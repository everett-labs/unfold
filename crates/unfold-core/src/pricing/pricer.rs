// Copyright 2027 Everett Labs Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Price contracts on a fitted expiry and share terminal trees and prices across views.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;
use std::sync::OnceLock;

use exn::bail;
use unfold_pricing::american::ExerciseTree;

use crate::contract::OptionKind;
use crate::ir::surface::SurfaceRef;
use crate::pricing::american::TreeMarket;
use crate::pricing::american::validate_tree_steps;
use crate::pricing::clock::ExerciseGridMode;
use crate::pricing::clock::PricingSurface;
use crate::pricing::clock::exercise_iv;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;
use crate::support::error::positive;

/// Premium under the fitted exercise style, in the same units as the quote.
#[derive(Clone, Copy)]
pub(crate) struct ContractPrice(pub(crate) f64);

/// Strike input in either contract units or a pre-validated forward ratio.
#[derive(Clone, Copy)]
pub(crate) enum PriceInput {
    ContractStrike(f64),
    NormalizedRatio(f64),
}

/// Surface-level contract pricer for one expiry, independent of coordinate views.
pub(crate) struct ContractPricer<'a> {
    surface: PricingSurface<'a>,
    index: usize,
    tree: OnceLock<Arc<ExerciseTree>>,
}

impl<'a> ContractPricer<'a> {
    pub(crate) fn new(surface: PricingSurface<'a>, index: usize) -> Self {
        Self {
            surface,
            index,
            tree: OnceLock::new(),
        }
    }

    pub(crate) fn try_new(surface: PricingSurface<'a>, index: usize) -> Result<Self> {
        if index >= surface.n_expiries() {
            bail!(UnfoldError::solver_failure(format!(
                "expiry index {index} out of range (len {})",
                surface.n_expiries()
            )));
        }
        Ok(Self::new(surface, index))
    }

    pub(crate) fn clone_settings(&self) -> Self {
        Self::new(self.surface, self.index)
    }

    pub(crate) fn min_tree_steps(&self) -> usize {
        self.surface.min_tree_steps
    }

    pub(crate) fn with_min_tree_steps(mut self, steps: usize) -> Result<Self> {
        validate_tree_steps(steps)?;
        if steps != self.surface.min_tree_steps {
            self.tree = OnceLock::new();
            self.surface.min_tree_steps = steps;
        }
        Ok(self)
    }

    pub(crate) fn normalized_price_at_ratio(
        surface: SurfaceRef<'_>,
        index: usize,
        kind: OptionKind,
        x: f64,
    ) -> f64 {
        let curve = surface.curve(index);
        let left = curve.breaks()[0];
        let normalized = match kind {
            OptionKind::Call => curve.call(x),
            // Avoid losing a tiny put by subtracting intrinsic from a full call.
            OptionKind::Put if x <= left => curve.put * (x / left).powf(curve.tails().0),
            OptionKind::Put => curve.call(x) - (1.0 - x),
        };
        // Resolve the zero boundary in solver units, before premium scaling.
        surface.resolve_zero(normalized)
    }

    pub(crate) fn validate_contract_strike(&self, strike: f64) -> Result<f64> {
        if strike == 0.0 {
            return Ok(0.0);
        }
        positive("strike", strike)?;
        let x = strike / self.forward();
        positive("K / F", x)?;
        Ok(x)
    }

    pub(crate) fn european_at_ratio(
        &self,
        kind: OptionKind,
        x: f64,
        normalized_units: bool,
    ) -> Result<f64> {
        let normalized = Self::normalized_price_at_ratio(*self.surface, self.index, kind, x);
        let price = if normalized_units {
            normalized
        } else {
            self.premium_scale() * normalized
        };
        non_negative("European price", price)?;
        Ok(price)
    }

    pub(crate) fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        let x = self.validate_contract_strike(strike)?;
        self.european_at_ratio(kind, x, false)
    }

    pub(crate) fn price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        Ok(self.price_legs(kind, PriceInput::ContractStrike(strike))?.0)
    }

    pub(crate) fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        if !self.surface.carry.spec.is_american() {
            self.validate_contract_strike(strike)?;
            return Ok(0.0);
        }
        let (price, european) = self.price_legs(kind, PriceInput::ContractStrike(strike))?;
        Ok(price - european)
    }

    pub(crate) fn audit_price(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&mut TerminalPrices>,
    ) -> Result<ContractPrice> {
        let Some(cache) = cache else {
            return self.contract_price(kind, strike, None);
        };
        // Calendar workers share the same immutable exercise grid while
        // owning disjoint prices. Each cache acquires a grid only on demand.
        let entry = cache.for_audit(
            self.index,
            self.surface.min_tree_steps,
            self.surface.mode,
            || Arc::clone(self.exercise_tree()),
        );
        if let Some(price) = entry.get(kind, strike) {
            return Ok(price);
        }
        let price = self.contract_price(kind, strike, Some(&entry.tree))?;
        entry.insert(kind, strike, price);
        Ok(price)
    }

    pub(crate) fn scoring_price(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&TerminalPrices>,
    ) -> Result<ContractPrice> {
        let Some(entry) = cache.and_then(|c| {
            c.for_scoring(self.index, self.surface.min_tree_steps, self.surface.mode)
        }) else {
            return self.contract_price(kind, strike, None);
        };
        if let Some(price) = entry.get(kind, strike) {
            return Ok(price);
        }
        self.contract_price(kind, strike, Some(&entry.tree))
    }

    pub(crate) fn price_legs(&self, kind: OptionKind, input: PriceInput) -> Result<(f64, f64)> {
        self.price_legs_with_tree(kind, input, None, None)
    }

    // Reuse the exercise IV for this same surface, expiry and contract strike.
    pub(crate) fn price_legs_with_iv(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
    ) -> Result<(f64, f64)> {
        self.price_legs_with_tree(kind, PriceInput::ContractStrike(strike), None, Some(sigma))
    }

    pub(super) fn with_refined_exercise(mut self) -> Self {
        if self.surface.mode == ExerciseGridMode::Uniform {
            self.tree = OnceLock::new();
            self.surface.mode = ExerciseGridMode::Refined;
        }
        self
    }

    pub(super) fn forward(&self) -> f64 {
        self.surface.carry.f[self.index]
    }

    pub(super) fn maturity(&self) -> f64 {
        self.surface.carry.times[self.index]
    }

    pub(super) fn premium_scale(&self) -> f64 {
        self.surface.carry.premium_scale(self.index)
    }

    /// Reprice a bumped European leg in contract units on this pricer's exercise grid.
    pub(super) fn bumped_exercise_price(
        &self,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
    ) -> Result<f64> {
        Self::exercise_price(self.exercise_tree(), kind, strike, sigma, european, 1.)
    }

    fn price_legs_with_tree(
        &self,
        kind: OptionKind,
        input: PriceInput,
        tree: Option<&ExerciseTree>,
        sigma: Option<f64>,
    ) -> Result<(f64, f64)> {
        let (european, strike, scale) = match input {
            PriceInput::ContractStrike(strike) => {
                let x = self.validate_contract_strike(strike)?;
                let european = self.european_at_ratio(kind, x, false)?;
                if !self.surface.carry.spec.is_american() {
                    return Ok((european, european));
                }
                (european, strike, 1.0)
            }
            PriceInput::NormalizedRatio(x) => {
                let european = self.european_at_ratio(kind, x, true)?;
                if !self.surface.carry.spec.is_american() {
                    return Ok((european, european));
                }
                // The tree, dividends and intrinsic-value floor all use contract units.
                let k = x * self.forward();
                if x > 0.0 {
                    positive("American tree strike", k)?;
                }
                (european, k, self.premium_scale())
            }
        };
        let tree = tree.unwrap_or_else(|| self.exercise_tree());
        let sigma = sigma.unwrap_or_else(|| exercise_iv(*self.surface, self.index, strike));
        let price = Self::exercise_price(tree, kind, strike, sigma, european, scale)?;
        Ok((price, european))
    }

    fn exercise_tree(&self) -> &Arc<ExerciseTree> {
        self.tree
            .get_or_init(|| Arc::new(TreeMarket::pricing_tree(self.surface, self.index)))
    }

    // Terminal prices are shared across views. Always use contract units.
    fn contract_price(
        &self,
        kind: OptionKind,
        strike: f64,
        tree: Option<&ExerciseTree>,
    ) -> Result<ContractPrice> {
        let (price, _) =
            self.price_legs_with_tree(kind, PriceInput::ContractStrike(strike), tree, None)?;
        Ok(ContractPrice(price))
    }

    fn exercise_price(
        tree: &ExerciseTree,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
        scale: f64,
    ) -> Result<f64> {
        let right = kind.pricing();
        let premium = tree.exercise_premium(right, strike, sigma);
        // Scale only the tree outputs. A zero premium must leave the spline value unchanged.
        let price = european + premium / scale;
        // f64::max would otherwise replace a NaN price with the exercise value.
        non_negative("American price", price)?;
        // In the tails the tree can use a reference volatility, so replacing
        // its European leg with the fitted price must preserve exercise rights.
        let floor = tree.exercise_floor(right, strike) / scale;
        non_negative("exercise value", floor)?;
        Ok(price.max(floor))
    }
}

/// Contract-unit prices on one surface, keyed by expiry, tree resolution and refinement.
#[derive(Default)]
pub(crate) struct TerminalPrices {
    trees: BTreeMap<(usize, usize, ExerciseGridMode), TerminalTree>,
}

impl TerminalPrices {
    // Futures trees depend only on their delivery block, even after interleaving.
    pub(crate) fn extend_delivery(&mut self, indices: &[usize], block: Self) {
        self.trees.extend(
            block
                .trees
                .into_iter()
                .map(|((i, steps, refine), tree)| ((indices[i], steps, refine), tree)),
        );
    }

    pub(crate) fn retain_refined(&mut self) {
        self.trees
            .retain(|&(_, _, mode), _| mode == ExerciseGridMode::Refined);
    }

    pub(crate) fn merge(&mut self, other: Self) {
        for (key, tree) in other.trees {
            match self.trees.entry(key) {
                Entry::Vacant(v) => {
                    v.insert(tree);
                }
                Entry::Occupied(mut e) => e.get_mut().prices.extend(tree.prices),
            }
        }
    }

    fn for_audit(
        &mut self,
        j: usize,
        min_steps: usize,
        mode: ExerciseGridMode,
        tree: impl FnOnce() -> Arc<ExerciseTree>,
    ) -> &mut TerminalTree {
        self.trees
            .entry((j, min_steps, mode))
            .or_insert_with(|| TerminalTree::new(tree()))
    }

    // Each validated quote occurs once. No need to retain scoring-only trees or prices.
    fn for_scoring(
        &self,
        j: usize,
        min_steps: usize,
        mode: ExerciseGridMode,
    ) -> Option<&TerminalTree> {
        self.trees.get(&(j, min_steps, mode))
    }
}

struct TerminalTree {
    tree: Arc<ExerciseTree>,
    prices: BTreeMap<(u64, bool), ContractPrice>,
}

impl TerminalTree {
    fn get(&self, kind: OptionKind, strike: f64) -> Option<ContractPrice> {
        self.prices
            .get(&(strike.to_bits(), kind == OptionKind::Call))
            .copied()
    }

    fn insert(&mut self, kind: OptionKind, strike: f64, price: ContractPrice) {
        self.prices
            .insert((strike.to_bits(), kind == OptionKind::Call), price);
    }

    fn new(tree: Arc<ExerciseTree>) -> Self {
        Self {
            tree,
            prices: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
impl TerminalPrices {
    pub(crate) fn assert_scoring_price(
        &self,
        surface: PricingSurface<'_>,
        j: usize,
        kind: OptionKind,
        strike: f64,
        expected: f64,
    ) {
        let tree = self
            .for_scoring(j, surface.min_tree_steps, surface.mode)
            .unwrap();
        assert_eq!(tree.get(kind, strike).unwrap().0, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;
    use crate::RatePoint;
    use crate::pricing::clock::exercise_iv_status;

    #[test]
    fn reusing_exercise_iv_preserves_both_price_legs_bit_for_bit() -> crate::Result<()> {
        for style in [American, European] {
            let spec = ContractSpec::linear_futures(style, Upfront);
            let mut expiry = ExpiryQuotes::new(1., vec![Quote::call(100., 7.95, 8.05)]);
            expiry.public_forward = Some(100.);
            let mut chain = OptionChain::new(spec, 0.01, vec![expiry]);
            // Positive rates give both futures rights a genuine exercise premium.
            chain.rate_curve = vec![RatePoint::new(1., 0.05)];
            let fit = crate::unfold(&chain)?;
            let surface = *fit.surface.view();
            let pricer = ContractPricer::try_new(surface, 0)?;
            for kind in [Call, Put] {
                let mut has_premium = false;
                for strike in [95., 100., 105.] {
                    let sigma = exercise_iv_status(*surface, 0, strike).0;
                    let expected = pricer.price_legs(kind, PriceInput::ContractStrike(strike))?;
                    let actual = pricer.price_legs_with_iv(kind, strike, sigma)?;
                    assert_eq!(
                        (actual.0.to_bits(), actual.1.to_bits()),
                        (expected.0.to_bits(), expected.1.to_bits()),
                        "{style:?} {kind:?} at {strike}"
                    );
                    has_premium |= actual.0 > actual.1;
                }
                assert_eq!(has_premium, style == American, "{style:?} {kind:?}");
            }
        }
        Ok(())
    }
}
