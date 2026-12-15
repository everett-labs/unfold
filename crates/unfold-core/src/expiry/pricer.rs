// Copyright 2026 Everett Labs Developers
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

//! Contract pricing at one fitted expiry.

use std::fmt;
use std::sync::OnceLock;

use exn::bail;

use super::Coordinate;
use super::Expiry;
use crate::american::ExerciseTree;
use crate::american::TerminalPrices;
use crate::american::TerminalTree;
use crate::american::TreeMarket;
use crate::american::validate_tree_steps;
use crate::chain::OptionKind;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::prices::ContractPrice;
use crate::prices::ExercisePremium;
use crate::prices::NormalizedCall;
use crate::spline_qp::Surface;
use crate::validation::non_negative;
use crate::validation::positive;

/// A reusable pricer for one [`Expiry`]. The first American price request
/// prepares the exercise grid for all strikes in this view.
///
/// | View | Strike input | Premium output |
/// | --- | --- | --- |
/// | [`Expiry::pricer`] | `K` | Contract units |
/// | [`normalized()`](Self::normalized) | `K / F` | Normalized |
/// | [`log_moneyness()`](Self::log_moneyness) | `ln(K / F)` | Normalized |
///
/// Prices accept zero in strike and ratio coordinates. A negative log-moneyness
/// is valid and zero means at the forward. All inputs must be finite and their
/// conversions must fit in `f64`. Changing views preserves the tree settings.
///
/// ```
/// # fn example(expiry: unfold_core::Expiry<'_>) -> unfold_core::Result<()> {
/// use unfold_core::OptionKind::Call;
/// use unfold_core::OptionKind::Put;
///
/// let pricer = expiry.pricer().with_min_tree_steps(300)?;
/// let prices = pricer.prices(&[(Call, 95.0), (Put, 105.0)])?;
/// let premium = pricer.early_exercise_premium(Put, 105.0)?;
///
/// let normalized = pricer.normalized();
/// let atm = normalized.european_price(Call, 1.0)?;
/// let x = 105.0 / expiry.forward();
/// let put = normalized.price(Put, x)?;
/// let log_put = pricer.log_moneyness().price(Put, x.ln())?;
/// # Ok(())
/// # }
/// ```
pub struct Pricer<'a> {
    expiry: Expiry<'a>,
    coordinate: Coordinate,
    min_tree_steps: usize,
    tree: OnceLock<ExerciseTree>,
}

impl<'a> Pricer<'a> {
    pub(super) fn new(expiry: Expiry<'a>) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
            min_tree_steps: expiry.surface.default_min_tree_steps,
            tree: OnceLock::new(),
        }
    }

    fn with_coordinate(&self, coordinate: Coordinate) -> Self {
        Self {
            coordinate,
            min_tree_steps: self.min_tree_steps,
            expiry: self.expiry,
            tree: OnceLock::new(),
        }
    }

    /// Accept `K / F` and return normalized premiums. Linear premiums are divided
    /// by the fitted `D * F`, with `D` constrained to one for futures-style margin.
    /// Inverse premiums are already normalized.
    pub fn normalized(&self) -> Self {
        self.with_coordinate(Coordinate::Normalized)
    }

    /// Alias for [`normalized()`](Self::normalized), including its premium units.
    pub fn moneyness(&self) -> Self {
        self.normalized()
    }

    /// Accept `ln(K / F)` and return the same normalized premiums as
    /// [`normalized()`](Self::normalized). The forward strike is at zero, as in
    /// [`Distribution::log_returns`](crate::Distribution::log_returns).
    pub fn log_moneyness(&self) -> Self {
        self.with_coordinate(Coordinate::LogMoneyness)
    }

    fn exercise_tree(&self) -> &ExerciseTree {
        self.tree.get_or_init(|| {
            let surface = self.expiry.surface;
            TreeMarket::new(surface.carry(), surface)
                .for_expiry(self.expiry.index, self.min_tree_steps)
        })
    }

    /// Override the minimum tree size for this pricer only. The minimum is two.
    /// Long-dated American spot options may use more steps. European prices are unaffected.
    pub fn with_min_tree_steps(mut self, steps: usize) -> Result<Self> {
        validate_tree_steps(steps)?;
        if steps != self.min_tree_steps {
            self.tree = OnceLock::new();
            self.min_tree_steps = steps;
        }
        Ok(self)
    }

    /// Price under the fitted exercise style, in the active view's units.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) for an invalid
    /// strike in the current view or an unrepresentable conversion or price.
    pub fn price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        Ok(self.price_legs(kind, strike, self.coordinate, None)?.0)
    }

    pub(crate) fn effective_premium(
        &self,
        kind: OptionKind,
        strike: f64,
        entry: &mut TerminalTree,
    ) -> Result<ExercisePremium> {
        let (american, european) = self.contract_prices(kind, strike, Some(&entry.tree))?;
        entry.insert(kind, strike, american);
        Ok(ExercisePremium::new(american.value() - european))
    }

    pub(crate) fn audit_price(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&mut TerminalPrices>,
    ) -> Result<ContractPrice> {
        let Some(cache) = cache else {
            return Ok(self.contract_prices(kind, strike, None)?.0);
        };
        let entry = cache.for_audit(self.expiry.surface, self.expiry.index, self.min_tree_steps);
        if let Some(price) = entry.get(kind, strike) {
            return Ok(price);
        }
        let (price, _) = self.contract_prices(kind, strike, Some(&entry.tree))?;
        entry.insert(kind, strike, price);
        Ok(price)
    }

    pub(crate) fn scoring_price(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&TerminalPrices>,
    ) -> Result<ContractPrice> {
        let Some(entry) = cache.and_then(|c| c.for_scoring(self.expiry.index, self.min_tree_steps))
        else {
            return Ok(self.contract_prices(kind, strike, None)?.0);
        };
        if let Some(price) = entry.get(kind, strike) {
            return Ok(price);
        }
        Ok(self.contract_prices(kind, strike, Some(&entry.tree))?.0)
    }

    // Terminal prices are shared across views. Both legs always use contract units.
    fn contract_prices(
        &self,
        kind: OptionKind,
        strike: f64,
        tree: Option<&ExerciseTree>,
    ) -> Result<(ContractPrice, f64)> {
        let (price, european) = self.price_legs(kind, strike, Coordinate::Price, tree)?;
        Ok((ContractPrice::new(price), european))
    }

    /// Price (kind, strike coordinate) pairs in input order, including repeats.
    /// Stops on the first pricing error and reports its zero-based index in
    /// `contracts`. For partial results, call [`Self::price`] for each pair.
    pub fn prices(&self, contracts: &[(OptionKind, f64)]) -> Result<Vec<f64>> {
        contracts
            .iter()
            .enumerate()
            .map(|(i, &(kind, strike))| {
                self.price(kind, strike)
                    .with_context(|| format!("contracts[{i}] ({kind:?}, strike {strike})"))
            })
            .collect()
    }

    // Only an explicit zero strike may map to zero. Distribution thresholds
    // use the same coordinate transform but allow values outside the support.
    fn strike_ratio(&self, strike: f64, coordinate: Coordinate) -> Result<f64> {
        let x = coordinate.ratio(strike, self.expiry.forward());
        match coordinate {
            Coordinate::Price => {
                non_negative("strike", strike)?;
                if strike > 0.0 {
                    positive("K / F", x)?;
                }
            }
            Coordinate::Normalized => non_negative("K / F", x)?,
            Coordinate::LogMoneyness => positive("exp(log_moneyness)", x)?,
        }
        Ok(x)
    }

    fn premium_scale(&self) -> f64 {
        self.expiry.surface.carry().premium_scale(self.expiry.index)
    }

    /// Price assuming European exercise, independent of the tree size.
    /// Uses the same strike checks as [`Self::price`].
    pub fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        let x = self.strike_ratio(strike, self.coordinate)?;
        self.european_at_ratio(kind, x, self.coordinate)
    }

    fn european_at_ratio(&self, kind: OptionKind, x: f64, coordinate: Coordinate) -> Result<f64> {
        let surface = self.expiry.surface;
        let curve = surface.curve(self.expiry.index);
        let left = curve.breaks()[0];
        let normalized = match kind {
            OptionKind::Call => curve.call(x),
            // Avoid losing a tiny put by subtracting intrinsic from a full call.
            OptionKind::Put if x <= left => curve.put * (x / left).powf(curve.tails().0),
            OptionKind::Put => curve.call(x) - (1.0 - x),
        };
        // Resolve the zero boundary in solver units, before premium scaling.
        let normalized = surface.resolve_zero(normalized);
        let price = match coordinate {
            Coordinate::Price => self.premium_scale() * normalized,
            _ => normalized,
        };
        non_negative("European price", price)?;
        Ok(price)
    }

    /// The contract price less its European equivalent, including any intrinsic-value floor.
    /// Zero for European contracts after [strike validation](Self::price).
    pub fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        if !self.expiry.surface.spec().is_american() {
            self.strike_ratio(strike, self.coordinate)?;
            return Ok(0.0);
        }
        let (price, european) = self.price_legs(kind, strike, self.coordinate, None)?;
        Ok(price - european)
    }

    fn price_legs(
        &self,
        kind: OptionKind,
        strike: f64,
        coordinate: Coordinate,
        tree: Option<&ExerciseTree>,
    ) -> Result<(f64, f64)> {
        let x = self.strike_ratio(strike, coordinate)?;
        let european = self.european_at_ratio(kind, x, coordinate)?;
        if !self.expiry.surface.spec().is_american() {
            return Ok((european, european));
        }
        let surface = self.expiry.surface;
        let j = self.expiry.index;
        let forward = self.expiry.forward();
        // The tree, dividends and intrinsic-value floor all use contract units.
        let (strike, scale) = match coordinate {
            Coordinate::Price => (strike, 1.0),
            _ => {
                let k = x * forward;
                if x > 0.0 {
                    positive("American tree strike", k)?;
                }
                (k, self.premium_scale())
            }
        };
        let tree = tree.unwrap_or_else(|| self.exercise_tree());
        let sigma = surface.exercise_iv(j, strike);
        let price = Self::exercise_price(tree, kind, strike, sigma, european, scale)?;
        Ok((price, european))
    }

    fn exercise_price(
        tree: &ExerciseTree,
        kind: OptionKind,
        strike: f64,
        sigma: f64,
        european: f64,
        scale: f64,
    ) -> Result<f64> {
        let premium = tree.price(kind, strike, sigma).premium();
        // Scale only the tree outputs. A zero premium must leave the spline value unchanged.
        let price = european + premium.value() / scale;
        // f64::max would otherwise replace a NaN price with the exercise value.
        non_negative("American price", price)?;
        // In the tails the tree can use a reference volatility, so replacing
        // its European leg with the fitted price must preserve exercise rights.
        let floor = tree.floor.value(kind, strike) / scale;
        non_negative("exercise value", floor)?;
        Ok(price.max(floor))
    }
}

impl fmt::Debug for Pricer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pricer")
            .field("expiry", &self.expiry)
            .field("coordinate", &self.coordinate)
            .field("min_tree_steps", &self.min_tree_steps)
            .finish_non_exhaustive()
    }
}

/// Each resolution has its own lazy tree. Reprice the candidates that could
/// set the maximum on adjacent even and odd grids to reduce lattice oscillation.
pub(crate) struct CalendarPricers<'a> {
    coarse: Pricer<'a>,
    even: Pricer<'a>,
    odd: Pricer<'a>,
}

impl<'a> CalendarPricers<'a> {
    pub(crate) fn new(expiry: Expiry<'a>) -> Result<Self> {
        Ok(Self {
            coarse: expiry.pricer().with_min_tree_steps(75)?,
            even: expiry.pricer().with_min_tree_steps(200)?,
            odd: expiry.pricer().with_min_tree_steps(201)?,
        })
    }

    fn refined(
        &self,
        kind: OptionKind,
        strike: f64,
        mut cache: Option<&mut TerminalPrices>,
    ) -> Result<ContractPrice> {
        let even = self.even.audit_price(kind, strike, cache.as_deref_mut())?;
        let odd = self.odd.audit_price(kind, strike, cache)?;
        Ok(ContractPrice::new(even.value().midpoint(odd.value())))
    }

    pub(crate) const DEFAULT_TOLERANCE: f64 = 1e-3;

    pub(crate) fn tolerance(spot: f64, tick: f64, minimum: f64) -> f64 {
        minimum.max(2e-5 * spot).max((0.75 * tick).min(1e-4 * spot))
    }

    pub(crate) fn compare(
        &self,
        later: &Self,
        kind: OptionKind,
        strike: f64,
        tolerance: f64,
        maximum: f64,
        mut cache: Option<&mut TerminalPrices>,
    ) -> Result<(ContractPrice, ContractPrice)> {
        let near = self
            .coarse
            .audit_price(kind, strike, cache.as_deref_mut())?;
        let far = later
            .coarse
            .audit_price(kind, strike, cache.as_deref_mut())?;
        // A coarse tree can reverse the sign of a small inversion. Allow
        // one tolerance of lattice error on each leg before screening out
        // a pair that could cross the limit or beat an existing violation.
        if near.value() - far.value() >= maximum.max(tolerance) - 2. * tolerance {
            return Ok((
                self.refined(kind, strike, cache.as_deref_mut())?,
                later.refined(kind, strike, cache)?,
            ));
        }
        Ok((near, far))
    }

    /// Reprice over the observed inversion, using the actual change in
    /// contract units when the Black price bounds require a shorter step.
    pub(crate) fn slope(
        &self,
        kind: OptionKind,
        strike: f64,
        price: ContractPrice,
        gap: f64,
    ) -> Result<f64> {
        let expiry = self.even.expiry;
        let scale = self.even.premium_scale();
        let call = self.even.european_price(OptionKind::Call, strike)?;
        let european = self.even.european_price(kind, strike)?;
        let x = strike / expiry.forward();
        let Some((step, sigma)) = calendar_step(call, scale, x, expiry.maturity(), gap) else {
            bail!(UnfoldError::solver_failure(
                "invalid calendar price sensitivity"
            ));
        };
        let bumped = |p: &Pricer<'_>| {
            Pricer::exercise_price(p.exercise_tree(), kind, strike, sigma, european + step, 1.)
        };
        let moved = bumped(&self.even)?.midpoint(bumped(&self.odd)?);
        let slope = (moved - price.value()) / step;
        if !slope.is_finite() {
            bail!(UnfoldError::solver_failure(
                "nonfinite calendar price sensitivity"
            ));
        }
        Ok(slope)
    }
}

// A deep ITM call has a narrow price interval even when its premium is
// large. If neither full step is invertible, move halfway to the farther
// bound. The Black inverse also rejects prices indistinguishable from a bound.
fn calendar_step(call: f64, scale: f64, x: f64, maturity: f64, gap: f64) -> Option<(f64, f64)> {
    let lower = scale * OptionKind::Call.intrinsic(1., x);
    let farther = if scale - call >= call - lower {
        scale
    } else {
        lower
    };
    [call + gap, call - gap, call.midpoint(farther)]
        .into_iter()
        .find_map(|trial| {
            if !(lower < trial && trial < scale) || trial == call {
                return None;
            }
            let sigma = Surface::usable_iv(x, NormalizedCall::new(trial / scale), maturity)?;
            Some((trial - call, sigma))
        })
}

#[cfg(test)]
mod tests {
    use super::calendar_step;
    use crate::black::black_price;
    use crate::chain::OptionKind::Call;

    #[test]
    fn calendar_step_skips_prices_below_the_exercise_trees_iv_floor() {
        // With F=K=100 and one year left, a one-basis-point IV gives
        // about 0.004 of time value. Only the larger bump is usable as is.
        for gap in [0.003, 0.005] {
            let (step, sigma) = calendar_step(0., 100., 1., 1., gap).expect("usable step");
            assert!(sigma > 1e-4);
            assert_eq!(step == gap, gap == 0.005);
        }
    }

    #[test]
    fn calendar_step_stays_inside_both_call_bounds_in_contract_units() {
        // F=100, K=10 and D=1 put the call between 90 and 100. From 95
        // a six-unit inversion crosses both bounds. Either side alone
        // still has room for a full step from 93 or 97.
        for (call, full_step) in [(93., true), (95., false), (97., true)] {
            let (step, sigma) = calendar_step(call, 100., 0.1, 1., 6.).expect("interior price");
            let trial = black_price(Call, 100., 10., 1., sigma, 1.);
            assert!(trial > 90. && trial < 100. && trial != call);
            assert!((trial - call - step).abs() < 1e-9);
            assert_eq!(step.abs() == 6., full_step);
        }
    }
}
