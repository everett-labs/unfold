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

//! Surface-level contract pricing and fixed-strike American calendar checks.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::OnceLock;

use exn::bail;

use crate::ir::carry::Carry;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::delivery::DeliveryPair;
use crate::ir::contract::OptionKind;
use crate::ir::prices::ContractPrice;
use crate::ir::prices::NormalizedCall;
use crate::ir::surface::SurfaceRef;
use crate::pricing::american::ExerciseTree;
use crate::pricing::american::TerminalPrices;
use crate::pricing::american::TreeMarket;
use crate::pricing::american::validate_tree_steps;
use crate::pricing::black::usable_iv;
use crate::pricing::clock::ExerciseGridMode;
use crate::pricing::clock::PricingSurface;
use crate::pricing::clock::exercise_iv;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;
use crate::support::error::positive;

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
        let normalized = Self::normalized_price_at_ratio(self.surface.data, self.index, kind, x);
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
        Ok(self
            .price_legs(kind, PriceInput::ContractStrike(strike), None)?
            .0)
    }

    pub(crate) fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        if !self.surface.spec().is_american() {
            self.validate_contract_strike(strike)?;
            return Ok(0.0);
        }
        let (price, european) = self.price_legs(kind, PriceInput::ContractStrike(strike), None)?;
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

    pub(crate) fn price_legs(
        &self,
        kind: OptionKind,
        input: PriceInput,
        tree: Option<&ExerciseTree>,
    ) -> Result<(f64, f64)> {
        let (european, strike, scale) = match input {
            PriceInput::ContractStrike(strike) => {
                let x = self.validate_contract_strike(strike)?;
                let european = self.european_at_ratio(kind, x, false)?;
                if !self.surface.spec().is_american() {
                    return Ok((european, european));
                }
                (european, strike, 1.0)
            }
            PriceInput::NormalizedRatio(x) => {
                let european = self.european_at_ratio(kind, x, true)?;
                if !self.surface.spec().is_american() {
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
        let sigma = exercise_iv(self.surface.data, self.index, strike);
        let price = Self::exercise_price(tree, kind, strike, sigma, european, scale)?;
        Ok((price, european))
    }

    fn with_refined_exercise(mut self) -> Self {
        if self.surface.mode == ExerciseGridMode::Uniform {
            self.tree = OnceLock::new();
            self.surface.mode = ExerciseGridMode::Refined;
        }
        self
    }

    fn forward(&self) -> f64 {
        self.surface.carry().f[self.index]
    }

    fn maturity(&self) -> f64 {
        self.surface.carry().times[self.index]
    }

    fn premium_scale(&self) -> f64 {
        self.surface.carry().premium_scale(self.index)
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
        let (price, _) = self.price_legs(kind, PriceInput::ContractStrike(strike), tree)?;
        Ok(ContractPrice::new(price))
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

/// Preserve the grid when repricing a leg to differentiate a calendar gap.
#[derive(Clone, Copy)]
pub(crate) struct CalendarPrice {
    price: ContractPrice,
    resolution: CalendarResolution,
}

impl CalendarPrice {
    pub(crate) fn value(self) -> f64 {
        self.price.value()
    }

    pub(crate) fn shifted(
        self,
        pricers: &CalendarPricers<'_>,
        kind: OptionKind,
        strike: f64,
    ) -> Result<ContractPrice> {
        pricers
            .price(self.resolution, kind, strike, None)
            .map(|p| p.price)
    }
}

pub(crate) struct CalendarPricers<'a> {
    coarse: ContractPricer<'a>,
    refined: CalendarGrid<'a>,
    doubled: CalendarGrid<'a>,
}

impl<'a> CalendarPricers<'a> {
    pub(crate) fn new(surface: PricingSurface<'a>, index: usize) -> Result<Self> {
        const REFINED: usize = 200;
        let pricer = |n| {
            ContractPricer::try_new(surface, index)?
                .with_refined_exercise()
                .with_min_tree_steps(n)
        };
        let grid = |n| -> Result<_> {
            Ok(CalendarGrid {
                even: pricer(n)?,
                odd: pricer(n + 1)?,
            })
        };
        Ok(Self {
            coarse: pricer(75)?,
            refined: grid(REFINED)?,
            doubled: grid(2 * REFINED)?,
        })
    }

    // Only deliveries contributing a comparison can set the premium scale.
    pub(crate) fn scale(carry: &Carry) -> f64 {
        if !carry.is_futures() {
            return carry.s0;
        }
        let pairs = carry.calendar.pairs();
        debug_assert!(!pairs.is_empty());
        pairs
            .iter()
            .map(|pair| carry.f[pair.earlier()].min(carry.f[pair.later()]))
            .fold(f64::INFINITY, f64::min)
    }

    pub(crate) fn surface_tolerance(carry: &Carry, tick: f64, minimum: f64) -> f64 {
        Self::tolerance(Self::scale(carry), tick, minimum)
    }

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
    ) -> Result<Option<(CalendarPrice, CalendarPrice)>> {
        let near = self
            .coarse
            .audit_price(kind, strike, cache.as_deref_mut())?;
        let far = later
            .coarse
            .audit_price(kind, strike, cache.as_deref_mut())?;
        // A coarse tree can reverse the sign of a small inversion. Allow
        // one tolerance of lattice error on each leg before screening out
        // a pair that could cross the limit or beat an existing violation.
        if near.value() - far.value() < maximum.max(tolerance) - 2. * tolerance {
            return Ok(None);
        }
        let near = self.refined(kind, strike, cache.as_deref_mut())?;
        let far = later.refined(kind, strike, cache.as_deref_mut())?;
        let gap = near.value() - far.value();
        // Even a confirmed violation may require a larger correction
        // at double resolution. Select one grid for both legs of the cut.
        // Allow a quarter of the coarse margin on each refined leg.
        if gap >= maximum.max(tolerance) - 0.5 * tolerance {
            let grid = CalendarResolution::Doubled;
            let a = self.price(grid, kind, strike, cache.as_deref_mut())?;
            let b = later.price(grid, kind, strike, cache)?;
            if a.value() - b.value() > gap {
                return Ok(Some((a, b)));
            }
        }
        Ok(Some((near, far)))
    }

    pub(crate) fn refined(
        &self,
        kind: OptionKind,
        strike: f64,
        cache: Option<&mut TerminalPrices>,
    ) -> Result<CalendarPrice> {
        self.price(CalendarResolution::Refined, kind, strike, cache)
    }

    /// Reprice over the observed inversion, using the actual change in
    /// contract units when the Black price bounds require a shorter step.
    pub(crate) fn slope(
        &self,
        kind: OptionKind,
        strike: f64,
        price: CalendarPrice,
        gap: f64,
    ) -> Result<Option<f64>> {
        let grid = self.grid(price.resolution);
        let scale = grid.even.premium_scale();
        let call = grid.even.european_price(OptionKind::Call, strike)?;
        let european = grid.even.european_price(kind, strike)?;
        let x = strike / grid.even.forward();
        let Some((step, sigma)) = calendar_step(call, scale, x, grid.even.maturity(), gap) else {
            return Ok(None);
        };
        let bumped = |p: &ContractPricer<'_>| {
            ContractPricer::exercise_price(
                p.exercise_tree(),
                kind,
                strike,
                sigma,
                european + step,
                1.,
            )
        };
        let moved = bumped(&grid.even)?.midpoint(bumped(&grid.odd)?);
        let slope = (moved - price.value()) / step;
        if !slope.is_finite() {
            bail!(UnfoldError::solver_failure(
                "nonfinite calendar price sensitivity"
            ));
        }
        Ok(Some(slope))
    }

    fn grid(&self, resolution: CalendarResolution) -> &CalendarGrid<'a> {
        match resolution {
            CalendarResolution::Refined => &self.refined,
            CalendarResolution::Doubled => &self.doubled,
        }
    }

    pub(crate) const DEFAULT_TOLERANCE: f64 = 1e-3;

    fn price(
        &self,
        resolution: CalendarResolution,
        kind: OptionKind,
        strike: f64,
        mut cache: Option<&mut TerminalPrices>,
    ) -> Result<CalendarPrice> {
        let grid = self.grid(resolution);
        let even = grid.even.audit_price(kind, strike, cache.as_deref_mut())?;
        let odd = grid.odd.audit_price(kind, strike, cache)?;
        Ok(CalendarPrice {
            price: ContractPrice::new(even.value().midpoint(odd.value())),
            resolution,
        })
    }
}

#[derive(Debug)]
pub(crate) struct AmericanCalendarCheck {
    pub(crate) passed: Option<bool>,
    pub(crate) tolerance: f64,
    pub(crate) max_violation: Option<f64>,
    pub(crate) checked_pairs: usize,
    pub(crate) total_pairs: usize,
    pub(crate) comparisons: usize,
    pub(crate) worst: Option<CalendarInversion>,
}

#[derive(Debug)]
pub(crate) struct CalendarInversion {
    pub(crate) expiry_lo_index: usize,
    pub(crate) expiry_hi_index: usize,
    pub(crate) expiry_lo: Option<String>,
    pub(crate) expiry_hi: Option<String>,
    pub(crate) strike: f64,
    pub(crate) kind: OptionKind,
    pub(crate) price_lo: f64,
    pub(crate) price_hi: f64,
    pub(crate) inversion: f64,
}

/// Compare American prices at fixed listed strikes, in contract units.
pub(crate) fn check_american_calendar(
    surface: PricingSurface<'_>,
    chain: Option<&PreparedChain<'_>>,
    tolerance: f64,
    mut cache: Option<&mut TerminalPrices>,
) -> Result<AmericanCalendarCheck> {
    let pairs = surface.carry().calendar.pairs();
    let mut report = AmericanCalendarCheck {
        passed: None,
        tolerance,
        max_violation: None,
        checked_pairs: 0,
        total_pairs: pairs.len(),
        comparisons: 0,
        worst: None,
    };
    let Some(chain) = chain else {
        return Ok(report);
    };

    // Positive finite strikes have the same ordering as their unsigned bit patterns.
    let mut listed = vec![BTreeSet::new(); surface.n_expiries()];
    let mut inputs = vec![Vec::new(); surface.n_expiries()];
    for expiry in &chain.expiries {
        if let Some(j) = surface.matching_expiry_index(expiry) {
            inputs[j].push(expiry.input_index);
            listed[j].extend(
                chain.rows[expiry.rows.clone()]
                    .iter()
                    .map(|q| q.strike.to_bits()),
            );
        }
    }

    for &pair in pairs {
        let (lo, hi) = (pair.earlier(), pair.later());
        let common: Vec<_> = listed[lo]
            .intersection(&listed[hi])
            .map(|&bits| f64::from_bits(bits))
            .collect();
        if !common.is_empty() {
            report.check_pair(
                surface,
                pair,
                [&inputs[lo], &inputs[hi]],
                &common,
                cache.as_deref_mut(),
            )?;
        }
    }

    report.passed = report
        .max_violation
        .map(|violation| violation <= report.tolerance);
    Ok(report)
}

impl AmericanCalendarCheck {
    fn check_pair(
        &mut self,
        surface: PricingSurface<'_>,
        pair: DeliveryPair,
        inputs: [&[usize]; 2],
        strikes: &[f64],
        mut cache: Option<&mut TerminalPrices>,
    ) -> Result<()> {
        let (lo, hi) = (pair.earlier(), pair.later());
        let near = CalendarPricers::new(surface, lo).at_expiries(inputs[0].iter().copied())?;
        let far = CalendarPricers::new(surface, hi).at_expiries(inputs[1].iter().copied())?;
        self.checked_pairs += 1;
        let maximum = self.max_violation.get_or_insert(0.0);
        for kind in [OptionKind::Call, OptionKind::Put] {
            for &strike in strikes {
                self.comparisons += 1;
                let Some((price_lo, price_hi)) = near
                    .compare(
                        &far,
                        kind,
                        strike,
                        self.tolerance,
                        *maximum,
                        cache.as_deref_mut(),
                    )
                    .at_expiries(inputs.into_iter().flatten().copied())?
                else {
                    continue;
                };
                let inversion = price_lo.value() - price_hi.value();
                if inversion > *maximum {
                    *maximum = inversion;
                    self.worst = Some(CalendarInversion {
                        expiry_lo_index: lo,
                        expiry_hi_index: hi,
                        expiry_lo: surface.carry().labels()[lo].clone(),
                        expiry_hi: surface.carry().labels()[hi].clone(),
                        strike,
                        kind,
                        price_lo: price_lo.value(),
                        price_hi: price_hi.value(),
                        inversion,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Adjacent even and odd grids reduce lattice oscillation. Each pricer
/// builds its own tree lazily, or borrows the corresponding terminal tree.
struct CalendarGrid<'a> {
    even: ContractPricer<'a>,
    odd: ContractPricer<'a>,
}

#[derive(Clone, Copy)]
enum CalendarResolution {
    Refined,
    Doubled,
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
            let sigma = usable_iv(x, NormalizedCall::new(trial / scale), maturity)?;
            Some((trial - call, sigma))
        })
}

#[cfg(test)]
mod tests {
    use crate::ir::contract::OptionKind::Call;
    use crate::pricing::black::black_price;
    use crate::pricing::calendar::calendar_step;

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
