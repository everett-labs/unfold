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
use std::sync::Arc;
use std::sync::OnceLock;

use exn::bail;

use crate::american::ExerciseTree;
use crate::american::TerminalPrices;
use crate::american::TreeMarket;
use crate::american::validate_tree_steps;
use crate::carry::CarryCurve;
use crate::chain::OptionKind;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::expiry::Coordinate;
use crate::expiry::Expiry;
use crate::expiry::Ratio;
use crate::prices::ContractPrice;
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
    refine: bool,
    tree: OnceLock<Arc<ExerciseTree>>,
}

impl Expiry<'_> {
    pub(super) fn normalized_price(self, kind: OptionKind, Ratio(x): Ratio) -> f64 {
        let surface = self.surface;
        let curve = surface.curve(self.index);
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
}

impl<'a> Pricer<'a> {
    pub(super) fn new(expiry: Expiry<'a>) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
            min_tree_steps: expiry.surface.default_min_tree_steps,
            refine: expiry.surface.refine_exercise,
            tree: OnceLock::new(),
        }
    }

    fn with_coordinate(&self, coordinate: Coordinate) -> Self {
        Self {
            coordinate,
            min_tree_steps: self.min_tree_steps,
            refine: self.refine,
            expiry: self.expiry,
            tree: OnceLock::new(),
        }
    }

    fn with_refined_exercise(mut self) -> Self {
        if !self.refine {
            self.tree = OnceLock::new();
            self.refine = true;
        }
        self
    }

    /// Accept `K / F` and return normalized premiums. Linear premiums are divided
    /// by the fitted `D * F`, with `D` constrained to one for futures-style margin.
    /// Inverse premiums are already normalized.
    pub fn normalized(&self) -> Self {
        self.with_coordinate(Coordinate::Normalized)
    }

    /// Accept `ln(K / F)` and return the same normalized premiums as
    /// [`normalized()`](Self::normalized). The forward strike is at zero, as in
    /// [`Distribution::log_returns`](crate::Distribution::log_returns).
    pub fn log_moneyness(&self) -> Self {
        self.with_coordinate(Coordinate::LogMoneyness)
    }

    fn exercise_tree(&self) -> &Arc<ExerciseTree> {
        self.tree.get_or_init(|| {
            let surface = self.expiry.surface;
            Arc::new(TreeMarket::pricing_tree(
                surface,
                self.expiry.index,
                self.min_tree_steps,
                self.refine,
            ))
        })
    }

    /// Override the minimum tree size for this pricer only. Accepts `2..=4096` steps.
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
        let entry = cache.for_audit(self.expiry.index, self.min_tree_steps, self.refine, || {
            Arc::clone(self.exercise_tree())
        });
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
        let Some(entry) =
            cache.and_then(|c| c.for_scoring(self.expiry.index, self.min_tree_steps, self.refine))
        else {
            return self.contract_price(kind, strike, None);
        };
        if let Some(price) = entry.get(kind, strike) {
            return Ok(price);
        }
        self.contract_price(kind, strike, Some(&entry.tree))
    }

    // Terminal prices are shared across views. Always use contract units.
    fn contract_price(
        &self,
        kind: OptionKind,
        strike: f64,
        tree: Option<&ExerciseTree>,
    ) -> Result<ContractPrice> {
        let (price, _) = self.price_legs(kind, strike, Coordinate::Price, tree)?;
        Ok(ContractPrice::new(price))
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

    fn strike_ratio(&self, strike: f64, coordinate: Coordinate) -> Result<Ratio> {
        match coordinate {
            Coordinate::Price => Ratio::from_strike(strike, self.expiry.forward()),
            Coordinate::Normalized => {
                non_negative("K / F", strike)?;
                Ok(Ratio(if strike == 0.0 { 0.0 } else { strike }))
            }
            Coordinate::LogMoneyness => {
                let x = strike.exp();
                positive("exp(log_moneyness)", x)?;
                Ok(Ratio(x))
            }
        }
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

    fn european_at_ratio(&self, kind: OptionKind, x: Ratio, coordinate: Coordinate) -> Result<f64> {
        let normalized = self.expiry.normalized_price(kind, x);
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
            Coordinate::Price => (if strike == 0.0 { 0.0 } else { strike }, 1.0),
            _ => {
                let k = if x.0 == 0.0 { 0.0 } else { x.0 * forward };
                if x.0 > 0.0 {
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

/// Adjacent even and odd grids reduce lattice oscillation. Each pricer
/// builds its own tree lazily, or borrows the corresponding terminal tree.
struct CalendarGrid<'a> {
    even: Pricer<'a>,
    odd: Pricer<'a>,
}

#[derive(Clone, Copy)]
enum CalendarResolution {
    Refined,
    Doubled,
}

/// Preserve the grid when repricing a leg to differentiate a calendar gap.
#[derive(Clone, Copy)]
pub(crate) struct CalendarPrice {
    price: ContractPrice,
    resolution: CalendarResolution,
}

impl CalendarPrice {
    pub fn value(self) -> f64 {
        self.price.value()
    }

    pub fn shifted(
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
    coarse: Pricer<'a>,
    refined: CalendarGrid<'a>,
    doubled: CalendarGrid<'a>,
}

impl<'a> CalendarPricers<'a> {
    pub(crate) fn new(expiry: Expiry<'a>) -> Result<Self> {
        const REFINED: usize = 200;
        let pricer = |n| {
            expiry
                .pricer()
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

    fn grid(&self, resolution: CalendarResolution) -> &CalendarGrid<'a> {
        match resolution {
            CalendarResolution::Refined => &self.refined,
            CalendarResolution::Doubled => &self.doubled,
        }
    }

    pub(crate) const DEFAULT_TOLERANCE: f64 = 1e-3;

    // Only deliveries contributing a comparison can set the premium scale.
    pub(crate) fn scale(carry: &CarryCurve) -> f64 {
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

    pub(crate) fn surface_tolerance(carry: &CarryCurve, tick: f64, minimum: f64) -> f64 {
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
        let expiry = grid.even.expiry;
        let scale = grid.even.premium_scale();
        let call = grid.even.european_price(OptionKind::Call, strike)?;
        let european = grid.even.european_price(kind, strike)?;
        let x = strike / expiry.forward();
        let Some((step, sigma)) = calendar_step(call, scale, x, expiry.maturity(), gap) else {
            return Ok(None);
        };
        let bumped = |p: &Pricer<'_>| {
            Pricer::exercise_price(p.exercise_tree(), kind, strike, sigma, european + step, 1.)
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
    use crate::black::black_price;
    use crate::chain::OptionKind::Call;
    use crate::expiry::pricer::calendar_step;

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
