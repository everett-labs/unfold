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

//! Contract pricing, fixed-strike American calendar checks and continuous spline separation.

use std::array;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::OnceLock;

use exn::bail;

use crate::contract::OptionKind;
use crate::ir::carry::Carry;
use crate::ir::chain::DeliveryPair;
use crate::ir::chain::PreparedChain;
use crate::ir::spline::CallSpline;
use crate::ir::surface::SurfaceRef;
use crate::pricing::american::ContractPrice;
use crate::pricing::american::ExerciseTree;
use crate::pricing::american::TerminalPrices;
use crate::pricing::american::TreeMarket;
use crate::pricing::american::validate_tree_steps;
use crate::pricing::black::usable_iv;
use crate::pricing::clock::ExerciseGridMode;
use crate::pricing::clock::PricingSurface;
use crate::pricing::clock::exercise_iv;
use crate::pricing::shape::stationary;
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
        Ok(self
            .price_legs(kind, PriceInput::ContractStrike(strike), None)?
            .0)
    }

    pub(crate) fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        if !self.surface.carry.spec.is_american() {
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
        let sigma = exercise_iv(*self.surface, self.index, strike);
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
        self.surface.carry.f[self.index]
    }

    fn maturity(&self) -> f64 {
        self.surface.carry.times[self.index]
    }

    fn premium_scale(&self) -> f64 {
        self.surface.carry.premium_scale(self.index)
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
        let premium = tree.exercise_premium(kind, strike, sigma);
        // Scale only the tree outputs. A zero premium must leave the spline value unchanged.
        let price = european + premium / scale;
        // f64::max would otherwise replace a NaN price with the exercise value.
        non_negative("American price", price)?;
        // In the tails the tree can use a reference volatility, so replacing
        // its European leg with the fitted price must preserve exercise rights.
        let floor = tree.exercise_floor(kind, strike) / scale;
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
        self.price.0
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
        if !carry.spec.is_futures() {
            return carry.s0;
        }
        let pairs = carry.calendar.pairs();
        debug_assert!(!pairs.is_empty());
        pairs
            .iter()
            .map(|pair| carry.f[pair.earlier].min(carry.f[pair.later]))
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
        if near.0 - far.0 < maximum.max(tolerance) - 2. * tolerance {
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
            price: ContractPrice(even.0.midpoint(odd.0)),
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
    let pairs = surface.carry.calendar.pairs();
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
        let (lo, hi) = (pair.earlier, pair.later);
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
        let (lo, hi) = (pair.earlier, pair.later);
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
                        expiry_lo: surface.carry.expiries[lo].clone(),
                        expiry_hi: surface.carry.expiries[hi].clone(),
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

/// Expiries on the same delivery must share a quote rule and have nested joins.
pub(crate) fn consistent_delivery(surface: SurfaceRef<'_>, pair: DeliveryPair) -> bool {
    let (i, j) = (pair.earlier, pair.later);
    surface.quote_selection[i] == surface.quote_selection[j]
        && nests_within(surface.curve(i), surface.curve(j))
}

/// On a span of the combined knot grid, return the cubic in local coordinates
/// or `None` if the span lies in an analytic tail.
pub(crate) fn interior_piece(curve: &CallSpline, a: f64, b: f64) -> Option<[f64; 4]> {
    let (left, right) = curve.join_bounds();
    if b <= left || a >= right {
        return None;
    }
    Some(restricted_piece(curve, a, b))
}

/// Check both sides of every join, including analytical premiums that
/// may differ from the polynomial endpoint by a solver residual.
/// Return the largest gap per strike above a finite, nonnegative tolerance,
/// or a single NaN pair if separation cannot be certified.
pub(crate) fn violations(early: &CallSpline, late: &CallSpline, tol: f64) -> Vec<(f64, f64)> {
    calendar_cuts(early, late, tol).unwrap_or_else(|| vec![(f64::NAN, f64::NAN)])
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
            let sigma = usable_iv(x, trial / scale, maturity)?;
            Some((trial - call, sigma))
        })
}

fn finite(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

// A common binary scale preserves rounding while keeping tiny
// coefficients from vanishing in products and discriminants.
fn scaled_coefficients([a, b, c]: [f64; 3]) -> Option<[f64; 3]> {
    let peak = finite(a)?.abs().max(finite(b)?.abs()).max(finite(c)?.abs());
    if peak == 0. {
        return Some([0.; 3]);
    }

    let scale = libm::scalbn(1., libm::ilogb(peak));
    Some([a / scale, b / scale, c / scale])
}

// An overflowing quotient lies outside (0, 1) and says nothing
// about the other root. Only NaN makes a root indeterminate.
fn roots(a: f64, b: f64, c: f64) -> Option<[f64; 2]> {
    let [a, b, c] = scaled_coefficients([a, b, c])?;
    let roots = stationary(a, b, c);
    roots.iter().all(|r| !r.is_nan()).then_some(roots)
}

// Preserve relative differences between adjacent values, including when
// their individual logarithms round to the same number.
fn tail_log_ratio(a: f64, b: f64) -> f64 {
    if (a - b).abs() <= 0.5 * b {
        ((a - b) / b).ln_1p()
    } else {
        a.ln() - b.ln()
    }
}

// The exponent is nonpositive. A product overflowing to -infinity is
// complete decay, but a subnormal factor may still scale a large amount.
fn decayed(amount: f64, exponent: f64) -> f64 {
    let factor = exponent.exp();
    if factor.is_normal() {
        amount * factor
    } else {
        (amount.abs().ln() + exponent).exp().copysign(amount)
    }
}

#[derive(Clone, Copy)]
enum Tail {
    Power { put: f64, join: f64, alpha: f64 },
    Exponential { call: f64, join: f64, rate: f64 },
}

impl Tail {
    // Keep the distance to the join in local coordinates. Rounding a
    // strike to the join first can erase most of a steep tail's decay.
    fn log_base(self, start: f64, end: f64, u: f64) -> f64 {
        let h = end - start;
        match self {
            Self::Power { join, .. } => {
                let x = if u == 1. { end } else { start + h * u };
                if u == 0. || x < 0.5 * join {
                    tail_log_ratio(x, join)
                } else {
                    (((end - join) - h * (1. - u)) / join).ln_1p()
                }
            }
            Self::Exponential { join, .. } => {
                if u == 1. {
                    join - end
                } else {
                    (join - start) - h * u
                }
            }
        }
    }

    fn value(self, start: f64, end: f64, u: f64) -> f64 {
        match self {
            Self::Power { put, join, alpha } => {
                // Away from the join, retain exact powers without a log round trip.
                let x = if u == 1. {
                    end
                } else {
                    start + (end - start) * u
                };
                if x <= 0.5 * join {
                    let factor = (x / join).powf(alpha);
                    if factor.is_normal() {
                        return put * factor;
                    }
                }
                decayed(put, alpha * self.log_base(start, end, u))
            }
            Self::Exponential { call, rate, .. } => {
                decayed(call, rate * self.log_base(start, end, u))
            }
        }
    }

    // After dividing G' by the positive analytical slope factor, its
    // turns solve Q = w P' + (v + m u) P'' = 0. Keep P' intact here:
    // expanding Q can round a turn onto a zero of P' on steep wings.
    fn partitions(self, x: f64, h: f64, coefficients: [f64; 3]) -> Option<[[f64; 2]; 7]> {
        let [b, c, d] = scaled_coefficients(coefficients)?;
        let mut split = [[0.; 2]; 7];
        if [b, c, d] == [0.; 3] {
            return Some(split);
        }
        let (w, v, m, denom) = match self {
            Self::Power { alpha, .. } => {
                // Divide by h first, then normalize. Form w + 2m before
                // scaling to preserve the cancellation at alpha = 3.
                let start = x / h;
                let scale = (alpha - 1.).max(start).max(1.);
                (
                    (alpha - 1.) / scale,
                    -start / scale,
                    -1. / scale,
                    (alpha - 3.) / scale,
                )
            }
            Self::Exponential { rate, .. } => {
                let k = rate * h;
                if k > 1. {
                    let v = if k.is_finite() {
                        k.recip()
                    } else {
                        rate.recip() / h
                    };
                    (1., v, 0., 1.)
                } else {
                    (k, 1., 0., k)
                }
            }
        };
        let q = |u: f64| {
            let first = cubic_slope([b, c, d], u)?;
            let second = finite((6. * d).mul_add(u, 2. * c))?;
            if first == 0. {
                // Even if the reciprocal scale underflows, its sign is known.
                return (v.signum() * second).partial_cmp(&0.);
            }
            w.mul_add(first, m.mul_add(u, v) * second).partial_cmp(&0.)
        };
        // Q and P' can turn less than one ulp apart. Probe both sides
        // of each rounded vertex to catch a one-float sign change.
        let neighbors = |u| {
            [
                libm::nextafter(u, f64::NEG_INFINITY),
                u,
                libm::nextafter(u, f64::INFINITY),
            ]
        };
        let mut points = [0.; 6];
        if d != 0. {
            let p_vertex = -c / (3. * d);
            points[..3].copy_from_slice(&neighbors(p_vertex));
            if denom != 0. {
                // Keep the small vertex displacement separate. For a distant
                // P' vertex use the coefficient form to avoid cancellation.
                let vertex = if p_vertex.abs() <= 2. {
                    p_vertex - m.mul_add(p_vertex, v) / denom
                } else {
                    -c.mul_add(w + m, 3. * d * v) / (3. * d) / denom
                };
                points[3..].copy_from_slice(&neighbors(vertex));
            }
            points.sort_unstable_by(f64::total_cmp);
        }
        let (mut lo, mut left) = (0., q(0.)?);
        for (pair, hi) in split.iter_mut().zip(points.into_iter().chain([1.])) {
            if !(hi > lo && hi <= 1.) {
                continue;
            }
            let right = q(hi)?;
            if left != right {
                // Approach a zero at a boundary from the nonzero side.
                let sign = if left.is_eq() { right.reverse() } else { left };
                *pair = bisect(lo, hi, sign, q)?;
            }
            (lo, left) = (hi, right);
        }
        Some(split)
    }
}

// Compensated Horner evaluation of P'. Near a double root even the
// rounding of the inner multiply-add can reverse the slope. Recover
// the product residual and the sum residual (TwoSum) before scaling.
fn cubic_slope([b, c, d]: [f64; 3], u: f64) -> Option<f64> {
    let a = 3. * d;
    let product = a * u;
    let sum = product + 2. * c;
    let shift = sum - product;
    let error = (product - (sum - shift)) + (2. * c - shift) + a.mul_add(u, -product);
    finite(error.mul_add(u, sum.mul_add(u, b)))
}

// A steep tail can decay across the final pair of adjacent floats.
// Retain both candidates when no representable midpoint remains.
fn bisect(
    mut lo: f64,
    mut hi: f64,
    left: Ordering,
    slope: impl Fn(f64) -> Option<Ordering>,
) -> Option<[f64; 2]> {
    loop {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            return Some([lo, hi]);
        }
        let value = slope(mid)?;
        if value.is_eq() {
            return Some([mid; 2]);
        }
        if value == left {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

fn mixed_gaps(
    tail: Tail,
    x: f64,
    end: f64,
    late: [f64; 4],
    mut record: impl FnMut((f64, f64)),
) -> Option<()> {
    let h = end - x;
    let [mut a, mut b, c, d] = late;
    // The analytical slope is amplitude * exp(scale + power * log_base).
    // Compare magnitudes in log space so neither rate*h overflow nor a
    // vanishing premium can erase a sign change.
    let (amplitude, scale, power) = match tail {
        Tail::Power { put, join, alpha } => {
            a -= 1. - x;
            b += h;
            (put, alpha.ln() + (h / join).ln(), alpha - 1.)
        }
        Tail::Exponential { call, rate, .. } => (-call, rate.ln() + h.ln(), rate),
    };
    let gap = |u| {
        let strike = if u == 1. { end } else { x + h * u };
        let v = tail.value(x, end, u);
        Some((strike, finite(v - (((d * u + c) * u + b) * u + a))?))
    };
    let slope = |u| {
        let p = cubic_slope([b, c, d], u)?;
        if amplitude == 0. || p == 0. || amplitude.is_sign_positive() != p.is_sign_positive() {
            return amplitude.partial_cmp(&p);
        }
        let ratio =
            tail_log_ratio(amplitude.abs(), p.abs()) + scale + power * tail.log_base(x, end, u);
        (amplitude.signum() * ratio).partial_cmp(&0.)
    };
    let split = tail.partitions(x, h, [b, c, d])?;
    record(gap(0.)?);
    let (mut lo, mut left) = (0., slope(0.)?);
    for hi in split
        .into_iter()
        .flatten()
        .filter(|&u| u > 0. && u < 1.)
        .chain([1.])
    {
        let right = slope(hi)?;
        if !left.is_eq() && right == left.reverse() {
            for u in bisect(lo, hi, left, slope)? {
                record(gap(u)?);
            }
        }
        record(gap(hi)?);
        (lo, left) = (hi, right);
    }

    Some(())
}

fn nests_within(early: &CallSpline, late: &CallSpline) -> bool {
    let (l, r) = early.join_bounds();
    let (outer_l, outer_r) = late.join_bounds();
    let (alpha, rate) = early.tails();
    let (power, decay) = late.tails();
    0. < outer_l
        && outer_l <= l
        && l < 1.
        && 1. < r
        && r <= outer_r
        && alpha >= power
        && power > 1.
        && rate >= decay
        && decay > 0.
        && [early, late].into_iter().all(|curve| {
            let (power, rate) = curve.tails();
            curve.pieces.len() + 1 == curve.breaks().len()
                && [curve.put, curve.right, power, rate]
                    .into_iter()
                    .all(f64::is_finite)
                && curve
                    .breaks()
                    .windows(2)
                    .all(|p| p[0] < p[1] && p[1].is_finite())
        })
}

// Both ends must lie in a single spline span.
fn restricted_piece(curve: &CallSpline, a: f64, b: f64) -> [f64; 4] {
    let breaks = curve.breaks();
    let i = breaks[1..breaks.len() - 1].partition_point(|&u| u <= a);
    let x = breaks[i];
    let h = breaks[i + 1] - x;
    // Compose the local polynomial with u = shift + scale * t.
    let shift = (a - x) / h;
    let scale = (b - a) / h;
    let [a, b, c, d] = curve.pieces[i];
    [
        ((d * shift + c) * shift + b) * shift + a,
        ((3. * d * shift + 2. * c) * shift + b) * scale,
        (3. * d * shift + c) * scale * scale,
        d * scale * scale * scale,
    ]
}

fn calendar_cuts(early: &CallSpline, late: &CallSpline, tol: f64) -> Option<Vec<(f64, f64)>> {
    let (l, r) = early.join_bounds();
    let (outer_l, outer_r) = late.join_bounds();
    let (alpha, rate) = early.tails();
    let (power, decay) = late.tails();
    if !nests_within(early, late) || !tol.is_finite() || tol < 0. {
        return None;
    }

    let left = Tail::Power {
        put: early.put,
        join: l,
        alpha,
    };
    let right = Tail::Exponential {
        call: early.right,
        join: r,
        rate,
    };
    let mut cuts = Vec::new();
    let mut record = |(x, gap): (f64, f64)| {
        if gap > tol {
            cuts.push((x, gap));
        }
    };
    // In outward distance t = log(join/x) or x-join, the gap is
    // A exp(-fast t) - B exp(-slow t). Any positive maximum is at
    // the join unless both premiums are negative (solver residuals).
    for (tail, join, fast, b, slow) in [
        (left, outer_l, alpha, late.put, power),
        (right, outer_r, rate, late.right, decay),
    ] {
        let a = finite(tail.value(join, join, 0.))?;
        record((join, finite(a - b)?));
        if a >= 0. || b >= 0. || fast == slow {
            continue;
        }
        let log = tail_log_ratio(-a, -b) + tail_log_ratio(fast, slow);
        if log <= 0. {
            continue;
        }
        let delta = fast - slow;
        let gap = decayed(-b, -log * (slow / delta)) * (delta / fast);
        if gap > tol {
            let t = finite(log / delta)?;
            let x = match tail {
                Tail::Power { .. } => join * (-t).exp(),
                Tail::Exponential { .. } => finite(join + t)?,
            };
            if x == 0. {
                return None;
            }
            record((x, gap));
        }
    }

    let mut grid = early.breaks().to_vec();
    grid.extend_from_slice(late.breaks());
    grid.sort_unstable_by(f64::total_cmp);
    grid.dedup();
    for p in grid.windows(2) {
        let later = restricted_piece(late, p[0], p[1]);
        let Some(earlier) = interior_piece(early, p[0], p[1]) else {
            let tail = if p[1] <= l { left } else { right };
            mixed_gaps(tail, p[0], p[1], later, &mut record)?;
            continue;
        };
        let [a, b, c, d] = array::from_fn(|i| earlier[i] - later[i]);
        record((p[0], finite(a)?));
        for u in roots(3. * d, 2. * c, b)?
            .into_iter()
            .filter(|u| *u > 0. && *u < 1.)
            .chain([1.])
        {
            let value = finite(((d * u + c) * u + b) * u + a)?;
            let x = if u == 1. {
                p[1]
            } else {
                p[0] + (p[1] - p[0]) * u
            };
            record((x, value));
        }
    }

    cuts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(b.1.total_cmp(&a.1)));
    cuts.dedup_by(|a, b| a.0 == b.0);
    Some(cuts)
}

#[cfg(test)]
mod tests;
