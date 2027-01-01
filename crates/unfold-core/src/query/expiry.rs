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

//! Borrowed views of fitted expiries.

mod delta;
mod distribution;
mod greeks;
mod pricer;

use std::fmt;

use crate::ir::carry::CarrySource;
use crate::ir::chain::PreparedExpiry;
use crate::ir::contract::OptionKind;
use crate::ir::prices::NormalizedCall;
use crate::pricing::black::BlackGreeks;
use crate::pricing::black::DeltaBasis;
use crate::pricing::black::GreekScale;
use crate::pricing::black::filter_iv;
use crate::pricing::black::implied_s_from_time_value;
use crate::pricing::black::implied_vol_from_normalized_call;
use crate::pricing::black::total_variance;
use crate::pricing::black::usable_iv;
use crate::pricing::surface::Surface;
use crate::query::carry::CarryPoint;
use crate::query::carry::CarryQuery;
use crate::query::expiry::delta::resolve;
use crate::query::expiry::distribution::PowerWing;
use crate::query::expiry::greeks::black;
use crate::query::expiry::greeks::dual;
use crate::query::expiry::greeks::scale;
use crate::query::expiry::greeks::surface;
use crate::support::error::Result;
use crate::support::error::non_negative;
use crate::support::error::positive;
use crate::support::numerics::smoothstep;

pub use crate::query::expiry::delta::DeltaPoint;
pub use crate::query::expiry::distribution::Distribution;
pub use crate::query::expiry::distribution::ExpectationEstimate;
pub use crate::query::expiry::distribution::ExpectationOptions;
pub use crate::query::expiry::distribution::ModelFreeVariance;
pub use crate::query::expiry::distribution::Moments;
pub use crate::query::expiry::distribution::VarianceBreakdown;
pub use crate::query::expiry::greeks::DualGreeks;
pub use crate::query::expiry::greeks::SurfaceGreeks;
pub use crate::query::expiry::pricer::Pricer;

/// One fitted expiry, borrowed from a [`Surface`].
///
/// Use [`Surface::expiries`] to visit fitted expiries in ascending maturity order.
/// [`Self::delivery`] identifies the underlying futures contract when supplied.
/// For a single column across all maturities, use [`Surface::carry`].
#[derive(Clone, Copy)]
pub struct Expiry<'a> {
    surface: &'a Surface,
    index: usize,
}

/// European-equivalent prices and distribution from [`Surface::interpolate_expiry`].
/// Before the first expiry, linear spot uses the fitted spot and inverse spot
/// requires `spot_ref`. Futures cannot extrapolate there. No exercise tree is built.
#[derive(Clone, Copy, Debug)]
pub struct InterpolatedExpiry<'a> {
    source: Source<'a>,
    carry: CarryPoint,
}

/// Terminal price divided by the forward, independent of the active coordinate.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
struct Ratio(f64);

impl Ratio {
    fn otm_side(self) -> OptionKind {
        if self.0 >= 1. {
            OptionKind::Call
        } else {
            OptionKind::Put
        }
    }

    fn from_positive_strike(strike: f64, forward: f64) -> Result<Self> {
        positive("strike", strike)?;
        let x = strike / forward;
        positive("K / F", x)?;
        Ok(Self(x))
    }

    // Only an explicit zero strike may map to zero when pricing.
    fn from_strike(strike: f64, forward: f64) -> Result<Self> {
        if strike == 0.0 {
            return Ok(Self(0.0));
        }
        Self::from_positive_strike(strike, forward)
    }
}

/// Input coordinate shared by the pricer and the terminal distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Coordinate {
    Price,
    Normalized,
    LogMoneyness,
}

impl Coordinate {
    fn ratio(self, value: f64, forward: f64) -> f64 {
        match self {
            Self::Price => value / forward,
            Self::Normalized => value,
            Self::LogMoneyness => value.exp(),
        }
    }
}

impl Surface {
    /// Fitted expiry at a zero-based index in ascending maturity order.
    /// Returns `None` if the index is out of bounds.
    pub fn expiry(&self, index: usize) -> Option<Expiry<'_>> {
        (index < self.n_expiries()).then_some(Expiry {
            surface: self,
            index,
        })
    }

    /// Scoring and calendar coverage must identify the same listed contract.
    pub(crate) fn matching_expiry(
        &self,
        expiry: &PreparedExpiry<'_>,
    ) -> Option<(usize, Expiry<'_>)> {
        self.matching_expiry_index(expiry).map(|index| {
            (
                index,
                Expiry {
                    surface: self,
                    index,
                },
            )
        })
    }

    /// Tail-smoothed European implied volatility at expiry `j` and ratio `K / F`.
    ///
    /// As normalized time value falls from 6e−5 to 1.8e−5, move from the
    /// Black inverse to the shifted reference IV. Wing IV may then diverge from
    /// the implied volatility of [`Expiry::european_price`].
    #[inline]
    pub(crate) fn smoothed_iv_at_ratio(&self, j: usize, x: f64) -> f64 {
        let call = self.curve(j).normalized_call(x);
        let c = call.value();
        let time_value = if x >= 1.0 { c } else { c - (1.0 - x) };
        let strict_iv = implied_vol_from_normalized_call(x, call, self.maturities()[j]);
        let reference_iv = self.reference_iv(j);
        let (tail_delta_l, tail_delta_r) = self.tail_deltas(j);
        let delta = if x >= 1.0 { tail_delta_r } else { tail_delta_l };
        let iv_tail = (reference_iv + delta).max(1e-4);

        let log_lo = 1.8e-5_f64.ln();
        let log_hi = 6.0e-5_f64.ln();
        let blend = smoothstep(time_value.max(1e-16).ln(), log_lo, log_hi);
        let spline_iv = if strict_iv.is_finite() {
            strict_iv
        } else {
            iv_tail
        };
        blend * spline_iv + (1.0 - blend) * iv_tail
    }

    /// Find a fitted expiry by its exact, case-sensitive label.
    /// Expiries without a label are skipped.
    pub fn expiry_by_label(&self, label: &str) -> Option<Expiry<'_>> {
        self.expiries().find(|expiry| expiry.label() == Some(label))
    }

    /// All fitted expiries in ascending maturity order, including unlabelled ones.
    ///
    /// ```
    /// # fn example(surface: &unfold_core::Surface) {
    /// for expiry in surface.expiries() {
    ///     println!("T={} F={}", expiry.maturity(), expiry.forward());
    /// }
    /// # }
    /// ```
    pub fn expiries(&self) -> impl ExactSizeIterator<Item = Expiry<'_>> + DoubleEndedIterator {
        (0..self.n_expiries()).map(|index| Expiry {
            surface: self,
            index,
        })
    }

    fn tail_deltas(&self, j: usize) -> (f64, f64) {
        *self.tail_deltas[j].get_or_init(|| {
            let curve = self.curve(j);
            let peak = curve
                .breaks()
                .iter()
                .map(|&x| curve.density(x))
                .fold(0.0_f64, f64::max);
            let density_floor = 1e-5 * peak;
            (
                self.tail_offset(j, OptionKind::Put, density_floor),
                self.tail_offset(j, OptionKind::Call, density_floor),
            )
        })
    }

    /// Match the reference IV to the spline at the outermost reliable time value.
    /// A put measures time value on the left wing, a call on the right.
    fn tail_offset(&self, j: usize, wing: OptionKind, density_floor: f64) -> f64 {
        const TARGET: f64 = 5e-5;
        let curve = self.curve(j);
        let grid = curve.breaks();
        let time_value = |x: f64, call: f64| match wing {
            OptionKind::Put => call - (1.0 - x),
            OptionKind::Call => call,
        };
        let reliable = |&i: &usize| {
            let x = grid[i];
            let on_wing = match wing {
                OptionKind::Put => x <= 1.0,
                OptionKind::Call => x >= 1.0,
            };
            on_wing && time_value(x, curve.call(x)) >= TARGET && curve.density(x) >= density_floor
        };
        let mut knots = 0..grid.len();
        let inner = match wing {
            OptionKind::Put => knots.find(reliable),
            OptionKind::Call => knots.rfind(reliable),
        };
        let Some(i) = inner else {
            return 0.0;
        };
        let outer = match wing {
            OptionKind::Put => i.checked_sub(1),
            OptionKind::Call => (i + 1 < grid.len()).then_some(i + 1),
        };

        let mut x = grid[i];
        if let Some(next) = outer.filter(|&k| time_value(grid[k], curve.call(grid[k])) < TARGET) {
            // Inside and outside refer to distance from the forward, so this
            // bisection works in either direction.
            let mut inside = x;
            let mut outside = grid[next];
            for _ in 0..8 {
                let mid = 0.5 * (inside + outside);
                if time_value(mid, curve.call(mid)) >= TARGET {
                    inside = mid;
                } else {
                    outside = mid;
                }
            }
            x = 0.5 * (inside + outside);
        }
        let call = curve.normalized_call(x);
        let iv = implied_vol_from_normalized_call(x, call, self.maturities()[j]);
        let reference = self.reference_iv(j);
        if iv.is_finite() && reference.is_finite() {
            (iv - reference).clamp(-0.50, 0.50)
        } else {
            0.0
        }
    }
}

// Use each view's target carry for all smile queries.
macro_rules! smile_queries {
    ($this:ident, $source:expr, $surface:expr) => {
        fn greek_scale(&$this, basis: DeltaBasis) -> Result<GreekScale> {
            scale(
                basis, $surface, $this.forward(), $this.discount_factor(),
                $this.prepaid_forward(), $this.zero_rate(), $this.implied_yield(),
            )
        }

        /// Sticky-moneyness sensitivities on the undiscounted forward basis.
        /// For inverse contracts these differentiate the quote equivalent `F * V_coin`.
        pub fn surface_greeks(&self, kind: OptionKind, strike: f64) -> Result<SurfaceGreeks> {
            self.surface_greeks_with(kind, strike, DeltaBasis::Forward)
        }

        /// [`SurfaceGreeks`] at fixed strike with the normalized smile held fixed.
        /// Unsupported bases are rejected before checking that the strike and
        /// its forward ratio are finite and positive. No IV or exercise tree is needed.
        pub fn surface_greeks_with(
            &$this,
            kind: OptionKind,
            strike: f64,
            basis: DeltaBasis,
        ) -> Result<SurfaceGreeks> {
            let scale = $this.greek_scale(basis)?;
            surface($source, kind, strike, scale)
        }

        /// Strike derivatives of [European price](Self::european_price) in native
        /// premium units. Both the strike and its ratio to the forward must be
        /// finite and positive. No implied volatility or exercise tree is needed.
        pub fn dual_greeks(&$this, kind: OptionKind, strike: f64) -> Result<DualGreeks> {
            dual($source, kind, strike, $this.prepaid_forward())
        }

        /// European-equivalent Black Greeks on the undiscounted forward basis.
        /// See [`Self::black_greeks_with`] for strike and IV requirements.
        pub fn black_greeks(&self, kind: OptionKind, strike: f64) -> Result<Option<BlackGreeks>> {
            self.black_greeks_with(kind, strike, DeltaBasis::Forward)
        }

        /// Fixed-volatility [`BlackGreeks`] at the strict [IV](Self::iv).
        /// Returns `None` when that IV is unavailable. Unsupported bases are
        /// rejected before checking the strike or looking up IV.
        pub fn black_greeks_with(
            &$this,
            kind: OptionKind,
            strike: f64,
            basis: DeltaBasis,
        ) -> Result<Option<BlackGreeks>> {
            let scale = $this.greek_scale(basis)?;
            let Some(iv) = $this.iv(strike)? else { return Ok(None) };
            black(scale, kind, strike, $this.forward(), $this.maturity(), iv).map(Some)
        }

        /// [`Self::smile_at_delta_with`] using undiscounted Black forward delta.
        pub fn smile_at_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<DeltaPoint>> {
            self.smile_at_delta_with(kind, delta, DeltaBasis::Forward)
        }

        /// Resolve a signed Black delta using strict European-equivalent [IV](Self::iv).
        /// Calls require positive and puts negative delta, with magnitude below the
        /// [basis](DeltaBasis) multiplier. Returns `None` for unavailable strikes or IV.
        /// Invalid inputs or unsupported bases return [`InvalidInput`](crate::ErrorKind::InvalidInput).
        /// Ambiguity or failed convergence returns [`SolverFailure`](crate::ErrorKind::SolverFailure).
        pub fn smile_at_delta_with(
            &$this,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<DeltaPoint>> {
            let m = basis.multiplier($surface, $this.discount_factor(), $this.prepaid_forward())?;
            resolve($source, $this.maturity(), kind, delta, basis, m, |k| $this.iv(k))
        }

        /// Strike from [`Self::smile_at_delta`].
        pub fn strike_for_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<f64>> {
            Ok(self.smile_at_delta(kind, delta)?.map(|p| p.strike))
        }

        /// Strike from [`Self::smile_at_delta_with`].
        pub fn strike_for_delta_with(
            &self,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<f64>> {
            let point = self.smile_at_delta_with(kind, delta, basis)?;
            Ok(point.map(|p| p.strike))
        }

        /// Strict IV from [`Self::smile_at_delta`].
        pub fn iv_at_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<f64>> {
            Ok(self.smile_at_delta(kind, delta)?.map(|p| p.iv))
        }

        /// Strict IV from [`Self::smile_at_delta_with`].
        pub fn iv_at_delta_with(
            &self,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<f64>> {
            Ok(self.smile_at_delta_with(kind, delta, basis)?.map(|p| p.iv))
        }

        /// Total implied variance to expiry, `iv(strike)² × maturity`.
        /// Uses the strict European-equivalent [IV](Self::iv), including for American
        /// options. Preserves both the errors and the `Ok(None)` result of [`Self::iv`].
        pub fn total_variance(&self, strike: f64) -> Result<Option<f64>> {
            Ok(self.iv(strike)?.map(|iv| total_variance(iv, self.maturity())))
        }
    };
}

impl<'a> Expiry<'a> {
    /// Label supplied with the quotes, if any.
    pub fn label(&self) -> Option<&'a str> {
        self.surface.carry().labels()[self.index].as_deref()
    }

    /// Supplied futures delivery, or `None` for independent futures and spot options.
    pub fn delivery(&self) -> Option<&'a str> {
        self.surface.carry().deliveries()[self.index].as_deref()
    }

    /// Time to expiry in years.
    pub fn maturity(&self) -> f64 {
        self.surface.carry().maturities()[self.index]
    }

    /// Forward price F(T).
    pub fn forward(&self) -> f64 {
        self.surface.carry().forwards()[self.index]
    }

    /// Discount factor D(T) for upfront linear contracts.
    pub fn discount_factor(&self) -> Option<f64> {
        self.surface
            .carry()
            .discount_factors()
            .map(|d| d[self.index])
    }

    /// Prepaid forward D(T) F(T) for upfront linear contracts.
    pub fn prepaid_forward(&self) -> Option<f64> {
        self.surface
            .carry()
            .prepaid_forwards()
            .map(|a| a[self.index])
    }

    /// Continuously compounded zero rate for upfront linear contracts.
    pub fn zero_rate(&self) -> Option<f64> {
        self.surface.carry().zero_rates().map(|r| r[self.index])
    }

    /// Total implied yield including discrete dividends, for linear spot options.
    pub fn implied_yield(&self) -> Option<f64> {
        self.surface.carry().implied_yields().map(|q| q[self.index])
    }

    /// How the forward at this maturity was obtained.
    pub fn carry_source(&self) -> CarrySource {
        self.surface.carry().sources()[self.index]
    }

    /// Lowest and highest listed strikes with two-sided quotes selected by the
    /// resolved reporting and scoring rule. A listed two-sided quote still
    /// counts even if the American fit screens out its bid.
    /// The default joint fit also considers quotes outside this range.
    ///
    /// One-sided bounds do not extend the range. A single strike gives equal
    /// endpoints. Returns `None` if no selected quote has both a bid and an ask.
    pub fn quoted_strike_range(&self) -> Option<(f64, f64)> {
        self.surface.quoted_strike_range(self.index)
    }

    /// Risk-neutral distribution of the terminal price at this expiry.
    pub fn distribution(&self) -> Distribution<'a> {
        Distribution::new(Source::Mixture(Mixture::Fitted(*self)))
    }

    /// Create a reusable pricer with the fit's minimum tree size.
    pub fn pricer(&self) -> Pricer<'a> {
        Pricer::new(*self)
    }

    /// Price with the contract's exercise style and the fit's pricing settings.
    /// Accepts finite, nonnegative strikes, including the zero-strike limit.
    pub fn price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.pricer().price(kind, strike)
    }

    /// Price (kind, strike) pairs in input order, sharing the tree schedules.
    /// On failure the error identifies the first invalid pair by its zero-based index.
    pub fn prices(&self, contracts: &[(OptionKind, f64)]) -> Result<Vec<f64>> {
        self.pricer().prices(contracts)
    }

    /// Price assuming European exercise, even for an American contract.
    /// Accepts the same strikes as [`Self::price`].
    pub fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.pricer().european_price(kind, strike)
    }

    /// Contract price minus [`Self::european_price`]. Zero for European contracts.
    /// Accepts the same strikes as [`Self::price`].
    pub fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.pricer().early_exercise_premium(kind, strike)
    }

    /// Annualized Black-76 IV implied by [`Self::european_price`], including for
    /// American contracts.
    ///
    /// | Result | Meaning |
    /// | --- | --- |
    /// | `Ok(Some(iv))` | The price implies an annualized volatility. |
    /// | `Ok(None)` | Time value is negligible or inversion failed. |
    /// | `Err(...)` | The strike or its ratio to the forward is outside the valid range. |
    ///
    /// Use [`Self::iv_smoothed`] to blend in a flat wing IV. To skip unavailable
    /// values while propagating input errors, use `?` before matching the option.
    ///
    /// ```
    /// # fn smile(expiry: unfold_core::Expiry<'_>, strikes: &[f64]) -> unfold_core::Result<()> {
    /// for &k in strikes {
    ///     let Some(iv) = expiry.iv(k)? else { continue };
    ///     println!("{k} {iv}");
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) unless both the
    /// strike and its ratio to the forward are finite and strictly positive.
    pub fn iv(&self, strike: f64) -> Result<Option<f64>> {
        let Ratio(x) = Ratio::from_positive_strike(strike, self.forward())?;
        Ok(self.surface.iv_at_ratio(self.index, x))
    }

    /// Strict implied volatility at the forward strike.
    pub fn atm_iv(&self) -> Option<f64> {
        self.surface.iv_at_ratio(self.index, 1.0)
    }

    smile_queries!(self, Source::Mixture(Mixture::Fitted(*self)), self.surface);

    /// [Total implied variance](Self::total_variance) at the forward strike.
    /// Uses the fitted IV without the adjustments applied for maturity interpolation.
    pub fn atm_total_variance(&self) -> Option<f64> {
        self.atm_iv().map(|iv| total_variance(iv, self.maturity()))
    }

    /// European-equivalent IV for a positive strike. At low time value, it blends
    /// toward a flat wing IV adjusted to the fitted smile where possible.
    /// Far-wing values may diverge from [`Self::iv`].
    /// Rejects invalid strikes just like [`Self::iv`].
    pub fn iv_smoothed(&self, strike: f64) -> Result<f64> {
        let Ratio(x) = Ratio::from_positive_strike(strike, self.forward())?;
        let iv = self.surface.smoothed_iv_at_ratio(self.index, x);
        positive("smoothed IV", iv)?;
        Ok(iv)
    }
}

impl fmt::Debug for Expiry<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Expiry")
            .field("label", &self.label())
            .field("delivery", &self.delivery())
            .field("maturity", &self.maturity())
            .field("forward", &self.forward())
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug)]
struct Contraction<'a> {
    expiry: Expiry<'a>,
    forward: f64,
    s: f64,
    log_mean: f64,
    wing: PowerWing,
    total: f64,
}

#[derive(Clone, Copy, Debug)]
enum Mixture<'a> {
    Fitted(Expiry<'a>),
    Blended {
        lo: Expiry<'a>,
        hi: Expiry<'a>,
        weight: f64,
        forward: f64,
    },
}

#[derive(Clone, Copy, Debug)]
enum Source<'a> {
    Mixture(Mixture<'a>),
    Contracted(Contraction<'a>),
}

impl Source<'_> {
    fn premium_scale(self, prepaid: Option<f64>) -> f64 {
        let expiry = match self {
            // Preserve the stored solver scale even for futures-style margin.
            Self::Mixture(Mixture::Fitted(e)) => return e.surface.carry().premium_scale(e.index),
            Self::Mixture(Mixture::Blended { lo, .. }) => lo,
            Self::Contracted(c) => c.expiry,
        };
        if expiry.surface.spec().is_inverse() {
            1.
        } else {
            prepaid.unwrap_or_else(|| self.forward())
        }
    }

    fn forward(self) -> f64 {
        match self {
            Self::Mixture(Mixture::Fitted(e)) => e.forward(),
            Self::Mixture(Mixture::Blended { forward, .. }) => forward,
            Self::Contracted(c) => c.forward,
        }
    }
}

impl<'a> Mixture<'a> {
    fn components(self) -> impl Iterator<Item = (f64, Expiry<'a>)> {
        match self {
            Self::Fitted(e) => [Some((1., e)), None],
            Self::Blended { lo, hi, weight, .. } => [Some((1. - weight, lo)), Some((weight, hi))],
        }
        .into_iter()
        .flatten()
    }

    fn blend(self, f: impl Fn(Expiry<'a>) -> f64) -> f64 {
        self.components().map(|(w, e)| w * f(e)).sum()
    }
}

impl Surface {
    /// Interpolate with default carry settings through the last listed expiry.
    /// Positive maturities before the first expiry require an available spot price:
    /// linear spot uses the fitted spot, inverse spot requires `spot_ref`, and
    /// futures do not support short-end extrapolation.
    pub fn interpolate_expiry(&self, maturity: f64) -> Result<InterpolatedExpiry<'_>> {
        self.interpolate_expiry_with(maturity, CarryQuery::default())
    }

    /// Blend at fixed strike-to-forward ratio using the delivery's ATM variance clock.
    /// Before the first expiry, contract its log returns by the square root
    /// of relative maturity and recenter to preserve the forward. This requires
    /// an available spot price as in [`Self::interpolate_expiry`].
    pub fn interpolate_expiry_with(
        &self,
        maturity: f64,
        query: CarryQuery<'_>,
    ) -> Result<InterpolatedExpiry<'_>> {
        let (carry, group) = self.carry().interpolate_in_group(maturity, query)?;
        let indices = group.expiries();
        let expiry = |index| Expiry {
            surface: self,
            index,
        };
        let i = indices.partition_point(|&j| self.maturities()[j] < maturity);
        let hi = expiry(indices[i]);
        let source = match i {
            _ if hi.maturity() == maturity => Source::Mixture(Mixture::Fitted(hi)),
            0 => Source::Contracted(Contraction::new(hi, maturity, carry.forward)?),
            1.. => Source::Mixture(Mixture::Blended {
                lo: expiry(indices[i - 1]),
                hi,
                weight: self.variance_weight(group.id(), i - 1, i, maturity),
                forward: carry.forward,
            }),
        };
        Ok(InterpolatedExpiry { source, carry })
    }
}

impl<'a> InterpolatedExpiry<'a> {
    /// Supplied futures delivery, if any.
    pub fn delivery(&self) -> Option<&'a str> {
        self.representative().delivery()
    }

    /// Carry at the requested maturity.
    pub fn carry(&self) -> CarryPoint {
        self.carry
    }

    /// Time to expiry in years.
    pub fn maturity(&self) -> f64 {
        self.carry.maturity
    }

    /// Forward price.
    pub fn forward(&self) -> f64 {
        self.carry.forward
    }

    /// Discount factor for upfront linear contracts.
    pub fn discount_factor(&self) -> Option<f64> {
        self.carry.discount_factor
    }

    /// Discounted forward for upfront linear contracts.
    pub fn prepaid_forward(&self) -> Option<f64> {
        self.carry.prepaid_forward
    }

    /// Continuously compounded zero rate.
    pub fn zero_rate(&self) -> Option<f64> {
        self.carry.zero_rate
    }

    /// Total implied yield for linear spot.
    pub fn implied_yield(&self) -> Option<f64> {
        self.carry.implied_yield
    }

    /// European price in contract units, including the zero-strike limit.
    pub fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        let ratio = || Ratio::from_strike(strike, self.forward());
        let normalized = match self.source {
            // Use the stored solver scale, including its exact rounding.
            Source::Mixture(Mixture::Fitted(e)) => return e.european_price(kind, strike),
            Source::Mixture(mix @ Mixture::Blended { .. }) => {
                let x = ratio()?;
                mix.blend(|e| e.normalized_price(kind, x))
            }
            Source::Contracted(c) => {
                let x = ratio()?;
                kind.intrinsic(1., x.0) + c.time_value(x)?
            }
        };
        let scale = self.source.premium_scale(self.prepaid_forward());
        let price = scale * normalized;
        non_negative("European price", price)?;
        Ok(price)
    }

    /// Annualized Black IV at a positive strike, if invertible.
    pub fn iv(&self, strike: f64) -> Result<Option<f64>> {
        self.iv_at_ratio(Ratio::from_positive_strike(strike, self.forward())?)
    }

    /// Strict [implied volatility](Self::iv) at the forward strike.
    /// Propagates errors from computing time value before the first listed expiry.
    pub fn atm_iv(&self) -> Result<Option<f64>> {
        self.iv_at_ratio(Ratio(1.0))
    }

    /// [Total implied variance](Self::total_variance) at the forward strike.
    /// Uses [`Self::atm_iv`] at the requested maturity, preserving errors and `Ok(None)`.
    pub fn atm_total_variance(&self) -> Result<Option<f64>> {
        Ok(self.atm_iv()?.map(|iv| total_variance(iv, self.maturity())))
    }

    /// Terminal distribution in price units.
    pub fn distribution(&self) -> Distribution<'a> {
        Distribution::new(self.source)
    }

    fn representative(&self) -> Expiry<'a> {
        match self.source {
            Source::Contracted(c) => c.expiry,
            Source::Mixture(Mixture::Fitted(e) | Mixture::Blended { lo: e, .. }) => e,
        }
    }

    fn iv_at_ratio(&self, x: Ratio) -> Result<Option<f64>> {
        Ok(match self.source {
            Source::Mixture(mix) => {
                let call = mix.blend(|e| e.surface.curve(e.index).call(x.0));
                usable_iv(x.0, NormalizedCall::new(call), self.maturity())
            }
            Source::Contracted(c) => {
                let iv = implied_s_from_time_value(x.0, c.time_value(x)?) / self.maturity().sqrt();
                filter_iv(iv)
            }
        })
    }

    smile_queries!(self, self.source, self.representative().surface);
}
