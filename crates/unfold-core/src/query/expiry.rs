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
use crate::pricing::american::iv_at_ratio;
use crate::pricing::black::BlackGreeks;
use crate::pricing::black::DeltaBasis;
use crate::pricing::black::GreekScale;
use crate::pricing::black::filter_iv;
use crate::pricing::black::implied_s_from_time_value;
use crate::pricing::black::implied_vol_from_normalized_call;
use crate::pricing::black::total_variance;
use crate::pricing::black::usable_iv;
use crate::query::cache::QuerySurface;
use crate::query::carry::CarryPoint;
use crate::query::carry::CarryQuery;
use crate::query::carry::interpolate_in_group;
use crate::query::expiry::delta::multiplier;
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
pub use crate::query::expiry::distribution::ExpectationEstimate;
pub use crate::query::expiry::distribution::ExpectationOptions;
pub use crate::query::expiry::distribution::ModelFreeVariance;
pub use crate::query::expiry::distribution::Moments;
pub use crate::query::expiry::distribution::VarianceBreakdown;
pub use crate::query::expiry::greeks::DualGreeks;
pub use crate::query::expiry::greeks::SurfaceGreeks;

pub(crate) use crate::query::expiry::distribution::DistributionView;
pub(crate) use crate::query::expiry::pricer::PricerView;

#[derive(Clone, Copy)]
pub(crate) struct ExpiryView<'a> {
    surface: QuerySurface<'a>,
    index: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct InterpolatedExpiryView<'a> {
    source: Source<'a>,
    carry: CarryPoint,
}

impl fmt::Debug for InterpolatedExpiryView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InterpolatedExpiry")
            .field("source", &self.source)
            .field("carry", &self.carry)
            .finish()
    }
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

pub(crate) fn listed_expiry<'a>(view: QuerySurface<'a>, index: usize) -> Option<ExpiryView<'a>> {
    (index < view.n_expiries()).then_some(ExpiryView {
        surface: view,
        index,
    })
}

/// Scoring and calendar coverage must identify the same listed contract.
pub(crate) fn matching_expiry<'a>(
    view: QuerySurface<'a>,
    expiry: &PreparedExpiry<'_>,
) -> Option<(usize, ExpiryView<'a>)> {
    view.matching_expiry_index(expiry).map(move |index| {
        (
            index,
            ExpiryView {
                surface: view,
                index,
            },
        )
    })
}

pub(crate) fn expiry_by_label<'a>(view: QuerySurface<'a>, label: &str) -> Option<ExpiryView<'a>> {
    listed_expiries(view).find(|expiry| expiry.label() == Some(label))
}

pub(crate) fn listed_expiries<'a>(
    view: QuerySurface<'a>,
) -> impl ExactSizeIterator<Item = ExpiryView<'a>> + DoubleEndedIterator {
    (0..view.n_expiries()).map(move |index| ExpiryView {
        surface: view,
        index,
    })
}

pub(crate) fn interpolate_expiry<'a>(
    view: QuerySurface<'a>,
    maturity: f64,
) -> Result<InterpolatedExpiryView<'a>> {
    interpolate_expiry_with(view, maturity, CarryQuery::default())
}

pub(crate) fn interpolate_expiry_with<'a>(
    view: QuerySurface<'a>,
    maturity: f64,
    query: CarryQuery<'_>,
) -> Result<InterpolatedExpiryView<'a>> {
    let (carry, group) = interpolate_in_group(view.carry(), maturity, query)?;
    let indices = group.expiries();
    let expiry = |index| ExpiryView {
        surface: view,
        index,
    };
    let i = indices.partition_point(|&j| view.maturities()[j] < maturity);
    let hi = expiry(indices[i]);
    let source = match i {
        _ if hi.maturity() == maturity => Source::Mixture(Mixture::Fitted(hi)),
        0 => Source::Contracted(Contraction::new(hi, maturity, carry.forward)?),
        1.. => Source::Mixture(Mixture::Blended {
            lo: expiry(indices[i - 1]),
            hi,
            weight: view
                .anchor()
                .variance_weight(group.id(), i - 1, i, maturity),
            forward: carry.forward,
        }),
    };
    Ok(InterpolatedExpiryView { source, carry })
}

/// Tail-smoothed European implied volatility at expiry `j` and ratio `K / F`.
///
/// As normalized time value falls from 6e−5 to 1.8e−5, move from the
/// Black inverse to the shifted reference IV. Wing IV may then diverge from
/// the implied volatility of [`Expiry::european_price`].
#[inline]
fn smoothed_iv_at_ratio(view: QuerySurface<'_>, j: usize, x: f64) -> f64 {
    let call = view.curve(j).normalized_call(x);
    let c = call.value();
    let time_value = if x >= 1.0 { c } else { c - (1.0 - x) };
    let strict_iv = implied_vol_from_normalized_call(x, call, view.maturities()[j]);
    let reference_iv = view.reference_iv(j);
    let (tail_delta_l, tail_delta_r) = tail_deltas(view, j);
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

fn tail_deltas(view: QuerySurface<'_>, j: usize) -> (f64, f64) {
    *view.cache.tail_deltas[j].get_or_init(|| {
        let curve = view.curve(j);
        let peak = curve
            .breaks()
            .iter()
            .map(|&x| curve.density(x))
            .fold(0.0_f64, f64::max);
        let density_floor = 1e-5 * peak;
        (
            tail_offset(view, j, OptionKind::Put, density_floor),
            tail_offset(view, j, OptionKind::Call, density_floor),
        )
    })
}

/// Match the reference IV to the spline at the outermost reliable time value.
/// A put measures time value on the left wing, a call on the right.
fn tail_offset(view: QuerySurface<'_>, j: usize, wing: OptionKind, density_floor: f64) -> f64 {
    const TARGET: f64 = 5e-5;
    let curve = view.curve(j);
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
    let iv = implied_vol_from_normalized_call(x, call, view.maturities()[j]);
    let reference = view.reference_iv(j);
    if iv.is_finite() && reference.is_finite() {
        (iv - reference).clamp(-0.50, 0.50)
    } else {
        0.0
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

        pub(crate) fn surface_greeks(&self, kind: OptionKind, strike: f64) -> Result<SurfaceGreeks> {
            self.surface_greeks_with(kind, strike, DeltaBasis::Forward)
        }

        pub(crate) fn surface_greeks_with(
            &$this,
            kind: OptionKind,
            strike: f64,
            basis: DeltaBasis,
        ) -> Result<SurfaceGreeks> {
            let scale = $this.greek_scale(basis)?;
            surface($source, kind, strike, scale)
        }

        pub(crate) fn dual_greeks(&$this, kind: OptionKind, strike: f64) -> Result<DualGreeks> {
            dual($source, kind, strike, $this.prepaid_forward())
        }

        pub(crate) fn black_greeks(&self, kind: OptionKind, strike: f64) -> Result<Option<BlackGreeks>> {
            self.black_greeks_with(kind, strike, DeltaBasis::Forward)
        }

        pub(crate) fn black_greeks_with(
            &$this,
            kind: OptionKind,
            strike: f64,
            basis: DeltaBasis,
        ) -> Result<Option<BlackGreeks>> {
            let scale = $this.greek_scale(basis)?;
            let Some(iv) = $this.iv(strike)? else { return Ok(None) };
            black(scale, kind, strike, $this.forward(), $this.maturity(), iv).map(Some)
        }

        pub(crate) fn smile_at_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<DeltaPoint>> {
            self.smile_at_delta_with(kind, delta, DeltaBasis::Forward)
        }

        pub(crate) fn smile_at_delta_with(
            &$this,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<DeltaPoint>> {
            let m = multiplier(basis, $surface, $this.discount_factor(), $this.prepaid_forward())?;
            resolve($source, $this.maturity(), kind, delta, basis, m, |k| $this.iv(k))
        }

        pub(crate) fn strike_for_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<f64>> {
            Ok(self.smile_at_delta(kind, delta)?.map(|p| p.strike))
        }

        pub(crate) fn strike_for_delta_with(
            &self,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<f64>> {
            let point = self.smile_at_delta_with(kind, delta, basis)?;
            Ok(point.map(|p| p.strike))
        }

        pub(crate) fn iv_at_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<f64>> {
            Ok(self.smile_at_delta(kind, delta)?.map(|p| p.iv))
        }

        pub(crate) fn iv_at_delta_with(
            &self,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<f64>> {
            Ok(self.smile_at_delta_with(kind, delta, basis)?.map(|p| p.iv))
        }

        pub(crate) fn total_variance(&self, strike: f64) -> Result<Option<f64>> {
            Ok(self.iv(strike)?.map(|iv| total_variance(iv, self.maturity())))
        }
    };
}

impl<'a> ExpiryView<'a> {
    pub(crate) fn label(&self) -> Option<&'a str> {
        self.surface.carry().labels()[self.index].as_deref()
    }

    pub(crate) fn delivery(&self) -> Option<&'a str> {
        self.surface.carry().deliveries()[self.index].as_deref()
    }

    pub(crate) fn maturity(&self) -> f64 {
        self.surface.carry().maturities()[self.index]
    }

    pub(crate) fn forward(&self) -> f64 {
        self.surface.carry().forwards()[self.index]
    }

    pub(crate) fn discount_factor(&self) -> Option<f64> {
        self.surface
            .carry()
            .discount_factors()
            .map(|d| d[self.index])
    }

    pub(crate) fn prepaid_forward(&self) -> Option<f64> {
        self.surface
            .carry()
            .prepaid_forwards()
            .map(|a| a[self.index])
    }

    pub(crate) fn zero_rate(&self) -> Option<f64> {
        self.surface.carry().zero_rates().map(|r| r[self.index])
    }

    pub(crate) fn implied_yield(&self) -> Option<f64> {
        self.surface.carry().implied_yields().map(|q| q[self.index])
    }

    pub(crate) fn carry_source(&self) -> CarrySource {
        self.surface.carry().sources()[self.index]
    }

    pub(crate) fn quoted_strike_range(&self) -> Option<(f64, f64)> {
        self.surface.quoted_strike_range(self.index)
    }

    pub(crate) fn distribution(&self) -> DistributionView<'a> {
        DistributionView::new(Source::Mixture(Mixture::Fitted(*self)))
    }

    pub(crate) fn pricer(&self) -> PricerView<'a> {
        PricerView::new(*self)
    }

    pub(crate) fn price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.pricer().price(kind, strike)
    }

    pub(crate) fn prices(&self, contracts: &[(OptionKind, f64)]) -> Result<Vec<f64>> {
        self.pricer().prices(contracts)
    }

    pub(crate) fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.pricer().european_price(kind, strike)
    }

    pub(crate) fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.pricer().early_exercise_premium(kind, strike)
    }

    pub(crate) fn iv(&self, strike: f64) -> Result<Option<f64>> {
        let Ratio(x) = Ratio::from_positive_strike(strike, self.forward())?;
        Ok(iv_at_ratio(self.surface.data, self.index, x))
    }

    pub(crate) fn atm_iv(&self) -> Option<f64> {
        iv_at_ratio(self.surface.data, self.index, 1.0)
    }

    smile_queries!(self, Source::Mixture(Mixture::Fitted(*self)), self.surface);

    pub(crate) fn atm_total_variance(&self) -> Option<f64> {
        self.atm_iv().map(|iv| total_variance(iv, self.maturity()))
    }

    pub(crate) fn iv_smoothed(&self, strike: f64) -> Result<f64> {
        let Ratio(x) = Ratio::from_positive_strike(strike, self.forward())?;
        let iv = smoothed_iv_at_ratio(self.surface, self.index, x);
        positive("smoothed IV", iv)?;
        Ok(iv)
    }
}

impl fmt::Debug for ExpiryView<'_> {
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
    expiry: ExpiryView<'a>,
    forward: f64,
    s: f64,
    log_mean: f64,
    wing: PowerWing,
    total: f64,
}

#[derive(Clone, Copy, Debug)]
enum Mixture<'a> {
    Fitted(ExpiryView<'a>),
    Blended {
        lo: ExpiryView<'a>,
        hi: ExpiryView<'a>,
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
    fn components(self) -> impl Iterator<Item = (f64, ExpiryView<'a>)> {
        match self {
            Self::Fitted(e) => [Some((1., e)), None],
            Self::Blended { lo, hi, weight, .. } => [Some((1. - weight, lo)), Some((weight, hi))],
        }
        .into_iter()
        .flatten()
    }

    fn blend(self, f: impl Fn(ExpiryView<'a>) -> f64) -> f64 {
        self.components().map(|(w, e)| w * f(e)).sum()
    }
}

impl<'a> InterpolatedExpiryView<'a> {
    pub(crate) fn delivery(&self) -> Option<&'a str> {
        self.representative().delivery()
    }

    pub(crate) fn carry(&self) -> CarryPoint {
        self.carry
    }

    pub(crate) fn maturity(&self) -> f64 {
        self.carry.maturity
    }

    pub(crate) fn forward(&self) -> f64 {
        self.carry.forward
    }

    pub(crate) fn discount_factor(&self) -> Option<f64> {
        self.carry.discount_factor
    }

    pub(crate) fn prepaid_forward(&self) -> Option<f64> {
        self.carry.prepaid_forward
    }

    pub(crate) fn zero_rate(&self) -> Option<f64> {
        self.carry.zero_rate
    }

    pub(crate) fn implied_yield(&self) -> Option<f64> {
        self.carry.implied_yield
    }

    pub(crate) fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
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

    pub(crate) fn iv(&self, strike: f64) -> Result<Option<f64>> {
        self.iv_at_ratio(Ratio::from_positive_strike(strike, self.forward())?)
    }

    pub(crate) fn atm_iv(&self) -> Result<Option<f64>> {
        self.iv_at_ratio(Ratio(1.0))
    }

    pub(crate) fn atm_total_variance(&self) -> Result<Option<f64>> {
        Ok(self.atm_iv()?.map(|iv| total_variance(iv, self.maturity())))
    }

    pub(crate) fn distribution(&self) -> DistributionView<'a> {
        DistributionView::new(self.source)
    }

    fn representative(&self) -> ExpiryView<'a> {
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
