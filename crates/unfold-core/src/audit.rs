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

//! Shape, distribution and calendar checks on the fitted surface.

use std::collections::BTreeSet;

use serde::Deserialize;
use serde::Serialize;

use crate::american::TerminalPrices;
use crate::chain::OptionChain;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::expiry::CalendarPricers;
use crate::expiry::Expiry;
use crate::expiry::resolve_density;
use crate::spline_qp::Surface;
use crate::spline_qp::stationary;
use crate::spline_qp::violations;
use crate::validation::non_negative;

pub(crate) const DEFAULT_SHAPE_TOLERANCE: f64 = 1e-6;

/// Shape, distribution and calendar checks returned in [`Fit::audit`](crate::Fit::audit).
///
/// Missing calendar verdicts do not fail the report. See [`CalendarAudit::checked_pairs`]
/// and [`CalendarAudit::skipped_pairs`] for coverage across futures deliveries.
/// Compare [`AmericanCalendarAudit::checked_pairs`] with [`AmericanCalendarAudit::total_pairs`]
/// to assess fixed-strike coverage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// True when every check that ran passed its tolerance.
    pub passed: bool,
    /// Finiteness, nonnegative prices, slope bounds, convexity and continuity at both joins.
    pub shape: ShapeAudit,
    /// Probability mass and first moment across all expiries.
    pub distribution: DistributionAudit,
    /// Normalized calls at fixed `K / F`. Absent for a single expiry.
    pub calendar: Option<CalendarAudit>,
    /// Present only for American spot options with multiple expiries.
    /// The inner verdict is `None` if no strikes could be compared.
    pub american_calendar: Option<AmericanCalendarAudit>,
}

/// Monotonicity and convexity of the normalized European-equivalent call curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShapeAudit {
    /// True if each curve is finite at positive strikes, its density is bounded
    /// below and shape violations are within tolerance. Negative premiums
    /// or densities outside the query roundoff bounds always fail, even
    /// when the requested audit tolerance is looser.
    pub passed: bool,
    /// Allowed deviation from nonnegative curvature and the slope bounds `[-1, 0]`,
    /// and in the price, slope and density at each analytic tail join.
    pub tolerance: f64,
    /// Whether fitted prices, slopes and densities are finite.
    pub all_finite: bool,
    /// Smallest slope across all expiries and strikes, including tail limits.
    pub min_slope: f64,
    /// Largest slope across all expiries and strikes, including tail limits.
    pub max_slope: f64,
    /// Magnitude of the most negative raw density at knots and tail joins,
    /// or zero if all are nonnegative. An unbounded negative density as strike
    /// approaches zero fails [`Self::passed`] independently of this finite measure.
    pub max_butterfly_violation: f64,
}

/// Probability mass and first moment of the terminal price ratio `S_T / F`.
///
/// Both integrals use the raw density, including analytic tails, before treatment of
/// solver residuals or normalization. [`ShapeAudit`] checks both joins separately.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DistributionAudit {
    /// True if both errors are within tolerance at every expiry.
    pub passed: bool,
    /// Absolute tolerance for both moment errors.
    pub tolerance: f64,
    /// Minimum knot density after resolving solver residuals at zero, as in
    /// [`crate::Distribution`]. [`ShapeAudit::max_butterfly_violation`] uses the raw values.
    pub min_density: f64,
    /// Largest absolute deviation of integrated probability from one.
    pub max_mass_error: f64,
    /// Largest absolute deviation of the first moment of the forward ratio from one.
    pub max_mean_error: f64,
}

/// Ordering of normalized European-equivalent calls at fixed `K / F`.
///
/// Check all knots, interior extrema and both analytic tails for consecutive maturities
/// on the same underlying. Futures comparisons require the same explicit delivery
/// and may span other deliveries. With no comparable pairs both results are `None`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalendarAudit {
    /// Whether the largest observed decrease is within tolerance, if checked.
    pub passed: Option<bool>,
    /// Allowed decrease in normalized call value.
    pub tolerance: f64,
    /// Largest decrease, floored at zero, if any comparisons ran.
    pub max_violation: Option<f64>,
    /// Comparable pairs, including nonadjacent expiries on one delivery.
    pub checked_pairs: usize,
    /// Adjacent maturity transitions between independent deliveries.
    /// For A-B-A this is two, while `checked_pairs` is one.
    pub skipped_pairs: usize,
}

/// Fixed-strike calendar check for American spot options.
///
/// For each adjacent pair, the audit reprices calls and puts at every shared strike.
///
/// | Comparisons | `passed` | `max_violation` |
/// | --- | --- | --- |
/// | No chain or no common strikes | `None` | `None` |
/// | Prices ordered | `Some(true)` | `Some(0.0)` |
/// | Largest inversion within tolerance | `Some(true)` | `Some(inversion)` |
/// | Largest inversion above tolerance | `Some(false)` | `Some(inversion)` |
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmericanCalendarAudit {
    /// Verdict for the comparisons actually made. Absent when none were possible.
    pub passed: Option<bool>,
    /// Effective tolerance in premium units, including the spot and tick floors.
    pub tolerance: f64,
    /// Largest price inversion in premium units, if any comparisons ran.
    pub max_violation: Option<f64>,
    /// Adjacent expiry pairs with at least one common listed strike.
    pub checked_pairs: usize,
    /// All adjacent expiry pairs on the fitted surface.
    pub total_pairs: usize,
    /// One comparison per pair, common strike and option kind. Tree refinements do not count
    /// twice.
    pub comparisons: usize,
    /// Largest positive inversion, even within tolerance. `None` if no inversion was observed.
    pub worst: Option<AmericanCalendarWorst>,
}

/// The largest observed drop in American premium from one expiry to the next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmericanCalendarWorst {
    /// Zero-based index of the earlier expiry on the fitted surface.
    pub expiry_lo_index: usize,
    /// Zero-based index of the later expiry on the fitted surface.
    pub expiry_hi_index: usize,
    /// Earlier expiry label, if supplied.
    pub expiry_lo: Option<String>,
    /// Later expiry label, if supplied.
    pub expiry_hi: Option<String>,
    /// Strike common to both expiries.
    pub strike: f64,
    /// Call or put used for both prices.
    pub kind: OptionKind,
    /// Audited American premium at the earlier expiry.
    pub price_lo: f64,
    /// Audited American premium at the later expiry.
    pub price_hi: f64,
    /// Positive difference `price_lo - price_hi` in premium units.
    pub inversion: f64,
}

/// Check a fitted surface for shape, distribution and calendar violations.
///
/// `tol` applies to shape (including price, slope and density at the joins) and normalized
/// calendar checks. The mass and first moment each have a fixed absolute tolerance of `1e-4`.
///
/// For American spot options, `american_tol` sets a minimum tolerance in premium
/// units. The tick floor uses the smallest quote tick across the input chain.
/// Quotes without a tick inherit the chain default. Measure maturities from the same
/// valuation time. The fixed-strike check skips maturities that do not match the
/// surface within `1e-12` years. Without shared listed strikes at adjacent
/// maturities, the fixed-strike check has no verdict.
///
/// # Errors
///
/// Rejects invalid chains, contract conventions that differ from the surface,
/// negative or non-finite tolerances and failed price queries. A completed
/// check that finds a violation returns a report with [`AuditReport::passed`] set to `false`.
pub fn audit_surface(
    surface: &Surface,
    chain: Option<&OptionChain>,
    tol: f64,
    american_tol: f64,
) -> Result<AuditReport> {
    non_negative("tol", tol)?;
    non_negative("american_tol", american_tol)?;
    let prepared = chain
        .map(|input| input.prepare_for(surface.spec()))
        .transpose()?;
    audit_validated(surface, prepared.as_ref(), tol, american_tol, None)
}

pub(crate) fn audit_validated(
    surface: &Surface,
    chain: Option<&PreparedChain<'_>>,
    tol: f64,
    american_tol: f64,
    cache: Option<&mut TerminalPrices>,
) -> Result<AuditReport> {
    let (shape, distribution) = audit_curves(surface, tol);
    let multiple = surface.n_expiries() > 1;
    let calendar = multiple.then(|| audit_calendar(surface, tol));
    let spec = surface.spec();
    let american_calendar = (multiple && spec.is_american() && !spec.is_futures())
        .then(|| audit_american_calendar(surface, chain, american_tol, cache))
        .transpose()?;

    let passed = shape.passed
        && distribution.passed
        && calendar.and_then(|c| c.passed) != Some(false)
        && american_calendar.as_ref().and_then(|c| c.passed) != Some(false);

    Ok(AuditReport {
        passed,
        shape,
        distribution,
        calendar,
        american_calendar,
    })
}

/// Differentiate the actual price polynomials and integrate the raw
/// density. Using the query CDF here would hide mass and convexity errors.
pub(crate) struct CurveMeasurement {
    pub all_finite: bool,
    pub unbounded_negative_left_tail: bool,
    pub join_price_error: f64,
    pub join_slope_error: f64,
    pub join_density_error: f64,
    pub min_premium: f64,
    pub min_slope: f64,
    pub max_slope: f64,
    pub min_density: f64,
    pub mass: f64,
    pub mean: f64,
}

pub(crate) fn measure_curve(curve: &crate::spline_qp::Curve) -> CurveMeasurement {
    let mut all_finite = true;
    let mut join_price_error = 0.0_f64;
    let mut join_slope_error = 0.0_f64;
    let mut join_density_error = 0.0_f64;
    let mut min_premium = 0.0_f64;
    let mut min_slope = -1.0_f64;
    let mut max_slope = 0.0_f64;
    let mut min_density = f64::INFINITY;
    let grid = curve.breaks();
    let (l, r) = (grid[0], grid[grid.len() - 1]);
    let (power, rate) = curve.tails();
    let left = power * curve.put / l;
    // Curve::eval multiplies the decayed premium by rate twice in this
    // order. Finiteness at the join bounds both products everywhere to its right.
    let right = rate * curve.right;
    let mut mass = left + right;
    let mut mean = (power - 1.0) * curve.put + curve.right * (1.0 + rate * r);

    // The power-law put and exponential call have monotone derivatives
    // outside the joins, so their extrema are at the joins or limits.
    // For power below two, x^(power - 2) diverges at zero. Even a
    // negative put within solver tolerance makes density unbounded below.
    let unbounded_negative_left_tail = power < 2. && curve.put < 0.;
    // The grid straddles the forward. The smallest tail premiums
    // are therefore attained at the joins or at the zero limits.
    min_premium = min_premium.min(curve.put).min(curve.right);
    let tails = [
        (l, 1.0 - l + curve.put, left - 1.0, left * (power - 1.0) / l),
        (r, curve.right, -right, rate * right),
    ];
    for (x, call, slope, density) in tails {
        all_finite &= [call, slope, density].into_iter().all(f64::is_finite);
        let error = |a: f64, b: f64| {
            let delta = (a - b).abs();
            if delta.is_finite() {
                delta
            } else {
                f64::INFINITY
            }
        };
        join_price_error = join_price_error.max(error(curve.call(x), call));
        join_slope_error = join_slope_error.max(error(curve.slope(x), slope));
        join_density_error = join_density_error.max(error(curve.density(x), density));
        min_slope = min_slope.min(slope);
        max_slope = max_slope.max(slope);
        min_density = min_density.min(density);
    }

    for (knots, &[a, b, c, d]) in grid.windows(2).zip(&curve.pieces) {
        let h = knots[1] - knots[0];
        let f0 = 2.0 * c / (h * h);
        let f1 = (2.0 * c + 6.0 * d) / (h * h);
        all_finite &= f0.is_finite() && f1.is_finite();
        // Slopes within tolerance can still let time value dip below
        // zero between knots. Check extrema of call and parity put.
        for u in [0.0, 1.0].into_iter().chain(
            [b, b + h]
                .into_iter()
                .flat_map(|s| stationary(3.0 * d, 2.0 * c, s))
                .filter(|&u| u > 0.0 && u < 1.0),
        ) {
            let call = ((d * u + c) * u + b) * u + a;
            let put = call - (1.0 - (knots[0] + h * u));
            all_finite &= call.is_finite() && put.is_finite();
            min_premium = min_premium.min(call).min(put);
        }
        min_density = min_density.min(f0).min(f1);
        // A quadratic slope can turn only at a zero of the linear density.
        let turn = if d == 0.0 {
            None
        } else {
            let u = -c / (3.0 * d);
            (u > 0.0 && u < 1.0).then_some(u)
        };
        for u in [0.0, 1.0].into_iter().chain(turn) {
            let slope = (b + (2.0 * c + 3.0 * d * u) * u) / h;
            all_finite &= slope.is_finite();
            min_slope = min_slope.min(slope);
            max_slope = max_slope.max(slope);
        }
        let area = h * (f0 + f1) / 2.0;
        mass += area;
        mean += knots[0] * area + h * h * (f0 + 2.0 * f1) / 6.0;
    }
    CurveMeasurement {
        all_finite,
        unbounded_negative_left_tail,
        join_price_error,
        join_slope_error,
        join_density_error,
        min_premium,
        min_slope,
        max_slope,
        min_density,
        mass,
        mean,
    }
}

fn audit_curves(surface: &Surface, tolerance: f64) -> (ShapeAudit, DistributionAudit) {
    let mut all_finite = true;
    let mut tails_valid = true;
    let mut min_premium = 0.0_f64;
    let mut min_slope = -1.0_f64;
    let mut max_slope = 0.0_f64;
    let mut min_density = f64::INFINITY;
    let mut max_mass_error = 0.0_f64;
    let mut max_mean_error = 0.0_f64;

    for j in 0..surface.n_expiries() {
        let curve = surface.curve(j);
        let measured = measure_curve(curve);
        all_finite &= measured.all_finite;
        tails_valid &= !measured.unbounded_negative_left_tail
            && measured.join_price_error <= tolerance
            && measured.join_slope_error <= tolerance
            && measured.join_density_error <= tolerance;
        min_premium = min_premium.min(measured.min_premium);
        min_density = min_density.min(measured.min_density);
        min_slope = min_slope.min(measured.min_slope);
        max_slope = max_slope.max(measured.max_slope);
        // f64::max discards NaNs, so fail explicitly on an invalid integral.
        let error = |v: f64| {
            if v.is_finite() {
                (v - 1.0).abs()
            } else {
                f64::INFINITY
            }
        };
        max_mass_error = max_mass_error.max(error(measured.mass));
        max_mean_error = max_mean_error.max(error(measured.mean));
    }
    let max_butterfly_violation = (-min_density).max(0.0);
    let resolved_min_density = resolve_density(min_density);
    let shape = ShapeAudit {
        passed: all_finite
            && tails_valid
            && min_premium >= -tolerance
            && surface.resolve_zero(min_premium) >= 0.0
            && resolved_min_density >= 0.0
            && max_butterfly_violation <= tolerance
            && min_slope >= -1.0 - tolerance
            && max_slope <= tolerance,
        tolerance,
        all_finite,
        min_slope,
        max_slope,
        max_butterfly_violation,
    };
    let tolerance = 1e-4;
    let distribution = DistributionAudit {
        passed: max_mass_error <= tolerance && max_mean_error <= tolerance,
        tolerance,
        min_density: resolved_min_density,
        max_mass_error,
        max_mean_error,
    };
    (shape, distribution)
}

/// Compare only consecutive expiries in a delivery. Use zero as the
/// reporting threshold so a later audit can apply a stricter tolerance.
fn audit_calendar(surface: &Surface, tolerance: f64) -> CalendarAudit {
    let calendar = &surface.carry().calendar;
    let pairs = calendar.pairs();
    let mut max_violation = 0.0_f64;
    for pair in pairs {
        for (_, gap) in violations(
            surface.curve(pair.earlier()),
            surface.curve(pair.later()),
            0.0,
        ) {
            max_violation = if gap.is_finite() {
                max_violation.max(gap)
            } else {
                f64::INFINITY
            };
        }
    }
    let max_violation = (!pairs.is_empty()).then_some(max_violation);
    CalendarAudit {
        passed: max_violation.map(|v| v <= tolerance),
        tolerance,
        max_violation,
        checked_pairs: pairs.len(),
        skipped_pairs: calendar.skipped_pairs(),
    }
}

/// Compare American prices at fixed listed strikes, in contract units.
fn audit_american_calendar(
    surface: &Surface,
    chain: Option<&PreparedChain<'_>>,
    american_tol: f64,
    mut cache: Option<&mut TerminalPrices>,
) -> Result<AmericanCalendarAudit> {
    let spot = surface.carry().s0;
    let tick = chain.map_or(0.0, PreparedChain::min_tick);
    let mut report = AmericanCalendarAudit {
        passed: None,
        tolerance: CalendarPricers::tolerance(spot, tick, american_tol),
        max_violation: None,
        checked_pairs: 0,
        total_pairs: surface.n_expiries() - 1,
        comparisons: 0,
        worst: None,
    };
    let Some(chain) = chain else {
        return Ok(report);
    };

    // Match maturity, never the optional display label. Positive finite
    // strikes have the same ordering as their unsigned bit patterns.
    let mut listed = vec![BTreeSet::new(); surface.n_expiries()];
    let mut inputs = vec![Vec::new(); surface.n_expiries()];
    for expiry in &chain.expiries {
        if let Some(j) = surface
            .maturities()
            .iter()
            .position(|&t| expiry.matches_maturity(t))
        {
            inputs[j].push(expiry.input_index);
            listed[j].extend(
                chain.rows[expiry.rows.clone()]
                    .iter()
                    .map(|q| q.strike.to_bits()),
            );
        }
    }
    let adjacent = surface.expiries().zip(surface.expiries().skip(1));
    for (j, (earlier, later)) in adjacent.enumerate() {
        let common: Vec<_> = listed[j]
            .intersection(&listed[j + 1])
            .map(|&bits| f64::from_bits(bits))
            .collect();
        if !common.is_empty() {
            report.check_pair(
                j,
                earlier,
                later,
                [&inputs[j], &inputs[j + 1]],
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

impl AmericanCalendarAudit {
    fn check_pair(
        &mut self,
        j: usize,
        earlier: Expiry<'_>,
        later: Expiry<'_>,
        inputs: [&[usize]; 2],
        strikes: &[f64],
        mut cache: Option<&mut TerminalPrices>,
    ) -> Result<()> {
        let near = CalendarPricers::new(earlier).at_expiries(inputs[0].iter().copied())?;
        let far = CalendarPricers::new(later).at_expiries(inputs[1].iter().copied())?;
        self.checked_pairs += 1;
        let maximum = self.max_violation.get_or_insert(0.0);
        for kind in [OptionKind::Call, OptionKind::Put] {
            for &strike in strikes {
                self.comparisons += 1;
                let (price_lo, price_hi) = near
                    .compare(
                        &far,
                        kind,
                        strike,
                        self.tolerance,
                        *maximum,
                        cache.as_deref_mut(),
                    )
                    .at_expiries(inputs.into_iter().flatten().copied())?;
                let inversion = price_lo.value() - price_hi.value();
                if inversion > *maximum {
                    *maximum = inversion;
                    self.worst = Some(AmericanCalendarWorst {
                        expiry_lo_index: j,
                        expiry_hi_index: j + 1,
                        expiry_lo: earlier.label().map(str::to_owned),
                        expiry_hi: later.label().map(str::to_owned),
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

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::audit_surface;
    use crate::FitConfig;
    use crate::OptionKind::Call;
    use crate::OptionKind::Put;
    use crate::Surface;
    use crate::spline_qp::Curve;
    use crate::spline_qp::tests::load_fixture;
    use crate::unfold;
    use crate::unfold_with;

    const SOLVER_TOL: f64 = 1.0 / (1 << 30) as f64;

    fn single(curve: Curve) -> Surface {
        let mut chain = load_fixture("ext_bimodal_event");
        chain.expiries.truncate(1);
        Surface::from_test_curves(&chain, vec![curve], SOLVER_TOL)
    }

    // Triangular probability density on [1/2, 3/2] with peak 2 at the forward.
    // Both wings meet zero time value, zero time-value slope and zero density.
    fn triangle() -> Curve {
        triangle_with_put(2.0, 0.0)
    }

    fn triangle_with_put(power: f64, put: f64) -> Curve {
        Curve::from_pieces(
            vec![0.5, 1.0, 1.5],
            vec![
                [0.5, -0.5, 0.0, 1.0 / 12.0],
                [1.0 / 12.0, -0.25, 0.25, -1.0 / 12.0],
            ],
            put,
            0.0,
            power,
            4.0,
        )
    }

    #[test]
    fn moments_ignore_empty_support_and_resolve_remote_power_tails() -> crate::Result<()> {
        let surface = single(triangle());
        let d = surface.expiry(0).unwrap().distribution().normalized();
        let width = f64::EPSILON / 2.;
        let hi = 0.5 + width;
        let m = d.condition(..=hi)?.moments()?;
        assert_eq!(m, d.condition(0.5..=hi)?.moments()?);

        // Both the rising triangle and the alpha=3 wing scale to Beta(2, 1).
        let surface = single(triangle_with_put(3., SOLVER_TOL));
        let d = surface.expiry(0).unwrap().distribution().normalized();
        let tail = d.condition(..=1e-90)?.moments()?;
        for (m, span) in [(m, width), (tail, 1e-90)] {
            assert_abs_diff_eq!(m.variance / span.powi(2), 1. / 18., epsilon = 1e-13);
            assert_abs_diff_eq!(m.skewness.unwrap(), -8_f64.sqrt() / 5., epsilon = 1e-13);
            assert_abs_diff_eq!(m.excess_kurtosis.unwrap(), -0.6, epsilon = 1e-12);
        }
        Ok(())
    }

    #[test]
    fn contraction_changes_whether_the_power_wing_is_unbounded() -> crate::Result<()> {
        use std::ops::Bound::Excluded;
        use std::ops::Bound::Unbounded;
        let surface = single(triangle_with_put(1.5, 0.01));
        let short = |s: f64| surface.interpolate_expiry(surface.maturities()[0] * s * s);
        let view = short(0.75)?;
        let d = view.distribution().normalized();
        // A pure power wing has conditional mean x*k/(k+s). The put
        // here is too small to recover from a rounded ITM call.
        let x = 1e-12;
        let strike = x * view.forward();
        let put = view.european_price(Put, strike)? / view.prepaid_forward().unwrap();
        assert_abs_diff_eq!(put / (x * d.cdf(x)), 0.75 / (0.5 + 0.75), epsilon = 1e-13);
        assert!(view.iv(strike)?.is_some());
        assert_eq!(d.mode()?, None);
        assert!(d.log_returns().mode()?.is_some());
        assert!(short(0.25)?.distribution().mode()?.is_some());
        let wing = d.condition(..0.25)?;
        assert_eq!(wing.condition(0.1..)?.mode()?, Some(0.1));
        assert_eq!(wing.condition((Excluded(0.1), Unbounded))?.mode()?, None);

        for put in [0., 0.01] {
            let surface = single(triangle_with_put(1.01, put));
            let view = surface.interpolate_expiry(surface.maturities()[0] / 4.)?;
            let d = view.distribution().normalized();
            let density = d.log_returns().density(1e-320_f64.ln());
            if put == 0. {
                assert_eq!(d.density(1e-320), 0.);
                assert_eq!(density, 0.);
            } else {
                assert!(density > 0. && density.is_finite());
            }
        }

        // alpha = 1.25 and s = 0.5 give a contracted exponent of 0.5.
        let (alpha, put, s) = (1.25, 0.01, 0.5);
        let surface = single(triangle_with_put(alpha, put));
        let view = surface.interpolate_expiry(surface.maturities()[0] * s * s)?;
        let d = view.distribution().normalized();
        // The put slope at the join adds wing mass to the unit-mass triangle.
        let weight = alpha * put / 0.5;
        let mass = weight / (1. + weight);
        let exponent = (alpha - 1.) / s;
        // Integrate z^s over the triangle and wing to normalize the join.
        let triangle =
            4. * (1.5_f64.powf(s + 2.) - 2. + 0.5_f64.powf(s + 2.)) / ((s + 1.) * (s + 2.));
        let join = 0.5_f64.powf(s);
        let mean = (triangle + weight * join * exponent / (exponent + 1.)) / (1. + weight);
        let p = 1e-200_f64;
        for (dist, end, probability) in [(d, join / mean, mass), (d.condition(..=0.25)?, 0.25, 1.)]
        {
            let expected = end.ln() + (p / probability).ln() / exponent;
            assert_abs_diff_eq!(
                dist.log_returns().quantile(p).unwrap(),
                expected,
                epsilon = 2e-13
            );
        }
        Ok(())
    }

    #[test]
    fn contracted_uniform_wing_survives_extreme_inverse_strikes() -> crate::Result<()> {
        // Choose s = alpha - 1 so the transformed wing is uniform.
        for alpha in [1.000001_f64, 1.01] {
            let s = alpha - 1.;
            let surface = single(triangle_with_put(alpha, 0.01));
            let view = surface.interpolate_expiry(surface.maturities()[0] * s.powi(2))?;
            let d = view.distribution().normalized();
            // Integrate z^s against the unit-mass triangle and the added wing.
            let triangle =
                4. * (1.5_f64.powf(s + 2.) - 2. + 0.5_f64.powf(s + 2.)) / ((s + 1.) * (s + 2.));
            let weight = alpha * 0.01 / 0.5;
            let mean = (triangle + weight * 0.5_f64.powf(s) / 2.) / (1. + weight);
            let end = 0.5_f64.powf(s) / mean;
            let density = weight / (1. + weight) / end;
            // The original strike underflows for the first case. In the
            // second it is subnormal and the original density overflows.
            let x = if alpha == 1.01 {
                (-730. * s).exp() / mean
            } else {
                end / 2.
            };
            let p = density * x;
            let strike = x * view.forward();
            let put = view.european_price(Put, strike)? / view.prepaid_forward().unwrap();
            assert_abs_diff_eq!(put / (x * p), 0.5, epsilon = 1e-13);
            assert!(view.iv(strike)?.is_some_and(f64::is_finite));
            assert_abs_diff_eq!(d.cdf(x) / p, 1., epsilon = 1e-13);
            assert_abs_diff_eq!(d.prob_above(x), 1. - p, epsilon = 1e-14);
            assert_abs_diff_eq!(d.density(x) / density, 1., epsilon = 1e-13);
            assert_abs_diff_eq!(d.quantile(p).unwrap() / x, 1., epsilon = 1e-13);
            assert_abs_diff_eq!(
                d.log_returns().quantile(p).unwrap(),
                x.ln(),
                epsilon = 1e-13
            );
            let wing = d.condition(..=x)?;
            for q in [0.25, 0.75] {
                assert_abs_diff_eq!(wing.quantile(q).unwrap() / x, q, epsilon = 1e-13);
                assert_abs_diff_eq!(
                    wing.log_returns().quantile(q).unwrap(),
                    (q * x).ln(),
                    epsilon = 1e-13
                );
            }
        }
        let surface = single(triangle_with_put(1.5, 0.01));
        let short = surface.interpolate_expiry(surface.maturities()[0] / 4.)?;
        let wing = short.distribution().normalized().condition(..=1e-20)?;
        let m = wing.moments()?;
        assert_abs_diff_eq!(m.mean / 1e-20, 0.5, epsilon = 1e-13);
        assert_abs_diff_eq!(m.variance / 1e-40, 1. / 12., epsilon = 1e-13);
        assert_abs_diff_eq!(m.skewness.unwrap(), 0., epsilon = 1e-13);
        assert_abs_diff_eq!(m.excess_kurtosis.unwrap(), -1.2, epsilon = 1e-12);
        assert_eq!(wing.mode()?, None);
        assert_eq!(wing.condition(1e-21..)?.mode()?, Some(1e-21));
        Ok(())
    }

    #[test]
    fn flat_power_wing_has_no_leftmost_point_at_zero() -> crate::Result<()> {
        let surface = single(triangle_with_put(2., 0.01));
        let wing = surface
            .expiry(0)
            .unwrap()
            .distribution()
            .normalized()
            .condition(..0.4)?;
        assert_eq!(wing.mode()?, None);
        assert_eq!(wing.condition(0.1..)?.mode()?, Some(0.1));
        assert!(wing.condition(0.4..).is_err());
        Ok(())
    }

    #[test]
    fn clipping_preserves_flat_density() -> crate::Result<()> {
        use std::ops::Bound::Excluded;
        use std::ops::Bound::Included;

        let mut curve = triangle();
        curve.pieces[0] = [0.5, -0.5, 1.3 / 8., 0.];
        let surface = single(curve);
        let d = surface.expiry(0).unwrap().distribution().normalized();
        assert_eq!(d.condition((Excluded(0.505), Included(1.)))?.mode()?, None);
        assert_eq!(d.condition(0.505..=1.)?.mode()?, Some(0.505));
        Ok(())
    }

    #[test]
    fn mode_ties_respect_open_endpoints_and_plateaus() -> crate::Result<()> {
        use std::ops::Bound::Excluded;
        use std::ops::Bound::Unbounded;

        // Density is flat up to 1, falls to zero, then rises to the same height.
        let surface = single(Curve::from_pieces(
            vec![0.5, 1., 1.5, 2.],
            vec![
                [0., 0., 0.125, 0.],
                [0., 0., 0.125, -1. / 24.],
                [0., 0., 0., 1. / 24.],
            ],
            0.,
            0.,
            2.,
            1.,
        ));
        let d = surface.expiry(0).unwrap().distribution().normalized();
        assert_eq!(d.mode()?, Some(0.5));
        assert_eq!(d.condition((Excluded(0.5), Unbounded))?.mode()?, None);
        assert_eq!(d.condition(1.0..)?.mode()?, Some(1.));
        assert_eq!(d.condition((Excluded(1.), Unbounded))?.mode()?, Some(2.));
        Ok(())
    }

    #[test]
    fn log_mode_is_the_vertex_between_knots() -> crate::Result<()> {
        // On [1/2,3/2] the log density is proportional to x*(3/2-x).
        let surface = single(Curve::from_pieces(
            vec![0.5, 1.5],
            vec![[0., 0., 0.5, -1. / 6.]],
            0.,
            0.,
            2.,
            1.,
        ));
        let view = surface.expiry(0).unwrap().distribution().log_returns();
        let mode = view.mode()?.unwrap();
        assert_abs_diff_eq!(mode, 0.75f64.ln(), epsilon = 1e-14);
        for knot in [0.5f64, 1.5] {
            assert!(view.density(mode) > view.density(knot.ln()));
        }
        Ok(())
    }

    #[test]
    fn power_wing_near_unit_alpha_resolves_all_moments() -> crate::Result<()> {
        let alpha = 1.000001;
        let surface = single(triangle_with_put(alpha, SOLVER_TOL));
        let d = surface.expiry(0).unwrap().distribution().normalized();
        let m = d.condition(..=0.5)?.moments()?;

        // Twice the conditioned ratio follows Beta(k, 1).
        let k = alpha - 1.;
        let mean = 0.5 * k / (k + 1.);
        let variance = 0.25 * k / ((k + 1.).powi(2) * (k + 2.));
        let skew = 2. * (1. - k) * ((k + 2.) / k).sqrt() / (k + 3.);
        let excess = 6. * ((k - 1.).powi(2) * (k + 2.) - k * (k + 3.)) / (k * (k + 3.) * (k + 4.));
        assert_abs_diff_eq!(m.mean / mean, 1., epsilon = 1e-12);
        assert_abs_diff_eq!(m.variance / variance, 1., epsilon = 1e-12);
        assert_abs_diff_eq!(m.skewness.unwrap() / skew, 1., epsilon = 1e-12);
        assert_abs_diff_eq!(m.excess_kurtosis.unwrap() / excess, 1., epsilon = 1e-12);
        Ok(())
    }

    #[test]
    fn uniform_power_wing_preserves_subnormal_variance() -> crate::Result<()> {
        let surface = single(triangle_with_put(2., SOLVER_TOL));
        let d = surface.expiry(0).unwrap().distribution().normalized();
        // Width² / 12 rounds to the smallest positive f64, then to zero.
        for (width, variance) in [(6e-162, f64::from_bits(1)), (5e-162, 0.)] {
            let m = d.condition(..=width)?.moments()?;
            assert_eq!(m.variance, variance);
            assert_abs_diff_eq!(m.skewness.unwrap(), 0., epsilon = 1e-12);
            assert_abs_diff_eq!(m.excess_kurtosis.unwrap(), -1.2, epsilon = 1e-12);
        }
        Ok(())
    }

    #[test]
    fn wing_quadrature_resolves_extreme_decay_rates() -> crate::Result<()> {
        // For tiny rates log(X)+log(rate) tends to log(Exp(1)).
        // For large rates rate*(X-2) is Exp(1) and log is locally linear.
        for rate in [1e-100, 1e-14, 1e14] {
            let surface = single(Curve::from_pieces(
                vec![0.5, 2.0],
                vec![[0.; 4]],
                0.,
                0.1 / rate,
                2.,
                rate,
            ));
            let tail = surface
                .expiry(0)
                .unwrap()
                .distribution()
                .normalized()
                .condition(2.0..)?;
            let linear = tail.moments()?;
            assert_abs_diff_eq!(linear.variance * rate.powi(2), 1., epsilon = 1e-12);
            assert_abs_diff_eq!(linear.skewness.unwrap(), 2., epsilon = 1e-12);
            assert_abs_diff_eq!(linear.excess_kurtosis.unwrap(), 6., epsilon = 1e-12);

            let m = tail.log_returns().moments()?;
            if rate < 1. {
                assert_abs_diff_eq!(m.mean + rate.ln(), -0.5772156649015329, epsilon = 1e-10);
                assert_abs_diff_eq!(
                    m.variance,
                    std::f64::consts::PI.powi(2) / 6.,
                    epsilon = 1e-9
                );
            } else {
                assert_abs_diff_eq!(m.variance * (2. * rate).powi(2), 1., epsilon = 1e-11);
                assert_abs_diff_eq!(m.skewness.unwrap(), 2., epsilon = 1e-11);
                assert_abs_diff_eq!(m.excess_kurtosis.unwrap(), 6., epsilon = 1e-11);
            }
        }
        Ok(())
    }

    #[test]
    fn a_negative_singular_put_tail_fails_even_when_the_join_passes() -> crate::Result<()> {
        // With power 3/2 the density grows like 1/sqrt(x) toward zero.
        // Every join discrepancy here is smaller than the audit tolerance.
        for (power, put, valid) in [
            (1.5, SOLVER_TOL, true),
            (1.5, 0.0, true),
            (1.5, -SOLVER_TOL, false),
            (1.5, -2.0 * SOLVER_TOL, false),
            (2.0 - f64::EPSILON, -SOLVER_TOL, false),
            (2.0, -SOLVER_TOL, true),
        ] {
            let surface = single(triangle_with_put(power, put));
            let report = audit_surface(&surface, None, 1e-6, 0.0)?;
            assert!(report.shape.max_butterfly_violation <= report.shape.tolerance);
            assert!(report.distribution.passed);
            assert_eq!(report.shape.passed, valid, "power={power}, put={put}");
            assert_eq!(report.passed, valid);

            let expiry = surface.expiry(0).unwrap();
            let price = expiry.pricer().normalized().european_price(Put, 0.5);
            if put < -SOLVER_TOL {
                assert!(price.is_err());
                assert!(expiry.distribution().normalized().density(5e-11) < -1e-6);
                assert!(expiry.distribution().condition(..).is_err());
                assert!(expiry.distribution().mean().is_err());
                assert!(expiry.distribution().moments().is_err());
                assert!(expiry.distribution().mode().is_err());
            } else {
                assert_eq!(price?, put.max(0.0));
                expiry.distribution().condition(..)?;
                expiry.distribution().moments()?;
            }
        }
        Ok(())
    }

    #[test]
    fn fitted_density_meets_both_analytic_tail_limits() -> crate::Result<()> {
        let mut cfg = FitConfig::default();
        let (alpha, lambda) = (1.5, 8.0);
        cfg.spline.left_tail_alpha = Some(alpha);
        cfg.spline.right_tail_lambda = Some(lambda);
        let fit = unfold_with(&load_fixture("ext_crash_250iv"), &cfg)?;
        assert!(fit.audit.unwrap().passed);
        let j = fit.surface.n_expiries() - 1;
        let expiry = fit.surface.expiry(j).unwrap();
        let dist = expiry.distribution().normalized();
        assert_eq!(dist.mode()?, None);
        // A finite, excluded wing peak still dominates the interior maximum.
        let low = 1e-20;
        assert!(dist.density(low) > dist.density(1.));
        assert_eq!(dist.condition(low..)?.mode()?, Some(low));
        assert_eq!(
            dist.condition((std::ops::Bound::Excluded(low), std::ops::Bound::Unbounded))?
                .mode()?,
            None
        );
        for view in [dist.log_returns(), dist.condition(0.01..)?] {
            let peak = view.density(view.mode()?.unwrap());
            assert!(peak > 0.);
            for i in -500..=500 {
                assert!(peak >= view.density(f64::from(i) / 100.));
            }
        }
        let pricer = expiry.pricer().normalized();
        let grid = fit.surface.curve(j).breaks();
        let last = grid.len() - 1;
        let (left, right) = (grid[0], grid[last]);
        let put = pricer.european_price(Put, left)?;
        let call = pricer.european_price(Call, right)?;
        for (x, neighbor, limit) in [
            (left, grid[1], alpha * (alpha - 1.0) * put / (left * left)),
            (right, grid[last - 1], lambda * lambda * call),
        ] {
            // Extrapolate from within the actual first and last intervals.
            let h = (neighbor - x) / 4.0;
            let inside = 2.0 * dist.density(x + h) - dist.density(x + 2.0 * h);
            assert!(
                limit > 1e-8 && (inside - limit).abs() < 1e-9,
                "x={x}: {inside} vs {limit}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_negative_price_between_nonnegative_knots_fails_shape() -> crate::Result<()> {
        // Extend the triangular distribution with a shallow quadratic dip
        // on either wing. Both endpoint prices and the other wing are valid.
        let bend = 16.0 * SOLVER_TOL;
        for kind in [Call, Put] {
            for minimum in [-SOLVER_TOL, -2.0 * SOLVER_TOL] {
                let end = minimum + bend / 4.0;
                let mut pieces = triangle().pieces;
                let mut grid = vec![0.5, 1.0, 1.5];
                let x = match kind {
                    Call => {
                        grid.push(1.75);
                        pieces.push([end, -bend, bend, 0.0]);
                        1.625
                    }
                    Put => {
                        grid.insert(0, 0.25);
                        pieces.insert(0, [0.75 + end, -0.25 - bend, bend, 0.0]);
                        0.375
                    }
                };
                let surface = single(Curve::from_pieces(grid, pieces, 0.0, 0.0, 2.0, 4.0));
                let report = audit_surface(&surface, None, 1e-6, 0.0)?;
                let pricer = surface.expiry(0).unwrap().pricer().normalized();
                assert_eq!(report.shape.passed, minimum >= -SOLVER_TOL);
                assert_eq!(pricer.european_price(kind, x).is_ok(), report.shape.passed);
                assert!(pricer.european_price(kind, 1.0)? > 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn both_density_joins_are_audited_at_the_requested_tolerance() -> crate::Result<()> {
        let jump = 1.0 / 65536.0;
        for i in [0, 1] {
            let mut curve = triangle();
            // Adding jump*x²/2 locally changes the join density by jump,
            // while every price and slope discrepancy is at most jump/2.
            curve.pieces[i][2] += jump / 8.0;
            let surface = single(curve);
            let strict = audit_surface(&surface, None, jump * 0.99, 0.0)?;
            let exact = audit_surface(&surface, None, jump, 0.0)?;
            assert!(!strict.shape.passed && !strict.passed);
            assert!(exact.shape.passed && exact.passed);
            assert_eq!(strict.shape.max_butterfly_violation, 0.0);
            assert_eq!(strict.distribution, exact.distribution);
        }
        Ok(())
    }

    #[test]
    fn condition_checks_density_only_on_retained_spans() -> crate::Result<()> {
        let tolerance = super::DEFAULT_SHAPE_TOLERANCE;
        let just_above = f64::from_bits(tolerance.to_bits() + 1);
        for dip in [tolerance, just_above] {
            let mut curve = triangle();
            // On the second half-width span f(1) = 8c. Reverse its
            // slope so the span still has positive area despite the dip.
            curve.pieces[1][2] = -dip / 8.;
            curve.pieces[1][3] = 1. / 12.;
            let surface = single(curve);
            let d = surface.expiry(0).unwrap().distribution().normalized();
            let short = surface.interpolate_expiry(surface.maturities()[0] / 2.);
            assert_eq!(short.is_ok(), dip <= tolerance);
            assert_eq!(d.condition(0.75..1.5).is_ok(), dip <= tolerance);
            assert_eq!(d.mean().is_ok(), dip <= tolerance);
            assert_eq!(d.moments().is_ok(), dip <= tolerance);
            assert_eq!(d.mode().is_ok(), dip <= tolerance);
            let retained = d.condition(1.25..1.5)?;
            retained.moments()?;
            retained.mode()?;
        }
        Ok(())
    }

    #[test]
    fn conditional_quantiles_cross_both_wings() -> crate::Result<()> {
        // Constant density 3/4 between joins, with 1/8 in each wing.
        let surface = single(Curve::from_pieces(
            vec![0.5, 1., 1.5],
            vec![
                [0.53125, -0.4375, 0.09375, 0.],
                [0.1875, -0.25, 0.09375, 0.],
            ],
            0.125 * 0.5 / 3.,
            0.125 / 4.,
            3.,
            4.,
        ));
        let d = surface.expiry(0).unwrap().distribution().normalized();
        // Retain half of each wing, for total mass 7/8.
        let view = d.condition(0.5 * 0.5_f64.sqrt()..1.5 + 2_f64.ln() / 4.)?;
        for (area, x) in [
            (1. / 32., 0.5 * 0.75_f64.sqrt()),
            (0.25, 0.75),
            (0.625, 1.25),
            (27. / 32., 1.5 - 0.75_f64.ln() / 4.),
        ] {
            let p = area / 0.875;
            assert_abs_diff_eq!(view.quantile(p).unwrap(), x, epsilon = 1e-14);
            assert_abs_diff_eq!(view.cdf(x), p, epsilon = 1e-14);
            assert_abs_diff_eq!(view.prob_above(x), 1. - p, epsilon = 1e-14);
        }
        Ok(())
    }

    #[test]
    fn backward_quantile_returns_the_start_of_a_plateau() -> crate::Result<()> {
        // Put 3/4 in the first span, nothing in the second and 1/4 in the right wing.
        let mut curve = triangle();
        curve.pieces[0] = [0.5625, -0.5, 0., 1. / 8.];
        curve.pieces[1] = [0.1875, -0.125, 0., 0.];
        curve.right = 0.25 / 4.;
        let surface = single(curve);
        let d = surface.expiry(0).unwrap().distribution().normalized();
        let view = d.condition(..)?;
        assert_eq!(view.cdf(1.5), 0.75);
        assert_eq!(view.quantile(0.75), Some(1.));
        assert!(d.condition(1.0..1.5).is_err());
        Ok(())
    }

    #[test]
    fn blended_quantile_stops_at_the_first_empty_span() -> crate::Result<()> {
        // The two curves reach the same empty interval with different mass.
        // Their quantiles bracket the gap, so inversion must find its left edge.
        let curve = |mass: f64| {
            let mut c = triangle();
            c.pieces[0] = [0.5, -0.5, 0., mass / 6.];
            c.pieces[1] = [0.125, -0.125, 0., 0.];
            c.right = (1. - mass) / 4.;
            c
        };
        let chain = load_fixture("ext_bimodal_event");
        let surface = Surface::from_test_curves(&chain, vec![curve(0.5), curve(0.875)], SOLVER_TOL);
        // At 0.0131 the survival probability rounds to 1 - next_up(CDF).
        for t in [0.0131, 0.02, 0.04, 0.07] {
            let d = surface.interpolate_expiry(t)?.distribution().normalized();
            for view in [d, d.condition(..)?] {
                let p = view.cdf(1.25);
                assert_eq!(view.quantile(p), Some(1.));
                assert!(view.condition(1.0..1.5).is_err());
                let before = f64::from_bits(p.to_bits() - 1);
                let after = f64::from_bits(p.to_bits() + 1);
                assert!(view.quantile(before).unwrap() <= 1.);
                assert!(view.quantile(after).unwrap() >= 1.5, "t={t}, p={p}");
            }
        }
        Ok(())
    }

    #[test]
    fn conditioning_can_remove_one_component_of_a_blend() -> crate::Result<()> {
        let chain = load_fixture("ext_bimodal_event");
        let mut wing = triangle();
        wing.right = 0.0625;
        for curves in [vec![triangle(), wing.clone()], vec![wing, triangle()]] {
            let surface = Surface::from_test_curves(&chain, curves, SOLVER_TOL);
            let tail = surface
                .interpolate_expiry(0.04)?
                .distribution()
                .normalized()
                .condition(2.0..)?;
            // Only the exponential wing with rate four reaches this interval.
            assert_abs_diff_eq!(tail.mean()?, 2.25, epsilon = 1e-13);
            assert_abs_diff_eq!(
                tail.quantile(0.5).unwrap(),
                2. + 2f64.ln() / 4.,
                epsilon = 1e-13
            );
        }
        Ok(())
    }

    #[test]
    fn audit_retains_raw_density_when_queries_resolve_roundoff() -> crate::Result<()> {
        // The second derivative can exceed the price residual budget.
        let residual = 2.0 * SOLVER_TOL;
        let mut curve = triangle();
        curve.pieces[0][2] = -residual / 8.0;
        let surface = single(curve);
        let dist = surface.expiry(0).unwrap().distribution().normalized();
        assert_eq!(dist.density(0.5), 0.0);
        // Just inside the join, integrating the raw negative endpoint
        // would give negative probability even though the audit passes.
        assert!(dist.cdf(0.5 + residual / 8.0) >= 0.0);
        assert_abs_diff_eq!(dist.cdf(1.0), 0.5, epsilon = SOLVER_TOL);
        let strict = audit_surface(&surface, None, 0.99 * residual, 0.0)?;
        let exact = audit_surface(&surface, None, residual, 0.0)?;
        assert_eq!(strict.shape.max_butterfly_violation, residual);
        assert!(!strict.passed && exact.passed);
        assert_eq!(strict.distribution.min_density, 0.0);
        assert_eq!(strict.distribution, exact.distribution);
        assert_abs_diff_eq!(
            strict.distribution.max_mass_error,
            residual / 2.0,
            epsilon = f64::EPSILON
        );
        Ok(())
    }

    #[test]
    fn zero_wing_premiums_allow_roundoff_but_reject_negative_prices() -> crate::Result<()> {
        for premium in [0.0, -SOLVER_TOL, -4.0 * SOLVER_TOL, -0.01] {
            let mut curve = triangle();
            curve.put = premium;
            curve.right = premium;
            let surface = single(curve);
            let expiry = surface.expiry(0).unwrap();
            let pricer = expiry.pricer().normalized();
            // At the right join the density is rate² times the premium.
            let report = audit_surface(&surface, None, 16.0 * SOLVER_TOL, 0.0)?;
            assert_eq!(report.passed, premium >= -SOLVER_TOL);
            for (kind, x) in [(Put, 0.5), (Call, 1.75)] {
                let price = pricer.european_price(kind, x);
                if premium < -SOLVER_TOL {
                    assert!(price.is_err());
                } else {
                    assert_eq!(price?, 0.0);
                    let dist = expiry.distribution().normalized();
                    assert_eq!(dist.density(x), 0.0);
                    assert_eq!(dist.prob_between(1.5, 2.0), 0.0);
                }
            }
            assert_abs_diff_eq!(pricer.european_price(Call, 1.0)?, 1.0 / 12.0);
        }
        Ok(())
    }

    #[test]
    fn analytic_tails_contribute_to_both_raw_moments_before_normalization() -> crate::Result<()> {
        // A uniform interior contains 3/4 of the probability. Adjust only
        // one tail at a time, leaving both polynomial slopes unchanged.
        for (power, rate, mass, mean) in [
            (3.0, 4.0, 1.0 + 1.0 / 16.0, 1.0 + 1.0 / 32.0),
            (2.0, 2.0, 1.0 - 1.0 / 16.0, 1.0 - 3.0 / 32.0),
        ] {
            let surface = single(Curve::from_pieces(
                vec![0.5, 1.5],
                vec![[0.53125, -0.875, 0.375, 0.0]],
                1.0 / 32.0,
                1.0 / 32.0,
                power,
                rate,
            ));
            let report = audit_surface(&surface, None, 1e-6, 0.0)?;
            let dist = report.distribution;
            assert!(!report.shape.passed && !dist.passed && !report.passed);
            assert_eq!(dist.max_mass_error, (mass - 1.0_f64).abs());
            assert_eq!(dist.max_mean_error, (mean - 1.0_f64).abs());
            let cdf = surface.expiry(0).unwrap().distribution().normalized();
            assert_eq!(cdf.cdf(0.5), (power / 16.0) / mass);
            assert_eq!(cdf.prob_above(1.5), (rate / 32.0) / mass);
        }
        Ok(())
    }

    #[test]
    fn nonfinite_inputs_cannot_disappear_in_maxima() -> crate::Result<()> {
        for i in 0..3 {
            let mut curve = triangle();
            match i {
                0 => curve.put = f64::NAN,
                1 => curve.right = f64::NEG_INFINITY,
                _ => curve.pieces[0][2] = f64::NAN,
            }
            let report = audit_surface(&single(curve), None, 1e-6, 0.0)?;
            assert!(
                !report.shape.all_finite && !report.shape.passed && !report.distribution.passed
            );
        }
        Ok(())
    }

    #[test]
    fn interleaved_calendar_checks_only_the_shared_interior() -> crate::Result<()> {
        let mut chain = load_fixture("syn_futures_style_margin");
        chain.expiries[0].delivery = Some("A".into());
        chain.expiries[2] = chain.expiries[0].clone();
        chain.expiries[2].maturity = 0.6;
        chain.expiries[2].label = None;

        // The unrelated middle expiry would swamp the 1/32 interior crossing
        // at x = 1. Neither related expiry has a knot there.
        let near = Curve::from_pieces(
            vec![0.5, 0.75, 1.5],
            vec![[0.625, -0.125, 0.0, 0.0], [0.5, -0.375, 0.0, 0.0]],
            0.125,
            0.125,
            3.0,
            4.0,
        );
        let far = Curve::from_pieces(
            vec![0.5, 1.5],
            vec![[0.65625, -0.75, 0.25, 0.0]],
            0.15625,
            0.15625,
            3.0,
            4.0,
        );
        let surface = Surface::from_test_curves(&chain, vec![near, triangle(), far], SOLVER_TOL);
        for (tol, passed) in [(1.0 / 64.0, false), (1.0 / 32.0, true)] {
            let check = audit_surface(&surface, None, tol, 0.0)?.calendar.unwrap();
            assert_eq!(check.max_violation, Some(1.0 / 32.0));
            assert_eq!(check.passed, Some(passed));
        }
        Ok(())
    }

    #[test]
    fn distribution_matches_call_slopes_between_knots() {
        for name in [
            "ext_crash_250iv",
            "ext_bimodal_event",
            "ext_5min_0dte",
            "syn_crypto_inverse_pure",
        ] {
            let surface = unfold(&load_fixture(name)).expect("fit").surface;
            for (j, expiry) in surface.expiries().enumerate() {
                let dist = expiry.distribution().normalized();
                let pricer = expiry.pricer().normalized();
                let mut prev = 0.0;
                for pair in surface.curve(j).breaks().windows(2) {
                    // The central difference of a cubic at half and quarter widths
                    // gives its exact midpoint slope by Richardson extrapolation.
                    let x = 0.5 * (pair[0] + pair[1]);
                    let call = |z| pricer.european_price(Call, z).expect("in-grid moneyness");
                    let slope = |h| (call(x + h) - call(x - h)) / (2.0 * h);
                    let h = (pair[1] - pair[0]) * 0.5;
                    let derivative = (4.0 * slope(h * 0.5) - slope(h)) / 3.0;
                    let cdf = dist.cdf(x);
                    assert_abs_diff_eq!(derivative, -dist.prob_above(x), epsilon = 1e-7);
                    assert_abs_diff_eq!(cdf + dist.prob_above(x), 1.0, epsilon = 1e-13);
                    assert!(cdf >= prev && cdf <= 1.0);
                    prev = cdf;
                }
            }
        }
    }

    #[test]
    fn distribution_preserves_small_upper_tail_probabilities() {
        let surface = unfold(&load_fixture("ext_crash_250iv"))
            .expect("fit")
            .surface;
        let dist = surface
            .expiries()
            .next_back()
            .expect("listed expiry")
            .distribution()
            .normalized();
        let curve = surface.curve(surface.n_expiries() - 1);
        let end = *curve.breaks().last().unwrap();
        let width = 1.0 / curve.tails().1;
        let lo = end + 45.0 * width;
        let hi = lo + width;
        assert_eq!(dist.cdf(lo), 1.0);
        assert!(dist.prob_above(lo) > 0.0);
        assert_abs_diff_eq!(
            dist.prob_between(lo, hi) / dist.prob_above(lo),
            1.0 - (-1.0_f64).exp(),
            epsilon = 1e-12
        );
    }
}
