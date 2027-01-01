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

//! Open quadrature of terminal payoffs under the component probability measure.

mod breaks;

use std::mem;
use std::result;

use exn::bail;
use ricemath_quad::Integral;
use ricemath_quad::Options;
use ricemath_quad::Pair;
use ricemath_quad::RuleEstimate;
use ricemath_quad::Workspace;
use ricemath_quad::gauss_kronrod;
use ricemath_quad::qags;

use crate::query::expiry::Coordinate;
use crate::query::expiry::Expiry;
use crate::query::expiry::Mixture;
use crate::query::expiry::Ratio;
use crate::query::expiry::Source;
use crate::query::expiry::distribution::ComponentScale;
use crate::query::expiry::distribution::Distribution;
use crate::query::expiry::distribution::Domain;
use crate::query::expiry::distribution::Segment;
use crate::query::expiry::distribution::Shape;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;

const DEFAULT_REL_TOL: f64 = 1e-10;
const TOL_FLOOR: f64 = 50. * f64::EPSILON;
const RESIDUAL_ROUNDOFF: f64 = 1024. * f64::EPSILON;
const DEFAULT_MAX_EVALUATIONS: usize = 100_000;
const RULE_NODES: usize = 15;
const TAIL: [(f64, f64); 4] = [(0.5, 1.), (0.25, 0.5), (0.125, 0.25), (0., 0.125)];

/// Configuration for [`Distribution::expectation_with`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpectationOptions<'a> {
    /// Known kinks, discontinuities or narrow feature boundaries in the active
    /// coordinate. Finite points are sorted and deduplicated. Points outside
    /// the active support are ignored.
    pub breaks: &'a [f64],
    /// Relative error tolerance (default `1e-10`). With no absolute tolerance
    /// the stopping threshold is `rel_tol * E[|f|]`, even for zero-mean payoffs,
    /// with a floor of one subnormal step (the smallest positive `f64`).
    pub rel_tol: f64,
    /// Absolute tolerance in payoff units (default `None`). Supplying `Some(a)`,
    /// including `Some(0.)`, requests `max(a, rel_tol * |E[f]|)` accuracy.
    /// This threshold is never relaxed to machine roundoff.
    pub abs_tol: Option<f64>,
    /// Maximum number of payoff callback evaluations (default `100_000`).
    pub max_evaluations: usize,
}

impl Default for ExpectationOptions<'_> {
    fn default() -> Self {
        Self::with_breaks(&[])
    }
}

impl<'a> ExpectationOptions<'a> {
    /// Default options with explicit payoff breakpoints in the active coordinate.
    pub const fn with_breaks(breaks: &'a [f64]) -> Self {
        Self {
            breaks,
            rel_tol: DEFAULT_REL_TOL,
            abs_tol: None,
            max_evaluations: DEFAULT_MAX_EVALUATIONS,
        }
    }

    /// Check finite breakpoints, nonnegative finite tolerances and a positive
    /// budget. Without a positive absolute tolerance, the minimum relative
    /// tolerance is `50 * f64::EPSILON`.
    pub fn validate(&self) -> Result<()> {
        non_negative("rel_tol", self.rel_tol)?;
        if let Some(a) = self.abs_tol {
            non_negative("abs_tol", a)?;
        }
        if self.abs_tol.is_none_or(|a| a == 0.) && self.rel_tol < TOL_FLOOR {
            bail!(UnfoldError::invalid_input(
                "relative tolerance below roundoff"
            ));
        }
        if self.max_evaluations == 0 {
            bail!(UnfoldError::invalid_input("empty evaluation budget"));
        }
        if !self.breaks.iter().all(|x| x.is_finite()) {
            bail!(UnfoldError::invalid_input("non-finite payoff breakpoint"));
        }
        Ok(())
    }
}

/// Numerical result and diagnostics from [`Distribution::expectation_with`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct ExpectationEstimate {
    /// Estimated undiscounted expectation `E[f(X)]`.
    pub value: f64,
    /// Accumulated upper estimate of absolute quadrature error.
    pub estimated_abs_error: f64,
    /// Exact number of payoff callback evaluations performed.
    pub evaluations: usize,
}

impl<'a> Distribution<'a> {
    /// Undiscounted expectation `E[f(X)]` using [`ExpectationOptions::default`].
    ///
    /// The argument is a price, a [normalized ratio](Self::normalized), or
    /// [log moneyness](Self::log_returns). Fitted, blended and contracted views use
    /// the normalized forward measure (also for inverse contracts), restricted by
    /// any active [condition](Self::condition).
    ///
    /// The payoff must be deterministic in its argument and absolutely integrable.
    /// Evaluation order and count are unspecified. Open quadrature avoids excluded
    /// boundaries. Sharp kinks, discontinuities and narrow pulses may need explicit
    /// [breakpoints](Self::expectation_with) or higher precision and can escape adaptive sampling.
    /// Finite samples can detect some divergent tails but cannot prove integrability.
    ///
    /// Returns [`SolverFailure`](crate::ErrorKind::SolverFailure) for non-finite
    /// payoffs, suspected divergent tails, exhausted convergence or evaluation
    /// budgets, or unrepresentable samples. This includes intervals without a
    /// representable strict interior (even closed one-ULP intervals). For very
    /// shallow power tails, try [log returns](Self::log_returns) to avoid underflow.
    pub fn expectation(&self, f: impl FnMut(f64) -> f64) -> Result<f64> {
        self.expectation_with(ExpectationOptions::default(), f)
            .map(|estimate| estimate.value)
    }

    /// Undiscounted [expectation](Self::expectation) with explicit breakpoints,
    /// tolerances, evaluation budget and integration diagnostics.
    ///
    /// The payoff is never sampled on a declared breakpoint. If an interior
    /// breakpoint is one float from an included condition endpoint, its
    /// intervening mass uses the endpoint as the only available sample.
    /// Invalid options and distinct active breaks that collapse in the
    /// integration coordinate return [`InvalidInput`](crate::ErrorKind::InvalidInput). An
    /// insufficient budget or unattainable tolerance returns
    /// [`SolverFailure`](crate::ErrorKind::SolverFailure).
    pub fn expectation_with(
        &self,
        options: ExpectationOptions<'_>,
        f: impl FnMut(f64) -> f64,
    ) -> Result<ExpectationEstimate> {
        options.validate()?;
        let breaks = self.active_breaks(options.breaks);
        let (low, high) = self.support();
        let total = if let Some(c) = self.condition {
            c.mass
        } else {
            match self.source {
                Source::Contracted(t) => t.total,
                Source::Mixture(Mixture::Fitted(e)) => e.checked_total_mass()?,
                Source::Mixture(Mixture::Blended { .. }) => 1.,
            }
        };
        let mut parents = Vec::new();
        let mut missing = Vec::new();
        let mut add = |e: Expiry, scale: ComponentScale, segment: Segment<'a>| {
            let piece = segment.piece;
            let weight = scale.apply(piece.checked_mass()?, total);
            // Check the original wing before clipping or blending can erase its mass.
            let unbounded = match piece.shape {
                Shape::Power(..) => {
                    let put = e.surface.resolve_zero(e.surface.curve(e.index).put);
                    if put < 0. || (put > 0. && e.wing().weight == 0.) {
                        bail!(UnfoldError::solver_failure(
                            "unrepresentable left-tail mass"
                        ));
                    }
                    put > 0. && low.log() == f64::NEG_INFINITY
                }
                Shape::Exponential(..) => {
                    e.checked_right_premium()? > 0. && high.ratio() == Ratio::INFINITY
                }
                Shape::Line(..) => false,
            };
            if weight > 0. && weight.is_finite() {
                parents.push((segment, weight));
            } else if weight != 0. {
                bail!(UnfoldError::solver_failure("invalid component probability"));
            } else if unbounded {
                missing.push(piece.shape);
            }
            Result::Ok(())
        };
        match self.source {
            Source::Contracted(t) => {
                // Clipping a span at its knot can leave both cuts outside
                // the span. Check distinct spline cuts before clipping.
                for pair in breaks.windows(2) {
                    let left = self.point(pair[0]);
                    if left.log() >= t.wing.log_end {
                        let z = t.spline_bound(left);
                        if z.0.is_finite() && z == t.spline_bound(self.point(pair[1])) {
                            bail!(UnfoldError::invalid_input("collapsed payoff breakpoint"));
                        }
                    }
                }
                for segment in t.segments(low, high) {
                    add(t.expiry, ComponentScale::raw(1.), segment)?;
                }
            }
            Source::Mixture(mix) => {
                for (scale, e) in mix.measure_components() {
                    let scale = scale.checked()?;
                    for piece in e.pieces(low, high) {
                        add(e, scale, Segment::displayed(piece))?;
                    }
                }
            }
        }
        // An underflowed infinite tail can still determine integrability.
        // Only a surviving tail on the same side with at least as slow a
        // decay can stand in for it, regardless of component order.
        for shape in missing {
            if !parents.iter().any(|(s, _)| s.covers_tail(shape)) {
                bail!(UnfoldError::solver_failure("unrepresented unbounded tail"));
            }
        }
        let mut maps = Vec::new();
        for (segment, weight) in parents {
            for map in Map::split(self, segment, weight, &breaks) {
                let map = map?;
                if !matches!(map.weight, Weight::Direct(0.)) {
                    maps.push(map);
                }
            }
        }
        solve(self, maps, f, options)
    }
}

impl Segment<'_> {
    fn covers_tail(self, other: Shape) -> bool {
        match (self.piece.shape, other) {
            (Shape::Power(k, ..), Shape::Power(limit, ..)) => {
                self.piece.a == Ratio::ZERO && k <= limit
            }
            (Shape::Exponential(k, ..), Shape::Exponential(limit, ..)) => {
                self.piece.b == Ratio::INFINITY && k <= limit
            }
            _ => false,
        }
    }
}

// Each map integrates a conditional law on the open unit interval. Shallow
// powers need separate maps near the join where a price can change by orders
// of magnitude within a tiny fraction of the exponential probability.
#[derive(Clone, Copy)]
struct Map<'a> {
    segment: Segment<'a>,
    weight: Weight,
    offset: f64,
    span: f64,
    q: i32,
    lower_break: Option<f64>,
    upper_break: Option<f64>,
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

impl<'a> Map<'a> {
    fn panels(self, tol: Tolerances) -> impl ExactSizeIterator<Item = Panel<'a>> {
        let grid: &[_] = if self.span.is_infinite() {
            &TAIL
        } else {
            &[(0., 1.)]
        };
        grid.iter().map(move |&(lo, hi)| Panel {
            map: self,
            lo,
            hi,
            tol,
        })
    }

    fn time(self, u: f64) -> f64 {
        let log_p = f64::from(self.q) * u.ln();
        if self.span.is_infinite() {
            return self.offset - log_p;
        }
        // Factor 1 - u^q at the join. At the far end add survival
        // probabilities in log space, even when exp(-span) rounds to zero.
        let complement = match self.q {
            1 => 1. - u,
            2 => (1. - u) * (1. + u),
            _ => (1. - u) * (1. + u) * (1. + u * u),
        };
        let mass = -(-self.span).exp_m1();
        let d = mass * complement;
        if d <= 0.5 {
            self.offset - (-d).ln_1p()
        } else {
            self.offset - log_add_exp(-self.span, mass.ln() + log_p)
        }
    }

    fn project(self, view: &Distribution, u: f64) -> (f64, f64) {
        let p = self.segment.piece;
        let forward = view.source.forward();
        let display = |z| {
            self.segment
                .domain
                .root(Ratio(z))
                .output(view.coordinate, forward)
        };
        let jacobian = f64::from(self.q) * u.powi(self.q - 1);
        let y = match p.shape {
            Shape::Line(l, r) => {
                let x = display(p.a.0 + (p.b.0 - p.a.0) * u);
                return (x, 2. * ((1. - u) * l + u * r) / (l + r));
            }
            Shape::Power(k, _, log_b, _) => log_b - self.time(u) / k,
            Shape::Exponential(rate, _) => {
                let t = self.time(u);
                let z = p.a.0 + t / rate;
                if z.is_finite() {
                    return (display(z), jacobian);
                }
                // A log or contracted sample can survive overflow of the original ratio.
                let log_z = log_add_exp(p.a.0.ln(), t.ln() - rate.ln());
                match self.segment.domain {
                    Domain::Displayed => log_z,
                    Domain::Spline(c) => c.s * log_z - c.log_mean,
                }
            }
        };
        let x = match view.coordinate {
            Coordinate::LogMoneyness => y,
            Coordinate::Normalized => y.exp(),
            Coordinate::Price => (forward.ln() + y).exp(),
        };
        (x, jacobian)
    }
}

#[derive(Clone, Copy)]
struct Panel<'a> {
    map: Map<'a>,
    lo: f64,
    hi: f64,
    tol: Tolerances,
}

#[derive(Clone, Copy)]
struct Tolerances {
    wing: f64,
    rel: f64,
    abs: Option<f64>,
}

#[derive(Clone, Copy)]
enum Weight {
    Direct(f64),
    Log(f64),
}

impl Weight {
    fn valid_probability(self) -> bool {
        match self {
            Self::Direct(w) => w.is_finite() && w > 0.,
            Self::Log(log_w) => log_w.is_finite(),
        }
    }

    fn weighted(self, value: f64) -> f64 {
        match self {
            Self::Direct(w) => value * w,
            Self::Log(log_w) => (value.abs().ln() + log_w).exp().copysign(value),
        }
    }
}

// Ordinary bisection repeats the same relative error for a log payoff
// centered at each new join. On the next split, refine within the endpoint
// too, keeping one anchor for the whole rule.
#[derive(Clone, Copy)]
struct Grid {
    power: f64,
    depth: usize,
}

impl Grid {
    const SINGLE: Self = Self {
        power: 1.,
        depth: 0,
    };

    fn transformed(power: f64) -> Self {
        // v^power compresses the anchor's weight near the join into a
        // fraction ~1/power of the interval. Resolve that width there.
        Self {
            power,
            depth: power.log2().ceil() as usize,
        }
    }

    fn intervals(self, panel: Panel) -> impl Iterator<Item = (f64, f64)> {
        let (mut lo, mut hi) = (panel.lo, panel.hi);
        (0..=self.depth).map(move |i| {
            let mid = (lo + hi) * 0.5;
            if i == self.depth {
                (lo, hi)
            } else if self.power > 1. {
                (mem::replace(&mut lo, mid), mid)
            } else {
                (mid, mem::replace(&mut hi, mid))
            }
        })
    }

    fn integrate(
        self,
        panel: Panel,
        saturation_floor: f64,
        mut sample: impl FnMut(f64) -> f64,
    ) -> result::Result<(RuleEstimate<f64>, bool), ricemath_quad::Error<f64>> {
        let mut sum = RuleEstimate {
            result: 0.,
            abserr: 0.,
            resabs: 0.,
            resasc: 0.,
            evaluations: 0,
        };
        let mut saturated = false;
        for (lo, hi) in self.intervals(panel) {
            let part = gauss_kronrod(&mut sample, lo, hi, Pair::Gk15)?;
            saturated |= part.abserr > saturation_floor * part.resabs && part.abserr == part.resasc;
            sum.result += part.result;
            sum.abserr += part.abserr;
            sum.resabs += part.resabs;
            sum.resasc += part.resasc;
            sum.evaluations += part.evaluations;
        }
        Ok((sum, saturated))
    }
}

// In scaled units half a subnormal step is still half an epsilon.
fn anchor_ulp(anchor: f64, scale: f64) -> f64 {
    let relative = f64::EPSILON * (anchor / scale).abs();
    if scale == f64::MIN_POSITIVE {
        relative.max(0.5 * f64::EPSILON)
    } else {
        relative
    }
}

impl<'a> Panel<'a> {
    fn interior(self, view: &Distribution) -> impl Fn(f64) -> bool {
        let a = self.map.project(view, self.lo).0;
        let b = self.map.project(view, self.hi).0;
        let (left, right) = (a.min(b), a.max(b));
        let open = libm::nextafter(left, f64::INFINITY) < right;
        move |x| {
            open && x.is_finite()
                && left < x
                && x < right
                && (view.coordinate == Coordinate::LogMoneyness || x > 0.)
                && self.map.lower_break.is_none_or(|k| x > k)
                && self.map.upper_break.is_none_or(|k| x < k)
                && view.contains(x)
        }
    }

    fn node(self, v: f64, power: f64) -> f64 {
        if power == 1. {
            v
        } else {
            self.hi * (v / self.hi).powf(power)
        }
    }

    fn representable(self, view: &Distribution, edge: f64, grid: Grid) -> bool {
        let interior = self.interior(view);
        grid.intervals(self).all(|(lo, hi)| {
            let dx = edge * (hi - lo);
            [lo + dx, hi - dx]
                .into_iter()
                .all(|v| interior(self.map.project(view, self.node(v, grid.power)).0))
        })
    }

    // On an untransformed q = 1 endpoint the Jacobian is one. QAGS
    // extrapolates across subdivisions of this same open interval.
    fn refine_endpoint(
        self,
        view: &Distribution,
        f: &mut impl FnMut(f64) -> f64,
        budget: usize,
        scale: f64,
        anchor: f64,
        resabs: f64,
    ) -> Result<Integral<f64>> {
        let interior = self.interior(view);
        // Keep the closest sample of each sign so cancellation can be
        // checked on the final endpoint segment without resampling.
        let (mut positive, mut negative) = (self.hi, self.hi);
        let sample = |u| {
            let x = self.map.project(view, u).0;
            if !interior(x) {
                return f64::NAN;
            }
            let residual = (f(x) - anchor) / scale;
            if residual > 0. {
                positive = positive.min(u);
            } else if residual < 0. {
                negative = negative.min(u);
            }
            residual
        };
        let width = self.hi - self.lo;
        let scaled_anchor = anchor / scale;
        // QAGS sees the scaled residual in conditional units. The global
        // absolute tolerance is in payoff units, after weighting this map.
        let panel_abs = self.tol.abs.map_or(f64::INFINITY, |a| {
            let denominator = self.map.weight.weighted(scale);
            if denominator == 0. {
                f64::INFINITY
            } else {
                a / denominator
            }
        });
        // Both the sample and its anchor have already been rounded.
        let mut options = Options::default();
        options.epsabs = panel_abs
            .min(self.tol.wing * resabs)
            .max(anchor_ulp(anchor, scale) * width);
        options.epsrel = self.tol.rel.min(self.tol.wing);
        if options.epsabs == 0. {
            options.epsrel = options.epsrel.max(TOL_FLOOR);
        }
        options.max_evaluations = u32::try_from(budget).unwrap_or(u32::MAX);
        let mut work = Workspace::<_, 128>::new();
        let mut result = qags(sample, self.lo, self.hi, &options, &mut work)
            .map_err(|e| UnfoldError::solver_failure(e.to_string()))?;
        // At the anchor noise floor, a growing harmonic tail can still be
        // wholly unresolved on the subinterval touching the endpoint.
        let unresolved = result.abserr > self.tol.wing * result.value.abs().max(resabs)
            && work
                .segments()
                .iter()
                .find(|s| s.a == self.lo)
                .is_some_and(|ep| {
                    ep.abserr > 0. && ep.abserr >= ep.result.abs() && positive.max(negative) >= ep.b
                });
        result.value += scaled_anchor * width;
        if !result.is_converged()
            || !result.value.is_finite()
            || !result.abserr.is_finite()
            || unresolved
        {
            bail!(UnfoldError::solver_failure("unresolved payoff endpoint"));
        }
        Ok(result)
    }

    fn evaluate(
        self,
        view: &Distribution,
        f: &mut impl FnMut(f64) -> f64,
        grid: Grid,
        extra_budget: usize,
    ) -> Result<Estimate<'a>> {
        let interior = self.interior(view);
        let endpoint = self.lo == 0. && self.map.span.is_infinite();
        let mut zero = true;
        let Grid { power, depth } = grid;
        let Some(extra_budget) = extra_budget.checked_sub(depth * RULE_NODES) else {
            bail!(UnfoldError::solver_failure(
                "expectation evaluation budget exhausted"
            ));
        };
        let mut first = [(0., 0., Weight::Direct(0.)); RULE_NODES];
        let mut rest = vec![first[0]; depth * RULE_NODES];
        let mut slots = first.iter_mut().chain(&mut rest);
        let mut tiny = true;
        let mut failure = None;
        let sample = |v: f64| {
            let u = self.node(v, power);
            let (x, jacobian) = self.map.project(view, u);
            if !interior(x) {
                failure = Some(format!("unrepresentable payoff coordinate {x:?}"));
                return f64::NAN;
            }
            let y = f(x);
            if !y.is_finite() {
                failure = Some(format!("non-finite payoff at {x:?}"));
                return f64::NAN;
            }
            zero &= y == 0.;
            let weight = if power == 1. {
                Weight::Direct(jacobian)
            } else {
                // u^q can underflow even when the payoff cancels its decay.
                let q = f64::from(self.map.q);
                Weight::Log(q * u.ln() + (q * power / v).ln())
            };
            tiny &= !y.is_normal();
            if endpoint || tiny {
                let Some(slot) = slots.next() else {
                    failure = Some("quadrature node buffer exhausted".to_owned());
                    return f64::NAN;
                };
                *slot = (u, y, weight);
            }
            weight.weighted(y)
        };
        let (mut rule, mut unresolved) = grid
            .integrate(self, 0., sample)
            .map_err(|e| UnfoldError::solver_failure(failure.unwrap_or_else(|| e.to_string())))?;
        // Replay in GK15 evaluation order. Keep all endpoint checks and any
        // extrapolation in the same units until the panel is complete.
        let scale = if tiny && !zero { f64::MIN_POSITIVE } else { 1. };
        let nodes = || first.iter().chain(&rest);
        let replay = |anchor: f64, saturation_floor| {
            let mut values = nodes().map(|&(_, y, weight)| weight.weighted((y - anchor) / scale));
            grid.integrate(self, saturation_floor, |_| {
                values.next().unwrap_or(f64::NAN)
            })
            .map_err(|e| UnfoldError::solver_failure(e.to_string()))
        };
        if scale != 1. {
            (rule, unresolved) = replay(0., 0.)?;
        }
        let values = [rule.result, rule.abserr, rule.resabs, rule.resasc];
        if !values.into_iter().all(f64::is_finite) {
            bail!(UnfoldError::solver_failure("non-finite payoff estimate"));
        }
        let mut estimate = Estimate {
            panel: self,
            rule,
            scaled_result: None,
            tail: TailFlags {
                zero,
                decay: false,
                steep_tail: false,
            },
            unresolved_residual: false,
            next: Grid::SINGLE,
            guard: None,
            unresolved,
        };
        if endpoint {
            // A growing term can cross zero or initially cancel a constant.
            // Test its decay relative to the signed value nearest the join.
            let Some(&(_, anchor, _)) = nodes().max_by(|a, b| a.0.total_cmp(&b.0)) else {
                bail!(UnfoldError::solver_failure("empty quadrature panel"));
            };
            let deviation = |y: f64| (y - anchor).abs();
            let next = |u| {
                nodes()
                    .filter(|n| n.0 > u)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|&(u, y, _)| (u, y))
            };
            let Some(deepest) = next(0.) else {
                bail!(UnfoldError::solver_failure(
                    "missing endpoint quadrature node"
                ));
            };
            // A trough can hide growth. Follow the weighted residual peak
            // only if it would remain in the endpoint half after bisection.
            // Measure it in u, since the substitution in v deliberately
            // flattens singularities and can move the apparent peak.
            let Some((u, y, _)) = nodes()
                .map(|&(u, y, _)| {
                    let log_weight = f64::from(self.map.q - 1) * u.ln();
                    (u, y, log_weight + deviation(y).ln())
                })
                .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.0.total_cmp(&a.0)))
            else {
                bail!(UnfoldError::solver_failure("empty quadrature panel"));
            };
            let (u0, y0) = if u > deepest.0 && u < self.hi * 0.5 {
                (u, y)
            } else {
                deepest
            };
            let Some((u1, y1)) = next(u0) else {
                bail!(UnfoldError::solver_failure(
                    "missing adjacent endpoint quadrature node"
                ));
            };
            let growing = deviation(y0) > deviation(y1);
            let baseline = if growing { anchor } else { 0. };
            let log_density =
                |u: f64, y: f64| f64::from(self.map.q) * u.ln() + (y - baseline).abs().ln();
            let (log0, log1) = (log_density(u0, y0), log_density(u1, y1));
            let slope = (log1 - log0) / (u1.ln() - u0.ln());
            estimate.tail.decay = log1.is_finite() && log0 <= log1 + 0.99_f64.ln();
            estimate.tail.steep_tail = growing && slope < 1.;
            if growing {
                // The constant's roundoff floor can dwarf the option. Test the
                // centered samples independently of the full panel and its siblings.
                // A substitution can flatten the residual to a constant up to
                // roundoff. Only the centered rule can safely ignore that jitter.
                let (delta, saturated) = replay(anchor, RESIDUAL_ROUNDOFF)?;
                if !delta.resabs.is_finite() || !delta.abserr.is_finite() {
                    bail!(UnfoldError::solver_failure("non-finite payoff residual"));
                }
                let resolved = delta.abserr <= self.tol.wing * delta.resabs && !saturated;
                let ulp = anchor_ulp(anchor, scale);
                let roundoff = !estimate.tail.steep_tail
                    && (!saturated || nodes().all(|&(_, y, _)| deviation(y) / scale <= 64. * ulp))
                    && deviation(y0) < 0.5 * anchor.abs()
                    && delta.abserr <= 100. * ulp * self.hi.powi(self.map.q);
                estimate.unresolved_residual = !(resolved || roundoff);
                if self.map.q > 1
                    && estimate.unresolved_residual
                    && !saturated
                    && estimate.tail.decay
                {
                    estimate.next.depth = depth + 1;
                }
                // At q = 1 even a bounded moment can look steep relative to
                // its anchor. Bisection preserves the relative error of a power.
                if self.map.q == 1
                    && estimate.tail.steep_tail
                    && power == 1.
                    && estimate.tail.decay
                    && (estimate.unresolved_residual
                        || estimate.unresolved
                        || rule.abserr > self.tol.wing * rule.resabs)
                {
                    let refined =
                        self.refine_endpoint(view, f, extra_budget, scale, anchor, delta.resabs)?;
                    estimate.rule.result = refined.value;
                    estimate.rule.abserr = refined.abserr;
                    estimate.rule.evaluations += refined.evaluations;
                    estimate.unresolved = false;
                    estimate.unresolved_residual = false;
                }
            }
            // A slowly decaying singularity benefits from v^(1/s).
            // A power below one would pull samples away from the endpoint.
            if (estimate.unresolved || estimate.unresolved_residual)
                && estimate.tail.decay
                && 0. < slope
                && slope < 1.
            {
                estimate.next = Grid::transformed(slope.recip());
            }
        }
        if scale != 1. {
            estimate.scaled_result = Some(estimate.rule.result);
            estimate.rule.result *= scale;
            estimate.rule.resabs *= scale;
            estimate.rule.resasc *= scale;
            estimate.rule.abserr *= scale;
        }
        Ok(estimate)
    }
}

struct TailFlags {
    zero: bool,
    decay: bool,
    steep_tail: bool,
}

struct Estimate<'a> {
    panel: Panel<'a>,
    rule: RuleEstimate<f64>,
    scaled_result: Option<f64>,
    tail: TailFlags,
    unresolved_residual: bool,
    next: Grid,
    guard: Option<Guard>,
    unresolved: bool,
}

impl Estimate<'_> {
    fn needs_tail_split(&self, edge: f64) -> bool {
        let p = self.panel;
        if let Some(g) = &self.guard {
            return g.failures > 0;
        }
        // A finite cutoff beyond the deepest node can make the sampled
        // integrand look constant. Resolve its width in u down to roundoff.
        p.lo == 0. && p.map.span > 0. && {
            let cutoff = (-p.map.span / f64::from(p.map.q)).exp();
            cutoff > 1e-16 && edge * p.hi > cutoff
        }
    }

    fn error(&self) -> f64 {
        self.panel.map.weight.weighted(self.rule.abserr)
    }
}

// Only the endpoint owns the last two complete shells. Their absolute
// integrals are independent of the component probability, however small.
struct Guard {
    previous: [f64; 2],
    shells_resabs: f64,
    failures: usize,
}

impl Guard {
    fn check(self, shell: &Estimate, end: &Estimate) -> Result<Self> {
        let [a, b] = self.previous;
        let c = shell.rule.resabs;
        let shells_resabs = self.shells_resabs + c;
        let total = shells_resabs + end.rule.resabs;
        // A small component must meet the same relative accuracy at its
        // endpoint even if the body already meets the global tolerance.
        let decaying = if c == 0. && end.rule.resabs == 0. {
            // The Jacobian can erase a nonzero subnormal payoff.
            end.tail.zero || end.tail.decay
        } else {
            c > 0. && b <= 0.99 * a && c <= 0.99 * b && end.tail.decay
        };
        let accepted = total.is_finite()
            && !end.unresolved
            && !end.unresolved_residual
            && end.rule.abserr <= end.panel.tol.wing * total
            && decaying;
        let failures = if accepted { 0 } else { self.failures + 1 };
        if failures >= 64 {
            bail!(UnfoldError::solver_failure(
                "suspected divergent payoff tail"
            ));
        }
        Ok(Self {
            previous: [b, c],
            shells_resabs,
            failures,
        })
    }
}

fn solve<'a>(
    view: &Distribution,
    mut maps: Vec<Map<'a>>,
    mut f: impl FnMut(f64) -> f64,
    options: ExpectationOptions<'_>,
) -> Result<ExpectationEstimate> {
    let budget = options.max_evaluations;
    // Guard integrability independently of the global payoff scale, including
    // when the caller requests absolute accuracy alone.
    let tol = Tolerances {
        wing: if options.abs_tol.is_none_or(|a| a == 0.) {
            options.rel_tol.min(DEFAULT_REL_TOL)
        } else {
            DEFAULT_REL_TOL
        },
        rel: options.rel_tol,
        abs: options.abs_tol,
    };
    if maps.is_empty() || maps.iter().any(|m| !m.weight.valid_probability()) {
        bail!(UnfoldError::solver_failure("invalid panel probability"));
    }
    let mut endpoints = Vec::new();
    maps.retain(|map| match map.endpoint_sample(view) {
        Some(x) => {
            endpoints.push((map.weight, x));
            false
        }
        None => true,
    });
    let mut evaluations = endpoints.len()
        + maps
            .iter()
            .map(|m| RULE_NODES * m.panels(tol).len())
            .sum::<usize>();
    let exhausted = || UnfoldError::solver_failure("expectation evaluation budget exhausted");
    if evaluations > budget {
        bail!(exhausted());
    }
    // Obtain the open rule's outermost node without probing the payoff.
    let mut edge = 1_f64;
    let locate = |u| {
        edge = edge.min(u);
        u
    };
    gauss_kronrod(locate, 0., 1., Pair::Gk15)
        .map_err(|e| UnfoldError::solver_failure(e.to_string()))?;
    for map in &mut maps {
        // Both outer nodes must be strictly inside each displayed panel.
        // This also rejects adjacent floats before calling the payoff.
        while !map
            .panels(tol)
            .all(|p| p.representable(view, edge, Grid::SINGLE))
        {
            if map.q == 1 {
                bail!(UnfoldError::solver_failure("unrepresentable payoff nodes"));
            }
            map.q /= 2;
        }
    }
    let (mut fixed, mut fixed_abs) = (0., 0.);
    for (weight, x) in endpoints {
        let value = weight.weighted(f(x));
        if !value.is_finite() {
            bail!(UnfoldError::solver_failure("non-finite payoff"));
        }
        fixed += value;
        fixed_abs += value.abs();
    }
    let mut active = Vec::<Estimate>::with_capacity(evaluations / RULE_NODES);
    for panel in maps.into_iter().flat_map(|m| m.panels(tol)) {
        let mut estimate = panel.evaluate(view, &mut f, Grid::SINGLE, budget - evaluations)?;
        evaluations = evaluations - RULE_NODES + estimate.rule.evaluations as usize;
        if panel.lo == 0. && panel.map.span.is_infinite() {
            let Some([a, b, c]) = active.last_chunk::<3>() else {
                bail!(UnfoldError::solver_failure("missing tail shell panels"));
            };
            let guard = Guard {
                previous: [a.rule.resabs, b.rule.resabs],
                shells_resabs: a.rule.resabs + b.rule.resabs,
                failures: 0,
            };
            estimate.guard = Some(guard.check(c, &estimate)?);
        }
        active.push(estimate);
    }

    let mut stagnant = 0;
    loop {
        // Rebuild from live panels so removing a large error cannot erase
        // smaller errors elsewhere.
        let (mut value, mut absolute, mut error) = (fixed, fixed_abs, 0.);
        let mut scaled_sum = 0_f64;
        let (mut pending, mut unresolved) = (None, None);
        let mut worst = 0;
        for (i, e) in active.iter().enumerate() {
            let weight = e.panel.map.weight;
            if let Some(scaled) = e.scaled_result {
                scaled_sum += weight.weighted(scaled);
            } else {
                value += weight.weighted(e.rule.result);
            }
            absolute += weight.weighted(e.rule.resabs);
            error += e.error();
            if e.needs_tail_split(edge) {
                pending = Some(i);
            }
            // A saturated scaled error can round to zero in payoff units.
            // The endpoint guard still checks saturation before this step.
            if e.unresolved
                && e.rule.abserr > 0.
                && unresolved.is_none_or(|j: usize| e.error() > active[j].error())
            {
                unresolved = Some(i);
            }
            if e.error() > active[worst].error() {
                worst = i;
            }
        }
        let value = scaled_sum.mul_add(f64::MIN_POSITIVE, value);
        if !value.is_finite() || !absolute.is_finite() || !error.is_finite() {
            bail!(UnfoldError::solver_failure("invalid expectation totals"));
        }
        let tolerance = match tol.abs {
            None => (tol.rel * absolute).max(f64::from_bits(1)),
            Some(a) => a.max(tol.rel * value.abs()),
        };
        let worst = (error > tolerance).then_some(worst);
        let Some(i) = pending.or(worst).or(unresolved) else {
            return Ok(ExpectationEstimate {
                value,
                estimated_abs_error: error,
                evaluations,
            });
        };
        if evaluations + 2 * RULE_NODES > budget {
            bail!(exhausted());
        }
        evaluations += 2 * RULE_NODES;
        let old = active.swap_remove(i);
        let p = old.panel;
        let mid = (p.lo + p.hi) * 0.5;
        let left = Panel { hi: mid, ..p };
        // A kink can mimic very slow decay. Back off before a transformed
        // node rounds to a boundary, without probing the payoff.
        let mut grid = old.next;
        while grid.power > 1. && !left.representable(view, edge, grid) {
            grid = Grid::transformed(1. + 0.5 * (grid.power - 1.));
        }
        let mut left = left.evaluate(view, &mut f, grid, budget - evaluations)?;
        evaluations = evaluations - RULE_NODES + left.rule.evaluations as usize;
        let mut right = Panel { lo: mid, ..p }.evaluate(view, &mut f, Grid::SINGLE, 0)?;
        // A rapidly vanishing payoff can saturate every endpoint descendant.
        // Accept subdivision agreement only when the error decreases. Slow
        // tails must still resolve the endpoint rule on its own.
        let delta = (left.rule.result + right.rule.result - old.rule.result).abs();
        let combined = left.rule.abserr + right.rule.abserr;
        let stalled = combined >= 0.99 * old.rule.abserr;
        if delta <= combined && !stalled {
            if !left.tail.steep_tail {
                left.unresolved = false;
            }
            right.unresolved = false;
        }
        // QUADPACK's roundoff check, restricted to consecutive global splits.
        if pending.is_none() && delta <= 1e-5 * old.rule.result.abs() && stalled {
            stagnant += 1;
            if stagnant >= 6 {
                bail!(UnfoldError::solver_failure("payoff refinement stalled"));
            }
        } else {
            stagnant = 0;
        }
        if let Some(guard) = old.guard {
            left.guard = Some(guard.check(&right, &left)?);
        }
        active.extend([left, right]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind::SolverFailure;
    use crate::query::expiry::distribution::PowerWing;
    use crate::support::testing::load_fixture;

    const K: f64 = 1e17;

    fn coincident_segment() -> Segment<'static> {
        let wing = PowerWing {
            end: Ratio(1.),
            log_end: 1e-17,
            k: K,
            weight: 1.,
        };
        Segment::displayed(
            wing.piece(Ratio(1.).into(), Ratio::INFINITY.into())
                .unwrap(),
        )
    }

    #[test]
    fn coincident_power_bounds_retain_a_log_interior() -> crate::Result<()> {
        let surface = crate::unfold(&load_fixture("ext_bimodal_event"))?.surface;
        let d = surface.expiry(0).unwrap().distribution();
        let maps = |view: &Distribution| {
            Map::split(view, coincident_segment(), 1., &[]).collect::<Result<_>>()
        };
        let budget = |max_evaluations| ExpectationOptions {
            max_evaluations,
            ..Default::default()
        };
        for view in [d, d.normalized()] {
            let err =
                solve(&view, maps(&view)?, |_| panic!("no interior"), budget(1000)).unwrap_err();
            assert_eq!(err.kind(), SolverFailure);
        }
        let log = d.log_returns();
        let err = solve(&log, maps(&log)?, |_| panic!("over budget"), budget(14)).unwrap_err();
        assert_eq!(err.kind(), SolverFailure);
        let mut calls = 0;
        let kink = |y: f64| {
            calls += 1;
            (y * K - 0.5).abs()
        };
        let err = solve(&log, maps(&log)?, kink, budget(44)).unwrap_err();
        assert_eq!((err.kind(), calls), (SolverFailure, 15));
        let mean = solve(&log, maps(&log)?, |y| y * K, budget(1000))?;
        approx::assert_abs_diff_eq!(mean.value, 1. / 1_f64.exp_m1(), epsilon = 1e-11);
        Ok(())
    }

    #[test]
    fn coincident_power_bounds_split_at_the_log_break() -> crate::Result<()> {
        let surface = crate::unfold(&load_fixture("ext_bimodal_event"))?.surface;
        let log = surface.expiry(0).unwrap().distribution().log_returns();
        let cut = 5e-18;
        let maps = Map::split(&log, coincident_segment(), 1., &[cut]).collect::<Result<_>>()?;
        let estimate = solve(&log, maps, |y| f64::from(y > cut), Default::default())?;
        approx::assert_abs_diff_eq!(
            estimate.value,
            1. / (1. + (-0.5_f64).exp()),
            epsilon = 1e-13
        );
        Ok(())
    }
}
