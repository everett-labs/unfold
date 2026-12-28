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

//! Open quadrature of terminal payoffs under the component probability measure.

use exn::bail;
use ricemath_quad::Integral;
use ricemath_quad::Options;
use ricemath_quad::Pair;
use ricemath_quad::RuleEstimate;
use ricemath_quad::Workspace;
use ricemath_quad::gauss_kronrod;
use ricemath_quad::qags;

use super::ComponentScale;
use super::Coordinate;
use super::Distribution;
use super::Domain;
use super::Expiry;
use super::Mixture;
use super::Ratio;
use super::Segment;
use super::Shape;
use super::Source;
use crate::Result;
use crate::UnfoldError;

const DEFAULT_REL_TOL: f64 = 1e-10;
const RESIDUAL_ROUNDOFF: f64 = 1024. * f64::EPSILON;
const DEFAULT_MAX_EVALUATIONS: usize = 100_000;
const RULE_NODES: usize = 15;
const TAIL: [(f64, f64); 4] = [(0.5, 1.), (0.25, 0.5), (0.125, 0.25), (0., 0.125)];

impl<'a> Distribution<'a> {
    /// Undiscounted expectation `E[f(X)]` of a terminal payoff in the active coordinate.
    ///
    /// The argument is a price, a [normalized ratio](Self::normalized), or
    /// [log moneyness](Self::log_returns). Fitted, blended and contracted views use
    /// the normalized forward measure (also for inverse contracts), restricted by
    /// any active [condition](Self::condition).
    ///
    /// The payoff must be deterministic in its argument and absolutely integrable.
    /// Evaluation order and count are unspecified. Open quadrature avoids excluded
    /// boundaries. Sharp kinks, discontinuities and narrow pulses may need explicit
    /// breakpoints or higher precision and can escape adaptive sampling.
    /// Finite samples can detect some divergent tails but cannot prove integrability.
    ///
    /// Returns [`SolverFailure`](crate::ErrorKind::SolverFailure) for non-finite
    /// payoffs, suspected divergent tails, exhausted convergence or evaluation
    /// budgets, or unrepresentable samples. This includes intervals without a
    /// representable strict interior (even closed one-ULP intervals). For very
    /// shallow power tails, try [log returns](Self::log_returns) to avoid underflow.
    pub fn expectation(&self, f: impl FnMut(f64) -> f64) -> Result<f64> {
        let (low, high) = self.bounds();
        let total = if let Some(c) = self.condition {
            c.mass
        } else {
            match self.source {
                Source::Contracted(t) => t.total,
                Source::Mixture(Mixture::Fitted(e)) => e.checked_total_mass()?,
                Source::Mixture(Mixture::Blended { .. }) => 1.,
            }
        };
        let mut maps = Vec::new();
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
                    put > 0. && low == Ratio::ZERO
                }
                Shape::Exponential(..) => {
                    e.checked_right_premium()? > 0. && high == Ratio::INFINITY
                }
                Shape::Line(..) => false,
            };
            if weight != 0. || unbounded {
                maps.extend(Map::split(segment, weight));
            }
            Result::Ok(())
        };
        match self.source {
            Source::Contracted(t) => {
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
        for m in maps
            .iter()
            .filter(|m| m.weight == 0. && m.span.is_infinite())
        {
            if !maps.iter().any(|other| other.covers_tail(*m)) {
                bail!(UnfoldError::solver_failure("unrepresented unbounded tail"));
            }
        }
        maps.retain(|m| m.weight != 0.);
        solve(self, maps, f, DEFAULT_MAX_EVALUATIONS)
    }
}

// Each map integrates a conditional law on the open unit interval. Shallow
// powers need separate maps near the join where a price can change by orders
// of magnitude within a tiny fraction of the exponential probability.
#[derive(Clone, Copy)]
struct Map<'a> {
    segment: Segment<'a>,
    weight: f64,
    offset: f64,
    span: f64,
    q: i32,
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

impl<'a> Map<'a> {
    fn covers_tail(self, other: Self) -> bool {
        if self.weight <= 0. || !self.span.is_infinite() {
            return false;
        }
        match (self.segment.piece.shape, other.segment.piece.shape) {
            (Shape::Power(k, ..), Shape::Power(limit, ..))
            | (Shape::Exponential(k, ..), Shape::Exponential(limit, ..)) => k <= limit,
            _ => false,
        }
    }

    fn split(segment: Segment<'a>, weight: f64) -> impl Iterator<Item = Self> {
        let p = segment.piece;
        let (limit, step) = match p.shape {
            Shape::Power(k, _, log_b) => (-k * p.log_ratio(log_b), k),
            Shape::Exponential(rate, _) => (rate * (p.b.0 - p.a.0), f64::INFINITY),
            Shape::Line(..) => (0., f64::INFINITY),
        };
        let mut start = Some(0_f64);
        std::iter::from_fn(move || {
            let offset = start?;
            let near_join = step < 0.5 && offset < 0.5;
            let end = if near_join {
                step.max(2. * offset).min(limit)
            } else {
                limit
            };
            start = (end < limit).then_some(end);
            let span = end - offset;
            let fraction = if offset == 0. && end == limit {
                1.
            } else {
                (-offset).exp() * (-span).exp_m1() / (-limit).exp_m1()
            };
            Some(Self {
                segment,
                weight: weight * fraction,
                offset,
                span,
                // On an infinite tail, sample survival probabilities below
                // machine epsilon. Degree seven is still exact for both rules.
                q: if near_join {
                    1
                } else if span.is_infinite() {
                    8
                } else {
                    4
                },
            })
        })
    }

    fn panels(self) -> impl ExactSizeIterator<Item = Panel<'a>> {
        let grid: &[_] = if self.span.is_infinite() {
            &TAIL
        } else {
            &[(0., 1.)]
        };
        grid.iter()
            .map(move |&(lo, hi)| Panel { map: self, lo, hi })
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
            Shape::Power(k, _, log_b) => log_b - self.time(u) / k,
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
}

#[derive(Clone, Copy)]
enum Weight {
    Direct(f64),
    Log(f64),
}

impl Weight {
    fn weighted(self, value: f64) -> f64 {
        match self {
            Self::Direct(jacobian) => value * jacobian,
            Self::Log(log_jacobian) => (value.abs().ln() + log_jacobian).exp().copysign(value),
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
                (std::mem::replace(&mut lo, mid), mid)
            } else {
                (mid, std::mem::replace(&mut hi, mid))
            }
        })
    }

    fn integrate(
        self,
        panel: Panel,
        saturation_floor: f64,
        mut sample: impl FnMut(f64) -> f64,
    ) -> std::result::Result<(RuleEstimate<f64>, bool), ricemath_quad::Error<f64>> {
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
        // Both the sample and its anchor have already been rounded.
        let mut options = Options::default();
        options.epsabs = (DEFAULT_REL_TOL * resabs).max(anchor_ulp(anchor, scale) * width);
        options.epsrel = DEFAULT_REL_TOL;
        options.max_evaluations = u32::try_from(budget).unwrap_or(u32::MAX);
        let mut work = Workspace::<_, 128>::new();
        let mut result = qags(sample, self.lo, self.hi, &options, &mut work)
            .map_err(|e| UnfoldError::solver_failure(e.to_string()))?;
        // At the anchor noise floor, a growing harmonic tail can still be
        // wholly unresolved on the subinterval touching the endpoint.
        let unresolved = result.abserr > DEFAULT_REL_TOL * result.value.abs().max(resabs)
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
                *slots.next().unwrap() = (u, y, weight);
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
            grid.integrate(self, saturation_floor, |_| values.next().unwrap())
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
            zero,
            decay: false,
            steep_tail: false,
            unresolved_residual: false,
            next: Grid::SINGLE,
            guard: None,
            unresolved,
        };
        if endpoint {
            // A growing term can cross zero or initially cancel a constant.
            // Test its decay relative to the signed value nearest the join.
            let &(_, anchor, _) = nodes().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            let deviation = |y: f64| (y - anchor).abs();
            let next = |u| {
                nodes()
                    .filter(|n| n.0 > u)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|&(u, y, _)| (u, y))
                    .unwrap()
            };
            let deepest = next(0.);
            // A trough can hide growth. Follow the weighted residual peak
            // only if it would remain in the endpoint half after bisection.
            // Measure it in u, since the substitution in v deliberately
            // flattens singularities and can move the apparent peak.
            let (u, y, _) = nodes()
                .map(|&(u, y, _)| {
                    let log_weight = f64::from(self.map.q - 1) * u.ln();
                    (u, y, log_weight + deviation(y).ln())
                })
                .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.0.total_cmp(&a.0)))
                .unwrap();
            let (u0, y0) = if u > deepest.0 && u < self.hi * 0.5 {
                (u, y)
            } else {
                deepest
            };
            let (u1, y1) = next(u0);
            let growing = deviation(y0) > deviation(y1);
            let baseline = if growing { anchor } else { 0. };
            let log_density =
                |u: f64, y: f64| f64::from(self.map.q) * u.ln() + (y - baseline).abs().ln();
            let (log0, log1) = (log_density(u0, y0), log_density(u1, y1));
            let slope = (log1 - log0) / (u1.ln() - u0.ln());
            estimate.decay = log1.is_finite() && log0 <= log1 + 0.99_f64.ln();
            estimate.steep_tail = growing && slope < 1.;
            if growing {
                // The constant's roundoff floor can dwarf the option. Test the
                // centered samples independently of the full panel and its siblings.
                // A substitution can flatten the residual to a constant up to
                // roundoff. Only the centered rule can safely ignore that jitter.
                let (delta, saturated) = replay(anchor, RESIDUAL_ROUNDOFF)?;
                if !delta.resabs.is_finite() || !delta.abserr.is_finite() {
                    bail!(UnfoldError::solver_failure("non-finite payoff residual"));
                }
                let resolved = delta.abserr <= DEFAULT_REL_TOL * delta.resabs && !saturated;
                let ulp = anchor_ulp(anchor, scale);
                let roundoff = !estimate.steep_tail
                    && (!saturated || nodes().all(|&(_, y, _)| deviation(y) / scale <= 64. * ulp))
                    && deviation(y0) < 0.5 * anchor.abs()
                    && delta.abserr <= 100. * ulp * self.hi.powi(self.map.q);
                estimate.unresolved_residual = !(resolved || roundoff);
                if self.map.q > 1 && estimate.unresolved_residual && !saturated && estimate.decay {
                    estimate.next.depth = depth + 1;
                }
                // At q = 1 even a bounded moment can look steep relative to
                // its anchor. Bisection preserves the relative error of a power.
                if self.map.q == 1
                    && estimate.steep_tail
                    && power == 1.
                    && estimate.decay
                    && (estimate.unresolved_residual
                        || estimate.unresolved
                        || rule.abserr > DEFAULT_REL_TOL * rule.resabs)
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
                && estimate.decay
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

struct Estimate<'a> {
    panel: Panel<'a>,
    rule: RuleEstimate<f64>,
    scaled_result: Option<f64>,
    zero: bool,
    decay: bool,
    steep_tail: bool,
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
        self.panel.map.weight * self.rule.abserr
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
            end.zero || end.decay
        } else {
            c > 0. && b <= 0.99 * a && c <= 0.99 * b && end.decay
        };
        let accepted = total.is_finite()
            && !end.unresolved
            && !end.unresolved_residual
            && end.rule.abserr <= DEFAULT_REL_TOL * total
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
    budget: usize,
) -> Result<f64> {
    let mut evaluations = maps
        .iter()
        .map(|m| RULE_NODES * m.panels().len())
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
    gauss_kronrod(locate, 0., 1., Pair::Gk15).unwrap();
    for map in &mut maps {
        if !map.weight.is_finite() || map.weight <= 0. {
            bail!(UnfoldError::solver_failure("invalid panel probability"));
        }
        // Both outer nodes must be strictly inside each displayed panel.
        // This also rejects adjacent floats before calling the payoff.
        while !map
            .panels()
            .all(|p| p.representable(view, edge, Grid::SINGLE))
        {
            if map.q == 1 || view.coordinate == Coordinate::LogMoneyness {
                bail!(UnfoldError::solver_failure("unrepresentable payoff nodes"));
            }
            map.q /= 2;
        }
    }
    let mut active = Vec::<Estimate>::with_capacity(evaluations / RULE_NODES);
    for panel in maps.into_iter().flat_map(Map::panels) {
        let mut estimate = panel.evaluate(view, &mut f, Grid::SINGLE, budget - evaluations)?;
        evaluations = evaluations - RULE_NODES + estimate.rule.evaluations as usize;
        if panel.lo == 0. && panel.map.span.is_infinite() {
            let [a, b, c] = active.last_chunk::<3>().unwrap();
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
        // smaller errors elsewhere. Scale the tolerance by E[|f|].
        let (mut value, mut absolute, mut error) = (0., 0., 0.);
        let mut scaled_sum = 0_f64;
        let (mut pending, mut unresolved) = (None, None);
        let mut worst = 0;
        for (i, e) in active.iter().enumerate() {
            if let Some(scaled) = e.scaled_result {
                scaled_sum += e.panel.map.weight * scaled;
            } else {
                value += e.panel.map.weight * e.rule.result;
            }
            absolute += e.panel.map.weight * e.rule.resabs;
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
        if !value.is_finite() || !absolute.is_finite() || !error.is_finite() || active.is_empty() {
            bail!(UnfoldError::solver_failure("invalid expectation totals"));
        }
        // The relative budget can round to zero for subnormal payoffs.
        let tolerance = (DEFAULT_REL_TOL * absolute).max(f64::from_bits(1));
        let worst = (error > tolerance).then_some(worst);
        let Some(i) = pending.or(worst).or(unresolved) else {
            return Ok(value);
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
            if !left.steep_tail {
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
    use crate::expiry::distribution::PowerWing;
    use crate::test_support::load_fixture;

    #[test]
    fn coincident_power_bounds_retain_a_log_interior() -> crate::Result<()> {
        let surface = crate::unfold(&load_fixture("ext_bimodal_event"))?.surface;
        let d = surface.expiry(0).unwrap().distribution();
        let wing = PowerWing {
            end: Ratio(1.),
            log_end: 1e-17,
            k: 1e17,
            weight: 1.,
        };
        let piece = wing.piece(Ratio(1.), Ratio::INFINITY).unwrap();
        let maps = || Map::split(Segment::displayed(piece), 1.).collect();
        for view in [d, d.normalized()] {
            let err = solve(&view, maps(), |_| panic!("no interior"), 1000).unwrap_err();
            assert_eq!(err.kind(), SolverFailure);
        }
        let log = d.log_returns();
        let err = solve(&log, maps(), |_| panic!("over budget"), 14).unwrap_err();
        assert_eq!(err.kind(), SolverFailure);
        let mut calls = 0;
        let kink = |y: f64| {
            calls += 1;
            (y * wing.k - 0.5).abs()
        };
        let err = solve(&log, maps(), kink, 44).unwrap_err();
        assert_eq!((err.kind(), calls), (SolverFailure, 15));
        let mean = solve(&log, maps(), |y| y * wing.k, 1000)?;
        approx::assert_abs_diff_eq!(mean, 1. / 1_f64.exp_m1(), epsilon = 1e-11);
        Ok(())
    }
}
