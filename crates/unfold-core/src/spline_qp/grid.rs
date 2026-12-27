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

//! Expiry-local grids with nested joins and ordered tail decay within each delivery.
use exn::bail;

use super::SplineConfig;
use super::quotes::ExpiryObservations;
use super::quotes::Observation;
use crate::chain::DeliverySlice;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::error::UnfoldError;
use crate::statistics::median;

pub(super) struct DeliveryGrid {
    left: f64,
    right: f64,
    power: f64,
    rate: f64,
}

#[derive(Clone)]
pub(super) struct Grid {
    pub knots: Vec<f64>,
    pub power: f64,
    pub rate: f64,
}

impl DeliveryGrid {
    pub(super) fn build<'a>(
        chain: &'a PreparedChain<'_>,
        group: DeliverySlice<'a, ExpiryObservations>,
        ticks: DeliverySlice<'a, f64>,
        cfg: &SplineConfig,
        carry: &crate::carry::CarryCurve,
    ) -> Result<impl Iterator<Item = Result<(usize, Grid, f64)>> + use<'a>> {
        assert!(std::ptr::eq(group.group(), ticks.group()));
        // Extend the body only outward with maturity. A later wide expiry
        // must not spend an earlier expiry's knot budget on empty wings.
        let mut members: Vec<Self> = Vec::with_capacity(group.len());
        let mut joins = (0., 0.);
        for (index, expiry) in group.iter() {
            let input_index = chain.expiries[index].input_index;
            joins = nested_joins(joins, expiry, input_index).at_expiries([input_index])?;
            // An expiry with no selected quotes contributes no evidence for
            // steeper decay. Carry forward the preceding slopes before the
            // backward pass so only later observations can raise them.
            let member = match members.last() {
                Some(prev) if expiry.rows.is_empty() => Self {
                    left: joins.0,
                    right: joins.1,
                    power: prev.power,
                    rate: prev.rate,
                },
                _ => Self::estimate(joins, expiry, cfg).at_expiries([input_index])?,
            };
            members.push(member);
        }
        // Beyond both joins a faster-decaying later tail would eventually
        // cross the earlier one. Raise only the earlier slopes as needed.
        for i in (1..members.len()).rev() {
            members[i - 1].power = members[i - 1].power.max(members[i].power);
            members[i - 1].rate = members[i - 1].rate.max(members[i].rate);
        }

        // Width estimation guarantees a usable midpoint in every delivery.
        // Empty maturities borrow only their own delivery's finest tick.
        let finest_tick = ticks
            .iter()
            .map(|(_, &tick)| tick)
            .fold(f64::INFINITY, f64::min);
        let max_intervals = cfg.max_intervals;
        let shared_tree = carry.shares_futures_tree(group.group());
        Ok(group.iter().zip(ticks.iter()).zip(members).map(
            move |(((index, expiry), (_, &tick)), member)| {
                let input_index = chain.expiries[index].input_index;
                let grid = member
                    .grid(input_index, expiry, max_intervals, shared_tree)
                    .at_expiries([input_index])?;
                let tick = if expiry.rows.is_empty() {
                    finest_tick
                } else {
                    tick
                };
                Ok((index, grid, tick))
            },
        ))
    }

    fn estimate(
        (left, right): (f64, f64),
        expiry: &ExpiryObservations,
        cfg: &SplineConfig,
    ) -> Result<Self> {
        // A fixed ATM volatility can make a deep put nearly worthless,
        // forcing its actual price into a density spike at the join.
        let w = expiry.width;
        let power = cfg
            .left_tail_alpha
            .unwrap_or_else(|| put_power(expiry, -left).clamp(2., 35.));
        let rate = cfg.right_tail_lambda.unwrap_or_else(|| {
            let join = right.exp();
            let reference = ((tail_elasticity(right, w) - 1.) / join).clamp(2., 35.);
            // The exponential call tail has log-strike elasticity lambda * join.
            // Match a slower observed wing without steepening the reference.
            call_elasticity(&expiry.rows, w).map_or(reference, |e| reference.min(e / join))
        });
        if !power.is_finite() || !rate.is_finite() {
            bail!(UnfoldError::invalid_input("unresolved tail slopes"));
        }
        Ok(Self {
            left,
            right,
            power,
            rate,
        })
    }

    fn grid(
        &self,
        input_index: usize,
        expiry: &ExpiryObservations,
        max_intervals: usize,
        shared_tree: bool,
    ) -> Result<Grid> {
        let quotes = &expiry.rows;
        let paired = Observation::has_spread;
        let two_sided = quotes.iter().any(paired);
        let mut active: Vec<_> = quotes
            .iter()
            .filter(|q| !two_sided || paired(q))
            .map(|q| q.x.ln())
            .collect();
        // Observations are already ordered by normalized strike.
        active.dedup();
        let knots = breakpoints(
            self.left,
            self.right,
            expiry.width,
            &active,
            max_intervals,
            expiry.coarse_body(),
        );
        let knots = if shared_tree && knots.len() <= max_intervals {
            resolve_smile(knots, expiry, max_intervals)
        } else {
            knots
        };
        if knots[0] <= 0.
            || !knots.last().unwrap().is_finite()
            || !knots.windows(2).all(|p| p[0] < p[1])
        {
            bail!(UnfoldError::invalid_input(format!(
                "unresolved spline intervals at expiry {input_index}"
            )));
        }
        Ok(Grid {
            knots,
            power: self.power,
            rate: self.rate,
        })
    }
}

// A shared futures tree couples early exercise to the smile at preceding
// maturities. Give sparse two-sided strikes a local control so a price
// update need not move the whole unquoted wing.
fn resolve_smile(knots: Vec<f64>, expiry: &ExpiryObservations, limit: usize) -> Vec<f64> {
    let strikes = expiry.smile_strikes();
    if strikes.is_empty() || strikes.len() > limit - (knots.len() - 1) {
        return knots;
    }
    // Only refine isolated strikes, leaving the join cells unchanged.
    // Adjacent quotes are already covered by the grid's strike kernel.
    let cells = strikes
        .iter()
        .map(|s| {
            let x = s.exp();
            (knots.partition_point(|&k| k <= x), x)
        })
        .collect::<Vec<_>>();
    let mut refined = Vec::with_capacity(knots.len() + cells.len());
    let mut start = 0;
    for (j, &(i, strike)) in cells.iter().enumerate() {
        if i <= 1
            || i >= knots.len() - 1
            || (j > 0 && cells[j - 1].0 + 1 >= i)
            || cells.get(j + 1).is_some_and(|next| next.0 <= i + 1)
        {
            continue;
        }
        // Keep the close pair centred as a quote crosses a knot. Reserve
        // a quarter of the smaller neighbouring span to avoid sliver cells.
        let nearest = if strike < knots[i - 1].midpoint(knots[i]) {
            i - 1
        } else {
            i
        };
        let mid = strike.midpoint(knots[nearest]);
        let gap = (mid - knots[nearest - 1]).min(knots[nearest + 1] - mid) / 4.;
        let span = (strike - knots[nearest]).abs().max(gap);
        refined.extend_from_slice(&knots[start..nearest]);
        refined.extend([mid - span / 2., mid + span / 2.]);
        start = nearest + 1;
    }
    refined.extend_from_slice(&knots[start..]);
    refined
}

fn nested_joins(
    (earlier_left, earlier_right): (f64, f64),
    expiry: &ExpiryObservations,
    input_index: usize,
) -> Result<(f64, f64)> {
    let w = expiry.width;
    let mut left = -(2.5 * w).max(1.5 * w * w).clamp(0.45, 4.6);
    let mut right = (2.2 * w).clamp(0.45, 2.);
    for q in &expiry.rows {
        let k = q.x.ln();
        if !k.is_finite() {
            bail!(UnfoldError::invalid_input(format!(
                "invalid log strike at expiry {input_index}"
            )));
        }
        left = left.min(k - 0.12);
        right = right.max(k + 0.14);
    }
    Ok((left.min(earlier_left), right.max(earlier_right)))
}

const OUTER_STRIKES: usize = 8;

fn put_power(expiry: &ExpiryObservations, distance: f64) -> f64 {
    // Observations arrive in strike order. Distinct strikes can still
    // round to the same log strike, so count only one price per abscissa.
    let mut puts = Vec::with_capacity(OUTER_STRIKES);
    for q in &expiry.rows {
        let Some(p) = q.otm_put else { continue };
        let k = q.x.ln();
        if p.value() > 0. && puts.last().is_none_or(|&(prev, _, _)| prev != k) {
            puts.push((k, q.x, p.value()));
        }
        if puts.len() == OUTER_STRIKES {
            break;
        }
    }
    let prices = puts
        .iter()
        .map(|&(k, _, p)| (k, p.ln()))
        .collect::<Vec<_>>();
    let power = median_log_slope(&prices).unwrap_or_else(|| {
        // Too few puts for a robust slope. Broaden the flat reference only
        // when at least two distinct strikes support the wider smile.
        let mut widths = puts
            .iter()
            .map(|&(_, x, p)| crate::black::implied_s_from_time_value(x, p / expiry.premium_scale))
            .filter(|w| w.is_finite() && *w > expiry.width)
            .collect::<Vec<_>>();
        widths.sort_unstable_by(|a, b| b.total_cmp(a));
        tail_elasticity(distance, widths.get(1).copied().unwrap_or(expiry.width))
    });
    // Measure the edge where the data end. Require a full secant
    // outside the central width before extrapolating the wing.
    if prices.len() >= 7 && prices[1].0 < -expiry.width {
        return power.min(outer_log_slope(&prices[..7]));
    }
    // The body can be much steeper than the edge. With three outer puts,
    // at least one pair survives a single bad quote. The steepest secant
    // bounds every such pair (longer secants average adjacent slopes).
    if prices.len() >= 3 && prices[2].0 < -expiry.width {
        let steepest = prices[..3]
            .windows(2)
            .map(|p| (p[1].1 - p[0].1) / (p[1].0 - p[0].0))
            .fold(f64::NEG_INFINITY, f64::max);
        return power.min(steepest);
    }
    power
}

// Fit a quadratic in log price vs log strike to each triple, evaluating
// its derivative at the outermost strike. Seven is the smallest sample
// where a bad quote affects fewer than half the triples (15 of 35).
fn outer_log_slope(prices: &[(f64, f64)]) -> f64 {
    let edge = prices[0].0;
    let mut slopes = Vec::with_capacity(35);
    for (i, &(x, y)) in prices.iter().enumerate() {
        for (j, &(u, v)) in prices.iter().enumerate().skip(i + 1) {
            let outer = (v - y) / (u - x);
            for &(a, b) in &prices[j + 1..] {
                // A quadratic's secants are derivatives at their midpoints.
                let inner = (b - v) / (a - u);
                slopes.push(outer + (inner - outer) * ((edge - x) + (edge - u)) / (a - x));
            }
        }
    }
    median(&mut slopes)
}

fn call_elasticity(quotes: &[Observation], width: f64) -> Option<f64> {
    // Scan inward for up to OUTER_STRIKES distinct calls strictly beyond
    // one width. median_log_slope requires at least five distinct strikes.
    let calls = quotes
        .iter()
        .rev()
        .filter_map(|q| Some((q.x.ln(), q.otm_call?.value().ln())))
        .filter(|(_, y)| y.is_finite());
    let mut prices = Vec::with_capacity(OUTER_STRIKES);
    for (x, y) in calls {
        if x <= width {
            break;
        }
        if prices.last().is_none_or(|&(prev, _)| prev != x) {
            prices.push((x, y));
        }
        if prices.len() == OUTER_STRIKES {
            break;
        }
    }
    // Under put-call symmetry a put power of two corresponds to a call
    // elasticity of one. Require a faster fall so K^(-e) is integrable
    // over strike, and discard flatter signals instead of flooring them.
    median_log_slope(&prices)
        .filter(|&slope| slope < -1.)
        .map(|slope| -slope)
}

// With five or more distinct strikes, a single bad price affects
// fewer than half the pairwise slopes in the Theil-Sen estimate.
fn median_log_slope(prices: &[(f64, f64)]) -> Option<f64> {
    if prices.len() < 5 {
        return None;
    }
    let mut slopes = vec![];
    for (i, &(x, y)) in prices.iter().enumerate() {
        for &(u, v) in &prices[i + 1..] {
            slopes.push((v - y) / (u - x));
        }
    }
    Some(median(&mut slopes))
}

// As in the production grid, match relative endpoint slopes. Use exact Black
// slopes for a flat lognormal reference. By put-call symmetry the right call's
// absolute elasticity at +k is the left put's elasticity at -k minus one.
pub(super) fn tail_elasticity(k: f64, width: f64) -> f64 {
    let z = k / width - width / 2.;
    // Mills ratio N(-z)/n(z) cancels the common tiny normal density. At
    // z > 26 the leading asymptote is enough even for far OTM short expiries.
    if z > 26. {
        return 1. + z / width;
    }
    let mills = |u: f64| (u * u / 2.).exp() * libm::erfc(u * std::f64::consts::FRAC_1_SQRT_2);
    let m = mills(z);
    m / (m - mills(z + width))
}

fn breakpoints(
    left: f64,
    right: f64,
    width: f64,
    strikes: &[f64],
    max_intervals: usize,
    coarse: bool,
) -> Vec<f64> {
    // Invert a mixture of three cumulative counts. A continuous kernel
    // around each distinct strike (one quarter width) keeps adjacent quotes
    // from generating coincident knots. The central component still resolves
    // a short expiry when its group spans many multiples of its own width.
    // Beyond two cells per distinct strike additional free controls
    // mostly resolve roundoff in the roughness penalty on sparse books.
    // Keep a base mesh for the unquoted body and the two analytic joins.
    // With a disconnected wing the strike kernel spends knots on
    // isolated quotes. A two-width central kernel resolves the shoulders
    // while keeping the same share for coverage of the delivery.
    let intervals = if coarse {
        max_intervals
    } else {
        (16 + 2 * strikes.len()).min(max_intervals)
    };
    let smooth = |z: f64| z / (1. + z * z).sqrt();

    let count = |k: f64| {
        let wing = (k - left) / (right - left);
        if coarse {
            return 10. * wing + 19. * smooth(k / (2. * width));
        }
        let center = smooth(k / width);
        let quoted = strikes
            .iter()
            .map(|s| smooth(4. * (k - s) / width))
            .sum::<f64>();
        // Eight units of central mass also define a grid when no quote survives.
        let detail = (quoted + 8. * center) / (strikes.len() + 8) as f64;
        // Allocate a fifth to coverage, a third near the forward and
        // the rest according to local strike concentration.
        10. * wing + 8. * center + 11. * detail
    };
    let start = count(left);
    let step = (count(right) - start) / intervals as f64;
    let mut knots = vec![left.exp()];
    for i in 1..intervals {
        let target = start + i as f64 * step;
        let (mut lo, mut hi) = (left, right);
        for _ in 0..32 {
            let mid = (lo + hi) / 2.;
            if count(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        knots.push(((lo + hi) / 2.).exp());
    }
    knots.push(right.exp());
    knots
}

// Require at least one sample per width across the six-width body.
// A gap as wide as that whole body disconnects a wing, and a central
// interval of half a width or more undersamples one-width features.
pub(super) fn coarse_body(w: f64, strikes: &[f64]) -> bool {
    strikes.windows(2).any(|p| p[1] - p[0] > 6. * w)
        && strikes.iter().filter(|&&k| k.abs() < 3. * w).count() >= 6
        && strikes.iter().filter(|&&k| k.abs() <= w).count() <= 4
        && strikes
            .windows(2)
            .any(|p| p[0] <= 0. && p[1] >= 0. && p[1] - p[0] >= 0.5 * w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContractSpec;
    use crate::ExerciseStyle::European;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::Quote;
    use crate::black::normalized_call_from_w;
    use crate::unfold;

    #[test]
    fn one_bad_put_does_not_steer_a_curved_wing() -> Result<()> {
        // The log-price slope is 5 + 2 log(K/F). A single stale price
        // anywhere on the wing must leave its outer slope intact.
        let tick = 0.001;
        for stale in [None, Some(30), Some(35), Some(45)] {
            let quotes = (30..=150)
                .step_by(5)
                .map(|k| {
                    let x = f64::from(k) / 100.;
                    if k < 100 {
                        let put = 10. * x.powf(5. + x.ln());
                        let mid = if stale == Some(k) { put * 1.5 } else { put };
                        Quote::put(100. * x, mid - tick, mid + tick)
                    } else {
                        let call = 10. * (-5. * (x - 1.)).exp();
                        Quote::call(100. * x, call - tick, call + tick)
                    }
                })
                .collect();
            let mut expiry = ExpiryQuotes::new(0.25, quotes);
            expiry.public_forward = Some(100.);
            let chain = OptionChain::new(
                ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
                tick,
                vec![expiry],
            );
            let fit = unfold(&chain)?;
            assert!(fit.audit.unwrap().passed);
            // Compare prices beyond the join so the fitted level cancels.
            let e = fit.surface.expiry(0).unwrap();
            let ratio = e.european_price(crate::OptionKind::Put, 15.)?
                / e.european_price(crate::OptionKind::Put, 20.)?;
            let expected = 0.75_f64.powf(5. + 2. * 0.3_f64.ln());
            assert!((ratio - expected).abs() < 1e-8, "{stale:?}: {ratio}");
        }
        Ok(())
    }

    #[test]
    fn separated_wing_needs_resolution_in_the_body() {
        let active = [-0.4, -0.06, -0.04, -0.02, -0.01, 0.01, 0.02, 0.04, 0.06];
        let w = 0.03;
        assert!(coarse_body(w, &active));
        assert!(!coarse_body(w, &active[1..]));
        let knots = breakpoints(-0.6, 0.45, w, &active, 48, true);
        assert_eq!(knots.len(), 49);
        assert!(knots.windows(2).all(|p| p[0] < p[1]));
        assert!(
            knots
                .windows(2)
                .filter(|p| p[0].ln().abs() < 2. * w)
                .all(|p| (p[1] / p[0]).ln() < 0.5 * w)
        );
        // Coarse refinement respects caller-configured max_intervals rather than
        // hardcoding the default budget.
        assert_eq!(breakpoints(-0.6, 0.45, w, &active, 64, true).len(), 65);
        assert_eq!(breakpoints(-0.6, 0.45, w, &active, 24, true).len(), 25);
    }

    fn make_expiry(vol: f64, maturity: f64, half: f64, strikes: &[f64]) -> ExpiryQuotes {
        let f = 100.0;
        let var = vol * vol * maturity;
        let mut quotes = Vec::with_capacity(2 * strikes.len());
        for &k in strikes {
            let x = k / f;
            let call = f * normalized_call_from_w(x, var);
            let put = call - (f - k);
            if call > half + 0.01 {
                quotes.push(Quote::call(k, call - half, call + half));
            }
            if put > half + 0.01 {
                quotes.push(Quote::put(k, put - half, put + half));
            }
        }
        ExpiryQuotes::new(maturity, quotes)
    }

    #[test]
    fn sparse_later_expiry_inherits_joins_and_can_steepen_earlier_tails() -> Result<()> {
        // Only the first expiry quotes both wings. The later one estimates
        // decay at the inherited joins, farther out than the observed slopes.
        let strikes = [
            55., 60., 65., 70., 75., 80., 85., 90., 95., 100., 105., 110., 115., 120., 125., 130.,
            135., 140., 145., 150., 155., 160.,
        ];
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(European),
            0.001,
            vec![make_expiry(0.2, 1., 0.001, &strikes)],
        );
        let standalone = unfold(&chain)?;
        let (power, rate) = standalone.surface.curve(0).tails();
        chain
            .expiries
            .push(make_expiry(0.2, 1.1, 0.001, &[95., 100., 105.]));
        let fit = unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
        let near = fit.surface.curve(0);
        let far = fit.surface.curve(1);
        assert_eq!(near.breaks().first(), far.breaks().first());
        assert_eq!(near.breaks().last(), far.breaks().last());
        assert!(
            far.tails().0 > power && far.tails().1 > rate,
            "{:?} vs {:?}",
            far.tails(),
            (power, rate)
        );
        assert_eq!(near.tails(), far.tails());
        Ok(())
    }

    #[test]
    fn later_expiry_without_selected_quotes_cannot_steepen_observed_tails() -> Result<()> {
        let strikes = (50..=160).step_by(5).map(f64::from).collect::<Vec<_>>();
        let mut near = make_expiry(0.3, 1., 0.001, &strikes);
        near.delivery = Some("A".into());
        near.public_forward = Some(100.);
        let mut chain = OptionChain::new(
            ContractSpec::linear_futures(European, crate::PremiumStyle::FuturesStyle),
            0.001,
            vec![near],
        );
        let standalone = unfold(&chain)?;
        let mut empty = ExpiryQuotes::new(
            1.01,
            vec![Quote::ask_only(crate::OptionKind::Put, 180., 80.1)],
        );
        empty.delivery = Some("A".into());
        empty.public_forward = Some(100.);
        chain.expiries.push(empty);
        let joint = unfold(&chain)?;
        assert!(joint.audit.as_ref().unwrap().passed);
        let (power, rate) = standalone.surface.curve(0).tails();
        let (new_power, new_rate) = joint.surface.curve(0).tails();
        assert!((power - new_power).abs() < f64::EPSILON.sqrt());
        assert!((rate - new_rate).abs() < f64::EPSILON.sqrt());
        Ok(())
    }

    #[test]
    fn high_vol_leaps_extends_left_join_past_mode_while_keeping_bounded_modes() -> Result<()> {
        // Shared delivery with a razor-sharp 3.6-day expiry and a 2Y high-vol LEAPS
        // (w = 1.05 * sqrt(2) ~ 1.485, lognormal mode at -1.5 * w^2 ~ -3.31).
        let short_strikes = [94., 96., 98., 100., 102., 104., 106.];
        let leaps_strikes = [
            5., 10., 15., 20., 30., 40., 50., 60., 75., 90., 100., 115., 130., 150., 180., 220.,
        ];
        let chain = OptionChain::new(
            ContractSpec::linear_spot(European),
            0.01,
            vec![
                make_expiry(0.30, 0.01, 0.02, &short_strikes),
                make_expiry(1.05, 2.0, 0.10, &leaps_strikes),
            ],
        );
        let fit = unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);

        // Adding a wide, shallow long expiry must leave the short expiry's
        // joins and decay intact, including the variance contributed by both wings.
        let short_only = unfold(&OptionChain::new(
            chain.spec,
            chain.tick,
            vec![chain.expiries[0].clone()],
        ))?;
        assert!(short_only.audit.as_ref().unwrap().passed);
        let near = fit.surface.curve(0);
        let far = fit.surface.curve(1);
        let standalone = short_only.surface.curve(0);
        assert_eq!(near.breaks().first(), standalone.breaks().first());
        assert_eq!(near.breaks().last(), standalone.breaks().last());
        assert_eq!(near.tails(), standalone.tails());
        assert!(near.tails().0 > far.tails().0 && near.tails().1 > far.tails().1);
        let variance = fit
            .surface
            .expiry(0)
            .unwrap()
            .model_free_variance()?
            .variance;
        let baseline = short_only
            .surface
            .expiry(0)
            .unwrap()
            .model_free_variance()?
            .variance;
        assert!(
            (variance - baseline).abs() < 0.01 * baseline,
            "{variance} vs {baseline}"
        );

        // Default tail exponent stays >= 2 so density remains bounded at 0+ and
        // every expiry in the shared delivery keeps a well-defined mode.
        let (power, _) = fit.surface.curve(1).tails();
        assert!(power >= 2.0, "default left power dropped below 2: {power}");
        for j in 0..2 {
            let mode = fit.surface.expiry(j).unwrap().distribution().mode()?;
            assert!(
                mode.is_some(),
                "expiry {j} lost its distribution mode under shared high-vol delivery"
            );
        }

        // Left join extends past the high-vol lognormal mode exp(-1.5 * w^2) so
        // the spline resolves the left mode instead of truncating it into the tail.
        let w_leaps = 1.05 * 2.0_f64.sqrt();
        let left_join = fit.surface.curve(1).breaks()[0];
        assert!(
            left_join < (-1.5 * w_leaps * w_leaps).exp(),
            "left join {left_join} did not clear lognormal mode {}",
            (-1.5 * w_leaps * w_leaps).exp()
        );
        let mut unsmoothed = crate::FitConfig::default();
        unsmoothed.spline.density_smooth = 0.0;
        let clean_fit = crate::unfold_with(&chain, &unsmoothed)?;
        assert!(
            clean_fit.audit.as_ref().unwrap().passed,
            "{:?}",
            clean_fit.audit
        );
        assert_eq!(
            clean_fit.diagnostics.quote_fit.inside_spread_pct, 100.0,
            "{:?}",
            clean_fit.diagnostics.quote_fit
        );
        Ok(())
    }
}
