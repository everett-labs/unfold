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

//! Quote selection, smile core, and adaptive observation-uncertainty tests.

use approx::assert_abs_diff_eq;

use super::*;
use crate::ContractSpec;
use crate::ExerciseStyle::American;
use crate::ExerciseStyle::European;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::OptionKind::Call;
use crate::OptionKind::Put;
use crate::PremiumStyle::FuturesStyle;
use crate::PremiumStyle::Upfront;
use crate::Quote;
use crate::unfold;

fn prepare_european_obs(
    chain: &OptionChain,
) -> Result<(crate::carry::CarryCurve, Vec<ExpiryObservations>)> {
    let prepared = chain.prepare()?;
    let carry = crate::carry::estimate_carry(&prepared, &Default::default())?;
    let obs = observations(
        &prepared,
        &carry,
        QuoteSelection::All,
        &[ResolvedQuoteSelection::All],
        &SplineConfig::default(),
    )?;
    Ok((carry, obs))
}

fn build_european_chain(
    maturity: f64,
    w: f64,
    z_grid: &[f64],
    half_spread: f64,
    shifts: impl Fn(usize) -> (f64, f64),
) -> OptionChain {
    let spot = 100.0;
    let tick = 0.01;
    let mut quotes = Vec::with_capacity(2 * z_grid.len());
    for (idx, &z) in z_grid.iter().enumerate() {
        let k = spot * (z * w).exp();
        let c = spot * crate::black::normalized_call_from_w(k / spot, w * w);
        let p = c - (spot - k);
        let (dc, dp) = shifts(idx);
        let (c_mid, p_mid) = (c + dc, p + dp);
        quotes.push(Quote::call(k, c_mid - half_spread, c_mid + half_spread));
        quotes.push(Quote::put(k, p_mid - half_spread, p_mid + half_spread));
    }
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        tick,
        vec![ExpiryQuotes::new(maturity, quotes)],
    );
    chain.spot_ref = Some(spot);
    chain
}

fn count_interior_peaks(values: &[f64]) -> usize {
    let peak_max = values.iter().copied().fold(0.0_f64, f64::max);
    let threshold = 0.01 * peak_max;
    values
        .windows(3)
        .filter(|w| w[1] > w[0] && w[1] > w[2] && w[1] >= threshold)
        .count()
}

#[test]
fn zero_limit_selects_no_neighbors() {
    let mut strikes = [1., 2.];
    assert_eq!(sort_nearest(&mut strikes, 0, 1., |&k| k, |&k| k), 0);
}

#[test]
fn nearest_four_keeps_both_wings_at_the_cutoff_across_price_units() {
    let grid = [84., 88., 92., 96., 104., 108., 112., 116.];
    for scale in [1., 10., 0.01, 0.7, 1. + 1e-15] {
        let strikes = grid.map(|k| k * scale);
        let mut nearby = nearest_four(&strikes, 3, |&k| k);
        nearby.sort_unstable_by(|a, b| a.total_cmp(b));
        assert_eq!(
            nearby,
            [0, 1, 2, 4, 5].map(|i| &strikes[i]),
            "scale={scale}"
        );
    }
}

#[test]
fn conflict_limits_neighbor_influence_even_with_a_subnormal_tick() {
    let errors = [(1., 1.), (20., f64::from_bits(1))];
    let weights = local_weights(&[(90., 0..1), (100., 1..2)], &errors, |i| [1., 10.][i]);
    assert!((weights[0] - 15.25 / 16.25).abs() < 1e-15);
}

#[test]
fn direct_selection_keeps_executable_pairs_outside_the_listed_otm_range() -> Result<()> {
    use ResolvedQuoteSelection::All;
    use ResolvedQuoteSelection::OtmOnly;

    let quotes = vec![
        Quote::call(80., 20., 21.),
        Quote::ask_only(Put, 80., 1.),
        Quote::call(90., 11., 12.),
        Quote::put(90., 1., 2.),
        Quote::bid_only(Call, 95., 8.),
        Quote::bid_only(Put, 95., 3.),
        Quote::call(110., 1., 2.),
        Quote::bid_only(Put, 115., 15.),
        Quote::ask_only(Call, 115., 1.),
        Quote::put(120., 20., 21.),
        Quote::ask_only(Put, 130., 31.),
        Quote::ask_only(Call, 130., 1.),
    ];
    let mut expiry = ExpiryQuotes::new(0.25, quotes);
    expiry.public_forward = Some(100.);
    for style in [Upfront, FuturesStyle] {
        let spec = ContractSpec::linear_futures(American, style);
        let input = OptionChain::new(spec, 0.01, vec![expiry.clone()]);
        let chain = input.prepare()?;
        let carry = crate::carry::estimate_carry(&chain, &Default::default())?;
        let upfront = style == Upfront;
        assert_eq!(
            selected_rows(&chain, &carry, QuoteSelection::OtmOnly),
            [
                upfront, true, // 80
                true, true, // 90
                false, true, // 95
                true, // 110
                upfront, true,  // 115
                false, // 120
                false, true, // 130
            ],
            "{style:?}"
        );
        for selection in [QuoteSelection::ContractDefault, QuoteSelection::All] {
            assert_eq!(selected_rows(&chain, &carry, selection), [true; 12]);
        }
        assert_eq!(
            listed_ranges(&carry, &chain, &[OtmOnly]),
            [Some((90., 110.))]
        );
        assert_eq!(listed_ranges(&carry, &chain, &[All]), [Some((80., 120.))]);
    }
    Ok(())
}

#[test]
fn smile_core_stops_at_wide_gaps_and_deserts_without_chopping_half_strikes() -> Result<()> {
    let mut quotes = Vec::new();
    let w = 0.08;
    // Contiguous core around F = 100 from 90 to 112 in steps of 2 (w = 0.08, 1.5*w = 0.12).
    for k in (90..=112).step_by(2).map(f64::from) {
        let c = 100.0 * crate::black::normalized_call_from_w(k / 100.0, w * w);
        let p = c - (100.0 - k);
        quotes.push(Quote::call(k, (c - 0.05).max(0.05), c + 0.05));
        quotes.push(Quote::put(k, (p - 0.05).max(0.05), p + 0.05));
    }
    // Negative boundary: two unbid intermediate half-strikes (112.5, 113.5) inside a
    // normal stride before liquid wing strikes (114, 116) must NOT truncate the core.
    quotes.push(Quote::ask_only(Call, 112.5, 0.40));
    quotes.push(Quote::ask_only(Call, 113.5, 0.35));
    quotes.push(Quote::call(114.0, 0.20, 0.30));
    quotes.push(Quote::call(116.0, 0.15, 0.25));
    // Positive boundary: multi-step ask-only desert (120, 124) beyond 116 stops
    // before an isolated far-wing quote at 128.
    quotes.push(Quote::ask_only(Call, 120.0, 0.15));
    quotes.push(Quote::ask_only(Call, 124.0, 0.10));
    quotes.push(Quote::call(128.0, 0.05, 0.10));
    // Positive boundary on left wing: wide unquoted gap before an isolated put at 50.
    quotes.push(Quote::put(50.0, 0.05, 0.10));

    let mut expiry = ExpiryQuotes::new(0.25, quotes);
    expiry.public_forward = Some(100.0);
    let input = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![expiry],
    );
    let chain = input.prepare()?;
    let carry = crate::carry::estimate_carry(&chain, &Default::default())?;
    let obs = observations(
        &chain,
        &carry,
        QuoteSelection::OtmOnly,
        &[ResolvedQuoteSelection::OtmOnly],
        &SplineConfig::default(),
    )?;
    let strikes = obs[0].smile_strikes();
    let (lo, hi) = obs[0].smile_core(&strikes);
    let f = carry.f[0];
    assert!(
        lo <= (90.0_f64 / f).ln() + 1e-6 && lo > (50.0_f64 / f).ln() + 0.1,
        "lo={lo}, f={f}"
    );
    // Right core bridges across half-strikes 112.5/113.5 to include 114 & 116,
    // then stops before the isolated 128 across the multi-step ask-only desert.
    assert!(
        hi >= (116.0_f64 / f).ln() - 1e-6 && hi < (128.0_f64 / f).ln() - 0.05,
        "hi={hi}, f={f}"
    );
    Ok(())
}

#[test]
fn tail_informative_filters_placeholder_asks_while_keeping_normal_wings() -> Result<()> {
    let quotes = vec![
        // Placeholder ask (1-tick bid, 30-tick ask -> width 0.29 > 16 * 0.01): excluded.
        Quote::put(70.0, 0.01, 0.30),
        // Wide but informative deep-OTM put (width 1.60 <= 16 * 0.20): retained.
        Quote::put(80.0, 0.20, 1.80),
        Quote::call(100.0, 3.95, 4.05),
        Quote::put(100.0, 3.95, 4.05),
        // Placeholder call ask on right wing: excluded.
        Quote::call(130.0, 0.01, 0.30),
        // Informative right-wing call: retained.
        Quote::call(120.0, 0.20, 1.80),
    ];
    let mut expiry = ExpiryQuotes::new(0.25, quotes);
    expiry.public_forward = Some(100.0);
    let input = OptionChain::new(
        ContractSpec::linear_futures(American, Upfront),
        0.01,
        vec![expiry],
    );
    let chain = input.prepare()?;
    let carry = crate::carry::estimate_carry(&chain, &Default::default())?;
    let obs = observations(
        &chain,
        &carry,
        QuoteSelection::OtmOnly,
        &[ResolvedQuoteSelection::OtmOnly],
        &SplineConfig::default(),
    )?;
    let by_strike = |k: f64| {
        obs[0]
            .rows
            .iter()
            .find(|o| (o.x * carry.f[0] - k).abs() < 1e-6)
            .unwrap()
    };
    assert!(by_strike(70.0).otm_put.is_none());
    assert!(by_strike(80.0).otm_put.is_some());
    assert!(by_strike(130.0).otm_call.is_none());
    assert!(by_strike(120.0).otm_call.is_some());
    Ok(())
}

#[test]
fn observation_uncertainty_is_invariant_to_price_scale() -> Result<()> {
    // Include both wide spreads and corroborated parity gaps so both channels are active.
    let z_grid: Vec<f64> = (-11..=11).map(|i| i as f64 * 0.1).collect();
    let shift = |idx: usize| match idx {
        8 | 10 => (0.20, 0.0),
        12 | 14 => (-0.20, 0.0),
        _ => (0.0, 0.0),
    };
    let base_chain = build_european_chain(0.25, 0.20, &z_grid, 0.15, shift);
    let (_, base_obs) = prepare_european_obs(&base_chain)?;
    let base_mult = base_obs[0].noise_multiplier;
    assert!(
        base_mult > 1.05 && base_mult < 4.95,
        "expected interior active multiplier, got {base_mult}"
    );
    let base_fit = unfold(&base_chain)?;
    assert!(base_fit.audit.expect("audit").passed);
    let base_expiry = base_fit.surface.expiry(0).unwrap();
    let base_f = base_expiry.forward();

    for factor in [1e-4, 1e4] {
        let mut scaled = base_chain.clone();
        scaled.tick *= factor;
        scaled.spot_ref = scaled.spot_ref.map(|s| s * factor);
        for q in &mut scaled.expiries[0].quotes {
            q.strike *= factor;
            q.bid = q.bid.map(|b| b * factor);
            q.ask = q.ask.map(|a| a * factor);
        }
        let (_, obs) = prepare_european_obs(&scaled)?;
        assert_abs_diff_eq!(obs[0].noise_multiplier, base_mult, epsilon = 1e-10);
        for (a, b) in base_obs[0].rows.iter().zip(&obs[0].rows) {
            assert_abs_diff_eq!(b.noise / factor, a.noise, epsilon = 1e-10);
        }
        let fit = unfold(&scaled)?;
        assert!(fit.audit.expect("audit").passed);
        let expiry = fit.surface.expiry(0).unwrap();
        let f = expiry.forward();
        for i in -10..=10 {
            let x = (i as f64 * 0.02).exp();
            let c_base = base_expiry.pricer().normalized().european_price(Call, x)?;
            let c_scaled = expiry.pricer().normalized().european_price(Call, x)?;
            assert_abs_diff_eq!(c_scaled, c_base, epsilon = 1e-6);
            let d_base = base_expiry.distribution().density(x * base_f) * base_f;
            let d_scaled = expiry.distribution().density(x * f) * f;
            assert_abs_diff_eq!(d_scaled, d_base, epsilon = 1e-5);
        }
    }
    Ok(())
}

#[test]
fn wide_sparse_book_increases_smoothing_while_tight_dense_book_stays_neutral() -> Result<()> {
    // Negative case: dense, tight, synchronous book stays untouched at 1.0.
    let dense_z: Vec<f64> = (-15..=15).map(|i| i as f64 * 0.1).collect();
    let tight_chain = build_european_chain(0.25, 0.20, &dense_z, 0.005, |_| (0.0, 0.0));
    let (_, tight_obs) = prepare_european_obs(&tight_chain)?;
    assert_abs_diff_eq!(tight_obs[0].noise_multiplier, 1.0, epsilon = 1e-12);

    // Positive case: sparse, wide-spread book with noisy midpoint bumps activates smoothing.
    let sparse_z: Vec<f64> = (-5..=5).map(|i| i as f64 * 0.25).collect();
    let bump = |idx: usize| {
        let d = if idx % 2 == 0 { 0.08 } else { -0.08 };
        (d, d)
    };
    let wide_chain = build_european_chain(0.25, 0.20, &sparse_z, 0.25, bump);
    let (_, wide_obs) = prepare_european_obs(&wide_chain)?;
    let mult = wide_obs[0].noise_multiplier;
    assert!(
        mult > 1.0 && mult <= 5.0,
        "expected wide sparse multiplier in (1, 5], got {mult}"
    );
    let fit = unfold(&wide_chain)?;
    assert!(fit.audit.expect("audit").passed);
    let expiry = fit.surface.expiry(0).unwrap();
    let grid: Vec<f64> = (0..=200)
        .map(|i| {
            let k = 70.0 + 60.0 * (i as f64 / 200.0);
            expiry.distribution().density(k)
        })
        .collect();
    assert_eq!(count_interior_peaks(&grid), 1);
    Ok(())
}

#[test]
fn corroborated_parity_conflict_scales_smoothing_and_only_conflicting_pair_noise() -> Result<()> {
    // Sparse, 1-tick tight European chain so spread alone has zero excess uncertainty.
    let w = 0.10;
    let z_grid: Vec<f64> = (-6..=6).map(|i| i as f64 * 0.2).collect();
    let clean_chain = build_european_chain(0.10, w, &z_grid, 0.005, |_| (0.0, 0.0));
    let (_, clean_obs) = prepare_european_obs(&clean_chain)?;
    assert_abs_diff_eq!(clean_obs[0].noise_multiplier, 1.0, epsilon = 1e-12);

    let expected_base_noise = |carry: &crate::carry::CarryCurve,
                               obs: &ExpiryObservations,
                               o: &Observation,
                               half_spread: f64| {
        let vega = carry.premium_scale(0)
            * crate::black::normalized_vega_sigma(o.x, obs.width.powi(2), carry.times[0]);
        o.tick
            .hypot(half_spread)
            .hypot((SplineConfig::default().noise_floor_vp / 100.0) * vega)
    };

    // Negative case: isolated single-strike parity dislocation must NOT trigger trust.
    let single_chain = build_european_chain(0.10, w, &z_grid, 0.005, |idx| {
        if idx == 6 { (0.30, -0.30) } else { (0.0, 0.0) }
    });
    let (single_carry, single_obs) = prepare_european_obs(&single_chain)?;
    assert_abs_diff_eq!(single_obs[0].noise_multiplier, 1.0, epsilon = 1e-12);
    for row in &single_obs[0].rows {
        let base = expected_base_noise(&single_carry, &single_obs[0], row, 0.005);
        assert_abs_diff_eq!(row.noise, base, epsilon = 1e-12);
    }

    // Positive case: corroborated multi-strike parity conflict around ATM while leaving
    // the adjacent ATM strike (idx == 6, z == 0.0) synchronous and clean.
    // The conflicting shifts create a sharp shoulder kink that induces a spurious
    // secondary density peak without adaptive observation uncertainty.
    let conflict_shifts = |idx: usize| match idx {
        1 => (-0.18, -0.04),
        2 => (0.22, 0.06),
        3 => (0.24, 0.10),
        4 => (0.22, 0.06),
        5 => (-0.18, -0.02),
        7 => (0.16, 0.0),
        _ => (0.0, 0.0),
    };
    let conflict_chain = build_european_chain(0.10, w, &z_grid, 0.005, conflict_shifts);
    let (conflict_carry, conflict_obs) = prepare_european_obs(&conflict_chain)?;
    // Channel A: slice-level multiplier activates.
    let mult = conflict_obs[0].noise_multiplier;
    assert!(
        mult > 1.0 && mult <= 5.0,
        "expected corroborated conflict multiplier in (1, 5], got {mult}"
    );
    // Channel B: conflicting strike's noise rises while adjacent clean strike's noise is untouched.
    let rows_at = |k: f64| -> Vec<&Observation> {
        conflict_obs[0]
            .rows
            .iter()
            .filter(|o| (o.x * conflict_carry.f[0] - k).abs() < 1e-6)
            .collect()
    };
    let k_clean = 100.0;
    let k_conflict = 100.0 * (z_grid[5] * w).exp();
    let conflict_rows = rows_at(k_conflict);
    assert_eq!(conflict_rows.len(), 2);
    for row in conflict_rows {
        let base = expected_base_noise(&conflict_carry, &conflict_obs[0], row, 0.005);
        assert!(
            row.noise > base * 2.0,
            "expected conflicting pair noise to increase substantially: base={base}, actual={}",
            row.noise
        );
    }
    let clean_rows = rows_at(k_clean);
    assert_eq!(clean_rows.len(), 2);
    for row in clean_rows {
        let base = expected_base_noise(&conflict_carry, &conflict_obs[0], row, 0.005);
        assert_abs_diff_eq!(row.noise, base, epsilon = 1e-12);
    }

    // End-to-end European fit passes audit and produces a single-peak density.
    let fit = unfold(&conflict_chain)?;
    assert!(fit.audit.expect("audit").passed);
    let expiry = fit.surface.expiry(0).unwrap();
    let densities: Vec<f64> = (0..=400)
        .map(|i| {
            let k = 80.0 + 40.0 * (i as f64 / 400.0);
            expiry.distribution().density(k)
        })
        .collect();
    assert_eq!(
        count_interior_peaks(&densities),
        1,
        "expected corroborated parity smoothing to suppress spurious secondary peaks"
    );
    Ok(())
}

#[test]
fn dense_two_sided_coverage_fades_noise_multiplier_smoothly_to_one() -> Result<()> {
    let mut multipliers = Vec::new();
    for half_count in 8..=15 {
        let z_grid: Vec<f64> = (-half_count..=half_count).map(|i| i as f64 * 0.1).collect();
        let chain = build_european_chain(0.25, 0.20, &z_grid, 0.15, |_| (0.0, 0.0));
        let (_, obs) = prepare_european_obs(&chain)?;
        multipliers.push(obs[0].noise_multiplier);
    }
    let first = *multipliers.first().unwrap();
    let last = *multipliers.last().unwrap();
    assert!(
        first > 4.0,
        "expected sparse end > 4.0, got {multipliers:?}"
    );
    assert_abs_diff_eq!(last, 1.0, epsilon = 1e-12);
    assert!(
        multipliers.iter().any(|&m| m > 1.2 && m < 4.8),
        "expected smooth intermediate fade values, got {multipliers:?}"
    );
    for pair in multipliers.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1e-12,
            "multiplier must not increase with denser coverage: {multipliers:?}"
        );
        assert!(
            pair[0] - pair[1] < 2.2,
            "multiplier dropped too steeply between adjacent densities: {multipliers:?}"
        );
    }
    Ok(())
}

#[test]
fn daily_conflict_conserves_probe_variance_and_upfront_attenuates_itm_parity() -> Result<()> {
    let w = 0.15;
    let z_grid: Vec<f64> = (-5..=5).map(|i| i as f64 * 0.2).collect();
    let half_spread = 0.005;
    let tick = 0.01;
    let build_futures = |style, shift: &dyn Fn(usize) -> f64| {
        let mut quotes = Vec::with_capacity(2 * z_grid.len());
        for (idx, &z) in z_grid.iter().enumerate() {
            let k = 100.0 * (z * w).exp();
            let c = 100.0 * crate::black::normalized_call_from_w(k / 100.0, w * w);
            let p = c - (100.0 - k);
            let dc = shift(idx);
            quotes.push(Quote::call(
                k,
                (c + dc - half_spread).max(0.05),
                c + dc + half_spread,
            ));
            quotes.push(Quote::put(k, (p - half_spread).max(0.05), p + half_spread));
        }
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(100.0);
        OptionChain::new(
            ContractSpec::linear_futures(American, style),
            tick,
            vec![expiry],
        )
    };

    // Part A: daily-margined American transfers part of `conflict` into `noise`
    // while conserving total `probe_noise()` variance (no double counting).
    let daily_chain = build_futures(FuturesStyle, &|idx| match idx {
        3 | 6 => 0.25,
        4 | 7 => -0.25,
        _ => 0.0,
    });
    let prepared = daily_chain.prepare()?;
    let carry = crate::carry::estimate_carry(&prepared, &Default::default())?;
    let obs = observations(
        &prepared,
        &carry,
        QuoteSelection::All,
        &[ResolvedQuoteSelection::All],
        &SplineConfig::default(),
    )?;
    assert!(
        obs[0].noise_multiplier > 1.0,
        "expected daily parity conflict to activate smoothing, got {}",
        obs[0].noise_multiplier
    );
    let k_conflict = 100.0 * (z_grid[4] * w).exp();
    let pair: Vec<&Observation> = obs[0]
        .rows
        .iter()
        .filter(|o| (o.x * carry.f[0] - k_conflict).abs() < 1e-6)
        .collect();
    assert_eq!(pair.len(), 2);
    let raw_gap = half_gap(pair[0], pair[1]);
    assert!(
        raw_gap > 0.05,
        "expected positive parity gap, got {raw_gap}"
    );
    for row in pair {
        let vega = carry.premium_scale(0)
            * crate::black::normalized_vega_sigma(row.x, obs[0].width.powi(2), carry.times[0]);
        let base_noise = tick
            .hypot(half_spread)
            .hypot((SplineConfig::default().noise_floor_vp / 100.0) * vega);
        assert!(
            row.noise > base_noise * 2.0,
            "expected Channel B noise rise: base={base_noise}, actual={}",
            row.noise
        );
        assert!(
            row.conflict < raw_gap,
            "expected residual conflict to shrink below {raw_gap}, got {}",
            row.conflict
        );
        assert_abs_diff_eq!(
            row.probe_noise(),
            base_noise.hypot(raw_gap),
            epsilon = 1e-12
        );
    }

    // Part B: upfront American attenuates `parity_weight` on deep ITM legs so
    // early-exercise allowance is not misclassified as executable parity error.
    let upfront_chain = build_futures(Upfront, &|_| 0.0);
    let prepared = upfront_chain.prepare()?;
    let carry = crate::carry::estimate_carry(&prepared, &Default::default())?;
    let obs = observations(
        &prepared,
        &carry,
        QuoteSelection::All,
        &[ResolvedQuoteSelection::All],
        &SplineConfig::default(),
    )?;
    let itm_call = obs[0]
        .rows
        .iter()
        .filter(|o| (o.x * carry.f[0] - 100.0 * (z_grid[0] * w).exp()).abs() < 1e-6)
        .min_by(|a, b| a.parity_weight.total_cmp(&b.parity_weight))
        .unwrap();
    let atm_leg = obs[0]
        .rows
        .iter()
        .filter(|o| (o.x * carry.f[0] - 100.0).abs() < 1e-6)
        .max_by(|a, b| a.parity_weight.total_cmp(&b.parity_weight))
        .unwrap();
    assert!(
        itm_call.parity_weight < 0.05,
        "expected deep ITM parity_weight attenuation, got {}",
        itm_call.parity_weight
    );
    assert!(
        atm_leg.parity_weight > 0.99,
        "expected ATM leg parity_weight near 1.0, got {}",
        atm_leg.parity_weight
    );
    Ok(())
}

#[test]
fn single_strike_book_keeps_neutral_observation_uncertainty() -> Result<()> {
    // One wide two-sided strike has no neighboring strikes to establish a
    // curvature spacing scale, so observation uncertainty stays neutral (1.0).
    let one = build_european_chain(0.25, 0.20, &[0.0], 0.50, |_| (0.0, 0.0));
    let (_, obs_one) = prepare_european_obs(&one)?;
    assert_abs_diff_eq!(obs_one[0].noise_multiplier, 1.0, epsilon = 1e-12);

    // Positive control: adding wide neighboring strikes activates uncertainty scaling.
    let multi = build_european_chain(0.25, 0.20, &[-0.25, 0.0, 0.25], 0.50, |_| (0.0, 0.0));
    let (_, obs_multi) = prepare_european_obs(&multi)?;
    assert!(
        obs_multi[0].noise_multiplier > 1.5,
        "expected multi-strike wide book to scale uncertainty, got {}",
        obs_multi[0].noise_multiplier
    );
    Ok(())
}

#[test]
fn atm_width_ignores_intrinsic_straddling_wide_itm_quotes() -> Result<()> {
    let t: f64 = 1.0 / 8760.0;
    let sigma = 0.30;
    let true_w = sigma * t.sqrt();
    let c100 = 100.0 * crate::black::normalized_call_from_w(1.0, true_w * true_w);
    let mut quotes = vec![
        Quote::call(100.0, c100 - 0.01, c100 + 0.01),
        Quote::put(100.0, c100 - 0.01, c100 + 0.01),
    ];
    // Surrounding wide ITM quotes whose bids sit below intrinsic carry fake
    // midpoint time value and must not inflate the near-0DTE ATM width.
    for k in [96.0, 97.0, 98.0, 99.0] {
        let intrinsic = 100.0 - k;
        quotes.push(Quote::call(k, intrinsic - 0.05, intrinsic + 0.15));
        quotes.push(Quote::ask_only(Put, k, 0.01));
    }
    for k in [101.0, 102.0, 103.0, 104.0] {
        let intrinsic = k - 100.0;
        quotes.push(Quote::put(k, intrinsic - 0.05, intrinsic + 0.15));
        quotes.push(Quote::ask_only(Call, k, 0.01));
    }
    let mut chain = OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(t, quotes)],
    );
    chain.spot_ref = Some(100.0);
    let (_, obs) = prepare_european_obs(&chain)?;
    assert_abs_diff_eq!(obs[0].width, true_w, epsilon = 5e-4);

    // Fallback: when only intrinsic-straddling ITM quotes exist, width estimation
    // still succeeds instead of failing.
    let mut fallback = OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![ExpiryQuotes::new(
            t,
            chain.expiries[0]
                .quotes
                .iter()
                .filter(|q| q.strike != 100.0)
                .cloned()
                .collect(),
        )],
    );
    fallback.expiries[0].public_forward = Some(100.0);
    let (_, fallback_obs) = prepare_european_obs(&fallback)?;
    assert!(fallback_obs[0].width.is_finite() && fallback_obs[0].width > 0.0);
    Ok(())
}

#[test]
fn atm_width_is_not_hijacked_by_far_wing_otm_when_near_atm_is_wide_itm() -> Result<()> {
    let t: f64 = 1.0 / 365.0;
    for (label, near_strikes) in [
        (
            "full 8-strike neighborhood",
            &[96.0, 97.0, 98.0, 99.0, 101.0, 102.0, 103.0, 104.0][..],
        ),
        (
            "small 4-strike neighborhood",
            &[98.0, 99.0, 101.0, 102.0][..],
        ),
    ] {
        let mut base_quotes = Vec::new();
        for &k in near_strikes {
            if k < 100.0 {
                let intrinsic = 100.0 - k;
                base_quotes.push(Quote::call(k, intrinsic - 0.05, intrinsic + 0.15));
            } else {
                let intrinsic = k - 100.0;
                base_quotes.push(Quote::put(k, intrinsic - 0.05, intrinsic + 0.15));
            }
        }
        let build = |quotes: Vec<Quote>| {
            let mut expiry = ExpiryQuotes::new(t, quotes);
            expiry.public_forward = Some(100.0);
            OptionChain::new(
                ContractSpec::linear_futures(European, FuturesStyle),
                0.01,
                vec![expiry],
            )
        };
        let (_, base_obs) = prepare_european_obs(&build(base_quotes.clone()))?;
        let mut with_far = base_quotes;
        // A 1-tick OTM call far in the wing has `has_smile_spread() == true`
        // and huge implied width (~4x near-ATM); it must not hijack `atm_width`.
        with_far.push(Quote::call(120.0, 0.01, 0.02));
        let (_, far_obs) = prepare_european_obs(&build(with_far))?;
        assert!(
            far_obs[0].width <= base_obs[0].width * 1.15,
            "{label}: far wing hijacked atm_width: base={}, with_far={}",
            base_obs[0].width,
            far_obs[0].width
        );
    }
    Ok(())
}
