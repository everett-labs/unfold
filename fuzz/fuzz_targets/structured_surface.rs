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

#![no_main]

use arbitrary::Result;
use arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use unfold_core::ContractSpec;
use unfold_core::DeclaredDividend;
use unfold_core::Engine;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::RatePoint;
use unfold_core::Surface;
use unfold_core::unfold;
use unfold_core::unfold_with;
use unfold_fuzz::oracle::verify_surface;
use unfold_fuzz::synth::Market;
use unfold_fuzz::synth::arb_spec;

#[derive(Clone, Copy)]
struct GridBook {
    half_spread_ticks: u32,
    ask_only_otm_threshold: Option<f64>,
    otm_only: bool,
    noisy: bool,
}

fn fixed_grid_quotes(
    u: &mut Unstructured<'_>,
    market: &Market<'_>,
    strikes: &[f64],
    vol: f64,
    tick: f64,
    book: GridBook,
) -> Result<Vec<Quote>> {
    let mut quotes = Vec::with_capacity(strikes.len() * 2);
    let half_spread = f64::from(book.half_spread_ticks) * tick;
    let center_ref = if market.spec.is_futures() {
        market.forward
    } else {
        market.spot
    };
    for (idx, &strike) in strikes.iter().enumerate() {
        let x = (strike / market.forward).ln().clamp(-0.6, 0.6);
        let smile = vol * (1.0 - 0.08 * x + 0.06 * x * x);
        for kind in [Call, Put] {
            let is_otm = match kind {
                Call => strike > center_ref,
                Put => strike < center_ref,
            };
            if book.otm_only && !is_otm {
                continue;
            }
            let mid = market.premium(kind, strike, smile);
            let noise = if book.noisy && u.ratio(1, 10)? {
                u.int_in_range(-4..=4)?
            } else {
                0
            };
            let center = mid / tick + f64::from(noise);
            let bid = (center - half_spread / tick).floor().max(1.0) * tick;
            let ask = ((center + half_spread / tick).ceil().max(bid / tick + 1.0)) * tick;
            let far_otm = book.ask_only_otm_threshold.is_some_and(|threshold| {
                is_otm && (strike - center_ref).abs() >= threshold * center_ref
            });
            let quote = if far_otm {
                if idx % 3 == 0 {
                    // Omit some far-OTM opposite legs to test uncontradicted absence.
                    continue;
                }
                Quote::ask_only(kind, strike, ask)
            } else if kind == Call {
                Quote::call(strike, bid, ask)
            } else {
                Quote::put(strike, bid, ask)
            };
            quotes.push(quote);
        }
    }
    Ok(quotes)
}

fn random_quotes(
    u: &mut Unstructured<'_>,
    market: &Market<'_>,
    vol: f64,
    tick: f64,
    clean_book: bool,
    wide_book: bool,
) -> Result<Vec<Quote>> {
    let mut quotes = Vec::new();
    let wings = if wide_book {
        u.int_in_range(4..=7)?
    } else {
        u.int_in_range(3..=5)?
    };
    let width = (vol * market.maturity.sqrt()).clamp(0.08, 0.85);
    let half_spread = if clean_book {
        f64::from(u.int_in_range(1..=2)?) * tick
    } else {
        f64::from(u.int_in_range(1..=if wide_book { 10 } else { 5 })?) * tick
    };
    for i in -wings..=wings {
        let x = f64::from(i) / f64::from(wings);
        let strike = market.forward * (x * width).exp();
        let smile = vol * (1.0 - 0.08 * x + 0.06 * x * x);
        for kind in [Call, Put] {
            let sides = if clean_book {
                0
            } else {
                u.int_in_range(0..=19)?
            };
            if sides == 1 {
                continue;
            }
            let mid = market.premium(kind, strike, smile);
            let spread = if clean_book {
                half_spread
            } else {
                half_spread.max(0.003 * mid)
            };
            let noise = if clean_book {
                0
            } else if u.ratio(1, 14)? {
                u.int_in_range(-40..=40)?
            } else if u.ratio(1, 10)? {
                u.int_in_range(-6..=6)?
            } else {
                0
            };
            let center = mid / tick + f64::from(noise);
            let bid = (center - spread / tick).floor().max(1.0) * tick;
            let ask = ((center + spread / tick).ceil().max(bid / tick + 1.0)) * tick;
            let mut quote = match sides {
                2 => Quote::ask_only(kind, strike, ask),
                3 => Quote::bid_only(kind, strike, bid),
                _ if kind == Call => Quote::call(strike, bid, ask),
                _ => Quote::put(strike, bid, ask),
            };
            if !clean_book && u.ratio(1, 12)? {
                quote.tick = Some(tick * 2.0);
            }
            if u.ratio(1, 16)? {
                quote.label = Some(format!("Q{i}"));
            }
            let _ = quote.has_bid_and_ask();
            quotes.push(quote);
        }
    }
    if !quotes.is_empty() && u.arbitrary()? {
        let offset = u.int_in_range(0..=quotes.len() - 1)?;
        quotes.rotate_left(offset);
    }
    Ok(quotes)
}

fn lin_strikes(center: f64, lo_ratio: f64, hi_ratio: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| {
            let frac = i as f64 / (count - 1) as f64;
            center * (lo_ratio + frac * (hi_ratio - lo_ratio))
        })
        .collect()
}

fn base_config(max_iterations: usize, min_tree_steps: usize) -> FitConfig {
    let mut cfg = FitConfig::default();
    cfg.american.min_tree_steps = min_tree_steps;
    cfg.american.max_iterations = max_iterations;
    cfg.spline.max_intervals = 24;
    cfg.spline.max_cal_refinements = 2;
    cfg.spline.anchor_weight = 1.0;
    cfg
}

/// Regime 0 & 1: Clean 4–7 expiry American spot (anchored / unanchored) exercising
/// long-term carry shape (`LogTerm`/`LogJoint`), `polish`, `forward_drift`,
/// `all_windows`, `retry`, nested pruning, `assess_smooth_carry`, and `zero_rate_drift`.
fn generate_american_spot_clean(
    u: &mut Unstructured<'_>,
    anchored_spot: bool,
) -> Result<(OptionChain, FitConfig, bool)> {
    let spec = ContractSpec::linear_spot(American);
    let sub = u.int_in_range(0..=4)?;
    let n_exp: usize = match sub {
        // Sub 3 targets the 4..=5 expiry financing retry path.
        3 => u.int_in_range(4..=5)?,
        // All other sub-modes target 6..=7 expiries (`long = kept.len() > 5`).
        _ => u.int_in_range(6..=7)?,
    };
    let spot = 100.0 * f64::from(u.int_in_range(1..=4)?);
    let tick = 0.0001 * spot;
    let mut chain = OptionChain::new(spec, tick, Vec::with_capacity(n_exp));
    if anchored_spot {
        chain.spot_ref = Some(spot);
    }
    let mut cfg = base_config(16, 20);
    cfg.quote_selection = if u.ratio(1, 3)? {
        QuoteSelection::All
    } else {
        QuoteSelection::ContractDefault
    };
    cfg.carry.allow_negative_rates = false;

    let zero_rate = sub == 4;
    let base_rate = if zero_rate {
        0.0
    } else {
        f64::from(u.int_in_range(200..=550)?) / 10000.0
    };
    let yield_rate = match sub {
        // Continuous yield + undeclared jump triggers `assess_smooth_carry` & `evidence`.
        1 => f64::from(u.int_in_range(150..=320)?) / 10000.0,
        // Smooth yield only triggers `all_windows`.
        2 => f64::from(u.int_in_range(80..=220)?) / 10000.0,
        _ => 0.0,
    };
    let has_curve = !zero_rate && u.arbitrary()?;
    let curve_shift = f64::from(u.int_in_range(-8..=8)?) / 10000.0;
    let base_vol = f64::from(u.int_in_range(20..=38)?) / 100.0;
    let strikes = lin_strikes(spot, 0.82, 1.18, if n_exp >= 6 { 7 } else { 9 });
    let book = GridBook {
        half_spread_ticks: u.int_in_range(1..=2)?,
        ask_only_otm_threshold: None,
        otm_only: false,
        noisy: false,
    };

    let mut dividends = Vec::new();
    let mut maturity = 0.0;
    for i in 0..n_exp {
        let dt = f64::from(u.int_in_range(30..=65)?) / 365.0;
        let div_bps: Option<u32> = match sub {
            // 2 clear dividends + 1 borderline pruning candidate.
            0 => match i {
                1 => Some(u.int_in_range(130..=210)?),
                3 => Some(u.int_in_range(120..=190)?),
                4 => Some(u.int_in_range(8..=24)?),
                _ => None,
            },
            // Continuous yield + 1 clear undeclared jump.
            1 => (i == 2 || i == 4)
                .then(|| u.int_in_range(70..=150))
                .transpose()?,
            // Smooth yield + tiny bump near noise floor.
            2 => (i == 3).then(|| u.int_in_range(10..=25)).transpose()?,
            // 4..=5 expiry retry: 2 undeclared divs in windows >= 1, one small.
            3 => match i {
                1 => Some(u.int_in_range(120..=180)?),
                3 => Some(u.int_in_range(7..=16)?),
                _ => None,
            },
            // Zero-rate drift (`h[0] == 0`, div in window >= 1).
            _ => (i == 2 || (n_exp >= 6 && i == 4))
                .then(|| u.int_in_range(140..=240))
                .transpose()?,
        };
        if let Some(bps) = div_bps {
            let ex_time = maturity + 0.5 * dt;
            let cash = spot * f64::from(bps) / 10000.0;
            dividends.push((ex_time, cash));
            if sub == 0 && i == 1 && u.ratio(1, 3)? {
                chain
                    .declared_dividends
                    .push(DeclaredDividend::cash(ex_time, cash));
            }
        }
        maturity += dt;
        if has_curve {
            let r = (base_rate + curve_shift).max(0.0);
            chain.rate_curve.push(RatePoint::new(maturity, r));
        }
        let pv: f64 = dividends
            .iter()
            .map(|&(ex, c)| c * (-base_rate * ex).exp())
            .sum();
        let forward = ((spot - pv) * ((base_rate - yield_rate) * maturity).exp()).max(0.2 * spot);
        let market = Market {
            spec,
            spot,
            forward,
            maturity,
            rate: base_rate,
            yield_rate,
            dividends: &dividends,
        };
        let mut expiry = ExpiryQuotes::new(
            maturity,
            fixed_grid_quotes(u, &market, &strikes, base_vol, tick, book)?,
        );
        expiry.label = Some(format!("E{i}"));
        chain.expiries.push(expiry);
    }
    Ok((chain, cfg, false))
}

/// Regime 2: Zero-rate front-window unanchored American spot (`front_window_unanchored`
/// + `rejects_smooth_carry` + deep-ITM opposite exercise plateaus).
fn generate_front_window_unanchored(
    u: &mut Unstructured<'_>,
) -> Result<(OptionChain, FitConfig, bool)> {
    let spec = ContractSpec::linear_spot(American);
    let n_exp: usize = u.int_in_range(1..=3)?;
    let spot = 100.0 * f64::from(u.int_in_range(1..=3)?);
    let tick = 0.0001 * spot;
    let mut chain = OptionChain::new(spec, tick, Vec::with_capacity(n_exp));
    // Intentionally leave `spot_ref = None`.
    let mut cfg = base_config(14, 20);
    cfg.quote_selection = QuoteSelection::All;
    cfg.carry.allow_negative_rates = false;

    let rate = if u.ratio(3, 4)? {
        0.0
    } else {
        f64::from(u.int_in_range(10..=150)?) / 10000.0
    };
    let vol = f64::from(u.int_in_range(14..=28)?) / 100.0;
    // 11 strikes spanning 0.68..1.32 give >= 5 deep ITM calls and >= 5 deep ITM puts.
    let strikes = lin_strikes(spot, 0.68, 1.32, 11);
    let book = GridBook {
        half_spread_ticks: 1,
        ask_only_otm_threshold: None,
        otm_only: false,
        noisy: false,
    };

    let mut dividends = Vec::new();
    let mut maturity = 0.0;
    for i in 0..n_exp {
        let dt = f64::from(u.int_in_range(25..=55)?) / 365.0;
        if i == 0 || (i == 2 && u.arbitrary()?) {
            let ex_time = maturity + 0.4 * dt;
            let bps = u.int_in_range(250..=450)?;
            dividends.push((ex_time, spot * f64::from(bps) / 10000.0));
        }
        maturity += dt;
        let pv: f64 = dividends
            .iter()
            .map(|&(ex, c)| c * (-rate * ex).exp())
            .sum();
        let forward = ((spot - pv) * (rate * maturity).exp()).max(0.2 * spot);
        let market = Market {
            spec,
            spot,
            forward,
            maturity,
            rate,
            yield_rate: 0.0,
            dividends: &dividends,
        };
        chain.expiries.push(ExpiryQuotes::new(
            maturity,
            fixed_grid_quotes(u, &market, &strikes, vol, tick, book)?,
        ));
    }
    Ok((chain, cfg, false))
}

/// Regime 3: Shared-strike exercise plateau (`parity/pairs.rs::exercise_windows` &
/// `exercise_wing`) AND declared-dividend refutation (`right_wing_shows_no_drop`).
fn generate_plateau_or_refutation(
    u: &mut Unstructured<'_>,
) -> Result<(OptionChain, FitConfig, bool)> {
    let spec = ContractSpec::linear_spot(American);
    let plateau_mode = u.arbitrary()?;
    let n_exp: usize = if plateau_mode {
        u.int_in_range(3..=4)?
    } else {
        u.int_in_range(4..=5)?
    };
    let spot = 100.0 * f64::from(u.int_in_range(1..=3)?);
    let tick = 0.0001 * spot;
    let mut chain = OptionChain::new(spec, tick, Vec::with_capacity(n_exp));
    chain.spot_ref = Some(spot);
    let mut cfg = base_config(12, 20);
    cfg.quote_selection = if plateau_mode {
        QuoteSelection::All
    } else {
        QuoteSelection::ContractDefault
    };
    cfg.carry.allow_negative_rates = false;

    let rate = f64::from(u.int_in_range(300..=600)?) / 10000.0;
    let vol = if plateau_mode {
        // Moderate-low vol keeps deep ITM exercise boundaries active across windows.
        f64::from(u.int_in_range(14..=24)?) / 100.0
    } else {
        f64::from(u.int_in_range(20..=36)?) / 100.0
    };
    let strikes = if plateau_mode {
        lin_strikes(spot, 0.68, 1.32, 13)
    } else {
        lin_strikes(spot, 0.80, 1.20, 11)
    };
    let book = GridBook {
        half_spread_ticks: 1,
        ask_only_otm_threshold: plateau_mode.then_some(0.12),
        otm_only: false,
        noisy: false,
    };

    let mut dividends = Vec::new();
    let mut maturity = 0.0;
    for i in 0..n_exp {
        let dt = f64::from(u.int_in_range(30..=60)?) / 365.0;
        if plateau_mode {
            // Dividend in window 1 creates an exercise onset on `books[1]` that
            // persists on `books[2]` for both deep ITM calls and puts.
            if i == 1 {
                let ex_time = maturity + 0.5 * dt;
                let bps = u.int_in_range(250..=450)?;
                dividends.push((ex_time, spot * f64::from(bps) / 10000.0));
            }
        } else {
            // Refutation: declared cash dividends in windows 1 & 2, with optional
            // true dividend only in window 1 so window 2 is refuted on right wing.
            if i == 1 || i == 2 {
                let ex_time = maturity + 0.5 * dt;
                let cash = spot * f64::from(u.int_in_range(120..=240)?) / 10000.0;
                chain
                    .declared_dividends
                    .push(DeclaredDividend::cash(ex_time, cash));
                if i == 1 && u.arbitrary()? {
                    dividends.push((ex_time, cash));
                }
            }
        }
        maturity += dt;
        let pv: f64 = dividends
            .iter()
            .map(|&(ex, c)| c * (-rate * ex).exp())
            .sum();
        let forward = ((spot - pv) * (rate * maturity).exp()).max(0.2 * spot);
        let market = Market {
            spec,
            spot,
            forward,
            maturity,
            rate,
            yield_rate: 0.0,
            dividends: &dividends,
        };
        chain.expiries.push(ExpiryQuotes::new(
            maturity,
            fixed_grid_quotes(u, &market, &strikes, vol, tick, book)?,
        ));
    }
    Ok((chain, cfg, false))
}

/// Regime 4: Large American spot chain (`rows.len() > 1200`) triggering
/// `Driver::warm_probe`, `Step::warm`, and `large_chain` trust-region paths.
fn generate_large_chain_warm(u: &mut Unstructured<'_>) -> Result<(OptionChain, FitConfig, bool)> {
    let spec = ContractSpec::linear_spot(American);
    // 2 expiries satisfy `!calendar.pairs().is_empty()` while avoiding multi-stage
    // long-chain polishing overhead so >1200-row warm probes finish in ~1-3 seconds.
    let n_exp: usize = 2;
    let spot = 100.0 * f64::from(u.int_in_range(1..=3)?);
    let tick = 0.0001 * spot;
    let mut chain = OptionChain::new(spec, tick, Vec::with_capacity(n_exp));
    if u.ratio(2, 3)? {
        chain.spot_ref = Some(spot);
    }
    let mut cfg = base_config(4, 16);
    cfg.spline.max_intervals = 10;
    cfg.quote_selection = QuoteSelection::ContractDefault;
    cfg.carry.allow_negative_rates = false;

    let rate = f64::from(u.int_in_range(200..=500)?) / 10000.0;
    let vol = f64::from(u.int_in_range(22..=38)?) / 100.0;
    let has_curve = u.arbitrary()?;
    // 2 expiries * 305 strikes * 2 kinds = 1,220 rows (> 1,200 threshold).
    let strikes = lin_strikes(spot, 0.72, 1.28, 305);
    let half_spread_ticks = u.int_in_range(1..=2)?;

    let mut dividends = Vec::new();
    let mut maturity = 0.0;
    for i in 0..n_exp {
        let dt = f64::from(u.int_in_range(30..=55)?) / 365.0;
        if i == 1 {
            let ex_time = maturity + 0.5 * dt;
            let cash = spot * f64::from(u.int_in_range(120..=220)?) / 10000.0;
            dividends.push((ex_time, cash));
        }
        maturity += dt;
        if has_curve {
            chain.rate_curve.push(RatePoint::new(maturity, rate));
        }
        let pv: f64 = dividends
            .iter()
            .map(|&(ex, c)| c * (-rate * ex).exp())
            .sum();
        let forward = ((spot - pv) * (rate * maturity).exp()).max(0.2 * spot);
        let market = Market {
            spec,
            spot,
            forward,
            maturity,
            rate,
            yield_rate: 0.0,
            dividends: &dividends,
        };
        // Keep ~20 liquid two-sided strikes near ATM and one-sided ask-only quotes
        // on outer wings so `rows.len() > 1200` while keeping QP rows lean.
        let mut quotes = Vec::with_capacity(strikes.len() * 2);
        let half_spread = f64::from(half_spread_ticks) * tick;
        for (k_idx, &strike) in strikes.iter().enumerate() {
            let x = (strike / forward).ln().clamp(-0.6, 0.6);
            let smile = vol * (1.0 - 0.08 * x + 0.06 * x * x);
            let core_pair = (k_idx % 30 == 0) || (strike - spot).abs() <= 0.015 * spot;
            for kind in [Call, Put] {
                let mid = market.premium(kind, strike, smile);
                let bid = (mid / tick - half_spread / tick).floor().max(1.0) * tick;
                let ask = ((mid / tick + half_spread / tick)
                    .ceil()
                    .max(bid / tick + 1.0))
                    * tick;
                let quote = if core_pair {
                    if kind == Call {
                        Quote::call(strike, bid, ask)
                    } else {
                        Quote::put(strike, bid, ask)
                    }
                } else {
                    Quote::ask_only(kind, strike, ask)
                };
                quotes.push(quote);
            }
        }
        chain.expiries.push(ExpiryQuotes::new(maturity, quotes));
    }
    Ok((chain, cfg, false))
}

/// Regime 5: Multi-delivery American futures (`Upfront` & `FuturesStyle`) exercising
/// `solve_well_identified`, `recertify_calendar`, and `pin_unpaired_published_discounts`.
fn generate_multi_delivery_futures(
    u: &mut Unstructured<'_>,
) -> Result<(OptionChain, FitConfig, bool)> {
    let margin = if u.ratio(3, 4)? {
        Upfront
    } else {
        FuturesStyle
    };
    let spec = ContractSpec::linear_futures(American, margin);
    let n_exp: usize = u.int_in_range(5..=6)?;
    let tick = 0.01;
    let mut chain = OptionChain::new(spec, tick, Vec::with_capacity(n_exp));
    let mut cfg = base_config(16, 24);
    cfg.quote_selection = *u.choose(&[
        QuoteSelection::ContractDefault,
        QuoteSelection::All,
        QuoteSelection::OtmOnly,
    ])?;
    cfg.carry.allow_negative_rates = false;

    let true_rate = if margin == FuturesStyle {
        0.0
    } else {
        f64::from(u.int_in_range(350..=550)?) / 10000.0
    };
    // Shift supplied rate curve beyond RATE_DEADBAND so 3+ well-identified expiries vote.
    let curve_offset = if u.arbitrary()? { -0.012 } else { 0.012 };
    let vol = f64::from(u.int_in_range(20..=36)?) / 100.0;
    let tighten_delivery = u.arbitrary()?;
    let include_unpaired = u.arbitrary()?;
    let interleaved = u.arbitrary()?;

    let mut maturity = 0.0;
    for i in 0..n_exp {
        let dt = f64::from(u.int_in_range(30..=60)?) / 365.0;
        maturity += dt;
        let group = if interleaved {
            i % 2
        } else {
            usize::from(i >= 3)
        };
        // Separate delivery forward scales so later delivery tightens calendar tolerance.
        let forward = if group == 0 {
            100.0
        } else if tighten_delivery {
            18.0
        } else {
            102.0
        };
        if margin == Upfront {
            let r_curve = (true_rate + curve_offset).max(0.001);
            chain.rate_curve.push(RatePoint::new(maturity, r_curve));
        }
        let strikes = lin_strikes(forward, 0.80, 1.20, 11);
        let unpaired_here = include_unpaired && i + 1 == n_exp;
        let book = GridBook {
            half_spread_ticks: 1,
            ask_only_otm_threshold: None,
            otm_only: unpaired_here,
            noisy: false,
        };
        let market = Market {
            spec,
            spot: forward,
            forward,
            maturity,
            rate: true_rate,
            yield_rate: 0.0,
            dividends: &[],
        };
        let mut expiry = ExpiryQuotes::new(
            maturity,
            fixed_grid_quotes(u, &market, &strikes, vol, tick, book)?,
        );
        expiry.delivery = Some(format!("D{group}"));
        expiry.label = Some(format!("F{i}"));
        if unpaired_here || u.ratio(1, 3)? {
            let shift = if !unpaired_here && u.ratio(1, 4)? {
                1.035
            } else {
                1.0
            };
            expiry.public_forward = Some(forward * shift);
        }
        chain.expiries.push(expiry);
    }
    Ok((chain, cfg, false))
}

/// Regime 6: European / inverse / negative-rate / short-front / anchored refit.
fn generate_european_and_anchored(
    u: &mut Unstructured<'_>,
) -> Result<(OptionChain, FitConfig, bool)> {
    let spec = *u.choose(&[
        ContractSpec::linear_spot(European),
        ContractSpec::linear_futures(European, Upfront),
        ContractSpec::linear_futures(European, FuturesStyle),
        ContractSpec::inverse_spot(),
        ContractSpec::linear_spot(American),
    ])?;
    let n_exp: usize = u.int_in_range(2..=4)?;
    let spot = 100.0;
    let tick = if spec.is_inverse() { 0.0001 } else { 0.01 };
    let mut chain = OptionChain::new(spec, tick, Vec::with_capacity(n_exp));
    if !spec.is_futures() {
        chain.spot_ref = Some(spot);
    }
    let mut cfg = base_config(14, 24);
    cfg.carry.allow_negative_rates = !spec.is_inverse() && u.arbitrary()?;
    let rate = if cfg.carry.allow_negative_rates {
        f64::from(u.int_in_range(-250..=300)?) / 10000.0
    } else if spec.is_inverse() || spec.is_futures_style_margin() {
        0.0
    } else {
        f64::from(u.int_in_range(0..=500)?) / 10000.0
    };
    let vol = f64::from(u.int_in_range(16..=65)?) / 100.0;
    let short_front = u.ratio(1, 3)?;
    let inverted = u.ratio(1, 3)?;

    let mut maturity = 0.0;
    for i in 0..n_exp {
        let dt = if short_front && i == 0 {
            f64::from(u.int_in_range(1..=18)?) / (365.0 * 24.0)
        } else {
            f64::from(u.int_in_range(20..=75)?) / 365.0
        };
        maturity += dt;
        if !spec.is_inverse() && !spec.is_futures_style_margin() && u.arbitrary()? {
            chain
                .rate_curve
                .push(RatePoint::from_discount(maturity, (-rate * maturity).exp()));
        }
        let forward = if spec.is_futures() {
            spot * (1.0 + 0.01 * i as f64)
        } else {
            spot * (rate * maturity).exp()
        };
        let market = Market {
            spec,
            spot,
            forward,
            maturity,
            rate,
            yield_rate: 0.0,
            dividends: &[],
        };
        let v = if inverted && i == 0 {
            (vol * 2.2).min(2.5)
        } else {
            vol
        };
        let mut expiry =
            ExpiryQuotes::new(maturity, random_quotes(u, &market, v, tick, false, false)?);
        if spec.is_futures() {
            expiry.delivery = Some(format!("D{}", i % 2));
        }
        if spec.is_futures() || spec.is_inverse() {
            expiry.public_forward = Some(forward);
        }
        chain.expiries.push(expiry);
    }
    Ok((chain, cfg, true))
}

/// Regime 7 & 8: General randomized fallback covering all 7 specs, wide/poisoned
/// books, extreme scales, stale spot references, and arbitrary combinations.
fn generate_general(u: &mut Unstructured<'_>) -> Result<(OptionChain, FitConfig, bool)> {
    let spec = if u.ratio(1, 2)? {
        ContractSpec::linear_spot(American)
    } else {
        arb_spec(u)?
    };
    let is_am_spot = spec.is_american() && !spec.is_futures();
    let clean_book = u.ratio(1, 2)?;
    let n_exp = u.int_in_range(1..=7)?;
    let spot = if clean_book {
        100.0 * f64::from(u.int_in_range(1..=5)?)
    } else {
        match u.int_in_range(0..=15)? {
            0 => 1e-4,
            1 => 1e5,
            _ => 0.2 * 500_000_f64.powf(f64::from(u.arbitrary::<u16>()?) / 65535.0),
        }
    };
    let relative_tick = if clean_book {
        0.0001
    } else {
        *u.choose(&[0.0001, 0.00001, 0.0005, 0.001])?
    };
    let tick = if spec.is_inverse() {
        relative_tick
    } else {
        relative_tick * spot
    };
    let mut chain = OptionChain::new(spec, tick, vec![]);
    match u.int_in_range(0..=5)? {
        0..=2 => chain.spot_ref = Some(spot),
        3 => {
            let stale = if u.arbitrary()? { 1.05 } else { 0.94 };
            chain.spot_ref = Some(spot * stale);
        }
        _ => {}
    }

    let mut cfg = base_config(
        if n_exp <= 4 {
            18
        } else if n_exp <= 6 {
            14
        } else {
            12
        },
        24,
    );
    cfg.quote_selection = *u.choose(&[
        QuoteSelection::ContractDefault,
        QuoteSelection::All,
        QuoteSelection::OtmOnly,
    ])?;
    cfg.carry.allow_negative_rates = !clean_book && u.arbitrary()? || u.ratio(1, 5)?;
    let min_rate = if cfg.carry.allow_negative_rates {
        -300
    } else {
        0
    };
    let base_rate = if u.ratio(1, 4)? {
        0.0
    } else {
        f64::from(u.int_in_range(min_rate..=600)?) / 10000.0
    };
    let slope = if clean_book {
        0.0
    } else {
        f64::from(u.int_in_range(-200..=200)?) / 10000.0
    };
    let yield_rate = if (clean_book && u.ratio(2, 3)?) || u.ratio(1, 3)? {
        0.0
    } else {
        f64::from(u.int_in_range(0..=300)?) / 10000.0
    };
    let curve = !spec.is_inverse() && !spec.is_futures_style_margin() && u.arbitrary()?;
    let shift = if clean_book {
        f64::from(u.int_in_range(-5..=5)?) / 10000.0
    } else {
        f64::from(u.int_in_range(-25..=25)?) / 10000.0
    };
    let base_vol = if clean_book {
        f64::from(u.int_in_range(18..=45)?) / 100.0
    } else {
        f64::from(u.int_in_range(10..=125)?) / 100.0
    };
    let inverted = !clean_book && n_exp >= 2 && u.ratio(1, 5)?;
    let short_front = !clean_book && u.ratio(1, 8)?;
    let wide_book = !clean_book && u.ratio(1, 4)?;
    let anchored = n_exp <= 4 && u.ratio(1, 4)?;
    let group_size = u.int_in_range(1..=n_exp)?;
    let interleaved = spec.is_futures() && u.arbitrary()?;
    let named = spec.is_futures() && u.arbitrary()?;
    let mut dividends = Vec::new();
    let scenario = if is_am_spot {
        u.int_in_range(0..=6)?
    } else {
        0
    };
    let mut maturity = 0.0;
    for i in 0..n_exp {
        let dt = if short_front && i == 0 {
            f64::from(u.int_in_range(1..=24)?) / (365.0 * 24.0)
        } else {
            f64::from(u.int_in_range(20..=75)?) / 365.0
        };
        let has_window_div = match scenario {
            0 => false,
            1..=3 => i == 1 || (n_exp >= 5 && i == 3) || (i == 0 && u.ratio(1, 3)?),
            4 => i == 1 || (n_exp >= 5 && i == 3),
            5 => i == 1 || i == 2,
            _ => i == 0 || i == 2 || (n_exp >= 6 && i == 4),
        };
        if has_window_div {
            let ex_time = maturity + 0.5 * dt;
            let bps = match scenario {
                5 if i == 2 => u.int_in_range(12..=28)?,
                5 => u.int_in_range(120..=220)?,
                6 => u.int_in_range(180..=350)?,
                _ => u.int_in_range(100..=240)?,
            };
            let cash = spot * f64::from(bps) / 10000.0;
            if scenario != 4 {
                dividends.push((ex_time, cash));
            }
            if matches!(scenario, 2 | 3 | 4 | 6) {
                let decl = match scenario {
                    3 if u.arbitrary()? => DeclaredDividend::date_only(ex_time),
                    3 => DeclaredDividend::cash(ex_time, cash * 1.3),
                    _ => DeclaredDividend::cash(ex_time, cash),
                };
                chain.declared_dividends.push(decl);
            }
        }
        maturity += dt;
        let rate = (base_rate + slope * maturity).max(f64::from(min_rate) / 10000.0);
        if curve {
            let r = rate + shift;
            let point = if i % 2 == 0 {
                RatePoint::new(maturity, r)
            } else {
                RatePoint::from_discount(maturity, (-r * maturity).exp())
            };
            chain.rate_curve.push(point);
        }
        let group = if interleaved {
            i % group_size
        } else {
            i / group_size
        };
        let forward = if spec.is_futures() {
            spot * (1.0 + 0.01 * f64::from(group))
        } else {
            let pv = dividends
                .iter()
                .map(|&(ex, cash)| cash * (-rate * ex).exp())
                .sum::<f64>();
            ((spot - pv) * ((rate - yield_rate) * maturity).exp()).max(0.1 * spot)
        };
        let market = Market {
            spec,
            spot,
            forward,
            maturity,
            rate,
            yield_rate,
            dividends: &dividends,
        };
        let vol = if inverted && i == 0 {
            (base_vol * 2.4).min(2.8)
        } else {
            base_vol
        };
        let mut expiry = ExpiryQuotes::new(
            maturity,
            random_quotes(u, &market, vol, tick, clean_book, wide_book)?,
        );
        expiry.label = Some(format!("E{i}"));
        expiry.delivery = named.then(|| format!("D{group}"));
        if (spec.is_futures() || spec.is_inverse()) && u.arbitrary()? {
            let pub_shift = if u.ratio(1, 5)? { 1.035 } else { 1.0 };
            expiry.public_forward = Some(forward * pub_shift);
        }
        chain.expiries.push(expiry);
    }
    Ok((chain, cfg, anchored))
}

fn generate(u: &mut Unstructured<'_>) -> Result<(OptionChain, FitConfig, bool)> {
    match u.arbitrary::<u8>()? % 9 {
        0 => generate_american_spot_clean(u, true),
        1 => generate_american_spot_clean(u, false),
        2 => generate_front_window_unanchored(u),
        3 => generate_plateau_or_refutation(u),
        4 => generate_large_chain_warm(u),
        5 => generate_multi_delivery_futures(u),
        6 => generate_european_and_anchored(u),
        _ => generate_general(u),
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 16 {
        return;
    }
    let Ok((chain, cfg, anchored)) = generate(&mut Unstructured::new(data)) else {
        return;
    };
    let use_default_unfold = chain.expiries.len() <= 2 && data.get(1).is_some_and(|&b| b % 16 == 0);
    let fit = match if use_default_unfold {
        unfold(&chain)
    } else {
        unfold_with(&chain, &cfg)
    } {
        Err(err) => {
            assert!(
                err.expiry_indices()
                    .iter()
                    .all(|&i| i < chain.expiries.len()),
                "{err:?}"
            );
            return;
        }
        Ok(fit) => fit,
    };
    let audit_passed = fit.audit.is_some_and(|a| a.passed);
    verify_surface(&fit.surface, Some(&chain), audit_passed, true);
    if anchored {
        let engine = Engine::new(cfg.clone()).expect("valid fit config");
        let _ = engine.config();
        let mut next = chain.clone();
        for expiry in &mut next.expiries {
            for q in expiry.quotes.iter_mut().step_by(3) {
                for price in [&mut q.bid, &mut q.ask].into_iter().flatten() {
                    *price += next.tick;
                }
            }
        }
        match engine.fit_anchored(&next, &fit.surface) {
            Err(err) => assert!(
                err.expiry_indices()
                    .iter()
                    .all(|&i| i < next.expiries.len()),
                "{err:?}"
            ),
            Ok(fit2) if fit2.audit.as_ref().is_some_and(|a| a.passed) => {
                Surface::from_snapshot(fit2.surface.to_snapshot())
                    .expect("reload audited anchored surface");
            }
            Ok(_) => {}
        }
        // Exercise Engine::default() and fit_anchored validation rejections.
        let default_engine = Engine::default();
        assert!(default_engine.fit_anchored(&next, &fit.surface).is_err());
        if next.spec != ContractSpec::inverse_spot() {
            next.spec = ContractSpec::inverse_spot();
            assert!(engine.fit_anchored(&next, &fit.surface).is_err());
        }
    }
});
