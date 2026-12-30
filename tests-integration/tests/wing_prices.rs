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

//! Nonnegative European wing premiums under short maturities and coarse ticks.

use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::QuoteSelection;
use unfold_core::SolverStatus;
use unfold_core::Surface;
use unfold_core::audit_surface;
use unfold_core::unfold_with;

fn assert_safe_wings(chain: &OptionChain, config: &FitConfig) -> unfold_core::Result<()> {
    let fit = unfold_with(chain, config)?;
    assert_eq!(
        fit.diagnostics.solver_status,
        SolverStatus::Solved,
        "{config:?}"
    );
    let audit = audit_surface(&fit.surface, Some(chain), 1e-6, 0.0)?;
    assert!(audit.passed, "{config:?} {audit:?}");
    let restored = Surface::from_snapshot(fit.surface.to_snapshot());
    assert!(restored.is_ok(), "{config:?} {restored:?}");
    Ok(())
}

fn rounded_pair(strike: f64, call: f64, put: f64, tick: f64) -> [Quote; 2] {
    let spread = 1.5 * tick;
    [(Call, call), (Put, put)].map(|(kind, mid)| {
        let ask = ((mid + spread) / tick).ceil() * tick;
        let mut quote = Quote::ask_only(kind, strike, ask);
        quote.bid = (mid >= tick * 0.5).then_some(((mid - spread) / tick).floor().max(1.) * tick);
        quote
    })
}

#[test]
fn short_dated_european_wings_pass_audit_and_snapshot_restore() -> unfold_core::Result<()> {
    // After the forward drops by 15, most calls above it have only an ask.
    let expiries = [(34.0, 960.0), (103.0, 945.0), (183.0, 945.0)].map(|(minutes, forward)| {
        let time = minutes / (365.0 * 24.0 * 60.0);
        let mut quotes = Vec::new();
        for i in (925..=1075).step_by(10) {
            let x = f64::from(i) / 1000.0;
            let strike = x * forward;
            let call = forward * reference_call(x, 0.5 * 0.5 * time);
            quotes.extend(rounded_pair(strike, call, call + strike - forward, 1.0));
        }
        ExpiryQuotes::new(time, quotes)
    });
    let chain = OptionChain::new(ContractSpec::linear_spot(European), 1.0, expiries.into());
    assert_safe_wings(&chain, &FitConfig::default())
}

fn wide_expiry(time: f64, vol: f64, scale: f64, tick: f64) -> ExpiryQuotes {
    let mut quotes = Vec::new();
    for i in 0..17 {
        let x = 0.35 + 0.08 * f64::from(i);
        let call = reference_call(x, vol * vol * time);
        let put = call - (1.0 - x);
        quotes.extend(rounded_pair(100.0 * x, call * scale, put * scale, tick));
    }
    ExpiryQuotes::new(time, quotes)
}

#[test]
fn coarse_futures_ticks_preserve_wing_prices_across_tail_powers() -> unfold_core::Result<()> {
    // Near expiry, one-tick spreads push the left put against zero.
    // Below power two, even a tiny negative put gives unbounded negative density.
    let tick = 0.2;
    let half_spread = tick * 0.5;
    let expiries = [1e-5, 1e-4, 1e-3].map(|time| {
        let mut quotes = Vec::new();
        for i in 0..=20 {
            let x = 0.5 + 0.05 * f64::from(i);
            let call = reference_call(x, 0.8 * 0.8 * time);
            let put = call - (1.0 - x);
            for (kind, mid) in [(Call, call * 100.0), (Put, put * 100.0)] {
                let mut quote = Quote::ask_only(kind, 100.0 * x, mid + half_spread);
                quote.bid = (mid > half_spread).then_some(mid - half_spread);
                quotes.push(quote);
            }
        }
        let mut expiry = ExpiryQuotes::new(time, quotes);
        expiry.public_forward = Some(100.0);
        expiry
    });
    let spec = ContractSpec::linear_futures(European, Upfront);
    let mut chain = OptionChain::new(spec, tick, expiries.into());
    chain.spot_ref = Some(100.0);
    for alpha in [1.5, 2.0] {
        let mut config = FitConfig::default();
        config.spline.max_intervals = 8;
        config.spline.left_tail_alpha = Some(alpha);
        assert_safe_wings(&chain, &config)?;
    }
    Ok(())
}

#[test]
fn coarse_inverse_ticks_preserve_wing_prices_across_solver_tolerances() -> unfold_core::Result<()> {
    let tick = 0.01;
    let expiries = [1e-4, 4e-4, 0.1, 0.5].map(|time| wide_expiry(time, 0.15, 1.0, tick));
    let mut chain = OptionChain::new(ContractSpec::inverse_spot(), tick, expiries.into());
    chain.spot_ref = Some(100.0);
    let mut config = FitConfig {
        quote_selection: QuoteSelection::OtmOnly,
        ..FitConfig::default()
    };
    config.spline.max_intervals = 8;
    config.spline.tenor_smooth = 0.0;
    for solver_tol in [1e-10, 1e-9] {
        config.spline.solver_tol = solver_tol;
        // Keep the quotes fixed while moving the tick by one ulp either way.
        let bits = tick.to_bits();
        for increment in [tick, f64::from_bits(bits - 1), f64::from_bits(bits + 1)] {
            chain.tick = increment;
            assert_safe_wings(&chain, &config)?;
        }
    }
    Ok(())
}
