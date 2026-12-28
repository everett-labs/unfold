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

//! Independent native oracle. No JS-facing binding code runs here.

mod pricing;

use serde_json::Value;
use serde_json::json;
use unfold_core::CarryQuery;
use unfold_core::ContractSpec;
use unfold_core::DeltaBasis;
use unfold_core::DeltaBasis::DiscountedForward;
use unfold_core::DeltaBasis::Forward;
use unfold_core::DeltaBasis::Spot;
use unfold_core::DividendPolicy;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::Exn;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::ModelFreeVariance;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle;
use unfold_core::Quote;
use unfold_core::SettlementKind;
use unfold_core::Surface;
use unfold_core::UnderlyingKind;
use unfold_core::UnfoldError;
use unfold_core::unfold;

fn quickstart() -> OptionChain {
    #[rustfmt::skip]
    let quotes = vec![
        Quote::call( 90.0, 10.55, 10.65),  Quote::put( 90.0,  0.65,  0.75),
        Quote::call( 95.0,  6.77,  6.87),  Quote::put( 95.0,  1.82,  1.92),
        Quote::call(100.0,  3.90,  4.00),  Quote::put(100.0,  3.90,  4.00),
        Quote::call(105.0,  1.99,  2.09),  Quote::put(105.0,  6.94,  7.04),
        Quote::call(110.0,  0.89,  0.99),  Quote::put(110.0, 10.79, 10.89),
    ];
    OptionChain::new(
        ContractSpec::linear_spot(European),
        0.01,
        vec![ExpiryQuotes::new(90.0 / 365.0, quotes)],
    )
}

// Read the derived fields independently of the shared binding conversion.
fn variance(value: ModelFreeVariance, puts: f64, central: f64, full: f64) -> Value {
    json!({
        "modelFreeVariance": {
            "variance": value.variance, "vol": value.vol(), "quoted_vol": value.quoted_vol(),
            "tail_share": value.tail_share(), "breakdown": value.breakdown,
        },
        "modelFreeVarianceIn": { "puts": puts, "central": central, "full": full },
    })
}

fn bases(spec: ContractSpec) -> &'static [DeltaBasis] {
    if spec.is_inverse() {
        &[Forward]
    } else if spec.is_futures() {
        &[Forward, DiscountedForward]
    } else {
        &[Forward, DiscountedForward, Spot]
    }
}

// Exercise both inherent APIs directly, independently of Wasm dispatch.
macro_rules! greeks {
    ($e:ident, $spec:expr) => {{
        let f = $e.forward();
        let mut probes = json!({});
        for (side, kind, delta, otm) in [
            ("call", Call, 0.25, 1.025 * f),
            ("put", Put, -0.25, 0.975 * f),
        ] {
            let mut sample = json!({
                "dual": {
                    "atm": $e.dual_greeks(kind, f)?,
                    "otm": $e.dual_greeks(kind, otm)?,
                },
            });
            for &basis in bases($spec) {
                let at = |k| -> unfold_core::Result<Value> {
                    Ok(json!({
                        "black": $e.black_greeks_with(kind, k, basis)?,
                        "surface": $e.surface_greeks_with(kind, k, basis)?,
                    }))
                };
                sample[unfold_bindings::delta_basis_name(basis)] = json!({
                    "smile": $e.smile_at_delta_with(kind, delta, basis)?,
                    "strike": $e.strike_for_delta_with(kind, delta, basis)?,
                    "iv": $e.iv_at_delta_with(kind, delta, basis)?,
                    "atm": at(f)?,
                    "otm": at(otm)?,
                });
            }
            probes[side] = sample;
        }
        probes
    }};
}

fn interpolated_variance(surface: &Surface) -> unfold_core::Result<Vec<Value>> {
    let mut samples = Vec::new();
    let mut sample = |maturity, delivery| -> unfold_core::Result<()> {
        let query = CarryQuery {
            delivery,
            ..Default::default()
        };
        let e = surface.interpolate_expiry_with(maturity, query)?;
        let f = e.forward();
        samples.push(json!({
            "maturity": maturity, "delivery": delivery,
            "atmIv": e.atm_iv()?, "atmTotalVariance": e.atm_total_variance()?,
            "totalVariance": e.total_variance(1.025 * f)?,
            "variance": variance(
                e.model_free_variance()?, e.model_free_variance_in(..f)?,
                e.model_free_variance_in(0.9 * f..1.1 * f)?, e.model_free_variance_in(..)?,
            ),
        }));
        Ok(())
    };
    // Sample listed maturities, midpoints within a delivery and the anchored short end.
    for (i, e) in surface.expiries().enumerate() {
        sample(e.maturity(), e.delivery())?;
        if i == 0 && surface.carry().spot().is_some() {
            sample(e.maturity() / 2., None)?;
        }
        // Each unnamed futures expiry is a separate delivery with no midpoint.
        if surface.spec().is_futures() && e.delivery().is_none() {
            continue;
        }
        if let Some(next) = surface
            .expiries()
            .skip(i + 1)
            .find(|n| n.delivery() == e.delivery())
        {
            sample((e.maturity() + next.maturity()) / 2., e.delivery())?;
        }
    }
    Ok(samples)
}

fn values(e: Expiry<'_>, k: f64) -> unfold_core::Result<Value> {
    let f = e.forward();
    let prices = e.prices(&[(Call, k), (Put, k)])?;
    let d = e.distribution();
    Ok(json!({
        "forward": f,
        "quotedStrikeRange": e.quoted_strike_range(),
        "quotedMass": d.quoted_mass(),
        "zeroRate": e.zero_rate(),
        "atmIv": e.atm_iv(),
        "call": prices[0],
        "put": prices[1],
        "iv": e.iv(k)?,
        "totalVariance": e.total_variance(k)?,
        "variance": variance(
            e.model_free_variance()?, e.model_free_variance_in(..f)?,
            e.model_free_variance_in(0.9 * f..1.1 * f)?, e.model_free_variance_in(..)?,
        ),
        "density": d.density(f),
        "cdf90": d.cdf(90.0),
        "probAbove": d.prob_above(k),
        "central": d.normalized().prob_between(0.9, 1.1),
        "median": d.quantile(0.50),
    }))
}

fn error<T>(result: unfold_core::Result<T>) -> Value {
    let err = result.err().expect("case must fail in native Rust");
    let mut causes = Vec::new();
    let mut stack = vec![err.frame().children().iter()];
    while let Some(children) = stack.last_mut() {
        if let Some(frame) = children.next() {
            causes.push(frame.error().to_string());
            stack.push(frame.children().iter());
        } else {
            stack.pop();
        }
    }
    json!({
        "kind": format!("{:?}", err.kind()), "message": err.message(),
        "causes": causes, "expiry_indices": err.expiry_indices(),
    })
}

fn plot(e: Expiry<'_>) -> unfold_core::Result<Vec<Value>> {
    let d = e.distribution();
    (0..=400)
        .map(|i| {
            let k = 75.0 + f64::from(i) / 8.0;
            Ok(json!([
                e.price(Call, k)?,
                e.price(Put, k)?,
                e.iv(k)?,
                d.density(k)
            ]))
        })
        .collect()
}

fn summary(fit: &Fit) -> Value {
    let selection = unfold_bindings::quote_selection(&fit.surface);
    json!({
        "status": fit.diagnostics.solver_status, "passed": fit.audit.as_ref().unwrap().passed,
        "spec": fit.surface.spec(), "quote_selection": selection,
        "quotes": fit.diagnostics.n_quotes, "evaluated": fit.diagnostics.quote_fit.n_evaluated_quotes,
    })
}

fn checks(chain: &OptionChain, original: &Fit) -> unfold_core::Result<Value> {
    let e = original.surface.expiry(0).unwrap();
    let fail = |change: fn(&mut OptionChain)| {
        let mut input = chain.clone();
        change(&mut input);
        error(unfold(&input))
    };
    let listed = original.surface.interpolate_expiry(e.maturity())?;
    // Invalid strings cannot reach typed core methods. Normalize the parser
    // failures to the public binding error shape.
    let invalid = |msg| Exn::new(UnfoldError::invalid_input(msg));
    let mut errors = json!({
        "badBasis": error(unfold_bindings::delta_basis("unknown").map_err(invalid)),
        "badEvaluateBasis": error(unfold_bindings::delta_basis("unknown").map_err(invalid)),
        "badKind": error(serde_json::from_value::<OptionKind>(json!("CALL"))
            .map_err(|_| invalid("kind must be 'call' or 'put'"))),
        "badDelta": error(e.smile_at_delta(Put, 0.25)),
        "zeroDualStrike": error(listed.dual_greeks(Call, 0.0)),
        "zeroMaturity": error(original.surface.carry().interpolate(0.0)),
        "nanMaturity": error(original.surface.interpolate_expiry(f64::NAN)),
        "pastLast": error(original.surface.interpolate_expiry(e.maturity() + 1.0)),
        "empty": fail(|c| c.expiries.clear()),
        "emptyExpiry": fail(|c| c.expiries[0].quotes.clear()),
        "noPairs": fail(|c| c.expiries[0].quotes.retain(|q| q.kind == Call)),
        "badTick": fail(|c| c.tick = 0.0),
        "crossed": fail(|c| c.expiries[0].quotes[4].bid = Some(4.01)),
        "missing": fail(|c| {
            c.expiries[0].quotes[2].bid = None;
            c.expiries[0].quotes[2].ask = None;
        }),
        "nonfinite": fail(|c| c.expiries[0].quotes[6].ask = Some(f64::NAN)),
        "duplicate": fail(|c| {
            let q = c.expiries[0].quotes[0].clone();
            c.expiries[0].quotes.push(q);
        }),
        "sameMaturity": fail(|c| {
            c.expiries.resize(3, c.expiries[0].clone());
            c.expiries[1].maturity = 0.1;
        }),
        "missingDeliveryAnchor": fail(|c| {
            c.spec = ContractSpec::linear_futures(European, PremiumStyle::Upfront);
            c.expiries.resize(3, c.expiries[0].clone());
            c.expiries[0].maturity = 0.5;
            c.expiries[1].maturity = 0.1;
            c.expiries[2].maturity = 0.75;
            for i in [0, 2] {
                c.expiries[i].delivery = Some("A".into());
                c.expiries[i].quotes.retain(|q| q.kind == Call);
            }
            c.expiries[1].delivery = Some("B".into());
        }),
        "badSpec": error(ContractSpec::try_new(American, UnderlyingKind::Spot, SettlementKind::Inverse, PremiumStyle::Upfront)),
        // At this strike, squaring the scaled spread underflows in the carry fit.
        "solver": fail(|c| c.expiries[0].quotes = vec![
            Quote::call(1e200, 1.0, 2.0), Quote::put(1e200, 1.0, 2.0),
        ]),
        "negativeStrike": error(e.price(Put, -1.0)),
        "infiniteStrike": error(e.price(Call, f64::INFINITY)),
        "badBatch": error(e.prices(&[(Call, 100.), (Put, -2.), (Call, -3.)])),
        "zeroIv": error(e.iv(0.0)),
        "negativeZeroIv": error(e.iv(-0.0)),
        "nanIv": error(e.iv(f64::NAN)),
        "badVariance": error(e.total_variance(-1.0)),
        "negativeVarianceLow": error(e.model_free_variance_in(-1.0..)),
        "negativeVarianceHigh": error(listed.model_free_variance_in(..-1.0)),
        "reversedVariance": error(e.model_free_variance_in(110.0..90.0)),
        "reversedListedVariance": error(listed.model_free_variance_in(110.0..90.0)),
        "tinyStrike": error(e.iv(f64::from_bits(1))),
    });
    errors
        .as_object_mut()
        .unwrap()
        .append(pricing::errors(e).as_object_mut().unwrap());
    let d = e.distribution();
    let view = d.normalized().condition(0.9..1.1)?.log_returns();
    let m = view.moments()?;
    let grid = [0.05, -0.03, 0.05];
    let mut statistics = vec![
        Some(view.mean()?),
        view.mode()?,
        Some(m.mean),
        Some(m.variance),
        m.skewness,
        m.excess_kurtosis,
    ];
    for batch in [
        view.densities(&grid),
        view.cdfs(&grid),
        view.probs_above(&grid),
    ] {
        statistics.extend(batch.into_iter().map(Some));
    }
    statistics.extend(view.quantiles(&grid));
    let edges = json!({
        "statistics":statistics,
        "smoothedWing": e.iv_smoothed(1.0)?,
        "ratioZeroPrices": e.pricer().normalized().prices(&[(Call, 0.), (Put, 0.)])?,
        "logAtForward": e.pricer().log_moneyness().price(Put, 0.)?,
        "zeroPrices": e.prices(&[(Call, 0.0), (Put, 0.0)])?,
        "repeats": e.prices(&[(Put, 100.), (Call, 95.), (Put, 100.)])?,
        "farIv": e.iv(1.0)?,
        "farVariance": e.total_variance(1.0)?,
        "quantiles": [d.quantile(0.), d.quantile(1.), d.quantile(-1.), d.quantile(f64::NAN)],
        "tails": [d.cdf(-1.), d.cdf(f64::INFINITY), d.prob_above(f64::NEG_INFINITY), d.density(0.), d.prob_between(102., 99.)],
        "rightTail": d.prob_above(400.),
        "nan": [d.cdf(f64::NAN).is_nan(), d.density(f64::NAN).is_nan(), d.prob_above(f64::NAN).is_nan(), d.prob_between(1., f64::NAN).is_nan()],
        "normalized": [d.normalized().cdf(1.0), d.normalized().density(1.0), d.normalized().quantile(0.8).unwrap()],
        "log": [d.log_returns().cdf(0.0), d.log_returns().density(0.0), d.log_returns().quantile(0.8).unwrap()],
    });
    let strikes = [1., 102.5, 400., 102.5];
    let selected = json!({
        "strike": strikes,
        "prob_above": strikes.map(|k| d.prob_above(k)),
        "total_variance": strikes.map(|k| e.total_variance(k)).into_iter().collect::<unfold_core::Result<Vec<_>>>()?,
        "cdf": strikes.map(|k| d.cdf(k)),
        "iv": strikes.map(|k| e.iv(k)).into_iter().collect::<unfold_core::Result<Vec<_>>>()?,
    });
    let mut delta = Vec::new();
    let mut theta = Vec::new();
    let mut sticky = Vec::new();
    let mut dual = Vec::new();
    for k in strikes {
        delta.push(e.black_greeks_with(Call, k, Spot)?.map(|g| g.delta));
        theta.push(e.black_greeks_with(Put, k, Spot)?.map(|g| g.theta));
        sticky.push(e.surface_greeks_with(Put, k, Spot)?.sticky_moneyness_delta);
        dual.push(e.dual_greeks(Call, k)?.gamma);
    }
    let mut edited = chain.clone();
    edited.expiries[0].quotes[4] = Quote::call(100.0, 4.30, 4.40);
    let fit = unfold(&edited)?;
    let updated = fit.surface.expiry(0).unwrap();
    let mut config = unfold_core::FitConfig {
        quote_selection: unfold_core::QuoteSelection::OtmOnly,
        run_audit: false,
        ..Default::default()
    };
    config.spline.max_intervals = 16;
    config.spline.anchor_weight = 2.0;
    let engine = unfold_core::Engine::new(config)?;
    let first = engine.fit(chain)?;
    let next = engine.fit_anchored(&edited, &first.surface)?;
    Ok(json!({
        "greeks": greeks!(e, original.surface.spec()),
        "greekGrid": {
            "strike": strikes, "black_call_delta": delta, "black_put_theta": theta,
            "sticky_moneyness_put_delta": sticky, "dual_gamma": dual,
        },
        "greekWings": {
            "black": e.black_greeks(Call, 1e100)?,
            "smile": e.smile_at_delta(Call, 1e-300)?,
            "strike": e.strike_for_delta(Call, 1e-300)?,
            "iv": e.iv_at_delta(Call, 1e-300)?,
        },
        "overrides": {
            "audit": next.audit,
            "standalone": unfold_core::audit_surface(&next.surface, None, 1e-6, 1e-3)?.shape,
            "selected": next.diagnostics.quote_fit.n_evaluated_quotes,
            "price": next.surface.expiry(0).unwrap().price(Call, 102.5)?,
            "score": unfold_core::score_quotes(&original.surface, &edited, 1e-4)?,
            "relaxed": unfold_core::score_quotes(&original.surface, &edited, 100.0)?,
        },
        "errors": errors,
        "edges": edges, "selected": selected, "editedSummary": summary(&fit),
        "edited": values(updated, 102.5)?,
        "plots": [plot(e)?, plot(updated)?],
    }))
}

fn snapshot_checks(surface: &Surface, chain: &OptionChain) -> unfold_core::Result<Value> {
    Ok(json!({
        "snapshot": surface.to_snapshot(),
        "audit": unfold_core::audit_surface(surface, Some(chain), 1e-6, 1e-3)?,
        "score": unfold_core::score_quotes(surface, chain, 1e-4)?,
    }))
}

fn scenario(name: &str, chain: &OptionChain) -> unfold_core::Result<Value> {
    let fit = unfold(chain)?;
    let mut expiries = Vec::new();
    for (i, e) in fit.surface.expiries().enumerate() {
        let strike = match name {
            "syn_american_discrete_div.json" if i == 0 => e.forward(),
            "syn_american_discrete_div.json" => 105.,
            "ext_5min_0dte.json" => e.forward(),
            _ if i % 2 == 0 => e.forward() * 1.025,
            _ => e.forward() * 0.975,
        };
        expiries.push(json!({
            "greeks": greeks!(e, fit.surface.spec()),
            "pricing": pricing::queries(e, strike)?,
            "maturity":e.maturity(), "label":e.label(), "values":values(e, e.forward())?,
        }));
    }
    let mut out = summary(&fit);
    out["restore"] = snapshot_checks(&fit.surface, chain)?;
    out["file"] = json!(name);
    out["carry"] = pricing::carry(fit.surface.carry());
    out["expiries"] = Value::Array(expiries);
    out["interpolatedVariance"] = json!(interpolated_variance(&fit.surface)?);
    Ok(out)
}

fn interpolation(spot: &Surface, futures: &Surface) -> unfold_core::Result<Value> {
    let event = &spot.carry().dividends().unwrap()[0];
    let between = (event.earliest + event.estimated_time) / 2.0;
    let sample = |t, dividends| -> unfold_core::Result<Value> {
        let query = CarryQuery {
            dividends,
            ..Default::default()
        };
        let point = spot.carry().interpolate_with(t, query)?;
        let e = spot.interpolate_expiry_with(t, query)?;
        assert_eq!(point, e.carry());
        let d = e.distribution();
        let log = d.log_returns().condition(-0.05..0.1)?;
        let k = 100.0;
        Ok(json!({
            "greeks": greeks!(e, spot.spec()),
            "carry": point, "call": e.european_price(Call, k)?, "put": e.european_price(Put, k)?,
            "iv": e.iv(k)?, "mean": d.mean()?, "moments": d.moments()?, "mode": d.mode()?,
            "cdf": d.cdf(k), "median": d.quantile(0.5), "quotedMass": d.quoted_mass(),
            "logMean": log.mean()?, "logCdf": log.cdf(0.0),
        }))
    };

    // The middle listed expiry belongs to B. A must blend its own outer expiries.
    let t = futures.carry().maturities()[1];
    let query = CarryQuery {
        delivery: Some("A"),
        ..Default::default()
    };
    let e = futures.interpolate_expiry_with(t, query)?;
    let rejected = |delivery| {
        let query = CarryQuery {
            delivery,
            ..Default::default()
        };
        json!({
            "carry": error(futures.carry().interpolate_with(t, query)),
            "expiry": error(futures.interpolate_expiry_with(t, query)),
        })
    };
    Ok(json!({
        "smooth": sample(between, DividendPolicy::Smooth)?,
        "discrete": sample(between, DividendPolicy::DiscreteAtEstimatedTime)?,
        "short": sample(spot.carry().maturities()[0] / 2.0, DividendPolicy::Smooth)?,
        "futures": {
            "greeks": greeks!(e, futures.spec()),
            "unsupportedBasis": error(e.black_greeks_with(Call, 1e100, Spot)),
            "unsupportedEvaluateBasis": error(futures.expiry(0).unwrap().black_greeks_with(Call, 1., Spot)),
            "delivery": e.delivery(), "carry": futures.carry().interpolate_with(t, query)?,
            "expiry": e.carry(), "missing": rejected(None), "unknown": rejected(Some("unknown")),
        },
    }))
}

fn fixtures(oracle: &mut Value) -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let read = |path| -> Result<Value, Box<dyn std::error::Error>> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    };
    let input = |name: &str| -> Result<OptionChain, Box<dyn std::error::Error>> {
        Ok(serde_json::from_value(
            read(dir.join(name))?["input"].take(),
        )?)
    };
    let spot = input("syn_american_discrete_div.json")?;
    let mut futures = input("syn_futures_style_margin.json")?;
    futures.spec = ContractSpec::linear_futures(European, PremiumStyle::Upfront);
    for (expiry, delivery) in futures.expiries.iter_mut().zip(["A", "B", "A"]) {
        expiry.delivery = Some(delivery.into());
    }
    oracle["interpolation"] = interpolation(&unfold(&spot)?.surface, &unfold(&futures)?.surface)?;
    oracle["interpolationInputs"] = json!({ "spot": spot, "futures": futures });

    let manifest = read(dir.join("manifest.json"))?;
    let mut cases = Vec::new();
    for entry in manifest["fixtures"].as_array().unwrap() {
        let file = entry["file"].as_str().unwrap();
        let chain = input(file)?;
        cases.push(scenario(file, &chain).map_err(|e| format!("{file}: {e:?}"))?);
        if file == "syn_crypto_inverse_pure.json" {
            oracle["sparse"] = json!(pricing::sparse_forwards(chain)?);
        }
    }
    oracle["fixtures"] = Value::Array(cases);
    Ok(())
}

// Complete the two contract combinations absent from the repository fixtures.
fn american_futures() -> unfold_core::Result<Vec<Value>> {
    let mut cases = Vec::new();
    for (name, style) in [
        ("American futures, upfront", PremiumStyle::Upfront),
        ("American futures, daily margin", PremiumStyle::FuturesStyle),
    ] {
        let mut chain = quickstart();
        chain.spec = ContractSpec::linear_futures(American, style);
        chain.expiries[0].public_forward = Some(100.0);
        chain.expiries[0].label = Some("90天合约".into());
        let mut case = scenario(name, &chain)?;
        case["input"] = json!(chain);
        case["generated"] = json!(true);
        cases.push(case);
    }
    Ok(cases)
}

fn rejected_specs() -> Vec<Value> {
    let mut rejected = Vec::new();
    for exercise in [European, American] {
        for underlying in [UnderlyingKind::Spot, UnderlyingKind::Futures] {
            for settlement in [SettlementKind::Linear, SettlementKind::Inverse] {
                for premium_style in [PremiumStyle::Upfront, PremiumStyle::FuturesStyle] {
                    let spec =
                        ContractSpec::try_new(exercise, underlying, settlement, premium_style);
                    if spec.is_err() {
                        rejected.push(json!({
                            "spec": { "exercise": exercise, "underlying": underlying,
                                      "settlement": settlement, "premium_style": premium_style },
                            "error": error(spec),
                        }));
                    }
                }
            }
        }
    }
    rejected
}

fn main() {
    let chain = quickstart();
    let fit = unfold(&chain).expect("native Quick start");
    let e = fit.surface.expiry(0).unwrap();
    let mut oracle = json!({
        "input":chain, "strike":102.5, "values":values(e, 102.5).unwrap(),
        "status":fit.diagnostics.solver_status, "passed":fit.audit.as_ref().unwrap().passed,
    });
    if std::env::args().any(|arg| arg == "--checks") {
        oracle["target"] = json!(format!(
            "{}-{}",
            std::env::consts::ARCH,
            std::env::consts::OS
        ));
        oracle["restore"] = snapshot_checks(&fit.surface, &chain).unwrap();
        oracle["summary"] = summary(&fit);
        oracle["interpolatedVariance"] = json!(interpolated_variance(&fit.surface).unwrap());
        oracle["checks"] = checks(&chain, &fit).unwrap();
        oracle["carry"] = pricing::carry(fit.surface.carry());
        oracle["pricing"] = pricing::queries(e, 102.5).unwrap();
        fixtures(&mut oracle).unwrap();
        oracle["additional"] = json!(american_futures().unwrap());
        oracle["rejected"] = json!(rejected_specs());
    }
    println!("{oracle}");
}
