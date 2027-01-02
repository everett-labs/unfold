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

//! Crate-internal test helpers shared across unit test modules.

use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use serde::Deserialize;

use crate::Surface;
use crate::book::ExpiryQuotes;
use crate::book::OptionChain;
use crate::book::Quote;
use crate::contract::ContractSpec;
use crate::contract::ExerciseStyle::American;
use crate::contract::OptionKind;
use crate::contract::OptionKind::Call;
use crate::contract::OptionKind::Put;
use crate::contract::PremiumStyle;
use crate::contract::PremiumStyle::Upfront;
use crate::ir::carry::Carry;
use crate::support::error::Result;

// Fixtures and fit checks

// Share the same one-call pilot across the reliability and screening tests.
pub(crate) static CALL_PILOT: LazyLock<Surface> = LazyLock::new(|| {
    let quotes = vec![Quote::call(100., 3.95, 4.05)];
    let input = american_futures(Upfront, 0.01, quotes);
    crate::unfold(&input).unwrap().surface
});

pub(crate) fn load_fixture(name: &str) -> OptionChain {
    #[derive(Deserialize)]
    struct Fixture {
        input: OptionChain,
    }

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(format!("{name}.json"));
    let data = fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    serde_json::from_slice::<Fixture>(&data)
        .unwrap_or_else(|e| panic!("parse {path:?}: {e}"))
        .input
}

pub(crate) fn audited(input: &OptionChain) -> Result<Surface> {
    let fit = crate::unfold(input)?;
    assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
    Ok(fit.surface)
}

pub(crate) fn check_prices(input: &OptionChain, surface: &Surface) -> Result<()> {
    for (j, e) in input.expiries.iter().enumerate() {
        let pricer = surface.expiry(j).unwrap().pricer();
        for q in &e.quotes {
            let price = pricer.price(q.kind, q.strike)?;
            let tick = q.tick.unwrap_or(input.tick);
            assert!(
                q.bid.is_none_or(|b| price >= b - tick) && q.ask.is_none_or(|a| price <= a + tick),
                "{j} {q:?}: {price}"
            );
        }
    }
    Ok(())
}

pub(crate) fn cash_error(surface: &Surface) -> f64 {
    let events = surface.carry().dividends().unwrap();
    assert_eq!(events.len(), 1, "{events:?}");
    let event = &events[0];
    assert_eq!((event.earliest, event.latest), (0.1, 0.3));
    (event.present_value - 4. * (-0.05_f64 * 0.2).exp()).abs()
}

// Quote and chain builders

pub(crate) fn quoted(kind: OptionKind, k: f64, bid: f64, ask: f64) -> Quote {
    match kind {
        Call => Quote::call(k, bid, ask),
        Put => Quote::put(k, bid, ask),
    }
}

pub(crate) fn spread(kind: OptionKind, k: f64, mid: f64, half: f64, min_bid: f64) -> Quote {
    if mid > half + min_bid {
        quoted(kind, k, mid - half, mid + half)
    } else {
        Quote::ask_only(kind, k, mid + half)
    }
}

pub(crate) fn pair(k: f64, call: f64, put: f64, half: f64) -> [Quote; 2] {
    [
        Quote::call(k, call - half, call + half),
        Quote::put(k, put - half, put + half),
    ]
}

pub(crate) fn widen(expiries: &mut [ExpiryQuotes], half: f64, tick: f64) {
    for q in expiries.iter_mut().flat_map(|e| &mut e.quotes) {
        if let (Some(b), Some(a)) = (q.bid, q.ask) {
            let mid = b.midpoint(a);
            q.bid = Some((mid - half).max(tick));
            q.ask = Some(mid + half);
        }
    }
}

pub(crate) fn paired_expiry(
    t: f64,
    strikes: impl IntoIterator<Item = f64>,
    quote: impl Fn(OptionKind, f64) -> Quote,
) -> ExpiryQuotes {
    let mut quotes = vec![];
    for k in strikes {
        quotes.extend([quote(Call, k), quote(Put, k)]);
    }
    ExpiryQuotes::new(t, quotes)
}

pub(crate) fn american_futures(style: PremiumStyle, tick: f64, quotes: Vec<Quote>) -> OptionChain {
    let mut expiry = ExpiryQuotes::new(1., quotes);
    expiry.public_forward = Some(100.);
    OptionChain::new(
        ContractSpec::linear_futures(American, style),
        tick,
        vec![expiry],
    )
}

pub(crate) fn american_spot(spot: f64, expiries: Vec<ExpiryQuotes>) -> OptionChain {
    let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, expiries);
    chain.spot_ref = Some(spot);
    chain
}

pub(crate) fn exercise_plateau_chain(bid: f64, ask: f64) -> OptionChain {
    let books = [(0.25, -0.5), (0.5, 0.), (0.75, 0.)].map(|(t, extra)| {
        let mut quotes = vec![Quote::call(100., bid, ask), Quote::put(100., bid, ask)];
        for (k, mid) in [(80., 20.8 + extra), (90., 10.9 + extra)] {
            quotes.push(Quote::call(k, mid - 0.01, mid + 0.01));
            quotes.push(Quote::put(200. - k, mid - 0.01, mid + 0.01));
        }
        ExpiryQuotes::new(t, quotes)
    });
    american_spot(100., books.into())
}

pub(crate) fn american_spot_chain_at_rate(
    times: &[f64],
    q: f64,
    cash: &[(f64, f64)],
    rate: f64,
) -> OptionChain {
    let market = CrrMarket {
        spot: 100.,
        rate,
        yield_rate: q,
        sigma: 0.2,
        cash,
    };
    let strikes = (88..=112).step_by(2).map(f64::from);
    let expiries = market.expiries(times, strikes, 0.005, 0.01);
    american_spot(market.spot, expiries)
}

// Reference binomial trees

pub(crate) struct CrrMarket<'a> {
    pub spot: f64,
    pub rate: f64,
    pub yield_rate: f64,
    pub sigma: f64,
    pub cash: &'a [(f64, f64)],
}

impl CrrMarket<'_> {
    pub(crate) fn expiries(
        &self,
        times: &[f64],
        strikes: impl Iterator<Item = f64> + Clone,
        half: f64,
        wing: f64,
    ) -> Vec<ExpiryQuotes> {
        times
            .iter()
            .map(|&t| {
                paired_expiry(t, strikes.clone(), |kind, k| {
                    let v = self.price(kind, k, t);
                    if v > half {
                        quoted(kind, k, v - half, v + half)
                    } else {
                        Quote::ask_only(kind, k, v + wing)
                    }
                })
            })
            .collect()
    }

    // Parity fixtures exercise after cash has left the tree on the ex-date.
    pub(crate) fn ex_cash_price(&self, kind: OptionKind, k: f64, t: f64, steps: usize) -> f64 {
        let dt = t / steps as f64;
        let up = (self.sigma * dt.sqrt()).exp();
        let p = (((self.rate - self.yield_rate) * dt).exp() - up.recip()) / (up - up.recip());
        let cash = |time: f64| {
            self.cash
                .iter()
                .filter(|&&(ex, _)| time < ex && ex < t)
                .map(|&(ex, v)| v * (-self.rate * (ex - time)).exp())
                .sum::<f64>()
        };
        let start = self.spot - cash(0.);
        rollback(
            steps,
            p,
            (-self.rate * dt).exp(),
            up * up,
            |i| (start * up.powi(-(i as i32)), cash(i as f64 * dt)),
            |node, pv| exercise_value(kind, node + pv, k),
        )
    }

    // Restore escrowed cash before exercise, including at the ex-date node.
    pub(crate) fn price(&self, kind: OptionKind, k: f64, t: f64) -> f64 {
        let n = 600;
        let dt = t / n as f64;
        let u = (self.sigma * dt.sqrt()).exp();
        let d = 1. / u;
        let p = (((self.rate - self.yield_rate) * dt).exp() - d) / (u - d);
        let discount = (-self.rate * dt).exp();
        let cash = |i: usize| {
            let time = i as f64 * dt;
            self.cash
                .iter()
                .filter(|&&(ex, _)| ex <= t && ex + dt * 0.5 >= time)
                .map(|&(ex, v)| v * (-self.rate * (ex - time)).exp())
                .sum::<f64>()
        };
        let start = self.spot - cash(0);
        rollback(
            n,
            p,
            discount,
            u / d,
            |i| (start * d.powi(i as i32), cash(i)),
            |s, remaining| exercise_value(kind, s + remaining, k),
        )
    }
}

pub(crate) fn futures_price(
    kind: OptionKind,
    k: f64,
    forward: f64,
    steps: usize,
    up: f64,
    discount: f64,
) -> f64 {
    rollback(
        steps,
        1. / (1. + up),
        discount,
        up * up,
        |i| (forward * up.powi(-(i as i32)), 0.),
        |f, _| exercise_value(kind, f, k),
    )
}

pub(crate) fn binomial_futures_expiry(
    forward: f64,
    rate: f64,
    sigma: f64,
    steps: usize,
    dt: f64,
    strikes: impl IntoIterator<Item = f64>,
    widths: (f64, f64),
) -> ExpiryQuotes {
    let up = (sigma * dt.sqrt()).exp();
    let discount = (-rate * dt).exp();
    let (half, min_bid) = widths;
    paired_expiry(steps as f64 * dt, strikes, |kind, k| {
        let mid = futures_price(kind, k, forward, steps, up, discount);
        spread(kind, k, mid, half, min_bid)
    })
}

// Synthetic carry rows

#[derive(Debug, Clone, Copy)]
pub(crate) struct CarryRow {
    pub maturity: f64,
    pub delivery: Option<&'static str>,
    pub forward: f64,
    pub discount_factor: f64,
    pub dividend_pv_step: Option<f64>,
    pub dividend_ex_time: Option<f64>,
}

pub(crate) fn carry_row(
    t: f64,
    f: f64,
    d: f64,
    payment_pv: Option<f64>,
    ex_time: Option<f64>,
) -> CarryRow {
    CarryRow {
        maturity: t,
        delivery: None,
        forward: f,
        discount_factor: d,
        dividend_pv_step: payment_pv,
        dividend_ex_time: ex_time,
    }
}

pub(crate) fn test_carry(
    spec: ContractSpec,
    spot: Option<f64>,
    rows: &[CarryRow],
) -> Result<Carry> {
    Carry::from_test_rows(spec, spot, rows)
}

// The reference trees share rollback, but differ in drift, node spacing
// arithmetic and when cash is restored for exercise.
fn rollback(
    steps: usize,
    p: f64,
    discount: f64,
    ratio: f64,
    level: impl Fn(usize) -> (f64, f64),
    exercise: impl Fn(f64, f64) -> f64,
) -> f64 {
    let mut values = vec![0.; steps + 2];
    for i in (0..=steps).rev() {
        let (mut node, cash) = level(i);
        for j in 0..=i {
            let hold = discount * (p * values[j + 1] + (1. - p) * values[j]);
            values[j] = hold.max(exercise(node, cash));
            node *= ratio;
        }
    }
    values[0]
}

fn exercise_value(kind: OptionKind, spot: f64, k: f64) -> f64 {
    match kind {
        Call => spot - k,
        Put => k - spot,
    }
}
