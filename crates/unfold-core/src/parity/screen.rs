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

//! Pre-screen American option quotes and seed carry before joint spline calibration.

use std::borrow::Cow;

use unfold_math::BinaryScale;
use unfold_math::scaled_product;

use crate::book::Contrast;
use crate::contract::OptionKind;
use crate::contract::QuoteSelection;
use crate::ir::carry::Carry;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::Row;
use crate::parity::config::CarryConfig;
use crate::parity::estimate::ParitySolver;
use crate::parity::estimate::american_seed;
use crate::parity::estimate::american_seed_with_plateaus;
use crate::parity::estimate::plateaus as detect_plateaus;
use crate::pricing::carry::ExercisePlateau;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;

/// Pre-screened chain, initial carry curve, and exercise-plateau windows for direct American fits.
pub(crate) struct ScreenedCarry<'a> {
    pub(crate) working: Cow<'a, PreparedChain<'a>>,
    pub(crate) carry: Carry,
    pub(crate) plateaus: Vec<ExercisePlateau>,
}

impl ParitySolver<'_> {
    pub(crate) fn screen_american<'chain>(
        &self,
        chain: &'chain PreparedChain<'chain>,
        quote_selection: QuoteSelection,
    ) -> Result<ScreenedCarry<'chain>> {
        screen_american(chain, self.cfg, quote_selection)
    }
}

fn screen_american<'a>(
    chain: &'a PreparedChain<'a>,
    cfg: &CarryConfig,
    quote_selection: QuoteSelection,
) -> Result<ScreenedCarry<'a>> {
    if chain.spec.is_futures_style_margin() {
        let carry = american_seed(chain, cfg, false, None)?;
        return Ok(ScreenedCarry {
            working: Cow::Borrowed(chain),
            carry,
            plateaus: Vec::new(),
        });
    }
    // Before the forward is known, only pairs are unconditionally eligible
    // under explicit OTM selection. Unpaired asks must not bias that seed.
    let otm = quote_selection == QuoteSelection::OtmOnly;
    let eligible = |i: usize| !otm || chain.has_parity_pair(&chain.rows[i]);
    let mut book = screened(chain.clone(), cfg, eligible)?;
    if book.spec.is_american() && !book.spec.is_futures() && book.expiries.len() > 1 {
        let spot_ref = book.spot_ref;
        let refuted = match spot_ref {
            Some(s) if otm => exercise_refutes(&screened(chain.clone(), cfg, |_| true)?, s),
            Some(s) => exercise_refutes(&book, s),
            None => false,
        };
        if refuted {
            book.spot_ref = None;
        }
    }
    let (mut carry, mut plateaus) = american_seed_with_plateaus(&book, cfg, otm, None)?;
    // Each broken pair can exclude an ask that shielded another bid.
    if otm && book.rows.iter().any(|r| !book.has_parity_pair(r)) {
        let count = |book: &PreparedChain<'_>| book.pairs.iter().map(Vec::len).collect::<Vec<_>>();
        let mut pairs = count(&book);
        loop {
            let selected = book.selected_rows(&carry.f, quote_selection);
            book = screened(book, cfg, |i| selected[i])?;
            let remaining = count(&book);
            if remaining == pairs {
                if book.spec.is_american()
                    && !book.spec.is_futures()
                    && book.expiries.len() >= 3
                    && book.spot_ref.is_some()
                {
                    plateaus = detect_plateaus(&book, cfg, otm)?;
                }
                break;
            }
            (carry, plateaus) =
                american_seed_with_plateaus(&book, cfg, otm, Some((&carry, &pairs)))?;
            pairs = remaining;
        }
    }
    Ok(ScreenedCarry {
        working: Cow::Owned(book),
        carry,
        plateaus,
    })
}

// Allow for small timing differences between feeds when two ticks are tiny relative to spot.
const EXERCISE_REFUTATION_REL_TOL: f64 = 2e-4;

// A single bad strike can recur across expiries. Require independent
// immediate-exercise violations in the same direction.
fn exercise_refutes(chain: &PreparedChain<'_>, spot: f64) -> bool {
    [OptionKind::Call, OptionKind::Put].into_iter().any(|kind| {
        let mut breaches = chain.rows.iter().filter(|r| {
            r.kind == kind
                && r.raw_spread().is_some_and(|q| {
                    let scale = BinaryScale::from_max([spot, r.strike, q.ask.0, r.tick]);
                    let s = scale.normalize(spot);
                    let k = scale.normalize(r.strike);
                    let ask = scale.normalize(q.ask.0);
                    let tick = scale.normalize(r.tick);
                    let tolerance = (2. * tick).max(EXERCISE_REFUTATION_REL_TOL * s);
                    kind.intrinsic(s, k) > ask + tolerance
                })
        });
        breaches
            .next()
            .is_some_and(|first| breaches.any(|r| r.strike != first.strike))
    })
}

fn screened<'a>(
    mut book: PreparedChain<'a>,
    cfg: &CarryConfig,
    eligible: impl Fn(usize) -> bool,
) -> Result<PreparedChain<'a>> {
    for (j, e) in book.expiries.iter().enumerate() {
        let max_d = cfg
            .discount_bounds(book.spec, e.maturity, e.public_forward.is_some())
            .at_expiries([e.input_index])?
            .hi();
        let slope_bound = max_d.max(1.);
        let rows = e.rows.clone().filter(|&i| eligible(i)).collect::<Vec<_>>();
        let futures = book.spec.is_futures();
        let scores = (!futures).then(|| Contrast::for_expiry(&book, j));
        let excess = |k: usize| scores.as_ref().map_or(0., |v| v[k - e.rows.start].excess);
        let paired = |book: &PreparedChain<'_>, i: usize| {
            !futures
                && book.rows[i].raw_spread().is_some()
                && book.rows[i]
                    .opposite
                    .is_some_and(|o| book.rows[o].raw_spread().is_some())
        };
        let break_pair = |rows: &mut [Row], idx: usize| {
            if let Some(other) = rows[idx].opposite.take() {
                rows[other].opposite = None;
            }
        };

        // Remove impossible one-sided asks before they can break neighboring bid
        // chords. Positive parity excess implicates a rich bid.
        let bid_witnesses: Vec<_> = rows
            .iter()
            .copied()
            .filter(|&k| book.rows[k].raw_spread().is_some() && excess(k) <= 0.)
            .collect();
        let drop_asks: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| {
                let r = &book.rows[i];
                if r.raw_spread().is_some() {
                    return false;
                }
                impossible_ask(r, bid_witnesses.iter().map(|&k| &book.rows[k]), slope_bound)
            })
            .collect();

        for i in drop_asks {
            book.rows[i].ask = None;
            break_pair(&mut book.rows, i);
        }
        // Negative excess implicates a cheap ask. Against a complete
        // pair, let unpaired witnesses establish only monotonicity.
        let witnesses: Vec<_> = rows
            .iter()
            .copied()
            .filter(|&k| book.rows[k].ask.is_some() && excess(k) >= 0.)
            .collect();
        let drop_bids: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| {
                let r = &book.rows[i];
                let protect = paired(&book, i);
                let bid = r.bid.map_or(0., |b| b.0);
                let others = witnesses
                    .iter()
                    .filter(|&&k| {
                        let wk = &book.rows[k];
                        !protect
                            || paired(&book, k)
                            || wk.ask.is_some_and(|a| {
                                r.kind.intrinsic(wk.strike, r.strike) == 0. && a.0 < bid
                            })
                    })
                    .map(|&k| &book.rows[k]);
                impossible_bid(r, others, slope_bound)
            })
            .collect();

        for i in drop_bids {
            book.rows[i].bid = None;
            break_pair(&mut book.rows, i);
        }
        book.pairs[j].retain(|p| book.rows[p.call].opposite.is_some());
    }
    Ok(book)
}

// Symmetric counterpart to `impossible_bid`: a single rich bid cannot establish
// a lower bound; require two independent neighboring bids whose vertical lower
// bounds `bid(K') - max_d * intrinsic(K, K')` both strictly exceed `ask`.
fn impossible_ask<'a>(r: &Row, others: impl Iterator<Item = &'a Row>, max_d: f64) -> bool {
    let Some(ask) = r.ask.map(|p| p.0) else {
        return false;
    };
    let width = r.raw_spread().map_or(0., |s| s.width());
    others
        .filter(|q| {
            q.kind == r.kind
                && q.strike != r.strike
                && q.bid.is_some_and(|bid| {
                    let scale =
                        BinaryScale::from_max([r.strike, q.strike, ask, bid.0, r.tick, width]);
                    let ask = scale.normalize(ask);
                    let bid = scale.normalize(bid.0);
                    let slack = 4. * scale.normalize(r.tick) + scale.normalize(width);
                    let step = r
                        .kind
                        .intrinsic(scale.normalize(r.strike), scale.normalize(q.strike));
                    ask + slack < bid - max_d * step
                })
        })
        .nth(1)
        .is_some()
}

// A single cheap ask cannot establish the vertical bound. The chord
// independently needs an ask on each side of the strike.
fn impossible_bid<'a>(r: &Row, others: impl Iterator<Item = &'a Row>, max_d: f64) -> bool {
    let Some(spread) = r.raw_spread() else {
        return false;
    };
    let scale = BinaryScale::from_max([r.strike, spread.ask.0, r.tick]);
    let r_strike = scale.normalize(r.strike);
    let [mut first, mut second] = [f64::INFINITY; 2];
    let (mut left, mut right) = (None, None);
    for q in others {
        let Some(ask) = q.ask.map(|p| p.0) else {
            continue;
        };
        if q.kind != r.kind || q.strike == r.strike {
            continue;
        }
        let q_ask = scale.normalize(ask);
        let q_strike = scale.normalize(q.strike);
        let bound = q_ask + max_d * r.kind.intrinsic(q_strike, r_strike);
        second = second.min(first.max(bound));
        first = first.min(bound);
        if q.strike < r.strike {
            if left.is_none_or(|(k, _)| q.strike > k) {
                left = Some((q.strike, ask));
            }
        } else if right.is_none_or(|(k, _)| q.strike < k) {
            right = Some((q.strike, ask));
        }
    }
    let chord = left.zip(right).map_or(f64::INFINITY, |((a, p), (b, q))| {
        let raw = if q == p {
            p
        } else {
            let span = b - a;
            scaled_product(&[p, b - r.strike], &[span])
                + scaled_product(&[q, r.strike - a], &[span])
        };
        scale.normalize(raw)
    });
    let slack = 4. * scale.normalize(r.tick) + scale.normalize(spread.width());
    scale.normalize(spread.bid.0) > second.min(chord) + slack
}

#[cfg(test)]
mod tests;
