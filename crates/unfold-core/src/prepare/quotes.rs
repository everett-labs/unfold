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

//! Option chain validation, maturity sorting, strike pairing, and quote selection.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;

use crate::ir::chain::DeliveryCalendar;
use crate::ir::chain::MAX_EXPIRIES;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::PreparedExpiry;
use crate::ir::chain::Row;
use crate::ir::chain::StrikePair;
use crate::ir::chain::same_maturity;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::OptionKind;
use crate::ir::contract::QuoteSelection;
use crate::ir::prices::RawPrice;
use crate::prepare::ExpiryQuotes;
use crate::prepare::OptionChain;
use crate::prepare::priors::prepare_declared_dividends;
use crate::prepare::priors::prepare_rates;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::UnfoldError;
use crate::support::parallel::ScheduleOrder;
use crate::support::parallel::available_workers;
use crate::support::parallel::try_map_indices;

// Keep both legs of executable carry pairs even for an OTM-only fit.
pub(crate) fn is_selected(
    chain: &PreparedChain<'_>,
    row: &Row,
    forward: f64,
    selection: QuoteSelection,
) -> bool {
    (row.bid.is_some() || row.ask.is_some())
        && (selection != QuoteSelection::OtmOnly
            || row.kind.is_otm(row.strike / forward)
            || chain.has_parity_pair(row))
}

pub(crate) fn selected_rows(
    chain: &PreparedChain<'_>,
    forwards: &[f64],
    selection: QuoteSelection,
) -> Vec<bool> {
    chain
        .expiry_rows()
        .enumerate()
        .flat_map(|(j, rows)| {
            chain.rows[rows]
                .iter()
                .map(move |r| is_selected(chain, r, forwards[j], selection))
        })
        .collect()
}

/// Expiries are independent until the joint solve. Schedule longer
/// maturities first and restore input order, including the first error.
pub(crate) fn map_expiries<T: Send>(
    chain: &PreparedChain<'_>,
    f: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let n = chain.expiries.len();
    try_map_indices(n, worker_count(chain, n), ScheduleOrder::Reverse, f)
}

pub(crate) fn worker_count(chain: &PreparedChain<'_>, n: usize) -> usize {
    if n < 4 || !chain.spec.is_american() {
        return 1;
    }
    available_workers(n)
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn validate_terms(expiry: &ExpiryQuotes, j: usize, spec: ContractSpec) -> Result<()> {
    if !positive(expiry.maturity) || expiry.public_forward.is_some_and(|v| !positive(v)) {
        exn::bail!(UnfoldError::invalid_input(format!(
            "expiries[{j}]: maturity and any supplied forward must be finite and positive"
        )));
    }

    if let Some(id) = &expiry.delivery {
        if !spec.is_futures() || id.trim().is_empty() {
            exn::bail!(UnfoldError::invalid_input(format!(
                "expiries[{j}]: delivery requires a futures contract and a nonblank identifier"
            )));
        }
    }

    if expiry.public_forward.is_some() && !(spec.is_futures() || spec.is_inverse()) {
        exn::bail!(UnfoldError::invalid_input(format!(
            "expiries[{j}]: public_forward requires futures or inverse settlement"
        )));
    }

    Ok(())
}

fn validate_quotes(expiry: &ExpiryQuotes, j: usize) -> Result<()> {
    if expiry.quotes.is_empty() {
        exn::bail!(UnfoldError::invalid_input(format!(
            "expiries[{j}]: no quotes"
        )));
    }

    let mut contracts = HashSet::with_capacity(expiry.quotes.len());
    for (i, quote) in expiry.quotes.iter().enumerate() {
        let invalid = |reason: &str| {
            UnfoldError::invalid_input(format!(
                "expiries[{j}].quotes[{i}] ({:?}, strike {}): {reason}",
                quote.kind, quote.strike
            ))
        };
        if !positive(quote.strike) || quote.tick.is_some_and(|v| !positive(v)) {
            exn::bail!(invalid("strike and tick must be finite and positive"));
        }
        if quote.bid.is_none() && quote.ask.is_none() {
            exn::bail!(invalid("missing both bid and ask"));
        }
        if quote.bid.is_some_and(|v| !positive(v)) || quote.ask.is_some_and(|v| !positive(v)) {
            exn::bail!(invalid("supplied bid and ask must be finite and positive"));
        }
        if matches!((quote.bid, quote.ask), (Some(bid), Some(ask)) if bid > ask) {
            exn::bail!(invalid("bid exceeds ask"));
        }
        if !contracts.insert((quote.strike.to_bits(), quote.kind)) {
            exn::bail!(invalid("duplicate contract"));
        }
    }

    Ok(())
}

impl OptionChain {
    /// Assemble a snapshot. [`unfold`](crate::unfold) validates it before fitting.
    pub fn new(spec: ContractSpec, tick: f64, expiries: Vec<ExpiryQuotes>) -> Self {
        Self {
            spec,
            tick,
            spot_ref: None,
            label: None,
            rate_curve: Vec::new(),
            declared_dividends: Vec::new(),
            expiries,
        }
    }

    /// Check structure, contract uniqueness and quote validity. A valid snapshot
    /// may still lack enough bid/ask pairs for a fit.
    pub fn validate(&self) -> Result<()> {
        let sorted = self.validated_expiries()?;
        prepare_rates(self.spec, &self.rate_curve)?;
        prepare_declared_dividends(self.spec, &sorted, &self.declared_dividends)?;
        Ok(())
    }

    /// Validate a separate snapshot before comparing it to a fitted surface.
    pub(crate) fn prepare_for(&self, spec: ContractSpec) -> Result<PreparedChain<'_>> {
        if self.spec != spec {
            exn::bail!(UnfoldError::invalid_input(
                "the chain and surface must have the same ContractSpec"
            ));
        }
        self.prepare()
    }

    pub(crate) fn prepare(&self) -> Result<PreparedChain<'_>> {
        let sorted = self.validated_expiries()?;
        let rate_curve = prepare_rates(self.spec, &self.rate_curve)?;
        let declared_dividends =
            prepare_declared_dividends(self.spec, &sorted, &self.declared_dividends)?;
        let mut rows = Vec::with_capacity(sorted.iter().map(|(_, e)| e.quotes.len()).sum());
        let mut pairs = Vec::with_capacity(sorted.len());
        let mut expiries = Vec::with_capacity(sorted.len());
        for ((input_index, expiry), declared_dividend) in sorted.into_iter().zip(declared_dividends)
        {
            let start = rows.len();
            // Positive finite strikes sort in the same order as their unsigned bits.
            let mut by_strike = BTreeMap::new();
            for quote in &expiry.quotes {
                if quote.has_bid_and_ask() || self.spec.is_american() {
                    let (call, put) = by_strike
                        .entry(quote.strike.to_bits())
                        .or_insert((None, None));
                    match quote.kind {
                        OptionKind::Call => *call = Some(rows.len()),
                        OptionKind::Put => *put = Some(rows.len()),
                    }
                }
                rows.push(Row {
                    strike: quote.strike,
                    kind: quote.kind,
                    bid: quote.bid.map(RawPrice::new),
                    ask: quote.ask.map(RawPrice::new),
                    tick: quote.tick.unwrap_or(self.tick),
                    opposite: None,
                });
            }
            let complete = by_strike.into_iter().filter_map(|(strike, (call, put))| {
                let (call, put) = (call?, put?);
                rows[call].opposite = Some(put);
                rows[put].opposite = Some(call);
                if self.spec.is_futures_style_margin()
                    && (rows[call].raw_spread().is_none() || rows[put].raw_spread().is_none())
                {
                    return None;
                }
                Some(StrikePair {
                    strike: f64::from_bits(strike),
                    call,
                    put,
                })
            });
            pairs.push(complete.collect());
            expiries.push(PreparedExpiry {
                maturity: expiry.maturity,
                label: expiry.label.as_deref(),
                delivery: expiry.delivery.as_deref(),
                public_forward: expiry.public_forward,
                declared_dividend,
                rows: start..rows.len(),
                input_index,
            });
        }
        Ok(PreparedChain {
            calendar: DeliveryCalendar::new(self.spec, &expiries),
            expiries,
            rows,
            pairs,
            spec: self.spec,
            spot_ref: self.spot_ref,
            rate_curve,
        })
    }

    fn validated_expiries(&self) -> Result<Vec<(usize, &ExpiryQuotes)>> {
        if self.expiries.is_empty() {
            exn::bail!(UnfoldError::insufficient_quotes("empty option chain"));
        }
        if self.expiries.len() > MAX_EXPIRIES {
            exn::bail!(UnfoldError::invalid_input(format!(
                "too many expiries (maximum {MAX_EXPIRIES})"
            )));
        }
        if !positive(self.tick) || self.spot_ref.is_some_and(|v| !positive(v)) {
            exn::bail!(UnfoldError::invalid_input(
                "tick and any supplied spot_ref must be finite and positive"
            ));
        }

        // Validate in input order. Carry the original indices through sorting
        // so even duplicate maturities point back to the caller's snapshot.
        let mut labels = HashMap::new();
        let mut sorted = Vec::with_capacity(self.expiries.len());
        for (j, expiry) in self.expiries.iter().enumerate() {
            validate_terms(expiry, j, self.spec).at_expiries([j])?;
            if let Some(label) = &expiry.label {
                let first = labels.insert(label, j);
                if label.trim().is_empty() || first.is_some() {
                    exn::bail!(
                        UnfoldError::invalid_input(format!(
                            "expiries[{j}]: empty or repeated expiry label {label:?}"
                        ))
                        .with_expiry_indices(first.into_iter().chain([j]))
                    );
                }
            }
            validate_quotes(expiry, j).at_expiries([j])?;
            sorted.push((j, expiry));
        }
        sorted.sort_by(|(_, a), (_, b)| a.maturity.total_cmp(&b.maturity));
        for pair in sorted.windows(2) {
            let (i, a) = pair[0];
            let (j, b) = pair[1];
            if same_maturity(a.maturity, b.maturity) {
                exn::bail!(
                    UnfoldError::invalid_input(format!(
                        "expiries[{i}] and expiries[{j}] have indistinguishable maturities"
                    ))
                    .with_expiry_indices([i, j])
                );
            }
        }
        Ok(sorted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExerciseStyle;
    use crate::PremiumStyle;
    use crate::Quote;

    #[test]
    fn delivery_blocks_preserve_quote_identity_after_maturity_sort() -> Result<()> {
        let spec = ContractSpec::linear_futures(ExerciseStyle::American, PremiumStyle::Upfront);
        let books = [(0.4, "B"), (0.1, "A"), (0.3, "A"), (0.2, "B")].map(|(t, id)| {
            let k = 100. + 10. * t;
            let mut e = ExpiryQuotes::new(t, vec![Quote::put(k, 2., 3.), Quote::call(k, 3., 4.)]);
            e.quotes.push(Quote::call(k + 5., 1., 2.));
            e.delivery = Some(id.into());
            e.public_forward = Some(k + 1.);
            e
        });
        let input = OptionChain::new(spec, 0.01, books.into());
        let chain = input.prepare()?;
        let groups = chain.calendar.groups();
        assert_eq!(groups.len(), 2);
        for (group, indices) in groups.iter().zip([[1, 2], [3, 0]]) {
            let block = chain.delivery_block(group);
            assert_eq!(block.rows.len(), 6);
            assert_eq!(block.calendar.groups().len(), 1);
            assert_eq!(block.calendar.group_of(0).expiries(), &[0, 1]);
            let [pair]: [_; 1] = block.calendar.pairs().try_into().unwrap();
            assert_eq!((pair.earlier(), pair.later()), (0, 1));
            for (j, index) in indices.into_iter().enumerate() {
                let book = &input.expiries[index];
                let e = &block.expiries[j];
                assert_eq!((e.input_index, e.maturity), (index, book.maturity));
                assert_eq!(e.delivery, book.delivery.as_deref());
                assert_eq!(e.public_forward, book.public_forward);
                let (put, call, unmatched) = (3 * j, 3 * j + 1, 3 * j + 2);
                assert_eq!(e.rows, put..unmatched + 1);
                for (i, other) in [(put, Some(call)), (call, Some(put)), (unmatched, None)] {
                    let r = &block.rows[i];
                    let q = &book.quotes[i - put];
                    assert_eq!((r.kind, r.strike), (q.kind, q.strike));
                    assert_eq!(r.opposite, other);
                }
                let [pair]: [_; 1] = block.pairs[j].as_slice().try_into().unwrap();
                assert_eq!(pair.strike, book.quotes[0].strike);
                assert_eq!((pair.call, pair.put), (call, put));
            }
        }
        Ok(())
    }

    #[test]
    fn a_missing_opposite_with_a_live_vertical_bound_rules_out_exercise() -> Result<()> {
        for (strike, bid, eligible) in [(89., 0.5, false), (91., 1.5, false), (91., 0.5, true)] {
            let data = OptionChain::new(
                ContractSpec::linear_spot(ExerciseStyle::American),
                0.01,
                vec![ExpiryQuotes::new(
                    0.5,
                    vec![
                        Quote::call(90., 10., 10.1),
                        Quote::put(strike, bid, bid + 0.01),
                    ],
                )],
            );
            let book = data.prepare()?;
            assert_eq!(book.allows_exercise(0, &book.rows[0], 1.), eligible);
        }
        Ok(())
    }
}
