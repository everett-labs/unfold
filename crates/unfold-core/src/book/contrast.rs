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

//! Local put-call parity contrast and Siegel repeated-median line fits on a prepared chain.

use unfold_math::BinaryScale;
use unfold_math::median;

use crate::ir::chain::PreparedChain;
use crate::ir::chain::StrikePair;

#[derive(Clone, Copy)]
pub(crate) struct Parity {
    pub(crate) pair: StrikePair,
    pub(crate) y: f64,
    pub(crate) width: f64,
    pub(crate) tick: f64,
}

impl Parity {
    pub(crate) fn collect(chain: &PreparedChain<'_>, expiry_index: usize) -> Vec<Self> {
        chain.pairs[expiry_index]
            .iter()
            .filter_map(|&pair| {
                let c = chain.rows[pair.call].raw_spread()?;
                let p = chain.rows[pair.put].raw_spread()?;
                let scale = BinaryScale::from_max([pair.strike, c.ask.0, p.ask.0]);
                let y = scale.denormalize(
                    scale.normalize(pair.strike) + scale.normalize(c.midpoint().0)
                        - scale.normalize(p.midpoint().0),
                );
                let width = c.width().hypot(p.width());
                if !y.is_finite() || !width.is_finite() {
                    return None;
                }
                Some(Self {
                    pair,
                    y,
                    width,
                    tick: chain.pair_tick(pair),
                })
            })
            .collect()
    }

    // Siegel's repeated median gives each strike one vote, even when two
    // adjacent bad pairs contaminate many of the pairwise slopes.
    pub(crate) fn line(points: &[Self], strike: f64) -> (f64, f64, f64) {
        let mut slopes = Vec::with_capacity(points.len());
        let mut values = Vec::with_capacity(points.len());
        for a in points {
            values.clear();
            for b in points {
                if a.pair.strike != b.pair.strike {
                    let dk = a.pair.strike - b.pair.strike;
                    let sy = BinaryScale::from_max([a.y.abs(), b.y.abs()]);
                    let dy = sy.normalize(a.y) - sy.normalize(b.y);
                    let sign = if dk < 0.0 { -1.0 } else { 1.0 };
                    values.push(sign * sy.div_by(dy, dk.abs()));
                }
            }
            slopes.push(median(&mut values));
        }
        let slope = median(&mut slopes);
        if !slope.is_finite() {
            values.clear();
            values.extend(points.iter().map(|p| p.y));
            return (median(&mut values), slope, f64::INFINITY);
        }
        values.clear();
        values.extend(points.iter().map(|p| {
            let sp = BinaryScale::from_max([p.pair.strike, strike, p.y.abs()]);
            sp.denormalize(
                sp.normalize(p.y) - slope * (sp.normalize(p.pair.strike) - sp.normalize(strike)),
            )
        }));
        let centre = median(&mut values);
        if !centre.is_finite() {
            return (centre, slope, f64::INFINITY);
        }
        for v in &mut values {
            *v = (*v - centre).abs();
        }
        (centre, slope, median(&mut values))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Contrast {
    pub(crate) score: f64,
    pub(crate) excess: f64,
}

impl Contrast {
    pub(crate) fn scores(chain: &PreparedChain<'_>, expiry_index: usize) -> Vec<f64> {
        Self::for_expiry(chain, expiry_index)
            .into_iter()
            .map(|item| item.score)
            .collect()
    }

    pub(crate) fn for_expiry(chain: &PreparedChain<'_>, expiry_index: usize) -> Vec<Self> {
        let range = &chain.expiries[expiry_index].rows;
        let mut scores = vec![Self::default(); range.len()];
        let all = Parity::collect(chain, expiry_index);
        let tight = all
            .iter()
            .copied()
            .filter(|p| {
                let scale = BinaryScale::from_max([p.pair.strike, p.width, p.tick]);
                scale.normalize(p.width)
                    <= (0.002 * scale.normalize(p.pair.strike)).max(4. * scale.normalize(p.tick))
            })
            .collect::<Vec<_>>();
        // A repeated median needs five independent neighbors. With fewer
        // precise pairs allow wider references, accounting for their uncertainty.
        let precise = tight.len() >= 6;
        let pairs = if precise { tight } else { all };
        if pairs.len() >= 6 {
            let mut nearby = Vec::with_capacity(10);
            let mut widths = Vec::new();
            for (l, p) in pairs.iter().enumerate() {
                let k = p.pair.strike;
                nearby.clear();
                nearby.extend(
                    pairs[l.saturating_sub(5)..(l + 6).min(pairs.len())]
                        .iter()
                        .copied()
                        .filter(|a| a.pair.strike != k),
                );
                let (centre, _, scatter) = Parity::line(&nearby, k);
                if !centre.is_finite() || !scatter.is_finite() {
                    continue;
                }
                let uncertainty = if precise {
                    0.
                } else {
                    widths.clear();
                    widths.extend(nearby.iter().map(|p| p.width));
                    median(&mut widths)
                };
                let scale_unit = BinaryScale::from_max([scatter, uncertainty, p.width, p.tick, k]);
                let scale_norm = (3. * scale_unit.normalize(scatter))
                    .hypot(scale_unit.normalize(uncertainty))
                    .hypot(scale_unit.normalize(p.width))
                    .hypot(2. * scale_unit.normalize(p.tick))
                    .hypot(0.0005 * scale_unit.normalize(k));
                let scale = scale_unit.denormalize(scale_norm);
                let gap_unit = BinaryScale::from_max([p.y.abs(), centre.abs(), scale]);
                let gap = gap_unit.normalize(p.y) - gap_unit.normalize(centre);
                let excess_norm = (gap.abs() - gap_unit.normalize(scale))
                    .max(0.)
                    .copysign(gap);
                let score = if excess_norm == 0.0 {
                    0.0
                } else {
                    gap_unit.div_by(excess_norm.abs(), scale)
                };
                let excess = gap_unit.denormalize(excess_norm);
                scores[p.pair.call - range.start] = Self { score, excess };
                scores[p.pair.put - range.start] = Self {
                    score,
                    excess: -excess,
                };
            }
        }
        scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContractSpec;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::OptionKind::Call;
    use crate::Quote;
    use crate::support::error::Result;

    #[test]
    fn contrast_needs_six_pairs_and_finds_adjacent_outliers_in_either_order() -> Result<()> {
        let mut quotes = vec![];
        for k in [95., 97., 99., 101., 103., 105.] {
            let c = 108. - k + if k == 99. || k == 101. { 0.5 } else { 0. };
            quotes.extend([
                Quote::call(k, c - 0.01, c + 0.01),
                Quote::put(k, 7.99, 8.01),
            ]);
        }
        for n in [5, 6] {
            let mut data = OptionChain::new(
                ContractSpec::linear_spot(American),
                0.01,
                vec![ExpiryQuotes::new(0.5, quotes[..2 * n].to_vec())],
            );
            let scores = Contrast::for_expiry(&data.prepare()?, 0);
            let rows = &mut data.expiries[0].quotes;
            assert_eq!(scores.len(), rows.len());
            for (q, &score) in rows.iter().zip(&scores) {
                assert_eq!(
                    score.score > 0.,
                    n == 6 && (q.strike == 99. || q.strike == 101.),
                    "{scores:?}"
                );
            }
            rows.reverse();
            assert!(
                Contrast::for_expiry(&data.prepare()?, 0)
                    .iter()
                    .rev()
                    .eq(&scores)
            );
        }
        Ok(())
    }

    #[test]
    fn american_deep_itm_puts_with_ask_only_calls_get_zero_contrast() -> Result<()> {
        // Clean American spot chain with r = 5%, T = 1.0: deep ITM puts carry large
        // early-exercise premium e_P >> 0, so a one-sided (call ask, put bid) pair at
        // K = 140..150 deviates far from linear European ATM parity and must NOT be
        // falsely flagged by Contrast::for_expiry().
        use crate::support::testing::CrrMarket;
        use crate::support::testing::paired_expiry;
        use crate::support::testing::quoted;

        let spot = 100.;
        let market = CrrMarket {
            spot,
            rate: 0.05,
            sigma: 0.25,
            yield_rate: 0.,
            cash: &[],
        };
        let strikes = (80..=120).step_by(5).map(f64::from).chain([140., 150.]);
        let expiry = paired_expiry(1., strikes, |kind, k| {
            let v = market.ex_cash_price(kind, k, 1., 200);
            if kind == Call && k >= 140. {
                Quote::ask_only(kind, k, v + 0.02)
            } else {
                quoted(kind, k, v - 0.02, v + 0.02)
            }
        });
        let mut chain = OptionChain::new(ContractSpec::linear_spot(American), 0.01, vec![expiry]);
        chain.spot_ref = Some(spot);
        let prepared = chain.prepare()?;
        let scores = Contrast::for_expiry(&prepared, 0);
        for (row, score) in prepared.rows.iter().zip(&scores) {
            if row.strike >= 140.0 {
                assert_eq!(
                    *score,
                    Contrast::default(),
                    "false contrast on clean deep-ITM American wing at k={}: {score:?}",
                    row.strike
                );
            }
        }
        let fit = crate::unfold(&chain)?;
        assert!(fit.audit.as_ref().unwrap().passed, "{:?}", fit.audit);
        assert_eq!(
            fit.diagnostics.quote_fit.inside_spread_pct, 100.0,
            "{:?}",
            fit.diagnostics.quote_fit
        );
        Ok(())
    }

    #[test]
    fn repeated_median_and_contrast_resist_extreme_scale_outliers() -> Result<()> {
        // A single 1e200 outlier must not underflow five 1e-200 clean points into 0/0 = NaN.
        let mut points = Vec::new();
        for (i, k) in [1e-200, 2e-200, 3e-200, 4e-200, 5e-200, 1e200]
            .into_iter()
            .enumerate()
        {
            points.push(Parity {
                pair: StrikePair {
                    strike: k,
                    call: 2 * i,
                    put: 2 * i + 1,
                },
                y: k,
                width: 0.0,
                tick: 1e-202,
            });
        }
        let (centre, slope, scatter) = Parity::line(&points, 3e-200);
        assert_eq!(slope, 1.0);
        assert_eq!(centre, 3e-200);
        assert_eq!(scatter, 0.0);

        // Huge parity level y = centre = 1e250 relative to small strikes k = 1e-100
        // must keep Contrast::for_expiry finite with zero score instead of 0/0 = NaN.
        let mut quotes = Vec::new();
        for i in 1..=6 {
            let k = f64::from(i) * 1e-100;
            quotes.push(Quote::call(k, 1e250, 1e250));
            quotes.push(Quote::put(k, 1e-102, 1e-102));
        }
        let chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            1e-102,
            vec![ExpiryQuotes::new(0.5, quotes)],
        );
        let scores = Contrast::for_expiry(&chain.prepare()?, 0);
        assert!(scores.iter().all(|s| s.score == 0.0 && s.excess == 0.0));

        // Near f64::MAX, `strike + call - put` overflows without per-pair scaling
        // even though the true parity level equals `strike`.
        let huge = 1e308;
        let pair_chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            1e304,
            vec![ExpiryQuotes::new(
                0.5,
                vec![Quote::call(huge, huge, huge), Quote::put(huge, huge, huge)],
            )],
        );
        let collected = Parity::collect(&pair_chain.prepare()?, 0);
        assert_eq!(collected.len(), 1);
        assert_eq!(collected[0].y, huge);

        // Steep overflowing slopes (k = i * 1e-200, call = i * 1e200) must not leak NaN.
        let mut steep = Vec::new();
        for i in 1..=6 {
            let k = f64::from(i) * 1e-200;
            let c = f64::from(i) * 1e200;
            steep.push(Quote::call(k, c, c));
            steep.push(Quote::put(k, 1e-202, 1e-202));
        }
        let steep_chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            1e-202,
            vec![ExpiryQuotes::new(0.5, steep)],
        );
        let steep_scores = Contrast::for_expiry(&steep_chain.prepare()?, 0);
        assert!(
            steep_scores
                .iter()
                .all(|s| s.score == 0.0 && s.excess == 0.0)
        );
        Ok(())
    }
}
