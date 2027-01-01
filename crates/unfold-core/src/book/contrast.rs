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
                Some(Self {
                    pair,
                    y: pair.strike + c.midpoint().0 - p.midpoint().0,
                    width: c.width().hypot(p.width()),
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
                    values.push((a.y - b.y) / (a.pair.strike - b.pair.strike));
                }
            }
            slopes.push(median(&mut values));
        }
        let slope = median(&mut slopes);
        values.clear();
        values.extend(
            points
                .iter()
                .map(|p| p.y - slope * (p.pair.strike - strike)),
        );
        let centre = median(&mut values);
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
            .filter(|p| p.width <= (0.002 * p.pair.strike).max(4. * p.tick))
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
                let uncertainty = if precise {
                    0.
                } else {
                    widths.clear();
                    widths.extend(nearby.iter().map(|p| p.width));
                    median(&mut widths)
                };
                let scale = (3. * scatter)
                    .hypot(uncertainty)
                    .hypot(p.width)
                    .hypot(2. * p.tick)
                    .hypot(0.0005 * k);
                let gap = p.y - centre;
                let excess = (gap.abs() - scale).max(0.).copysign(gap);
                let score = excess.abs() / scale;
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
        let (spot, rate, vol, t) = (100.0, 0.05, 0.25, 1.0);
        let steps = 200usize;
        let dt = t / steps as f64;
        let up = (vol * dt.sqrt()).exp();
        let disc = (-rate * dt).exp();
        let p = ((rate * dt).exp() - up.recip()) / (up - up.recip());
        let crr = |sign: f64, k: f64| {
            let mut vals = vec![0.0; steps + 2];
            for i in (0..=steps).rev() {
                let mut s = spot * up.powi(-(i as i32));
                for j in 0..=i {
                    let hold = if i == steps {
                        0.0
                    } else {
                        disc * ((1.0 - p) * vals[j] + p * vals[j + 1])
                    };
                    vals[j] = hold.max(sign * (s - k));
                    s *= up * up;
                }
            }
            vals[0]
        };
        let mut quotes = Vec::new();
        for k in (80..=120).step_by(5).map(f64::from) {
            let c = crr(1.0, k);
            let put = crr(-1.0, k);
            quotes.push(Quote::call(k, c - 0.02, c + 0.02));
            quotes.push(Quote::put(k, put - 0.02, put + 0.02));
        }
        for k in [140.0, 150.0] {
            let c = crr(1.0, k);
            let put = crr(-1.0, k);
            quotes.push(Quote::ask_only(Call, k, c + 0.02));
            quotes.push(Quote::put(k, put - 0.02, put + 0.02));
        }
        let mut chain = OptionChain::new(
            ContractSpec::linear_spot(American),
            0.01,
            vec![ExpiryQuotes::new(t, quotes)],
        );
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
}
