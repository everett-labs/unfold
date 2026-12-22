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

use super::*;

#[derive(Default)]
pub(super) struct Variables {
    pub(super) spot: Row,
    pub(super) forward: Vec<Row>,
    pub(super) discount: Vec<Row>,
    pub(super) payment: Vec<Row>,
}
impl Variables {
    pub(super) fn new(
        polish: bool,
        plateau: bool,
        chain: &PreparedChain<'_>,
        cfg: &FitConfig,
        base: &CarryCurve,
        at: &CarryCurve,
        qp: &mut Qp,
    ) -> Self {
        let unit = chain.min_tick();
        let mut vars = Self::default();
        let n = at.f.len();
        let spot = at.dividends.is_some();
        let cash = base
            .dividend_pv_steps()
            .is_some_and(|v| v.iter().any(|&x| x > 0.));
        // A one-tick pair contributes 1/2 to precision. One such pair
        // identifies only a level. An additional
        // independent observation supports a slope. With cash candidates
        // the financing trend is also needed to distinguish the jump.
        let trend = if cash {
            1.
        } else {
            1. - pilot_support(unit, base)
                * (2. - 2. * (0..n).map(|j| precision(chain, j)).sum::<f64>()).clamp(0., 1.)
        };
        if spot && !(n == 1 && chain.spot_ref.is_some()) {
            vars.spot = qp.var() * unit;
            qp.penalty(
                (vars.spot.clone() + c(at.s0 - base.s0)) * (1. / unit),
                if chain.spot_ref == Some(base.s0) {
                    0.1
                } else {
                    0.0001
                },
            );
        }
        let s = c(at.s0) + vars.spot.clone();
        let mut df = vec![Row::default(); n];
        for group in chain.calendar.groups() {
            let mut shared = None;
            let unit = local_tick(chain, group.first_expiry());
            for &j in group.expiries() {
                let anchored = matches!(
                    at.sources()[j],
                    CarrySource::SpotReference
                        | CarrySource::JointFit {
                            parity_pairs: 0,
                            public_forward_weight: Some(_)
                        }
                );
                if !spot
                    && group.expiries().iter().all(|&k| {
                        matches!(
                            at.sources()[k],
                            CarrySource::SpotReference
                                | CarrySource::JointFit {
                                    parity_pairs: 0,
                                    ..
                                }
                        )
                    })
                {
                    continue;
                }
                df[j] = if spot {
                    qp.var() * unit
                } else {
                    shared.get_or_insert_with(|| qp.var() * unit).clone()
                };
                // Keep the publication as a soft observation, with its raw
                // reliability frozen throughout the local solves.
                if let (
                    Some(price),
                    CarrySource::JointFit {
                        public_forward_weight: Some(weight),
                        ..
                    },
                ) = (chain.expiries[j].public_forward, at.sources()[j])
                {
                    let sigma = unit.max(0.0005 * price);
                    qp.penalty(
                        (df[j].clone() + c(at.f[j] - price)) * (1. / sigma),
                        weight / 10000.,
                    );
                }
                let delta = df[j].clone() + c(at.f[j] - base.f[j]);
                qp.penalty(
                    delta.clone() * (1. / unit),
                    if anchored
                        || chain.pairs[j].iter().all(|p| {
                            chain.rows[p.call].raw_spread().is_none()
                                || chain.rows[p.put].raw_spread().is_none()
                        })
                        || n == 1 && spot && chain.spot_ref.is_some() && chain.pairs[j].len() <= 3
                    {
                        0.5
                    // On an unanchored book keep weak curvature around
                    // the robust crossing when rates and prepaid levels
                    // cannot both be identified from the spread intervals.
                    } else if unanchored_term(chain, j) && !cash {
                        (1. - trend) * 0.01 / (1. + precision(chain, j)) + trend * 0.000001
                    } else if unanchored_term(chain, j) && cash {
                        let fraction = unit / (unit + base.s0 * 1e-4);
                        0.000001
                            + pilot_support(unit, base)
                                * (0.02 * fraction.powi(2) / (1. + precision(chain, j)).powi(2)
                                    - 0.000001)
                    } else {
                        0.000001
                    },
                );
                qp.le(c(-0.1 * base.f[j]), delta.clone());
                qp.le(delta, c(0.1 * base.f[j]));
            }
        }
        vars.forward = df;
        let dense = !cfg.carry.allow_negative_rates && supported_term(chain, base);
        let continuous = if dense && !cash {
            true
        } else if spot && n >= 4 && !plateau {
            // A smooth carry trend with no observed jump is compatible
            // with continuous stock loan. Fitting synthetic cash events
            // here would alias borrow into the exercise schedule.
            let mut y = base
                .f
                .iter()
                .zip(&base.times)
                .map(|(f, t)| (f / base.s0).ln() / t)
                .collect::<Vec<_>>();
            let drift = median(&mut y);
            base.dividend_pv_steps().unwrap().iter().all(|&x| x == 0.)
                && base
                    .f
                    .iter()
                    .zip(&base.times)
                    .enumerate()
                    .all(|(i, (f, t))| {
                        precision(chain, i) >= 1.
                            && (f - base.s0 * (drift * t).exp()).abs()
                                <= (0.003 * base.s0).max(4. * unit)
                    })
        } else {
            false
        };
        let mut prev_d = c(1.);
        let mut prev_a = s.clone();
        let mut total = Row::default();
        let mut old_slopes: Option<(Row, Row)> = None;
        for j in 0..n {
            let unit = local_tick(chain, j);
            let t = at.times[j];
            let scale = at.f[j];
            let (lo, hi) = cfg.carry.discount_bounds(
                chain.spec,
                t,
                chain.expiries[j].public_forward.is_some(),
            );
            // A published forward without a pair leaves the discount fixed.
            let dd = if chain.pairs[j].is_empty() && chain.expiries[j].public_forward.is_some() {
                Row::default()
            } else if lo == hi {
                c(lo - at.d[j])
            } else {
                qp.var() * (unit / scale)
            };
            let d = c(at.d[j]) + dd.clone();
            if lo != hi {
                qp.le(c(lo), d.clone());
                qp.le(d.clone(), c(hi));
                if j > 0 && !cfg.carry.allow_negative_rates {
                    qp.le(d.clone(), prev_d.clone());
                }
            }
            // A corroborated exercise plateau identifies a discount directly.
            if plateau {
                qp.penalty(d.clone() - c(base.d[j]), (scale / unit).powi(2));
            } else {
                if let Some((slope, width)) = broad_slope(chain, j, scale) {
                    qp.penalty(d.clone() - c(slope.clamp(lo, hi)), width * 1000.);
                }
                // Weak minimum movement from par. This term is symmetric
                // when the configuration admits both signs.
                let w = if cfg.carry.allow_negative_rates {
                    1.
                } else {
                    1. / t.max(0.01)
                };
                qp.penalty(d.clone() - c(1.), w);
                if !cfg.carry.allow_negative_rates && chain.expiries[j].public_forward.is_some() {
                    // With a published forward and little continuation value,
                    // discount information can vanish. Use the centre of
                    // the configured feasible interval in units of its radius.
                    // Fade this stabilizer with tenor as the signal grows.
                    let radius = 0.5 * (hi - lo);
                    if radius > 0. {
                        // Count intervals resolving a change of discount
                        // across the feasible range. Do not let a single
                        // strike turn off regularization.
                        let information = chain.pairs[j]
                            .iter()
                            .filter_map(|p| {
                                let c = chain.rows[p.call].raw_spread()?;
                                let put = chain.rows[p.put].raw_spread()?;
                                let spread = (c.width() + put.width()).max(unit);
                                Some(
                                    (2. * radius * (p.strike - base.f[j]).abs() / spread - 1.)
                                        .clamp(0., 1.),
                                )
                            })
                            .sum::<f64>();
                        qp.penalty(
                            (d.clone() - c(lo.midpoint(hi))) * (1. / radius),
                            0.01 / t.powi(3).max(0.005) / (1. + information.powi(2)),
                        );
                    }
                }
            }
            // Long books get a soft term observation from their own crossings.
            // One percentage point of discount disagreement costs 1.5 loss units.
            if n > 5 && !plateau && !cfg.carry.allow_negative_rates && base.d[j] < 1. {
                qp.penalty(d.clone() - c(base.d[j]), 15000.);
                if unanchored_term(chain, j) && !cash && trend < 1. {
                    qp.penalty(
                        (d.clone() - c(base.d[j])) * (base.f[j] / unit),
                        0.001 * (1. - trend) / (1. + precision(chain, j)),
                    );
                } else if unanchored_term(chain, j) && cash && pilot_support(unit, base) > 0. {
                    qp.penalty(
                        (d.clone() - c(base.d[j])) * (base.f[j] / unit),
                        pilot_support(unit, base) * 0.001 / (1. + precision(chain, j)).powi(2),
                    );
                }
            }
            let dt = (t - if j == 0 { 0. } else { at.times[j - 1] }).max(1. / 365.);
            let ds = (d.clone() - prev_d) * (1. / dt);
            let mut da = Row::default();
            let mut dh = Row::default();
            if spot {
                let pv = at.dividend_pv_steps().unwrap()[j];
                let prior = base.dividend_pv_steps().unwrap()[j];
                if pv > 0.
                    || !polish
                        && (prior > 0.
                            || !continuous
                                && !dense
                                && supported_drop(chain, base, j)
                                && cash_evidence(chain, base, j))
                {
                    dh = if polish && prior == 0. {
                        c(-pv)
                    } else {
                        qp.var() * unit
                    };
                    let h = dh.clone() + c(pv);
                    qp.le(c(0.), h.clone());
                    // The selection stage pays a linear sparsity cost.
                    // On the selected support retain only a small ridge
                    // (1/10000 of the seeded penalty) to identify flat directions.
                    if !polish {
                        qp.cost(&h, 0.002 / unit);
                    }
                    qp.penalty(
                        (h.clone() - c(prior)) * (1. / unit),
                        if polish {
                            0.000005
                        } else if plateau {
                            2.
                        } else if prior > 0. {
                            0.05
                        } else {
                            0.0005
                        },
                    );
                    total = total + h;
                }
                let (ac, hc) = CarryCurve::caps(t);
                qp.le(total.clone(), s.clone() * hc);
                let a = c(at.a[j]) + vars.forward[j].clone() * at.d[j] + dd.clone() * scale;
                if !cfg.carry.allow_negative_rates {
                    qp.le(a.clone(), s.clone() * ac);
                }
                if prior > 0. && !plateau && !cfg.carry.allow_negative_rates {
                    // A drop identified from crossings must be financed by
                    // the observed prepaid decrease, allowing for smooth yield.
                    qp.le(a.clone() + total.clone() + c(unit * 0.01), prev_a.clone());
                }
                let smooth = a + total.clone();
                // Add the uncertainty of an inferred reference in quadrature
                // to the one-basis-point scale of the prepaid anchor.
                let anchor_variance = if unanchored_term(chain, j) {
                    1. + (unit * 10000. / base.s0).powi(2)
                } else {
                    1.
                };
                da = (smooth.clone() - prev_a) * (1. / (dt * base.s0));
                qp.penalty(
                    (smooth.clone() - s.clone()) * (1. / base.s0),
                    if plateau {
                        (base.s0 / unit).powi(2)
                    } else {
                        (if cfg.carry.allow_negative_rates || continuous || polish {
                            1.
                        } else if chain.pairs[j].len() < 3 {
                            1000.
                        } else {
                            30000. / (1. + (t / 1.).powi(4)) / anchor_variance
                        }) / t.max(0.05)
                    },
                );
                prev_a = smooth;
            }
            if let Some((pd, pa)) = old_slopes {
                // Normalize adjacent financing slopes by the premium
                // resolution over their common horizon.
                if unanchored_term(chain, j) && trend > 0. {
                    let horizon = dt.min(base.times[j - 1]);
                    // A tick cannot resolve the inferred underlying below
                    // its own one-basis-point anchor resolution.
                    let resolution = unit.max(base.s0 * 1e-4);
                    let sigma = (scale * horizon / resolution).min(1000.);
                    // Apply the second-difference prior to prepaid carry
                    // net of cash as well. This is invariant to a uniform
                    // borrow slope and discounts widely spaced intervals.
                    let prev_dt = base.times[j - 1] - if j > 1 { base.times[j - 2] } else { 0. };
                    let span = dt + prev_dt;
                    let distance = dt * prev_dt / span;
                    let width = resolution.hypot(scale * cfg.carry.max_rate * dt * prev_dt);
                    let curvature = scale * distance / width;
                    qp.penalty(
                        da.clone() - pa.clone(),
                        trend * curvature.powi(2) / (1. + precision(chain, j)),
                    );
                    qp.penalty(
                        ds.clone() - pd.clone(),
                        trend * sigma.powi(2) / (1. + precision(chain, j)),
                    );
                }
                qp.penalty(
                    ds.clone() - pd,
                    (if !cfg.carry.allow_negative_rates && !plateau && prior_event(at, j) {
                        2000.
                    } else {
                        100.
                    }) * dt,
                );
                qp.penalty(da.clone() - pa, 100. * dt);
            }
            old_slopes = Some((ds, da));
            prev_d = d;
            vars.payment.push(dh);
            vars.discount.push(dd);
        }
        vars
    }
}
