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

//! Robust constrained carry estimation (D(T), A(T), F(T), discrete dividends) & OTM static outlier
//! filter.

use std::collections::BTreeMap;
use std::collections::HashSet;

use clarabel::algebra::CscMatrix;
use clarabel::solver::DefaultSettingsBuilder;
use clarabel::solver::DefaultSolver;
use clarabel::solver::IPSolver;
use clarabel::solver::SolverStatus;
use clarabel::solver::SupportedConeT;
use exn::ResultExt;
use exn::bail;

use crate::american::CarryScheduleRef;
use crate::black::interp_clamped;
use crate::chain::ContractSpec;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::sparse::CooBuilder;
use crate::validation::positive;

/// Rate constraints for carry estimation.
#[derive(Debug, Clone)]
pub struct CarryConfig {
    /// Allow negative rates and relax the corresponding carry constraints.
    pub allow_negative_rates: bool,
    /// Upper bound on the annualized continuously compounded rate (0.15 means 15%).
    /// Futures with a published forward may use a tighter bound.
    pub max_rate: f64,
}

impl Default for CarryConfig {
    fn default() -> Self {
        Self {
            allow_negative_rates: false,
            max_rate: 0.15,
        }
    }
}

impl CarryConfig {
    /// Check the rate cap used in carry estimation.
    pub fn validate(&self) -> Result<()> {
        positive("carry.max_rate", self.max_rate)
    }
}

pub(crate) fn ensure_solver_ok(
    stage: &str,
    status: SolverStatus,
    iterations: u32,
    x: &[f64],
) -> Result<()> {
    let ok_status = matches!(status, SolverStatus::Solved | SolverStatus::AlmostSolved);
    if !ok_status || !x.iter().all(|v| v.is_finite()) {
        bail!(UnfoldError::solver_failure(format!(
            "{stage} solver failed (status={status:?}, iterations={iterations})"
        )));
    }
    Ok(())
}

/// How a forward at one fitted maturity was obtained.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarrySource {
    /// Joint fit across maturities for linear contracts.
    JointFit {
        /// Number of call/put pairs used at this maturity, possibly zero.
        parity_pairs: usize,
        /// Penalty weight on the published futures price. Zero disables the penalty.
        /// Absent when no futures price was supplied.
        public_forward_weight: Option<f64>,
    },
    /// Published forward used directly for an inverse contract.
    PublicForward,
    /// Inverse call/put parity, C - P = 1 - K/F.
    InverseParity,
    /// Missing inverse forward filled by log-linear interpolation.
    Interpolated,
    /// Missing inverse forward filled from the nearest endpoint.
    FlatExtrapolation,
    /// No usable inverse forwards or pairs at any maturity.
    SpotReference,
}

/// Discrete dividends inferred between successive expiry dates.
///
/// A window can aggregate several payments. Times are in years from the snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpliedDividend {
    /// Previous maturity, or zero for the first window.
    pub earliest: f64,
    /// Maturity ending the window.
    pub latest: f64,
    /// Midpoint of the window. The exact ex-dividend date is unknown.
    pub estimated_time: f64,
    /// Fitted present value of all discrete dividends in this window.
    pub present_value: f64,
    /// Present value divided by the linearly interpolated discount factor at the midpoint.
    pub estimated_cash: f64,
}

/// Discrete dividends inferred from a linear spot option chain.
#[derive(Debug, Clone)]
pub struct DividendSchedule {
    pv_steps: Vec<f64>,
    events: Vec<ImpliedDividend>,
}

impl DividendSchedule {
    fn new(times: &[f64], discounts: &[f64], pv_steps: Vec<f64>) -> Self {
        let mut events = Vec::new();
        for (j, &present_value) in pv_steps.iter().enumerate() {
            if present_value == 0.0 {
                continue;
            }
            let (earliest, d_start) = if j == 0 {
                (0.0, 1.0)
            } else {
                (times[j - 1], discounts[j - 1])
            };
            let latest = times[j];
            let estimated_time = 0.5 * (earliest + latest);
            let discount = interp_clamped(
                estimated_time,
                &[earliest, latest],
                &[d_start, discounts[j]],
            );
            events.push(ImpliedDividend {
                earliest,
                latest,
                estimated_time,
                present_value,
                estimated_cash: present_value / discount.max(1e-12),
            });
        }
        Self { pv_steps, events }
    }

    /// Events in chronological order. Windows without dividends are omitted,
    /// so event indices do not correspond to [`CarryCurve::maturities`].
    pub fn events(&self) -> &[ImpliedDividend] {
        &self.events
    }

    fn cash_flows_before(&self, maturity: f64) -> Vec<(f64, f64)> {
        self.events
            .iter()
            .take_while(|e| e.estimated_time < maturity)
            .filter(|e| e.estimated_time > 1e-9)
            .map(|e| (e.estimated_time, e.estimated_cash))
            .collect()
    }
}

/// Fitted carry in ascending maturity order. All columns share the same indices.
///
/// An unavailable column means the contract does not identify that quantity.
/// See [`Self::sources`] for the evidence used at individual maturities.
#[derive(Debug, Clone)]
pub struct CarryCurve {
    spec: ContractSpec,
    pub(crate) expiries: Vec<Option<String>>,
    pub(crate) times: Vec<f64>,
    pub(crate) d: Vec<f64>,
    pub(crate) a: Vec<f64>,
    pub(crate) f: Vec<f64>,
    pub(crate) r: Vec<f64>,
    q: Vec<f64>,
    // Pricing schedules need a numeric starting value even when spot is unavailable.
    pub(crate) s0: f64,
    spot: Option<f64>,
    pub(crate) parity_conflict_ticks: Vec<f64>,
    dividends: Option<DividendSchedule>,
    q_cont: Vec<f64>,
    sources: Vec<CarrySource>,
}

impl CarryCurve {
    /// Expiry labels supplied with the quotes, ordered by maturity.
    pub fn labels(&self) -> &[Option<String>] {
        &self.expiries
    }

    /// Times to expiry in years.
    pub fn maturities(&self) -> &[f64] {
        &self.times
    }

    /// Fitted spot for linear spot options, the supplied spot reference for
    /// inverse options, and `None` for futures.
    pub fn spot(&self) -> Option<f64> {
        self.spot
    }

    /// Forward prices F(T).
    pub fn forwards(&self) -> &[f64] {
        &self.f
    }

    /// Discount factors D(T) for upfront linear contracts.
    pub fn discount_factors(&self) -> Option<&[f64]> {
        (!self.spec.is_inverse() && !self.spec.is_futures_style_margin()).then_some(&self.d)
    }

    /// Prepaid forwards A(T) = D(T) F(T) for upfront linear contracts.
    pub fn prepaid_forwards(&self) -> Option<&[f64]> {
        self.discount_factors().map(|_| self.a.as_slice())
    }

    /// Continuously compounded zero rates -ln(D(T)) / T for upfront linear contracts.
    pub fn zero_rates(&self) -> Option<&[f64]> {
        self.discount_factors().map(|_| self.r.as_slice())
    }

    /// Total implied yields -ln(A(T) / S₀) / T, including discrete dividends.
    /// Only available for linear spot options.
    pub fn implied_yields(&self) -> Option<&[f64]> {
        (!self.spec.is_inverse() && !self.spec.is_futures()).then_some(&self.q)
    }

    /// Implied discrete dividends for linear spot options. An empty schedule means
    /// no dividends were detected. Futures and inverse options return `None`.
    pub fn dividends(&self) -> Option<&DividendSchedule> {
        self.dividends.as_ref()
    }

    /// Estimated parity conflict in ticks for each maturity.
    pub fn parity_conflict_ticks(&self) -> &[f64] {
        &self.parity_conflict_ticks
    }

    /// Origin of each forward, including any missing-data fallback.
    pub fn sources(&self) -> &[CarrySource] {
        &self.sources
    }

    /// Yield and cash flows for the American tree. Once a discrete payment is
    /// included, use only the residual continuous yield to avoid double counting.
    pub(crate) fn tree_dividends(&self, j: usize) -> (f64, Vec<(f64, f64)>) {
        let Some(schedule) = self.dividends() else {
            return (self.q[j], Vec::new());
        };
        let cash_flows = schedule.cash_flows_before(self.times[j]);
        let yield_rate = if cash_flows.is_empty() {
            self.q[j]
        } else {
            self.q_cont[j]
        };
        (yield_rate, cash_flows)
    }

    /// The tree grid starts at zero and contains each fitted maturity.
    pub(crate) fn tree_schedule<'a>(&self, times: &'a [f64]) -> CarryScheduleRef<'a> {
        debug_assert_eq!(&times[1..], self.maturities());
        let n = self.times.len();
        let mut d_k = Vec::with_capacity(n + 1);
        let mut at_k = Vec::with_capacity(n + 1);
        d_k.push(1.0);
        at_k.push(self.s0);
        let mut cum_div = 0.0;
        for j in 0..n {
            d_k.push(self.d[j]);
            if let Some(schedule) = self.dividends() {
                cum_div += schedule.pv_steps[j];
            }
            at_k.push(self.a[j] + cum_div);
        }
        CarryScheduleRef::new(times, &d_k, &at_k)
    }
}

fn median_sorted(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

/// Exact 3-variable LP lower bound on minimax single-leg parity relaxation (in ticks) via Clarabel.
/// Variables: [A >= 0, D in [d_min, d_max], eps >= 0] minimizing eps subject to:
///   A - K_i * D - 2*eps <= hi_i
///  -A + K_i * D - 2*eps <= -lo_i
fn minimax_parity_conflict(
    ks: &[f64],
    los: &[f64],
    his: &[f64],
    tick: f64,
    d_min: f64,
    d_max: f64,
) -> Result<f64> {
    let m = ks.len();
    if m == 0 {
        return Ok(0.0);
    }
    // Scale K by median K for tight LP conditioning
    let mut k_tmp = ks.to_vec();
    let k_scale = median_sorted(&mut k_tmp).max(1e-8);

    // 3 vars: a_sc = A/k_scale, d = D, eps_sc = eps/k_scale
    // Constraints: 2*m pair rows + 4 box rows (a_sc >= 0, d >= d_min, d <= d_max, eps_sc >= 0)
    let n_rows = 2 * m + 4;
    let mut a_coo = CooBuilder::with_capacity(n_rows, 3, 6 * m + 4);
    let mut b = Vec::with_capacity(n_rows);
    let mut r = 0usize;
    for i in 0..m {
        let k_sc = ks[i] / k_scale;
        a_coo.push(r, 0, 1.0);
        a_coo.push(r, 1, -k_sc);
        a_coo.push(r, 2, -2.0);
        b.push(his[i] / k_scale);
        r += 1;

        a_coo.push(r, 0, -1.0);
        a_coo.push(r, 1, k_sc);
        a_coo.push(r, 2, -2.0);
        b.push(-los[i] / k_scale);
        r += 1;
    }
    // -a_sc <= 0
    a_coo.push(r, 0, -1.0);
    b.push(0.0);
    r += 1;
    // -d <= -d_min
    a_coo.push(r, 1, -1.0);
    b.push(-d_min);
    r += 1;
    // d <= d_max
    a_coo.push(r, 1, 1.0);
    b.push(d_max);
    r += 1;
    // -eps_sc <= 0
    a_coo.push(r, 2, -1.0);
    b.push(0.0);

    let p = CscMatrix::zeros((3, 3));
    let q = vec![0.0, 0.0, 1.0];
    let a = a_coo.into_csc();
    let cones = [SupportedConeT::NonnegativeConeT(n_rows)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .tol_gap_abs(1e-10)
        .tol_gap_rel(1e-10)
        .tol_feas(1e-10)
        .build()
        .or_raise(|| UnfoldError::solver_failure("invalid parity conflict LP settings"))?;

    let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings)
        .or_raise(|| UnfoldError::solver_failure("parity conflict LP initialization failed"))?;
    solver.solve();
    ensure_solver_ok(
        "parity conflict LP",
        solver.solution.status,
        solver.solution.iterations,
        &solver.solution.x,
    )?;
    let eps_sc = solver.solution.x[2].max(0.0);
    Ok((eps_sc * k_scale) / tick.max(1e-12))
}

fn solve_inverse_carry(
    chain: &PreparedChain,
    expiries: Vec<Option<String>>,
    times: Vec<f64>,
) -> Result<CarryCurve> {
    let n = expiries.len();

    let mut f_vec = vec![f64::NAN; n];
    let mut conflicts = vec![0.0; n];

    let mut sources = vec![CarrySource::SpotReference; n];
    for (j, e) in chain.expiries.iter().enumerate() {
        if let Some(f) = e.public_forward {
            f_vec[j] = f;
            sources[j] = CarrySource::PublicForward;
        }
    }

    if f_vec.iter().any(|f| !f.is_finite()) {
        // Estimate missing expiries per-expiry from two-sided C/P pairs
        // (K, th_lo, th_hi, th_mid, w)
        type InverseBound = (f64, f64, f64, f64, f64);
        let mut by_exp_bounds: Vec<Vec<InverseBound>> = vec![Vec::new(); n];
        for &(j, call, put) in &chain.pairs {
            if f_vec[j].is_finite() {
                continue;
            }
            let (cbid, cask) = chain.paired_bid_ask(call);
            let (pbid, pask) = chain.paired_bid_ask(put);
            let k = chain.rows[call].k;
            let lo = cbid - pask;
            let hi = cask - pbid;
            let th_lo = ((1.0 - hi) / k).max(1e-12);
            let th_hi = (1.0 - lo) / k;
            if th_hi <= 0.0 {
                continue;
            }
            let th_mid = 0.5 * (th_lo + th_hi);
            let spread = (hi - lo).max(2.0 * chain.tick);
            let mid_diff = (0.5 * (cbid + cask) - 0.5 * (pbid + pask)).abs();
            let atm_w = (-4.0 * mid_diff * mid_diff).exp();
            let w = atm_w / spread;
            by_exp_bounds[j].push((k, th_lo, th_hi, th_mid, w));
        }

        for j in 0..n {
            if f_vec[j].is_finite() {
                continue;
            }
            let bnds = &by_exp_bounds[j];
            if bnds.is_empty() {
                continue;
            }
            let mut mids: Vec<f64> = bnds.iter().map(|b| b.3).collect();
            let th_rough = median_sorted(&mut mids);
            let f_rough = 1.0 / th_rough.max(1e-12);

            let near: Vec<(f64, f64, f64, f64, f64)> = bnds
                .iter()
                .copied()
                .filter(|b| (b.0 / f_rough).ln().abs() <= 0.45)
                .collect();
            let arr = if near.len() >= 2 { &near } else { bnds };

            let mut ws_tmp: Vec<f64> = arr.iter().map(|b| b.4).collect();
            let w_cap = (median_sorted(&mut ws_tmp) * 1.5).max(1e-12);
            let w_rob: Vec<f64> = arr.iter().map(|b| b.4.min(w_cap)).collect();

            let lo_max = arr.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
            let hi_min = arr.iter().map(|b| b.2).fold(f64::INFINITY, f64::min);

            let th_star = if lo_max <= hi_min {
                let w_sum: f64 = w_rob.iter().sum();
                let th_pref: f64 =
                    arr.iter().zip(&w_rob).map(|(b, &w)| b.3 * w).sum::<f64>() / w_sum.max(1e-12);
                conflicts[j] = 0.0;
                th_pref.clamp(lo_max, hi_min)
            } else {
                let mut cands: Vec<f64> = Vec::with_capacity(arr.len() * 3);
                for b in arr {
                    cands.push(b.1);
                    cands.push(b.2);
                    cands.push(b.3);
                }
                cands.sort_by(|a, b| a.total_cmp(b));
                cands.dedup();
                let mut best_th = th_rough;
                let mut best_loss = f64::INFINITY;
                for &th in &cands {
                    let mut loss = 0.0;
                    for (b, &w) in arr.iter().zip(&w_rob) {
                        let viol = (b.1 - th).max(th - b.2).max(0.0);
                        let mid_dev = (b.3 - th).abs();
                        loss += w * b.0 * (viol + 0.15 * mid_dev);
                    }
                    if loss < best_loss {
                        best_loss = loss;
                        best_th = th;
                    }
                }
                let max_price_viol = arr
                    .iter()
                    .map(|b| b.0 * (b.1 - best_th).max(best_th - b.2).max(0.0))
                    .fold(0.0_f64, f64::max);
                conflicts[j] = max_price_viol / (2.0 * chain.tick).max(1e-12);
                best_th
            };
            f_vec[j] = 1.0 / th_star.max(1e-12);
            sources[j] = CarrySource::InverseParity;
        }
    }

    let spot_ref = chain.spot_ref.unwrap_or(0.0);
    let valid_idx: Vec<usize> = (0..n)
        .filter(|&j| f_vec[j].is_finite() && f_vec[j] > 0.0)
        .collect();
    if valid_idx.is_empty() {
        if spot_ref > 0.0 {
            f_vec.fill(spot_ref);
        } else {
            bail!(UnfoldError::insufficient_quotes(
                "no two-sided C/P pairs or public_forward available for inverse carry",
            ));
        }
    } else if valid_idx.len() < n {
        let vt: Vec<f64> = valid_idx.iter().map(|&i| times[i]).collect();
        let vlf: Vec<f64> = valid_idx.iter().map(|&i| f_vec[i].ln()).collect();
        for j in 0..n {
            if !f_vec[j].is_finite() {
                f_vec[j] = interp_clamped(times[j], &vt, &vlf).exp();
                sources[j] = if times[j] < vt[0] || times[j] > vt[vt.len() - 1] {
                    CarrySource::FlatExtrapolation
                } else {
                    CarrySource::Interpolated
                };
            }
        }
    }

    let d = vec![1.0; n];
    let a = f_vec.clone();
    let s0 = chain.spot_ref.unwrap_or(f_vec[0]);
    let r = vec![0.0; n];
    let q: Vec<f64> = (0..n)
        .map(|j| -((f_vec[j] / s0).max(1e-12)).ln() / times[j].max(1e-8))
        .collect();
    let q_cont = q.clone();

    Ok(CarryCurve {
        expiries,
        times,
        d,
        a,
        f: f_vec,
        r,
        q,
        s0,
        parity_conflict_ticks: conflicts,
        dividends: None,
        q_cont,
        spec: chain.spec,
        spot: chain.spot_ref,
        sources,
    })
}

/// Estimate per-expiry D(T), A(T), F(T), and sparse discrete ex-dividends purely from bid/ask
/// quotes.
pub(crate) fn estimate_carry(
    chain: &PreparedChain,
    premiums: Option<&[f64]>,
    cfg: &CarryConfig,
    atm_focus: bool,
) -> Result<CarryCurve> {
    let expiries: Vec<_> = chain.expiries.iter().map(|e| e.label.clone()).collect();
    let times: Vec<_> = chain.expiries.iter().map(|e| e.maturity).collect();
    let n = expiries.len();
    let spec = chain.spec;
    if spec.is_inverse() {
        return solve_inverse_carry(chain, expiries, times);
    }

    let is_futures = spec.is_futures();
    let is_amer_spot = spec.is_american() && !is_futures;
    let is_pass0 = premiums.is_none();

    let mut pub_f = vec![f64::NAN; n];
    if is_futures {
        for (j, e) in chain.expiries.iter().enumerate() {
            if let Some(f) = e.public_forward {
                pub_f[j] = f;
            }
        }
    }

    let mut raw_by_exp = vec![Vec::new(); n];
    for &(j, call, put) in &chain.pairs {
        raw_by_exp[j].push((chain.rows[call].k, call, put));
    }

    let mut rough_f = vec![f64::NAN; n];
    for j in 0..n {
        if !raw_by_exp[j].is_empty() {
            let mut best_diff = f64::INFINITY;
            let mut best_f = f64::NAN;
            for &(k, call, put) in &raw_by_exp[j] {
                let (cbid, cask) = chain.paired_bid_ask(call);
                let (pbid, pask) = chain.paired_bid_ask(put);
                let md = 0.5 * (cbid + cask) - 0.5 * (pbid + pask);
                if md.abs() < best_diff {
                    best_diff = md.abs();
                    best_f = k + md;
                }
            }
            if best_f.is_finite() && best_f > 0.0 {
                rough_f[j] = best_f;
            }
        } else if pub_f[j].is_finite() {
            rough_f[j] = pub_f[j];
        }
    }

    let spot_ref = chain.spot_ref.unwrap_or(0.0);
    let mut valid_rf: Vec<f64> = rough_f
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > 0.0)
        .collect();
    let s_ref_global = if valid_rf.is_empty() {
        if spot_ref > 0.0 {
            rough_f.fill(spot_ref);
            spot_ref
        } else {
            bail!(UnfoldError::insufficient_quotes(
                "no two-sided C/P pairs or public_forward available to estimate carry",
            ));
        }
    } else {
        let med_rf = median_sorted(&mut valid_rf);
        let sr = if spot_ref > 0.0 { spot_ref } else { med_rf };
        for j in 0..n {
            if !rough_f[j].is_finite() {
                rough_f[j] = if pub_f[j].is_finite() { pub_f[j] } else { sr };
            }
        }
        sr
    };

    // Detect futures limit-up / limit-down divergence between pub_F and near-ATM parity intervals
    let mut fut_anchor_w = vec![0.0; n];
    if is_futures {
        for j in 0..n {
            if pub_f[j].is_finite() {
                let pf = pub_f[j];
                let d_approx = (-0.02 * times[j]).exp();
                let mut viols = Vec::new();
                for &(k, call, put) in &raw_by_exp[j] {
                    let (cbid, cask) = chain.paired_bid_ask(call);
                    let (pbid, pask) = chain.paired_bid_ask(put);
                    if (k.max(1e-8) / rough_f[j].max(1e-8)).ln().abs() > 0.12 {
                        continue;
                    }
                    let lo = cbid - pask;
                    let hi = cask - pbid;
                    let par_pf = d_approx * (pf - k);
                    let v_out = (lo - par_pf).max(par_pf - hi).max(0.0);
                    viols.push(v_out / pf.max(1e-8));
                }
                if viols.len() >= 2 {
                    let med_viol = median_sorted(&mut viols);
                    if med_viol <= 0.012 {
                        fut_anchor_w[j] = 5000.0;
                    } else if med_viol >= 0.030 {
                        fut_anchor_w[j] = 0.0;
                    } else {
                        let u = (med_viol - 0.012) / (0.030 - 0.012);
                        fut_anchor_w[j] = 5000.0 * (1.0 - u).powi(3);
                    }
                } else {
                    fut_anchor_w[j] = 5000.0;
                }
            }
        }
    }

    // Filter C/P pairs per market physics: (K, lo, hi, spread, mid_diff)
    type ParityPair = (f64, f64, f64, f64, f64);
    let mut pairs_by_exp: Vec<Vec<ParityPair>> = vec![Vec::new(); n];
    for j in 0..n {
        let tj = times[j];
        let fj_ref = if is_futures && fut_anchor_w[j] < 100.0 {
            rough_f[j]
        } else if is_futures && pub_f[j].is_finite() {
            pub_f[j]
        } else {
            rough_f[j]
        };

        for &(k, call, put) in &raw_by_exp[j] {
            let (cbid, cask) = chain.paired_bid_ask(call);
            let (pbid, pask) = chain.paired_bid_ask(put);
            let cm = 0.5 * (cbid + cask);
            let pm = 0.5 * (pbid + pask);

            if is_futures && pub_f[j].is_finite() {
                if (k.max(1e-8) / fj_ref).ln().abs() > 0.08 {
                    continue;
                }
                if cask < (fj_ref - k).max(0.0) - 2.0 * chain.tick {
                    continue;
                }
                if pask < (k - fj_ref).max(0.0) - 2.0 * chain.tick {
                    continue;
                }
                if (cask - cbid) > 0.04 * fj_ref || (pask - pbid) > 0.04 * fj_ref {
                    continue;
                }
            }

            if is_amer_spot {
                let lk = (k.max(1e-8) / s_ref_global).ln();
                if lk < -0.75 || lk > (if is_pass0 { 0.30 } else { 0.45 }) {
                    continue;
                }
                let tv_floor = (0.012 * s_ref_global * tj.min(1.0)).max(2.0 * chain.tick);
                if k > s_ref_global * 1.02 {
                    let put_tv = pm - (k - s_ref_global);
                    if put_tv < tv_floor {
                        continue;
                    }
                }
                if k < s_ref_global * 0.98 {
                    let call_tv = cm - (s_ref_global - k);
                    if call_tv < tv_floor {
                        continue;
                    }
                }
                if (cask - cbid) > 0.12 * s_ref_global || (pask - pbid) > 0.12 * s_ref_global {
                    continue;
                }
            }

            let ec = premiums.map_or(0.0, |v| v[call]);
            let ep = premiums.map_or(0.0, |v| v[put]);

            if is_amer_spot && !is_pass0 && k > s_ref_global * 1.05 {
                let put_tv = (pm - (k - s_ref_global).max(0.0)).max(0.0);
                if ep > 0.65 * put_tv.max(chain.tick) && ep > 5.0 * chain.tick {
                    continue;
                }
            }

            let cb = (cbid - ec).max(0.0);
            let ca = (cask - ec).max(cb);
            let pb = (pbid - ep).max(0.0);
            let pa = (pask - ep).max(pb);
            let lo = cb - pa;
            let hi = ca - pb;
            let spread = (hi - lo).max(2.0 * chain.tick);
            let mid_diff = 0.5 * (cb + ca) - 0.5 * (pb + pa);
            pairs_by_exp[j].push((k, lo, hi, spread, mid_diff));
        }

        // Safety fallback if strict filter removed every pair
        if pairs_by_exp[j].is_empty() && !raw_by_exp[j].is_empty() {
            let mut ranked = raw_by_exp[j].clone();
            ranked.sort_by(|a, b| (a.0 - fj_ref).abs().total_cmp(&(b.0 - fj_ref).abs()));
            for &(k, call, put) in ranked.iter().take(5) {
                let (cbid, cask) = chain.paired_bid_ask(call);
                let (pbid, pask) = chain.paired_bid_ask(put);
                let ec = premiums.map_or(0.0, |v| v[call]);
                let ep = premiums.map_or(0.0, |v| v[put]);
                let cb = (cbid - ec).max(0.0);
                let ca = (cask - ec).max(cb);
                let pb = (pbid - ep).max(0.0);
                let pa = (pask - ep).max(pb);
                let lo = cb - pa;
                let hi = ca - pb;
                let spread = (hi - lo).max(2.0 * chain.tick);
                let mid_diff = 0.5 * (cb + ca) - 0.5 * (pb + pa);
                pairs_by_exp[j].push((k, lo, hi, spread, mid_diff));
            }
        }
    }

    let mut atm_ests = Vec::new();
    for j in 0..n {
        if let Some(best) = pairs_by_exp[j]
            .iter()
            .min_by(|a, b| a.4.abs().total_cmp(&b.4.abs()))
        {
            let cand = best.0 + best.4;
            if cand.is_finite() && cand > 0.0 {
                rough_f[j] = cand;
                atm_ests.push(cand);
            } else if pub_f[j].is_finite() && pub_f[j] > 0.0 {
                rough_f[j] = pub_f[j];
                atm_ests.push(pub_f[j]);
            }
        } else if pub_f[j].is_finite() && pub_f[j] > 0.0 {
            rough_f[j] = pub_f[j];
            atm_ests.push(pub_f[j]);
        }
    }
    if atm_ests.is_empty() {
        bail!(UnfoldError::insufficient_quotes(
            "no valid positive forward anchor available to estimate carry",
        ));
    }
    let s_scale = median_sorted(&mut atm_ests);
    if !s_scale.is_finite() || s_scale <= 0.0 {
        bail!(UnfoldError::insufficient_quotes(
            "carry scale estimate is non-positive or non-finite",
        ));
    }
    for f in &mut rough_f {
        if !f.is_finite() {
            *f = s_scale;
        }
    }

    // Exact minimax parity conflict per expiry
    let mut conflicts = vec![0.0; n];
    for j in 0..n {
        if !pairs_by_exp[j].is_empty() {
            let ks: Vec<f64> = pairs_by_exp[j].iter().map(|p| p.0).collect();
            let los: Vec<f64> = pairs_by_exp[j].iter().map(|p| p.1).collect();
            let his: Vec<f64> = pairs_by_exp[j].iter().map(|p| p.2).collect();
            let d_min = if spec.is_futures_style_margin() {
                1.0
            } else {
                (-cfg.max_rate * times[j]).exp()
            };
            let d_max = if spec.is_futures_style_margin() {
                1.0
            } else if cfg.allow_negative_rates {
                1.02
            } else {
                1.0
            };
            conflicts[j] = minimax_parity_conflict(&ks, &los, &his, chain.tick, d_min, d_max)?;
        }
    }

    // Flatten normalized pairs: (j, k_sc, lo_sc, hi_sc, eff_scale, atm_w)
    let mut all_pairs: Vec<(usize, f64, f64, f64, f64, f64)> = Vec::new();
    for j in 0..n {
        let mj = pairs_by_exp[j].len();
        if mj == 0 {
            continue;
        }
        let exp_norm = (12.0 / mj as f64).min(1.0);
        for &(k, lo, hi, spread, _md) in &pairs_by_exp[j] {
            let rel_dist = (k.max(1e-8) / rough_f[j]).ln().abs();
            let atm_w = if atm_focus {
                (-0.5 * rel_dist * rel_dist).exp() * exp_norm
            } else {
                exp_norm
            };
            let eff_scale =
                (spread.max(2.0 * chain.tick) / s_scale).max(2.0 * chain.tick / s_scale);
            all_pairs.push((j, k / s_scale, lo / s_scale, hi / s_scale, eff_scale, atm_w));
        }
    }

    let m = all_pairs.len();
    let n_var = 3 * n + 1 + 2 * m;
    let idx_a = |j: usize| j;
    let idx_s0 = n;
    let idx_d = |j: usize| n + 1 + j;
    let idx_cd = |j: usize| 2 * n + 1 + j;
    let idx_xp = |p: usize| 3 * n + 1 + p;
    let idx_xn = |p: usize| 3 * n + 1 + m + p;

    let mut p_coo = CooBuilder::with_capacity(n_var, n_var, 8 * m + 40 * n);
    let mut q_vec = vec![0.0_f64; n_var];

    // 1. Robust L1 + L2 pair slack loss + weak midpoint tie-breaker
    let l1_weight = 1.0;
    let l2_weight = 0.25;
    let mid_tie = 2e-3;
    for (p, &(j, k_sc, lo_sc, hi_sc, eff_scale, atm_w)) in all_pairs.iter().enumerate() {
        let w_l1 = l1_weight * atm_w / eff_scale;
        let w_l2 = l2_weight * atm_w / (eff_scale * eff_scale);
        q_vec[idx_xp(p)] += w_l1;
        q_vec[idx_xn(p)] += w_l1;
        p_coo.add_quad(&[(idx_xp(p), 1.0)], w_l2);
        p_coo.add_quad(&[(idx_xn(p), 1.0)], w_l2);

        let mid_sc = 0.5 * (lo_sc + hi_sc);
        let w_mid = mid_tie * atm_w / (eff_scale * eff_scale);
        p_coo.add_quad(&[(idx_a(j), 1.0), (idx_d(j), -k_sc)], w_mid);
        q_vec[idx_a(j)] += -2.0 * w_mid * mid_sc;
        q_vec[idx_d(j)] += 2.0 * w_mid * k_sc * mid_sc;
    }

    // 2. Economic regularization on D(T) and A_tilde(T) = A(T) + cdiv(T)
    let lam_d_curv = 25.0;
    let lam_a_curv = if is_futures { 0.0 } else { 25.0 };
    let lam_q_zero = if is_futures { 0.0 } else { 1.0 };
    let lam_div_l1 = if is_futures { 100.0 } else { 0.25 };

    for j in 0..n {
        if j == 0 {
            p_coo.add_quad(&[(idx_cd(0), 1.0)], 1e-3);
        } else {
            p_coo.add_quad(&[(idx_cd(j), 1.0), (idx_cd(j - 1), -1.0)], 1e-3);
        }
    }

    for j in 0..n {
        let tj = times[j].max(1.0 / 365.0);
        if is_futures {
            if pub_f[j].is_finite() && fut_anchor_w[j] > 0.0 {
                let f_sc = pub_f[j] / s_scale;
                p_coo.add_quad(&[(idx_a(j), 1.0), (idx_d(j), -f_sc)], fut_anchor_w[j]);
            } else {
                p_coo.add_quad(&[(idx_a(j), 1.0), (idx_s0, -1.0)], 1e-3);
            }
            let d_ref = if spec.is_futures_style_margin() {
                1.0
            } else {
                (-0.02 * tj).exp()
            };
            let w_dr = 5.0;
            p_coo.add_quad(&[(idx_d(j), 1.0)], w_dr);
            q_vec[idx_d(j)] += -2.0 * w_dr * d_ref;
        } else {
            let w_q = lam_q_zero / tj.max(0.05);
            p_coo.add_quad(&[(idx_a(j), 1.0), (idx_cd(j), 1.0), (idx_s0, -1.0)], w_q);
            let d_ref = (-0.03 * tj).exp();
            let w_dr = 1e-3;
            p_coo.add_quad(&[(idx_d(j), 1.0)], w_dr);
            q_vec[idx_d(j)] += -2.0 * w_dr * d_ref;
        }
    }

    if is_futures {
        p_coo.add_quad(&[(idx_s0, 1.0)], 1e-3);
        q_vec[idx_s0] += -2.0 * 1e-3;
    }

    for j in 0..n.saturating_sub(1) {
        let dt_prev = (times[j] - if j == 0 { 0.0 } else { times[j - 1] }).max(1.0 / 365.0);
        let dt_next = (times[j + 1] - times[j]).max(1.0 / 365.0);
        let w_d = lam_d_curv * 0.5 * (dt_prev + dt_next);
        if j == 0 {
            let c0 = -(1.0 / dt_next + 1.0 / dt_prev);
            let c1 = 1.0 / dt_next;
            let c_const = 1.0 / dt_prev;
            p_coo.add_quad(&[(idx_d(0), c0), (idx_d(1), c1)], w_d);
            q_vec[idx_d(0)] += 2.0 * w_d * c0 * c_const;
            q_vec[idx_d(1)] += 2.0 * w_d * c1 * c_const;
        } else {
            p_coo.add_quad(
                &[
                    (idx_d(j - 1), 1.0 / dt_prev),
                    (idx_d(j), -(1.0 / dt_next + 1.0 / dt_prev)),
                    (idx_d(j + 1), 1.0 / dt_next),
                ],
                w_d,
            );
        }

        if lam_a_curv > 0.0 {
            let w_a = lam_a_curv * 0.5 * (dt_prev + dt_next);
            let inv_p = 1.0 / dt_prev;
            let inv_n = 1.0 / dt_next;
            let c_mid = -(inv_p + inv_n);
            if j == 0 {
                p_coo.add_quad(
                    &[
                        (idx_s0, inv_p),
                        (idx_a(0), c_mid),
                        (idx_cd(0), c_mid),
                        (idx_a(1), inv_n),
                        (idx_cd(1), inv_n),
                    ],
                    w_a,
                );
            } else {
                p_coo.add_quad(
                    &[
                        (idx_a(j - 1), inv_p),
                        (idx_cd(j - 1), inv_p),
                        (idx_a(j), c_mid),
                        (idx_cd(j), c_mid),
                        (idx_a(j + 1), inv_n),
                        (idx_cd(j + 1), inv_n),
                    ],
                    w_a,
                );
            }
        }
    }

    // Inequality constraints: A_con x <= b_con
    let est_rows = 4 * m + 7 * n + 2;
    let mut a_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(8 * m + 16 * n);
    let mut b_vec: Vec<f64> = Vec::with_capacity(est_rows);
    let mut row_id = 0usize;

    let mut add_ineq = |terms: &[(usize, f64)], rhs: f64| {
        for &(col, val) in terms {
            a_triplets.push((row_id, col, val));
        }
        b_vec.push(rhs);
        row_id += 1;
    };

    for (p, &(j, k_sc, lo_sc, hi_sc, _eff, _w)) in all_pairs.iter().enumerate() {
        add_ineq(
            &[(idx_a(j), 1.0), (idx_d(j), -k_sc), (idx_xp(p), -1.0)],
            hi_sc,
        );
        add_ineq(
            &[(idx_a(j), -1.0), (idx_d(j), k_sc), (idx_xn(p), -1.0)],
            -lo_sc,
        );
        add_ineq(&[(idx_xp(p), -1.0)], 0.0);
        add_ineq(&[(idx_xn(p), -1.0)], 0.0);
    }

    for j in 0..n {
        let (d_lo, d_hi) = if spec.is_futures_style_margin() {
            (1.0, 1.0)
        } else {
            let eff_max_r = if is_futures && pub_f[j].is_finite() {
                cfg.max_rate.min(0.06)
            } else {
                cfg.max_rate
            };
            let lo = (-eff_max_r * times[j]).exp();
            let hi = if cfg.allow_negative_rates {
                (0.05 * times[j]).exp()
            } else {
                1.0
            };
            (lo, hi)
        };
        add_ineq(&[(idx_d(j), -1.0)], -d_lo);
        add_ineq(&[(idx_d(j), 1.0)], d_hi);
        add_ineq(&[(idx_a(j), -1.0)], -0.1);
        if j == 0 {
            add_ineq(&[(idx_cd(0), -1.0)], 0.0);
        } else {
            add_ineq(&[(idx_cd(j - 1), 1.0), (idx_cd(j), -1.0)], 0.0);
        }
        let div_cap = (0.05 + 0.20 * times[j]).min(0.25);
        add_ineq(&[(idx_cd(j), 1.0), (idx_s0, -div_cap)], 0.0);
        if !cfg.allow_negative_rates {
            if j > 0 {
                add_ineq(&[(idx_d(j), 1.0), (idx_d(j - 1), -1.0)], 0.0);
            }
            if !is_futures {
                add_ineq(&[(idx_a(j), 1.0), (idx_s0, -(0.02 * times[j]).exp())], 0.0);
            }
        }
    }
    add_ineq(&[(idx_s0, -1.0)], -0.1);

    let p_csc = p_coo.into_csc();
    let mut a_coo = CooBuilder::with_capacity(row_id, n_var, a_triplets.len());
    for (r, c, v) in a_triplets {
        a_coo.push(r, c, v);
    }
    let a_csc = a_coo.into_csc();
    let cones = [SupportedConeT::NonnegativeConeT(row_id)];

    // 2-pass Candes-Wakin-Boyd reweighted L1 on discrete dividend steps
    let mut step_weights = vec![lam_div_l1; n];
    let mut x_sol = vec![0.0_f64; n_var];
    for _rw in 0..2 {
        let mut q_cur = q_vec.clone();
        for j in 0..n.saturating_sub(1) {
            q_cur[idx_cd(j)] += step_weights[j] - step_weights[j + 1];
        }
        q_cur[idx_cd(n - 1)] += step_weights[n - 1];

        let settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .tol_gap_abs(1e-10)
            .tol_gap_rel(1e-10)
            .tol_feas(1e-10)
            .build()
            .or_raise(|| UnfoldError::solver_failure("invalid carry QP settings"))?;
        let mut solver = DefaultSolver::new(&p_csc, &q_cur, &a_csc, &b_vec, &cones, settings)
            .or_raise(|| UnfoldError::solver_failure("carry QP solver initialization failed"))?;
        solver.solve();
        ensure_solver_ok(
            "carry QP",
            solver.solution.status,
            solver.solution.iterations,
            &solver.solution.x,
        )?;
        x_sol.copy_from_slice(&solver.solution.x);

        let mut prev_cd = 0.0;
        let mut deltas = vec![0.0; n];
        let mut max_d = 0.0_f64;
        for j in 0..n {
            let cd = x_sol[idx_cd(j)].max(0.0);
            let dj = (cd - prev_cd).max(0.0);
            deltas[j] = dj;
            max_d = max_d.max(dj);
            prev_cd = cd;
        }
        if max_d < 2e-4 {
            break;
        }
        let eps_rw = 2.0e-3;
        for j in 0..n {
            step_weights[j] = lam_div_l1 * (2.5 * eps_rw / (deltas[j] + eps_rw));
        }
    }

    let a_est: Vec<f64> = (0..n).map(|j| x_sol[idx_a(j)] * s_scale).collect();
    let mut s0_est = x_sol[idx_s0] * s_scale;
    let d_est: Vec<f64> = (0..n).map(|j| x_sol[idx_d(j)]).collect();
    let mut prev_cd = 0.0;
    let mut div_steps = vec![0.0; n];
    for j in 0..n {
        let cd = (x_sol[idx_cd(j)] * s_scale).max(0.0);
        let d_j = (cd - prev_cd).max(0.0);
        div_steps[j] = if d_j >= 5e-4 * s0_est { d_j } else { 0.0 };
        prev_cd = cd;
    }

    let f_est: Vec<f64> = (0..n).map(|j| a_est[j] / d_est[j]).collect();
    let r_est: Vec<f64> = (0..n)
        .map(|j| -d_est[j].max(1e-12).ln() / times[j].max(1e-8))
        .collect();

    let (q_est, q_cont_est) = if is_futures {
        s0_est = f_est[0];
        (r_est.clone(), r_est.clone())
    } else {
        let mut cum = 0.0;
        let mut q_e = Vec::with_capacity(n);
        let mut qc_e = Vec::with_capacity(n);
        for j in 0..n {
            cum += div_steps[j];
            let a_tilde = a_est[j] + cum;
            q_e.push(-(a_est[j] / s0_est).max(1e-12).ln() / times[j].max(1e-8));
            qc_e.push(-(a_tilde / s0_est).max(1e-12).ln() / times[j].max(1e-8));
        }
        (q_e, qc_e)
    };

    let dividends = (!is_futures).then(|| DividendSchedule::new(&times, &d_est, div_steps));
    Ok(CarryCurve {
        expiries,
        times,
        d: d_est,
        a: a_est,
        f: f_est,
        r: r_est,
        q: q_est,
        s0: s0_est,
        parity_conflict_ticks: conflicts,
        dividends,
        q_cont: q_cont_est,
        spec,
        spot: (!is_futures).then_some(s0_est),
        sources: (0..n)
            .map(|j| CarrySource::JointFit {
                parity_pairs: pairs_by_exp[j].len(),
                public_forward_weight: pub_f[j].is_finite().then_some(fut_anchor_w[j]),
            })
            .collect(),
    })
}

/// Exact model-free OTM static-arbitrage outlier detector (monotonicity + 2-pass unified 3-point
/// convexity).
///
/// Returns `(outlier_ids, max_mono_ticks, outlier_frac)`.
pub(crate) fn detect_otm_static_outliers(
    chain: &PreparedChain,
    carry: &CarryCurve,
) -> (HashSet<usize>, f64, f64) {
    let is_inv = chain.spec.is_inverse();

    let mut by_exp_side: BTreeMap<(usize, bool), Vec<usize>> = BTreeMap::new();
    // (x, c_bid, c_ask, tick_norm, row index)
    type UnifiedOtmRow = (f64, f64, f64, f64, usize);
    let mut by_exp_unified: BTreeMap<usize, Vec<UnifiedOtmRow>> = BTreeMap::new();
    let mut n_otm_2s = 0usize;

    for (i, row) in chain.rows.iter().enumerate() {
        let Some((bid, ask)) = row.bid_ask() else {
            continue;
        };
        let j = row.expiry;
        let x = row.k / carry.f[j];
        let is_otm = (row.is_call && x >= 1.0 - 1e-12) || (!row.is_call && x < 1.0 - 1e-12);
        if !is_otm {
            continue;
        }
        by_exp_side.entry((j, row.is_call)).or_default().push(i);
        let aj = if is_inv { 1.0 } else { carry.a[j] };
        let (cb, ca) = if row.is_call {
            (bid / aj, ask / aj)
        } else {
            (bid / aj + (1.0 - x), ask / aj + (1.0 - x))
        };
        by_exp_unified
            .entry(j)
            .or_default()
            .push((x, cb, ca, row.tick / aj, i));
        n_otm_2s += 1;
    }

    let mut outlier_ids: HashSet<usize> = HashSet::new();
    let mut max_mono_ticks = 0.0_f64;

    for ((_j, is_c), mut rlist) in by_exp_side {
        rlist.sort_by(|&a, &b| chain.rows[a].k.total_cmp(&chain.rows[b].k));
        if !is_c {
            rlist.reverse();
        }
        let mut min_ask = f64::INFINITY;
        for i in rlist {
            let r = &chain.rows[i];
            // SAFETY: by_exp_side only receives rows that passed the bid_ask check above.
            let (bid, ask) = r
                .bid_ask()
                .expect("an OTM outlier candidate has both prices");
            let vt = (bid - min_ask) / r.tick.max(1e-12);
            max_mono_ticks = max_mono_ticks.max(vt);
            if vt > 1.0 {
                outlier_ids.insert(i);
            }
            min_ask = min_ask.min(ask);
        }
    }

    // Unified 2-pass 3-point butterfly convexity across ALL OTM quotes (seamless across Put/Call
    // ATM seam)
    for (_j, mut ulist) in by_exp_unified {
        ulist.sort_by(|a, b| a.0.total_cmp(&b.0));
        let m_u = ulist.len();
        if m_u < 3 {
            continue;
        }
        let mut up_flagged: HashSet<usize> = HashSet::new();
        for i in 1..(m_u - 1) {
            let (xl, _cbl, cal, _tl, _idl) = ulist[i - 1];
            let (xm, cbm, _cam, tm, idm) = ulist[i];
            let (xr, _cbr, car, _tr, _idr) = ulist[i + 1];
            let dx = xr - xl;
            if dx <= 1e-12 {
                continue;
            }
            let w_r = (xm - xl) / dx;
            let w_l = 1.0 - w_r;
            let chord_hi = w_l * cal + w_r * car;
            let viol_up = (cbm - chord_hi) / tm.max(1e-12);
            let same_side = (xr < 1.0 - 1e-12) || (xl >= 1.0 - 1e-12);
            if same_side && viol_up > 0.0 {
                max_mono_ticks = max_mono_ticks.max(viol_up);
            }
            if viol_up > 1.0 {
                outlier_ids.insert(idm);
                up_flagged.insert(idm);
            }
        }
        for i in 1..(m_u - 1) {
            let (xl, cbl, _cal, _tl, idl) = ulist[i - 1];
            let (xm, _cbm, cam, tm, idm) = ulist[i];
            let (xr, cbr, _car, _tr, idr) = ulist[i + 1];
            if up_flagged.contains(&idm) {
                continue;
            }
            if i >= 2 {
                let (xll, _cbll, call, _tll, idll) = ulist[i - 2];
                if !up_flagged.contains(&idl) && !up_flagged.contains(&idll) && xl > xll + 1e-12 {
                    let lb = cbl + ((xm - xl) / (xl - xll)) * (cbl - call);
                    let viol_dn = (lb - cam) / tm.max(1e-12);
                    if viol_dn > 1.0 {
                        outlier_ids.insert(idm);
                    }
                }
            }
            if i + 2 < m_u {
                let (xrr, _cbrr, carr, _trr, idrr) = ulist[i + 2];
                if !up_flagged.contains(&idr) && !up_flagged.contains(&idrr) && xrr > xr + 1e-12 {
                    let lb = cbr + ((xr - xm) / (xrr - xr)) * (cbr - carr);
                    let viol_dn = (lb - cam) / tm.max(1e-12);
                    if viol_dn > 1.0 {
                        outlier_ids.insert(idm);
                    }
                }
            }
        }
    }

    let outlier_frac = outlier_ids.len() as f64 / n_otm_2s.max(1) as f64;
    (outlier_ids, max_mono_ticks, outlier_frac)
}

#[cfg(test)]
mod tests {
    use super::DividendSchedule;

    #[test]
    fn dividend_windows_skip_gaps_and_reuse_cash_amounts_across_expiries() {
        let schedule = DividendSchedule::new(
            &[0.25, 0.50, 0.75, 1.0],
            &[0.98, 0.96, 0.94, 0.92],
            vec![0.99, 0.0, 1.90, 0.0],
        );
        let [first, second] = schedule.events() else {
            panic!("expected two events");
        };
        assert_eq!((first.earliest, first.latest), (0.0, 0.25));
        assert_eq!((second.earliest, second.latest), (0.50, 0.75));
        assert_eq!(first.estimated_time, 0.125);
        assert_eq!(second.estimated_time, 0.625);
        assert!((first.estimated_cash - 1.0).abs() < 1e-12);
        assert!((second.estimated_cash - 2.0).abs() < 1e-12);
        let all = schedule.cash_flows_before(1.0);
        assert_eq!(all.len(), 2);
        assert_eq!(schedule.cash_flows_before(0.25), all[..1]);
        assert_eq!(schedule.cash_flows_before(0.50), all[..1]);
        assert_eq!(schedule.cash_flows_before(0.75), all);
    }
}
