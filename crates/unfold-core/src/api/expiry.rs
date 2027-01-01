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

//! Borrowed public query handles.

use std::fmt;
use std::ops::RangeBounds;

use crate::ir::carry::CarrySource;
use crate::ir::contract::DeltaBasis;
use crate::ir::contract::OptionKind;
use crate::pricing::black::BlackGreeks;
use crate::query::carry::CarryPoint;
use crate::query::expiry::ExpiryView;
use crate::query::expiry::InterpolatedExpiryView;
use crate::query::expiry::delta::DeltaPoint;
use crate::query::expiry::distribution::DistributionView;
use crate::query::expiry::distribution::expectation::ExpectationEstimate;
use crate::query::expiry::distribution::expectation::ExpectationOptions;
use crate::query::expiry::distribution::moments::Moments;
use crate::query::expiry::distribution::variance::ModelFreeVariance;
use crate::query::expiry::greeks::DualGreeks;
use crate::query::expiry::greeks::SurfaceGreeks;
use crate::query::expiry::pricer::PricerView;
use crate::support::error::Result;

macro_rules! smile_queries {
    () => {
        /// Sticky-moneyness sensitivities on the undiscounted forward basis.
        /// For inverse contracts these differentiate the quote equivalent `F * V_coin`.
        pub fn surface_greeks(&self, kind: OptionKind, strike: f64) -> Result<SurfaceGreeks> {
            self.inner.surface_greeks(kind, strike)
        }

        /// [`SurfaceGreeks`] at fixed strike with the normalized smile held fixed.
        /// Unsupported bases are rejected before checking that the strike and
        /// its forward ratio are finite and positive. No IV or exercise tree is needed.
        pub fn surface_greeks_with(
            &self,
            kind: OptionKind,
            strike: f64,
            basis: DeltaBasis,
        ) -> Result<SurfaceGreeks> {
            self.inner.surface_greeks_with(kind, strike, basis)
        }

        /// Strike derivatives of [European price](Self::european_price) in native
        /// premium units. Both the strike and its ratio to the forward must be
        /// finite and positive. No implied volatility or exercise tree is needed.
        pub fn dual_greeks(&self, kind: OptionKind, strike: f64) -> Result<DualGreeks> {
            self.inner.dual_greeks(kind, strike)
        }

        /// European-equivalent Black Greeks on the undiscounted forward basis.
        /// See [`Self::black_greeks_with`] for strike and IV requirements.
        pub fn black_greeks(&self, kind: OptionKind, strike: f64) -> Result<Option<BlackGreeks>> {
            self.inner.black_greeks(kind, strike)
        }

        /// Fixed-volatility [`BlackGreeks`] at the strict [IV](Self::iv).
        /// Returns `None` when that IV is unavailable. Unsupported bases are
        /// rejected before checking the strike or looking up IV.
        pub fn black_greeks_with(
            &self,
            kind: OptionKind,
            strike: f64,
            basis: DeltaBasis,
        ) -> Result<Option<BlackGreeks>> {
            self.inner.black_greeks_with(kind, strike, basis)
        }

        /// [`Self::smile_at_delta_with`] using undiscounted Black forward delta.
        pub fn smile_at_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<DeltaPoint>> {
            self.inner.smile_at_delta(kind, delta)
        }

        /// Resolve a signed Black delta using strict European-equivalent [IV](Self::iv).
        /// Calls require positive and puts negative delta, with magnitude below the
        /// [basis](DeltaBasis) multiplier. Returns `None` for unavailable strikes or IV.
        /// Invalid inputs or unsupported bases return
        /// [`InvalidInput`](crate::ErrorKind::InvalidInput). Ambiguity or failed convergence
        /// returns [`SolverFailure`](crate::ErrorKind::SolverFailure).
        pub fn smile_at_delta_with(
            &self,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<DeltaPoint>> {
            self.inner.smile_at_delta_with(kind, delta, basis)
        }

        /// Strike from [`Self::smile_at_delta`].
        pub fn strike_for_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<f64>> {
            self.inner.strike_for_delta(kind, delta)
        }

        /// Strike from [`Self::smile_at_delta_with`].
        pub fn strike_for_delta_with(
            &self,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<f64>> {
            self.inner.strike_for_delta_with(kind, delta, basis)
        }

        /// Strict IV from [`Self::smile_at_delta`].
        pub fn iv_at_delta(&self, kind: OptionKind, delta: f64) -> Result<Option<f64>> {
            self.inner.iv_at_delta(kind, delta)
        }

        /// Strict IV from [`Self::smile_at_delta_with`].
        pub fn iv_at_delta_with(
            &self,
            kind: OptionKind,
            delta: f64,
            basis: DeltaBasis,
        ) -> Result<Option<f64>> {
            self.inner.iv_at_delta_with(kind, delta, basis)
        }

        /// Total implied variance to expiry, `iv(strike)² × maturity`.
        /// Uses the strict European-equivalent [IV](Self::iv), including for American
        /// options. Preserves both the errors and the `Ok(None)` result of [`Self::iv`].
        pub fn total_variance(&self, strike: f64) -> Result<Option<f64>> {
            self.inner.total_variance(strike)
        }
    };
}

/// One fitted expiry, borrowed from a [`Surface`](crate::Surface).
///
/// Use [`Surface::expiries`](crate::Surface::expiries) to visit fitted expiries in ascending
/// maturity order. [`Self::delivery`] identifies the underlying futures contract when supplied.
/// For a single column across all maturities, use [`Surface::carry`](crate::Surface::carry).
#[derive(Clone, Copy)]
pub struct Expiry<'a> {
    pub(super) inner: ExpiryView<'a>,
}

impl<'a> Expiry<'a> {
    /// Label supplied with the quotes, if any.
    pub fn label(&self) -> Option<&'a str> {
        self.inner.label()
    }

    /// Supplied futures delivery, or `None` for independent futures and spot options.
    pub fn delivery(&self) -> Option<&'a str> {
        self.inner.delivery()
    }

    /// Time to expiry in years.
    pub fn maturity(&self) -> f64 {
        self.inner.maturity()
    }

    /// Forward price F(T).
    pub fn forward(&self) -> f64 {
        self.inner.forward()
    }

    /// Discount factor D(T) for upfront linear contracts.
    pub fn discount_factor(&self) -> Option<f64> {
        self.inner.discount_factor()
    }

    /// Prepaid forward D(T) F(T) for upfront linear contracts.
    pub fn prepaid_forward(&self) -> Option<f64> {
        self.inner.prepaid_forward()
    }

    /// Continuously compounded zero rate for upfront linear contracts.
    pub fn zero_rate(&self) -> Option<f64> {
        self.inner.zero_rate()
    }

    /// Total implied yield including discrete dividends, for linear spot options.
    pub fn implied_yield(&self) -> Option<f64> {
        self.inner.implied_yield()
    }

    /// How the forward at this maturity was obtained.
    pub fn carry_source(&self) -> CarrySource {
        self.inner.carry_source()
    }

    /// Lowest and highest listed strikes with two-sided quotes selected by the
    /// resolved reporting and scoring rule. A listed two-sided quote still
    /// counts even if the American fit screens out its bid.
    /// The default joint fit also considers quotes outside this range.
    ///
    /// One-sided bounds do not extend the range. A single strike gives equal
    /// endpoints. Returns `None` if no selected quote has both a bid and an ask.
    pub fn quoted_strike_range(&self) -> Option<(f64, f64)> {
        self.inner.quoted_strike_range()
    }

    /// Risk-neutral distribution of the terminal price at this expiry.
    pub fn distribution(&self) -> Distribution<'a> {
        Distribution {
            inner: self.inner.distribution(),
        }
    }

    /// Create a reusable pricer with the fit's minimum tree size.
    pub fn pricer(&self) -> Pricer<'a> {
        Pricer {
            inner: self.inner.pricer(),
        }
    }

    /// Price with the contract's exercise style and the fit's pricing settings.
    /// Accepts finite, nonnegative strikes, including the zero-strike limit.
    pub fn price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.inner.price(kind, strike)
    }

    /// Price (kind, strike) pairs in input order, sharing the tree schedules.
    /// On failure the error identifies the first invalid pair by its zero-based index.
    pub fn prices(&self, contracts: &[(OptionKind, f64)]) -> Result<Vec<f64>> {
        self.inner.prices(contracts)
    }

    /// Price assuming European exercise, even for an American contract.
    /// Accepts the same strikes as [`Self::price`].
    pub fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.inner.european_price(kind, strike)
    }

    /// Contract price minus [`Self::european_price`]. Zero for European contracts.
    /// Accepts the same strikes as [`Self::price`].
    pub fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.inner.early_exercise_premium(kind, strike)
    }

    /// Annualized Black-76 IV implied by [`Self::european_price`], including for
    /// American contracts.
    ///
    /// | Result | Meaning |
    /// | --- | --- |
    /// | `Ok(Some(iv))` | The price implies an annualized volatility. |
    /// | `Ok(None)` | Time value is negligible or inversion failed. |
    /// | `Err(...)` | The strike or its ratio to the forward is outside the valid range. |
    ///
    /// Use [`Self::iv_smoothed`] to blend in a flat wing IV. To skip unavailable
    /// values while propagating input errors, use `?` before matching the option.
    ///
    /// ```
    /// # fn smile(expiry: unfold_core::Expiry<'_>, strikes: &[f64]) -> unfold_core::Result<()> {
    /// for &k in strikes {
    ///     let Some(iv) = expiry.iv(k)? else { continue };
    ///     println!("{k} {iv}");
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) unless both the
    /// strike and its ratio to the forward are finite and strictly positive.
    pub fn iv(&self, strike: f64) -> Result<Option<f64>> {
        self.inner.iv(strike)
    }

    /// Strict implied volatility at the forward strike.
    pub fn atm_iv(&self) -> Option<f64> {
        self.inner.atm_iv()
    }

    /// [Total implied variance](Self::total_variance) at the forward strike.
    /// Uses the fitted IV without the adjustments applied for maturity interpolation.
    pub fn atm_total_variance(&self) -> Option<f64> {
        self.inner.atm_total_variance()
    }

    /// European-equivalent IV for a positive strike. At low time value, it blends
    /// toward a flat wing IV adjusted to the fitted smile where possible.
    /// Far-wing values may diverge from [`Self::iv`].
    /// Rejects invalid strikes just like [`Self::iv`].
    pub fn iv_smoothed(&self, strike: f64) -> Result<f64> {
        self.inner.iv_smoothed(strike)
    }

    smile_queries!();
}

impl Expiry<'_> {
    /// Annualized [model-free implied variance](ModelFreeVariance) from the
    /// European-equivalent terminal distribution (VIX-style continuous strikes).
    ///
    /// As for [`Distribution::quoted_mass`](crate::Distribution::quoted_mass), a
    /// breakdown is available for fitted expiries with a [quoted span](Self::quoted_strike_range).
    /// A single strike contributes zero quoted variance and gives a tail share
    /// of one for positive full variance. If restored metadata cannot represent
    /// the span as positive forward ratios, only full variance is returned.
    pub fn model_free_variance(&self) -> Result<ModelFreeVariance> {
        self.inner.model_free_variance()
    }

    /// Annualized [model-free implied variance](ModelFreeVariance) contributed by
    /// OTM strikes in `range`. Specify strikes in price units. Unbounded
    /// endpoints extend to zero and infinity. Inclusion flags have no effect and equal bounds give
    /// zero.
    ///
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) for reversed,
    /// negative or nonfinite explicit bounds, or if normalization loses a
    /// positive endpoint or collapses distinct strikes to the same ratio.
    pub fn model_free_variance_in(&self, range: impl RangeBounds<f64>) -> Result<f64> {
        self.inner.model_free_variance_in(range)
    }
}

impl fmt::Debug for Expiry<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

/// European-equivalent prices and distribution from
/// [`Surface::interpolate_expiry`](crate::Surface::interpolate_expiry). Before the first expiry,
/// linear spot uses the fitted spot and inverse spot requires `spot_ref`. Futures cannot
/// extrapolate there. No exercise tree is built.
#[derive(Clone, Copy)]
pub struct InterpolatedExpiry<'a> {
    pub(super) inner: InterpolatedExpiryView<'a>,
}

impl<'a> InterpolatedExpiry<'a> {
    /// Supplied futures delivery, if any.
    pub fn delivery(&self) -> Option<&'a str> {
        self.inner.delivery()
    }

    /// Carry at the requested maturity.
    pub fn carry(&self) -> CarryPoint {
        self.inner.carry()
    }

    /// Time to expiry in years.
    pub fn maturity(&self) -> f64 {
        self.inner.maturity()
    }

    /// Forward price.
    pub fn forward(&self) -> f64 {
        self.inner.forward()
    }

    /// Discount factor for upfront linear contracts.
    pub fn discount_factor(&self) -> Option<f64> {
        self.inner.discount_factor()
    }

    /// Discounted forward for upfront linear contracts.
    pub fn prepaid_forward(&self) -> Option<f64> {
        self.inner.prepaid_forward()
    }

    /// Continuously compounded zero rate.
    pub fn zero_rate(&self) -> Option<f64> {
        self.inner.zero_rate()
    }

    /// Total implied yield for linear spot.
    pub fn implied_yield(&self) -> Option<f64> {
        self.inner.implied_yield()
    }

    /// European price in contract units, including the zero-strike limit.
    pub fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.inner.european_price(kind, strike)
    }

    /// Annualized Black IV at a positive strike, if invertible.
    pub fn iv(&self, strike: f64) -> Result<Option<f64>> {
        self.inner.iv(strike)
    }

    /// Strict [implied volatility](Self::iv) at the forward strike.
    /// Propagates errors from computing time value before the first listed expiry.
    pub fn atm_iv(&self) -> Result<Option<f64>> {
        self.inner.atm_iv()
    }

    /// [Total implied variance](Self::total_variance) at the forward strike.
    /// Uses [`Self::atm_iv`] at the requested maturity, preserving errors and `Ok(None)`.
    pub fn atm_total_variance(&self) -> Result<Option<f64>> {
        self.inner.atm_total_variance()
    }

    /// Terminal distribution in price units.
    pub fn distribution(&self) -> Distribution<'a> {
        Distribution {
            inner: self.inner.distribution(),
        }
    }

    smile_queries!();
}

impl InterpolatedExpiry<'_> {
    /// Annualized [model-free implied variance](ModelFreeVariance) from the
    /// European-equivalent terminal distribution. An exact listed maturity
    /// retains the [fitted breakdown](Expiry::model_free_variance) when available.
    /// Blended and contracted expiries have no quoted span.
    ///
    /// For constant maturity, [`Surface::interpolate_expiry`](crate::Surface::interpolate_expiry)
    /// uses the surface's ATM variance clock rather than Cboe's calendar-time
    /// linear interpolation.
    ///
    /// ```
    /// # fn example(surface: &unfold_core::Surface) -> unfold_core::Result<()> {
    /// let vol = surface
    ///     .interpolate_expiry(30.0 / 365.0)?
    ///     .model_free_variance()?
    ///     .vol();
    /// # Ok(())
    /// # }
    /// ```
    pub fn model_free_variance(&self) -> Result<ModelFreeVariance> {
        self.inner.model_free_variance()
    }

    /// Annualized [model-free implied variance](ModelFreeVariance) restricted to
    /// strikes in `range`. Uses the interpolated forward and the same strike
    /// units and validation as
    /// [`Expiry::model_free_variance_in`](crate::Expiry::model_free_variance_in).
    pub fn model_free_variance_in(&self, range: impl RangeBounds<f64>) -> Result<f64> {
        self.inner.model_free_variance_in(range)
    }
}

impl<'a> fmt::Debug for InterpolatedExpiry<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

/// Risk-neutral distribution of the terminal underlying price for one expiry.
///
/// Queries start in price units. Use [`normalized()`](Self::normalized) for
/// forward ratios or [`log_returns()`](Self::log_returns) for their natural logs.
/// Each view uses the same European-equivalent curve, including for American
/// options. For inverse contracts, premiums are in coins, but the distribution
/// describes the price of one coin in the quote currency. Probabilities use the
/// quote currency's forward measure, assuming no discounting in coins.
///
/// Density, probabilities and quantiles use the same unit-mass distribution.
/// Each fitted component treats negative knot densities within the default
/// shape tolerance (1e-6 in forward ratios) as zero and divides the density
/// by its total resolved mass before blending.
///
/// ```
/// # fn example(expiry: unfold_core::Expiry<'_>) -> unfold_core::Result<()> {
/// let dist = expiry.distribution();
/// let lower = dist.quantile(0.10);
/// let upper = dist.quantile(0.90);
/// let within_10_pct = dist.normalized().prob_between(0.9, 1.1);
/// let downside = dist.condition(..expiry.forward())?;
/// let quartiles = downside.quantiles(&[0.25, 0.50, 0.75]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy)]
pub struct Distribution<'a> {
    pub(super) inner: DistributionView<'a>,
}

impl<'a> Distribution<'a> {
    /// Use the ratio to the forward, so a strike `K` is queried at `K / F`.
    pub fn normalized(&self) -> Self {
        Self {
            inner: self.inner.normalized(),
        }
    }

    /// Use `ln(K / F)` relative to the forward at this expiry, even from a normalized view.
    pub fn log_returns(&self) -> Self {
        Self {
            inner: self.inner.log_returns(),
        }
    }

    /// Restrict this view in its current units. Open endpoints have zero
    /// density. Further restrictions intersect this one. Explicit bounds
    /// must be finite and the retained mass must be positive and normal.
    pub fn condition(&self, range: impl RangeBounds<f64>) -> Result<Self> {
        self.inner.condition(range).map(|inner| Self { inner })
    }

    /// Densities in input order.
    pub fn densities(&self, values: &[f64]) -> Vec<f64> {
        self.inner.densities(values)
    }

    /// Cumulative probabilities in input order.
    pub fn cdfs(&self, values: &[f64]) -> Vec<f64> {
        self.inner.cdfs(values)
    }

    /// Survival probabilities in input order.
    pub fn probs_above(&self, values: &[f64]) -> Vec<f64> {
        self.inner.probs_above(values)
    }

    /// Invert probabilities in input order, including uniform samples in (0, 1).
    pub fn quantiles(&self, probs: &[f64]) -> Vec<Option<f64>> {
        self.inner.quantiles(probs)
    }

    /// Probability density per unit of the active coordinate. Integrating it
    /// over an interval gives [`prob_between`](Self::prob_between), including
    /// after conditioning.
    pub fn density(&self, value: f64) -> f64 {
        self.inner.density(value)
    }

    /// Probability of finishing at or below `value` in the active coordinate.
    pub fn cdf(&self, value: f64) -> f64 {
        self.inner.cdf(value)
    }

    /// Probability of finishing above `value`, retaining precision in the right tail.
    pub fn prob_above(&self, value: f64) -> f64 {
        self.inner.prob_above(value)
    }

    /// Probability of finishing in `(lo, hi]`. Empty or reversed intervals have zero mass.
    pub fn prob_between(&self, lo: f64, hi: f64) -> f64 {
        self.inner.prob_between(lo, hi)
    }

    /// Fitted probability inside [the selected strike span](Expiry::quoted_strike_range)
    /// in any coordinate view. Coverage includes gaps between strikes and does
    /// not measure market confidence or how well quotes identify the density.
    /// Returns zero for a single strike and `None` for blends, contractions or without a two-sided
    /// quote.
    pub fn quoted_mass(&self) -> Option<f64> {
        self.inner.quoted_mass()
    }

    /// Smallest value whose CDF reaches `p`, in the active coordinate.
    /// Returns `None` for probabilities outside (0, 1), invalid component
    /// mass, or an unrepresentable quantile in the active coordinate.
    pub fn quantile(&self, p: f64) -> Option<f64> {
        self.inner.quantile(p)
    }
}

impl<'a> Distribution<'a> {
    /// Expected value in the current coordinate.
    pub fn mean(&self) -> Result<f64> {
        self.inner.mean()
    }

    /// Integrate about the mean to avoid subtracting nearly equal raw moments.
    pub fn moments(&self) -> Result<Moments> {
        self.inner.moments()
    }

    /// Leftmost density maximum, or None if no leftmost maximizer exists.
    pub fn mode(&self) -> Result<Option<f64>> {
        self.inner.mode()
    }
}

impl<'a> Distribution<'a> {
    /// Undiscounted expectation `E[f(X)]` using [`ExpectationOptions::default`].
    ///
    /// The argument is a price, a [normalized ratio](Self::normalized), or
    /// [log moneyness](Self::log_returns). Fitted, blended and contracted views use
    /// the normalized forward measure (also for inverse contracts), restricted by
    /// any active [condition](Self::condition).
    ///
    /// The payoff must be deterministic in its argument and absolutely integrable.
    /// Evaluation order and count are unspecified. Open quadrature avoids excluded
    /// boundaries. Sharp kinks, discontinuities and narrow pulses may need explicit
    /// [breakpoints](Self::expectation_with) or higher precision and can escape adaptive sampling.
    /// Finite samples can detect some divergent tails but cannot prove integrability.
    ///
    /// Returns [`SolverFailure`](crate::ErrorKind::SolverFailure) for non-finite
    /// payoffs, suspected divergent tails, exhausted convergence or evaluation
    /// budgets, or unrepresentable samples. This includes intervals without a
    /// representable strict interior (even closed one-ULP intervals). For very
    /// shallow power tails, try [log returns](Self::log_returns) to avoid underflow.
    pub fn expectation(&self, f: impl FnMut(f64) -> f64) -> Result<f64> {
        self.inner.expectation(f)
    }

    /// Undiscounted [expectation](Self::expectation) with explicit breakpoints,
    /// tolerances, evaluation budget and integration diagnostics.
    ///
    /// The payoff is never sampled on a declared breakpoint. If an interior
    /// breakpoint is one float from an included condition endpoint, its
    /// intervening mass uses the endpoint as the only available sample.
    /// Invalid options and distinct active breaks that collapse in the
    /// integration coordinate return [`InvalidInput`](crate::ErrorKind::InvalidInput). An
    /// insufficient budget or unattainable tolerance returns
    /// [`SolverFailure`](crate::ErrorKind::SolverFailure).
    pub fn expectation_with(
        &self,
        options: ExpectationOptions<'_>,
        f: impl FnMut(f64) -> f64,
    ) -> Result<ExpectationEstimate> {
        self.inner.expectation_with(options, f)
    }
}

impl<'a> fmt::Debug for Distribution<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

/// A reusable pricer for one [`Expiry`](crate::Expiry). The first American price request
/// prepares the exercise grid for all strikes in this view.
///
/// | View | Strike input | Premium output |
/// | --- | --- | --- |
/// | [`Expiry::pricer`](crate::Expiry::pricer) | `K` | Contract units |
/// | [`normalized()`](Self::normalized) | `K / F` | Normalized |
/// | [`log_moneyness()`](Self::log_moneyness) | `ln(K / F)` | Normalized |
///
/// Prices accept zero in strike and ratio coordinates. A negative log-moneyness
/// is valid and zero means at the forward. All inputs must be finite and their
/// conversions must fit in `f64`. Changing views preserves the tree settings.
///
/// ```
/// # fn example(expiry: unfold_core::Expiry<'_>) -> unfold_core::Result<()> {
/// use unfold_core::OptionKind::Call;
/// use unfold_core::OptionKind::Put;
///
/// let pricer = expiry.pricer().with_min_tree_steps(300)?;
/// let prices = pricer.prices(&[(Call, 95.0), (Put, 105.0)])?;
/// let premium = pricer.early_exercise_premium(Put, 105.0)?;
///
/// let normalized = pricer.normalized();
/// let atm = normalized.european_price(Call, 1.0)?;
/// let x = 105.0 / expiry.forward();
/// let put = normalized.price(Put, x)?;
/// let log_put = pricer.log_moneyness().price(Put, x.ln())?;
/// # Ok(())
/// # }
/// ```
pub struct Pricer<'a> {
    pub(super) inner: PricerView<'a>,
}

impl<'a> Pricer<'a> {
    /// Accept `K / F` and return normalized premiums. Linear premiums are divided
    /// by the fitted `D * F`, with `D` constrained to one for futures-style margin.
    /// Inverse premiums are already normalized.
    pub fn normalized(&self) -> Self {
        Self {
            inner: self.inner.normalized(),
        }
    }

    /// Accept `ln(K / F)` and return the same normalized premiums as
    /// [`normalized()`](Self::normalized). The forward strike is at zero, as in
    /// [`Distribution::log_returns`](crate::Distribution::log_returns).
    pub fn log_moneyness(&self) -> Self {
        Self {
            inner: self.inner.log_moneyness(),
        }
    }

    /// Override the minimum tree size for this pricer only. Accepts `2..=4096` steps.
    /// Long-dated American spot options may use more steps. European prices are unaffected.
    pub fn with_min_tree_steps(self, steps: usize) -> Result<Self> {
        self.inner
            .with_min_tree_steps(steps)
            .map(|inner| Self { inner })
    }

    /// Price under the fitted exercise style, in the active view's units.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) for an invalid
    /// strike in the current view or an unrepresentable conversion or price.
    pub fn price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.inner.price(kind, strike)
    }

    /// Price (kind, strike coordinate) pairs in input order, including repeats.
    /// Stops on the first pricing error and reports its zero-based index in
    /// `contracts`. For partial results, call [`Self::price`] for each pair.
    pub fn prices(&self, contracts: &[(OptionKind, f64)]) -> Result<Vec<f64>> {
        self.inner.prices(contracts)
    }

    /// Price assuming European exercise, independent of the tree size.
    /// Uses the same strike checks as [`Self::price`].
    pub fn european_price(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.inner.european_price(kind, strike)
    }

    /// The contract price less its European equivalent, including any intrinsic-value floor.
    /// Zero for European contracts after [strike validation](Self::price).
    pub fn early_exercise_premium(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        self.inner.early_exercise_premium(kind, strike)
    }
}

impl fmt::Debug for Pricer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}
