from collections.abc import Iterable, Sequence
from typing import Any, Literal, final, overload

from ._reports import CarryCurve, CarryPoint, CarrySource
from ._types import (
    ContractSpec,
    DefaultEvaluation,
    DeltaBasis,
    DividendPolicy,
    EvaluationField,
    FitConfig,
    OptionChain,
    OptionKind,
    SelectedEvaluation,
    SurfaceSnapshot,
)

__all__ = [
    "unfold",
    "audit_surface",
    "score_quotes",
    "SHAPE_TOL",
    "AMERICAN_TOL",
    "TOL_TICKS",
    "Surface",
    "Expiry",
    "InterpolatedExpiry",
    "DeltaPoint",
    "BlackGreeks",
    "SurfaceGreeks",
    "DualGreeks",
    "ModelFreeVariance",
    "VarianceBreakdown",
    "Pricer",
    "Distribution",
    "Moments",
]

SHAPE_TOL: float
AMERICAN_TOL: float
TOL_TICKS: float

def unfold(
    chain: OptionChain, config: FitConfig | None, anchor: Surface | None
) -> tuple[Surface, dict[str, Any], dict[str, Any] | None]: ...
def audit_surface(
    surface: Surface, chain: OptionChain | None, tol: float, american_tol: float
) -> dict[str, Any]: ...
def score_quotes(surface: Surface, chain: OptionChain, tol_ticks: float) -> dict[str, Any]: ...

@final
class Surface:
    """A read-only fit with expiries ordered by increasing maturity."""

    def to_snapshot(self) -> SurfaceSnapshot:
        """Export an independent, JSON-compatible schema v1 dictionary without fit reports."""

    @classmethod
    def from_snapshot(cls, snapshot: SurfaceSnapshot) -> Surface:
        """Validate a snapshot dictionary and restore a new surface without refitting."""

    def _interpolate_carry(
        self,
        maturity: float,
        *,
        delivery: str | None = None,
        dividends: DividendPolicy = "smooth",
    ) -> CarryPoint: ...
    def interpolate_expiry(
        self,
        maturity: float,
        *,
        delivery: str | None = None,
        dividends: DividendPolicy = "smooth",
    ) -> InterpolatedExpiry:
        """Query European-equivalent prices at a maturity in years.

        Before the first expiry, linear spot uses the fitted spot and inverse
        spot requires spot_ref. Futures queries stay within one delivery's range.
        """

    @property
    def carry(self) -> CarryCurve:
        """An immutable snapshot of the carry curve and any inferred dividends."""

    @property
    def expiries(self) -> list[Expiry]:
        """A fresh list of fitted expiries in increasing maturity order."""

    def expiry(self, index: int) -> Expiry | None:
        """Return the expiry at a zero-based index, or None for negative or out-of-range indices."""

    def expiry_by_label(self, label: str | None) -> Expiry | None:
        """Return the exact, case-sensitive match, or None for a missing or unknown label."""

    @property
    def spec(self) -> ContractSpec:
        """The resolved contract conventions, including the premium style."""

    @property
    def quote_selection(self) -> Literal["all", "otm_only", "contract_default"]:
        """The fitting and scoring rule. ``contract_default`` means deliveries use different rules."""

@final
class VarianceBreakdown:
    """Annualized variance contributions relative to the quoted strike span."""

    @property
    def quoted(self) -> float:
        """Contribution from strikes inside the quoted span."""

    @property
    def left_tail(self) -> float:
        """Contribution from strikes below the lowest quoted strike."""

    @property
    def right_tail(self) -> float:
        """Contribution from strikes above the highest quoted strike."""

@final
class ModelFreeVariance:
    """Annualized model-free implied variance from the European-equivalent distribution."""

    @property
    def variance(self) -> float:
        """Full annualized variance in decimal squared units."""

    @property
    def vol(self) -> float:
        """Annualized decimal volatility, the square root of variance."""

    @property
    def quoted_vol(self) -> float | None:
        """Square root of the quoted contribution, or None without a breakdown."""

    @property
    def tail_share(self) -> float | None:
        """Fraction outside the quoted span, or None without a breakdown or at zero variance."""

    @property
    def breakdown(self) -> VarianceBreakdown | None:
        """Contributions by strike region, or None without a usable quoted span."""

@final
class DeltaPoint:
    """A strict smile point with the signed Black delta achieved at its strike."""

    @property
    def basis(self) -> DeltaBasis: ...
    @property
    def strike(self) -> float: ...
    @property
    def iv(self) -> float: ...
    @property
    def delta(self) -> float: ...

@final
class BlackGreeks:
    """Fixed-IV Black Greeks per unit of decimal volatility and year of elapsed time.

    For inverse contracts the value is the coin premium times the forward.
    Gamma, vanna and volga refer to the ordinary option value before premium adjustment.
    """

    @property
    def basis(self) -> DeltaBasis: ...
    @property
    def iv(self) -> float: ...
    @property
    def delta(self) -> float: ...
    @property
    def gamma(self) -> float: ...
    @property
    def vega(self) -> float: ...
    @property
    def theta(self) -> float: ...
    @property
    def vanna(self) -> float: ...
    @property
    def volga(self) -> float: ...
    @property
    def premium_adjusted_delta(self) -> float: ...

@final
class SurfaceGreeks:
    """Sticky-moneyness sensitivities of the fitted European-equivalent curve."""

    @property
    def basis(self) -> DeltaBasis: ...
    @property
    def sticky_moneyness_delta(self) -> float: ...
    @property
    def sticky_moneyness_gamma(self) -> float: ...

@final
class DualGreeks:
    """Strike derivatives in native premium units, including coin units for inverse contracts."""

    @property
    def delta(self) -> float: ...
    @property
    def gamma(self) -> float: ...

@final
class InterpolatedExpiry:
    """A European-equivalent view at a listed or interpolated maturity."""

    @property
    def delivery(self) -> str | None: ...
    @property
    def carry(self) -> CarryPoint: ...
    @property
    def maturity(self) -> float: ...
    @property
    def forward(self) -> float: ...
    @property
    def discount_factor(self) -> float | None: ...
    @property
    def prepaid_forward(self) -> float | None: ...
    @property
    def zero_rate(self) -> float | None: ...
    @property
    def implied_yield(self) -> float | None: ...
    @property
    def atm_iv(self) -> float | None:
        """Annualized Black-76 volatility at the forward as a decimal, or None if unavailable."""

    @property
    def atm_total_variance(self) -> float | None:
        """Squared at-the-money IV times maturity, or None if atm_iv is unavailable."""

    @property
    def distribution(self) -> Distribution:
        """The risk-neutral distribution of the terminal price in strike units."""

    def european_price(self, kind: OptionKind, strike: float) -> float:
        """Price without an early exercise premium."""

    def iv(self, strike: float) -> float | None:
        """Return European implied volatility as a decimal, or None if unavailable."""

    def total_variance(self, strike: float) -> float | None:
        """Return iv(strike) squared times maturity, or None if IV is unavailable."""

    def smile_at_delta(
        self, kind: OptionKind, delta: float, *, basis: DeltaBasis = "forward"
    ) -> DeltaPoint | None:
        """Resolve a signed Black delta to a smile point, or None if strict IV is unavailable."""

    def strike_for_delta(
        self, kind: OptionKind, delta: float, *, basis: DeltaBasis = "forward"
    ) -> float | None:
        """Return the strike at a signed Black delta, or None if strict IV is unavailable."""

    def iv_at_delta(
        self, kind: OptionKind, delta: float, *, basis: DeltaBasis = "forward"
    ) -> float | None:
        """Return strict annualized IV at a signed Black delta, or None if unavailable."""

    def black_greeks(
        self, kind: OptionKind, strike: float, *, basis: DeltaBasis = "forward"
    ) -> BlackGreeks | None:
        """Return fixed-volatility Black Greeks, or None if strict IV is unavailable."""

    def surface_greeks(
        self, kind: OptionKind, strike: float, *, basis: DeltaBasis = "forward"
    ) -> SurfaceGreeks:
        """Return sticky-moneyness delta and gamma without requiring IV."""

    def dual_greeks(self, kind: OptionKind, strike: float) -> DualGreeks:
        """Return the first and second strike derivatives of european_price in premium units."""

    def model_free_variance(self) -> ModelFreeVariance:
        """Return annualized model-free implied variance.

        Only exact listed maturities retain a quoted-span breakdown.
        """

    def model_free_variance_in(
        self, low: float | None = None, high: float | None = None
    ) -> float:
        """Return the annualized contribution between nonnegative strikes in price units.

        Omitted endpoints extend to zero and infinity. Equal strikes give zero.
        """

@final
class Expiry:
    """Prices, implied volatility and the terminal distribution at one fitted maturity."""

    @property
    def delivery(self) -> str | None:
        """The futures delivery identifier, or None if omitted."""

    @property
    def label(self) -> str | None:
        """The input label for this expiry, or None if no label was supplied."""

    @property
    def maturity(self) -> float:
        """Time to expiry in years from the chain snapshot."""

    @property
    def forward(self) -> float:
        """The forward price in strike units."""

    @property
    def quoted_strike_range(self) -> tuple[float, float] | None:
        """Lowest and highest strikes with selected two-sided quotes, or None if absent."""

    @property
    def discount_factor(self) -> float | None:
        """The discount factor for upfront linear contracts, otherwise None."""

    @property
    def prepaid_forward(self) -> float | None:
        """The forward times the discount factor for upfront linear contracts, otherwise None."""

    @property
    def implied_yield(self) -> float | None:
        """The total yield including discrete dividends for linear spot options, otherwise None."""

    @property
    def carry_source(self) -> CarrySource:
        """How the forward was obtained for this maturity."""

    @property
    def zero_rate(self) -> float | None:
        """The continuously compounded zero rate as a decimal, or None if unavailable."""

    @property
    def atm_iv(self) -> float | None:
        """Annualized Black-76 volatility at the forward as a decimal, or None if unavailable."""

    @property
    def atm_total_variance(self) -> float | None:
        """Squared at-the-money IV times maturity, or None if atm_iv is unavailable."""

    @property
    def distribution(self) -> Distribution:
        """The risk-neutral distribution of the terminal price in strike units."""

    def price(self, kind: OptionKind, strike: float) -> float:
        """Price a call or put in contract units using the fitted exercise style."""

    def prices(self, contracts: Iterable[tuple[OptionKind, float]]) -> list[float]:
        """Price (kind, strike) tuples in input order, preserving repeated contracts."""

    def european_price(self, kind: OptionKind, strike: float) -> float:
        """Return the premium assuming European exercise, even for an American contract."""

    def early_exercise_premium(self, kind: OptionKind, strike: float) -> float:
        """Return price minus european_price, including any intrinsic value floor."""

    def pricer(self, *, min_tree_steps: int | None = None) -> Pricer:
        """Create a reusable pricer in contract units without changing this expiry.

        Set min_tree_steps to an integer from 2 through 4096 to override the fitted American tree minimum.
        European prices are independent of the tree size.
        """

    def iv(self, strike: float) -> float | None:
        """Return annualized Black-76 IV as a decimal for a positive strike.

        Uses the European-equivalent premium. Returns None if time value is negligible
        or the price cannot be inverted.
        """

    def iv_smoothed(self, strike: float) -> float:
        """Return European-equivalent IV for a positive strike.

        At low time value, it blends toward a flat wing IV adjusted to the fitted
        smile where possible.
        """

    def total_variance(self, strike: float) -> float | None:
        """Return iv(strike) squared times maturity, or None if IV is unavailable."""

    def smile_at_delta(
        self, kind: OptionKind, delta: float, *, basis: DeltaBasis = "forward"
    ) -> DeltaPoint | None:
        """Resolve a signed Black delta to a smile point, or None if strict IV is unavailable."""

    def strike_for_delta(
        self, kind: OptionKind, delta: float, *, basis: DeltaBasis = "forward"
    ) -> float | None:
        """Return the strike at a signed Black delta, or None if strict IV is unavailable."""

    def iv_at_delta(
        self, kind: OptionKind, delta: float, *, basis: DeltaBasis = "forward"
    ) -> float | None:
        """Return strict annualized IV at a signed Black delta, or None if unavailable."""

    def black_greeks(
        self, kind: OptionKind, strike: float, *, basis: DeltaBasis = "forward"
    ) -> BlackGreeks | None:
        """Return fixed-volatility Black Greeks, or None if strict IV is unavailable."""

    def surface_greeks(
        self, kind: OptionKind, strike: float, *, basis: DeltaBasis = "forward"
    ) -> SurfaceGreeks:
        """Return sticky-moneyness delta and gamma without requiring IV."""

    def dual_greeks(self, kind: OptionKind, strike: float) -> DualGreeks:
        """Return the first and second strike derivatives of european_price in premium units."""

    def model_free_variance(self) -> ModelFreeVariance:
        """Return annualized model-free implied variance.

        Includes a breakdown when a usable quoted strike span is available.
        """

    def model_free_variance_in(
        self, low: float | None = None, high: float | None = None
    ) -> float:
        """Return the annualized contribution between nonnegative strikes in price units.

        Omitted endpoints extend to zero and infinity. Equal strikes give zero.
        """

    @overload
    def evaluate(
        self, strikes: Iterable[float], *, fields: None = None, basis: DeltaBasis = "forward"
    ) -> DefaultEvaluation:
        """Evaluate positive strikes in input order and return strike, call, put, iv and density."""

    @overload
    def evaluate(
        self,
        strikes: Iterable[float],
        *,
        fields: Sequence[EvaluationField],
        basis: DeltaBasis = "forward",
    ) -> SelectedEvaluation:
        """Return strike and the requested columns in input order for positive strikes.

        Select each field at most once. The strike column is always included.
        The basis applies only to Black and sticky-moneyness Greeks.
        """

@final
class Pricer:
    """A reusable view of one expiry that shares an exercise grid across American prices.

    Changing coordinates returns a new view with the same tree settings.
    """

    def normalized(self) -> Pricer:
        """Accept K / F and return normalized premiums.

        Linear premiums are divided by the discounted forward, with a discount factor
        of one for futures-style margining. Inverse premiums are already normalized.
        """

    def log_moneyness(self) -> Pricer:
        """Accept ln(K / F) and return normalized premiums. Zero denotes the forward strike."""

    def price(self, kind: OptionKind, strike: float) -> float:
        """Price a call or put under the fitted exercise style in this view's units."""

    def prices(self, contracts: Iterable[tuple[OptionKind, float]]) -> list[float]:
        """Price (kind, strike) tuples in this view's units, preserving order and repeats."""

    def european_price(self, kind: OptionKind, strike: float) -> float:
        """Return the European-equivalent premium in this view's units."""

    def early_exercise_premium(self, kind: OptionKind, strike: float) -> float:
        """Return price minus european_price in this view's units, zero for European exercise."""

@final
class Moments:
    """Distribution statistics in the current coordinate, after any conditioning."""

    @property
    def mean(self) -> float:
        """Return the expected value in the current units."""

    @property
    def variance(self) -> float: ...
    @property
    def skewness(self) -> float | None: ...
    @property
    def excess_kurtosis(self) -> float | None: ...

@final
class Distribution:
    """The risk-neutral distribution of terminal price, price relative to forward or log return."""

    def normalized(self) -> Distribution:
        """Return a new view of terminal price divided by the forward."""

    def log_returns(self) -> Distribution:
        """Return a new view of ln(terminal price / forward)."""

    @property
    def quoted_mass(self) -> float | None:
        """Fitted probability in the selected two-sided strike span, or None if absent.

        Exact listed maturities retain coverage. Blends and short-end
        interpolations return None. A single strike gives zero.
        All coordinate views report the same coverage.
        """

    def density(self, value: float) -> float:
        """Return the probability density per unit of this view's coordinate.

        Each fitted component is normalized by its total resolved mass before blending.
        """

    def cdf(self, value: float) -> float:
        """Return the probability of finishing at or below value."""

    def prob_above(self, value: float) -> float:
        """Return the probability of finishing strictly above value."""

    def prob_between(self, lo: float, hi: float) -> float:
        """Return the probability of finishing in (lo, hi], or zero when lo >= hi."""

    def quantile(self, p: float) -> float | None:
        """Return the quantile in this view's units, or None unless 0 < p < 1."""

    def condition(self, low: float | None = None, high: float | None = None) -> Distribution:
        """Restrict the current view to a positive-probability interval in its units."""

    def mean(self) -> float:
        """Return the expected value in the current units."""

    def moments(self) -> Moments:
        """Compute the mean, variance, skewness and excess kurtosis of this view."""

    def mode(self) -> float | None:
        """Return the leftmost density maximum, or None if the maximum is unattained."""

    def densities(self, values: Iterable[float]) -> list[float]:
        """Evaluate density at each value in input order."""

    def cdfs(self, values: Iterable[float]) -> list[float]:
        """Return probabilities at or below each value in input order."""

    def probs_above(self, values: Iterable[float]) -> list[float]:
        """Return probabilities strictly above each value in input order."""

    def quantiles(self, probs: Iterable[float]) -> list[float | None]:
        """Return quantiles in input order, with None for probabilities outside (0, 1)."""
