"""Named chain inputs and the columns returned by Expiry.evaluate."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, Optional, TypedDict, Union

# Keep the runtime alias a union, matching mypy's representation in stubtest.
DividendPolicy = Literal["smooth", "discrete_at_estimated_time"]
OptionKind = Union[Literal["call"], Literal["put"]]  # noqa: PYI030
DeltaBasis = Union[Literal["forward"], Literal["discounted_forward"], Literal["spot"]]  # noqa: PYI030
EvaluationField = Union[
    OptionKind,
    Literal[
        "iv",
        "density",
        "cdf",
        "prob_above",
        "total_variance",
        "black_call_delta",
        "black_put_delta",
        "black_gamma",
        "black_vega",
        "black_call_theta",
        "black_put_theta",
        "black_vanna",
        "black_volga",
        "black_call_premium_adjusted_delta",
        "black_put_premium_adjusted_delta",
        "sticky_moneyness_call_delta",
        "sticky_moneyness_put_delta",
        "sticky_moneyness_gamma",
        "dual_call_delta",
        "dual_put_delta",
        "dual_gamma",
    ],
]


class _Spec(TypedDict):
    exercise: Literal["european", "american"]
    underlying: Literal["spot", "futures"]
    settlement: Literal["linear", "inverse"]


class ContractSpec(_Spec, total=False):
    """Contract conventions shared by every expiry.

    Specify exercise, underlying and settlement. The premium style defaults to
    "upfront". Only futures support "futures_style" daily margining, and inverse
    settlement requires European exercise on spot.
    """

    premium_style: Literal["upfront", "futures_style"]


class _Contract(TypedDict):
    kind: OptionKind
    strike: float


class Quote(_Contract, total=False):
    """A call or put at a positive strike with a bid, an ask or both.

    Supply positive premiums with bid at or below ask. An optional tick overrides
    the chain's premium increment for this quote. The label is for display.
    """

    bid: Optional[float]
    ask: Optional[float]
    tick: Optional[float]
    label: Optional[str]


class _ExpiryInput(TypedDict):
    maturity: float
    quotes: Iterable[Quote]


class ExpiryQuotes(_ExpiryInput, total=False):
    """Quotes at one maturity in years, with at most one call and one put per strike.

    An optional nonblank label identifies this expiry uniquely within the chain.
    For futures, repeat a nonblank delivery to group expiries on one contract.
    An omitted delivery makes that futures expiry independent.
    Only futures and inverse contracts accept a public_forward in strike units.
    """

    label: Optional[str]
    delivery: Optional[str]
    public_forward: Optional[float]


class RatePoint(TypedDict):
    """One tenor point on an external risk-free zero-rate curve.

    Maturity is in years and zero_rate is an annualized, continuously
    compounded rate as a decimal (for example, 0.045 for 4.5%).
    """

    maturity: float
    zero_rate: float


class _DeclaredDividend(TypedDict):
    ex_time: float


class DeclaredDividend(_DeclaredDividend, total=False):
    """One declared ex-dividend event on a linear American spot chain.

    ex_time is the positive time to ex-dividend in years. Leave amount omitted
    or None to supply only the exact ex-dividend date, or pass a positive cash
    amount in strike units as a soft present-value prior.
    """

    amount: Optional[float]


class _Chain(TypedDict):
    spec: ContractSpec
    tick: float
    expiries: Iterable[ExpiryQuotes]


class OptionChain(_Chain, total=False):
    """A snapshot with a shared contract spec, default premium tick and distinct maturities.

    Supply 1–256 maturities, separated by more than 1e-12 years, in any order.
    The optional label identifies the instrument in error messages.
    If supplied, spot_ref must be a positive, finite spot price in strike units.
    It guides carry estimation and can provide a fallback forward for futures
    and inverse contracts. For a single American spot expiry, it fixes the spot
    used for immediate exercise.
    An optional rate_curve supplies external continuously compounded zero rates
    for upfront linear contracts. Leave omitted, None, or empty for reference-free
    calibration.
    An optional declared_dividends list pins discrete cash dividend ex-times
    (and optional soft cash-amount priors) on linear American spot chains.
    """

    spot_ref: Optional[float]
    label: Optional[str]
    rate_curve: Optional[Iterable[RatePoint]]
    declared_dividends: Optional[Iterable[DeclaredDividend]]


def _quote(
    kind: OptionKind,
    strike: float,
    bid: Optional[float],
    ask: Optional[float],
    tick: Optional[float],
    label: Optional[str],
) -> Quote:
    row: Quote = {"kind": kind, "strike": strike, "bid": bid, "ask": ask}
    if tick is not None:
        row["tick"] = tick
    if label is not None:
        row["label"] = label
    return row


def call(
    strike: float,
    bid: Optional[float] = None,
    ask: Optional[float] = None,
    *,
    tick: Optional[float] = None,
    label: Optional[str] = None,
) -> Quote:
    """Build a call quote. Either side may be omitted."""
    return _quote("call", strike, bid, ask, tick, label)


def put(
    strike: float,
    bid: Optional[float] = None,
    ask: Optional[float] = None,
    *,
    tick: Optional[float] = None,
    label: Optional[str] = None,
) -> Quote:
    """Build a put quote. Either side may be omitted."""
    return _quote("put", strike, bid, ask, tick, label)


class _Grid(TypedDict):
    strike: list[float]


class DefaultEvaluation(_Grid):
    """Strike, call, put, IV and density lists in input order, with None for unavailable IV."""

    call: list[float]
    put: list[float]
    iv: list[Optional[float]]
    density: list[float]


class SelectedEvaluation(_Grid, total=False):
    """The strike list and one aligned list per field requested from Expiry.evaluate.

    IV, total variance and Black Greeks are None where strict IV is unavailable.
    """

    call: list[float]
    put: list[float]
    iv: list[Optional[float]]
    density: list[float]
    cdf: list[float]
    prob_above: list[float]
    total_variance: list[Optional[float]]
    black_call_delta: list[Optional[float]]
    black_put_delta: list[Optional[float]]
    black_gamma: list[Optional[float]]
    black_vega: list[Optional[float]]
    black_call_theta: list[Optional[float]]
    black_put_theta: list[Optional[float]]
    black_vanna: list[Optional[float]]
    black_volga: list[Optional[float]]
    black_call_premium_adjusted_delta: list[Optional[float]]
    black_put_premium_adjusted_delta: list[Optional[float]]
    sticky_moneyness_call_delta: list[float]
    sticky_moneyness_put_delta: list[float]
    sticky_moneyness_gamma: list[float]
    dual_call_delta: list[float]
    dual_put_delta: list[float]
    dual_gamma: list[float]


Evaluation = Union[DefaultEvaluation, SelectedEvaluation]


class CarryConfig(TypedDict, total=False):
    """Rate limits for carry estimation."""

    allow_negative_rates: bool
    max_rate: float


class AmericanConfig(TypedDict, total=False):
    """Iteration limit, convergence tolerance in ticks and minimum tree steps."""

    max_iterations: int
    tolerance_ticks: float
    min_tree_steps: int


class SplineConfig(TypedDict, total=False):
    """Spline resolution, smoothing, anchoring, solver and tail settings."""

    max_intervals: int
    density_smooth: float
    tenor_smooth: float
    noise_floor_vp: float
    anchor_weight: float
    solver_tol: float
    max_cal_refinements: int
    left_tail_alpha: Optional[float]
    right_tail_lambda: Optional[float]


class FitConfig(TypedDict, total=False):
    """Partial fit overrides. Omitted fields retain their defaults at every level."""

    quote_selection: Literal["contract_default", "all", "otm_only"]
    carry: CarryConfig
    american: AmericanConfig
    spline: SplineConfig
    run_audit: bool


class _JointFitSnapshot(TypedDict):
    kind: Literal["joint_fit"]
    parity_pairs: int
    public_forward_weight: Optional[float]


class _OtherSourceSnapshot(TypedDict):
    kind: Literal[
        "public_forward", "inverse_parity", "interpolated", "flat_extrapolation", "spot_reference"
    ]


class _ExpirySnapshotRequired(TypedDict):
    maturity: float
    label: Optional[str]
    delivery: Optional[str]
    quote_selection: Literal["all", "otm_only"]
    forward: float
    prepaid_forward: Optional[float]
    discount_factor: Optional[float]
    dividend_pv_step: Optional[float]
    carry_source: Union[_JointFitSnapshot, _OtherSourceSnapshot]
    width: float
    quoted_strike_range: Optional[Union[tuple[float, float], list[float]]]
    breakpoints: list[float]
    left_tail_alpha: float
    right_tail_lambda: float
    left_tail_put: float
    controls: list[float]


class _ExpirySnapshot(_ExpirySnapshotRequired, total=False):
    dividend_ex_time: Optional[float]


class SnapshotContractSpec(_Spec):
    """A snapshot records the premium convention explicitly."""

    premium_style: Literal["upfront", "futures_style"]


class SurfaceSnapshot(TypedDict):
    """Schema v1 fitted surface data, independent of the fit reports and query caches."""

    version: Literal[1]
    spec: SnapshotContractSpec
    spot: Optional[float]
    default_min_tree_steps: int
    solver_tol: float
    expiries: list[_ExpirySnapshot]
