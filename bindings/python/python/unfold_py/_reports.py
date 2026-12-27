"""Immutable records copied from the Rust fit and its carry curve."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from ._native import Surface
from ._types import DividendPolicy, OptionKind


@dataclass(frozen=True)
class CarrySource:
    """Origin of a forward. Only a joint fit has pair and weight metadata."""

    kind: Literal[
        "joint_fit",
        "public_forward",
        "inverse_parity",
        "interpolated",
        "flat_extrapolation",
        "spot_reference",
    ]
    parity_pairs: Optional[int]
    public_forward_weight: Optional[float]


@dataclass(frozen=True)
class ImpliedDividend:
    """Discrete dividends inferred over a window measured in years from the snapshot.

    The window can contain multiple payments. estimated_time is the declared
    ex-time when supplied, or the window midpoint otherwise. Divide present_value
    by the discount factor at estimated_time to obtain estimated_cash.
    """

    earliest: float
    latest: float
    estimated_time: float
    present_value: float
    estimated_cash: float


@dataclass(frozen=True)
class CarryPoint:
    """Carry at a single maturity in years."""

    maturity: float
    forward: float
    discount_factor: Optional[float]
    prepaid_forward: Optional[float]
    zero_rate: Optional[float]
    implied_yield: Optional[float]


@dataclass(frozen=True)
class CarryCurve:
    """Columns follow maturity order. Dividends have their own event timeline.

    Unavailable columns are None. For a linear spot chain with no inferred
    discrete payments, dividends is an empty tuple.
    """

    labels: tuple[Optional[str], ...]
    deliveries: tuple[Optional[str], ...]
    maturities: tuple[float, ...]
    spot: Optional[float]
    forwards: tuple[float, ...]
    discount_factors: Optional[tuple[float, ...]]
    prepaid_forwards: Optional[tuple[float, ...]]
    zero_rates: Optional[tuple[float, ...]]
    implied_yields: Optional[tuple[float, ...]]
    dividends: Optional[tuple[ImpliedDividend, ...]]
    sources: tuple[CarrySource, ...]

    def interpolate(
        self,
        maturity: float,
        *,
        delivery: Optional[str] = None,
        dividends: DividendPolicy = "smooth",
    ) -> CarryPoint:
        """Query carry at a maturity in years on a surface's carry curve.

        Choose a delivery for futures. Linear spot dividends are smoothed
        unless you request discrete steps at their estimated times.
        """
        surface: Optional[Surface] = getattr(self, "_surface", None)
        if surface is None:
            raise RuntimeError("Interpolation requires a carry curve obtained from Surface.carry")
        return surface._interpolate_carry(maturity, delivery=delivery, dividends=dividends)


def carry_curve(data: dict[str, Any], surface: Optional[Surface] = None) -> CarryCurve:
    """Freeze the shared binding snapshot without computing any new values."""
    for name in (
        "labels",
        "deliveries",
        "maturities",
        "forwards",
        "discount_factors",
        "prepaid_forwards",
        "zero_rates",
        "implied_yields",
    ):
        if data[name] is not None:
            data[name] = tuple(data[name])
    if data["dividends"] is not None:
        data["dividends"] = tuple(ImpliedDividend(**event) for event in data["dividends"])
    data["sources"] = tuple(CarrySource(**source) for source in data["sources"])
    curve = CarryCurve(**data)
    # Keep the native handle out of value comparisons and dataclass serialization.
    object.__setattr__(curve, "_surface", surface)
    return curve


ConfidenceLevel = Literal["informational", "investigate", "unresolved"]
ConfidenceReason = Literal[
    "weak_forward",
    "weak_discount",
    "rate_disagreement",
    "dividend_disagreement",
    "quote_conflict",
    "excessive_strike_influence",
    "competing_carry_model",
    "incomplete_check",
]


@dataclass(frozen=True)
class SuspectStrike:
    """Raw quote strike flagged for a local structural conflict or sparse concentration."""

    expiry_index: int
    strike: float
    score: float


@dataclass(frozen=True)
class CounterfactualSensitivity:
    """Carry sensitivity measured across counterfactual refits.

    discount_bp reports the maximum discount-factor shift in basis points (|ΔD| * 10_000).
    unstable_dividends is True when the active set of inferred dividend windows changed or
    any dividend PV shifted by more than one tick across refits.
    """

    forward_ticks: float
    spot_ticks: float
    discount_bp: float
    dividend_ticks: float
    unstable_dividends: bool


@dataclass(frozen=True)
class CalibrationConfidence:
    """Economic evidence and sensitivity diagnostics, separate from AuditReport."""

    level: ConfidenceLevel
    reasons: tuple[ConfidenceReason, ...]
    weak_forwards: tuple[int, ...]
    weak_discounts: tuple[int, ...]
    rate_disagreement: tuple[int, ...]
    max_rate_gap_bp: Optional[float]
    dividend_disagreement: tuple[int, ...]
    max_dividend_gap_ticks: Optional[float]
    suspect_strike: Optional[SuspectStrike]
    sensitivity: Optional[CounterfactualSensitivity]


@dataclass(frozen=True)
class Diagnostics:
    """Fit counts, final solver status, quote errors, elapsed times and confidence diagnostics.

    The quote count includes all input rows before selection.
    american_iterations counts early exercise adjustment passes after the
    initial fit and is zero for European options.
    """

    n_expiries: int
    n_quotes: int
    solver_status: Literal["Solved", "AlmostSolved"]
    american_iterations: int
    quote_fit: QuoteFitMetrics
    timing: Timing
    confidence: CalibrationConfidence


@dataclass(frozen=True)
class Timing:
    """Wall-clock milliseconds by stage across all fitting passes.

    The total includes overhead between stages, from preparation through quote evaluation.
    The probe covers estimating reference widths, building grids and fitting preliminary curves.
    """

    total_ms: float
    prepare_ms: float
    carry_ms: float
    probe_ms: float
    spline_ms: float
    early_exercise_ms: float
    audit_ms: float
    quote_fit_ms: float


@dataclass(frozen=True)
class QuoteFitMetrics:
    """Distances from fitted premiums to selected two-sided spreads.

    Errors are zero inside the spread and measured from the nearest edge outside it.
    Percentages range from 0 to 100 and allow a default tolerance of 0.0001 ticks.
    """

    n_evaluated_quotes: int
    inside_spread_pct: float
    within_one_tick_pct: float
    mean_outside_ticks: float
    max_outside_ticks: float
    max_outside_price: float


@dataclass(frozen=True)
class AuditReport:
    """Independent checks of the fitted surface.

    The overall verdict covers only checks that ran. Calendar checks require
    multiple expiries. The fixed-strike report covers American spot options and
    American futures options with multiple expiries on the same explicit delivery.
    """

    passed: bool
    shape: ShapeAudit
    distribution: DistributionAudit
    calendar: Optional[CalendarAudit]
    american_calendar: Optional[AmericanCalendarAudit]


@dataclass(frozen=True)
class ShapeAudit:
    """Shape checks for normalized European-equivalent call prices.

    The curve must have finite values. Within tolerance, slopes must lie between
    -1 and 0, curvature must be nonnegative, and price, slope and density must
    be continuous at both tail joins.
    """

    passed: bool
    tolerance: float
    all_finite: bool
    min_slope: float
    max_slope: float
    max_butterfly_violation: float


@dataclass(frozen=True)
class DistributionAudit:
    """Checks the distribution of terminal price divided by the forward.

    Before normalization, both total probability and the mean of this ratio
    must equal one within tolerance at every expiry.
    """

    passed: bool
    tolerance: float
    min_density: float
    max_mass_error: float
    max_mean_error: float


@dataclass(frozen=True)
class CalendarAudit:
    """Checks normalized calls at fixed K/F across consecutive comparable expiries.

    Futures comparisons stay within a named delivery and may span other deliveries.
    skipped_pairs counts adjacent transitions between independent deliveries.
    With no comparisons, passed and max_violation are None.
    """

    passed: Optional[bool]
    tolerance: float
    max_violation: Optional[float]
    checked_pairs: int
    skipped_pairs: int


@dataclass(frozen=True)
class AmericanCalendarAudit:
    """Compares American calls and puts at shared listed strikes.

    Pairs are consecutive spot expiries or consecutive expiries on the same
    explicit futures delivery. Other deliveries may lie between them.

    If no pairs share a strike, passed and max_violation are None. The worst
    inversion is recorded even when it falls within tolerance.
    """

    passed: Optional[bool]
    tolerance: float
    max_violation: Optional[float]
    total_pairs: int
    checked_pairs: int
    comparisons: int
    worst: Optional[AmericanCalendarWorst]


@dataclass(frozen=True)
class AmericanCalendarWorst:
    """The largest positive drop in American premium between comparable expiries.

    Indices are zero-based in maturity order. The inversion is price_lo minus
    price_hi for the same option kind and strike.
    """

    expiry_lo_index: int
    expiry_hi_index: int
    expiry_lo: Optional[str]
    expiry_hi: Optional[str]
    strike: float
    kind: OptionKind
    price_lo: float
    price_hi: float
    inversion: float


def calibration_confidence(data: dict[str, Any]) -> CalibrationConfidence:
    for name in (
        "reasons",
        "weak_forwards",
        "weak_discounts",
        "rate_disagreement",
        "dividend_disagreement",
    ):
        data[name] = tuple(data[name])
    if data["suspect_strike"] is not None:
        data["suspect_strike"] = SuspectStrike(**data["suspect_strike"])
    if data["sensitivity"] is not None:
        data["sensitivity"] = CounterfactualSensitivity(**data["sensitivity"])
    return CalibrationConfidence(**data)


def diagnostics(data: dict[str, Any]) -> Diagnostics:
    data["quote_fit"] = QuoteFitMetrics(**data["quote_fit"])
    data["timing"] = Timing(**data["timing"])
    data["confidence"] = calibration_confidence(data["confidence"])
    return Diagnostics(**data)


def audit_report(data: dict[str, Any]) -> AuditReport:
    data["shape"] = ShapeAudit(**data["shape"])
    data["distribution"] = DistributionAudit(**data["distribution"])
    if data["calendar"] is not None:
        data["calendar"] = CalendarAudit(**data["calendar"])
    american = data["american_calendar"]
    if american is not None:
        if american["worst"] is not None:
            american["worst"] = AmericanCalendarWorst(**american["worst"])
        data["american_calendar"] = AmericanCalendarAudit(**american)
    return AuditReport(**data)
