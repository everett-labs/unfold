"""Immutable records copied from the Rust fit and its carry curve."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from ._types import OptionKind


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
    """A cash estimate over a window in years, possibly aggregating payments."""

    earliest: float
    latest: float
    estimated_time: float
    present_value: float
    estimated_cash: float


@dataclass(frozen=True)
class CarryCurve:
    """Columns follow maturity order. Dividends have their own event timeline.

    Unavailable columns are None. For a linear spot chain with no inferred
    discrete payments, dividends is an empty tuple.
    """

    labels: tuple[Optional[str], ...]
    maturities: tuple[float, ...]
    spot: Optional[float]
    forwards: tuple[float, ...]
    discount_factors: Optional[tuple[float, ...]]
    prepaid_forwards: Optional[tuple[float, ...]]
    zero_rates: Optional[tuple[float, ...]]
    implied_yields: Optional[tuple[float, ...]]
    dividends: Optional[tuple[ImpliedDividend, ...]]
    sources: tuple[CarrySource, ...]


def carry_curve(data: dict[str, Any]) -> CarryCurve:
    """Freeze the shared binding snapshot without computing any new values."""
    for name in (
        "labels",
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
    return CarryCurve(**data)


@dataclass(frozen=True)
class Diagnostics:
    n_expiries: int
    n_quotes: int
    solver_status: Literal["Solved", "AlmostSolved"]
    american_iterations: int
    quote_fit: QuoteFitMetrics
    timing: Timing


@dataclass(frozen=True)
class Timing:
    total_ms: float
    prepare_ms: float
    carry_ms: float
    prior_ms: float
    spline_ms: float
    early_exercise_ms: float
    audit_ms: float
    quote_fit_ms: float


@dataclass(frozen=True)
class QuoteFitMetrics:
    n_evaluated_quotes: int
    inside_spread_pct: float
    within_one_tick_pct: float
    mean_outside_ticks: float
    max_outside_ticks: float
    max_outside_price: float


@dataclass(frozen=True)
class AuditReport:
    passed: bool
    shape: ShapeAudit
    distribution: DistributionAudit
    calendar: Optional[CalendarAudit]
    american_calendar: Optional[AmericanCalendarAudit]


@dataclass(frozen=True)
class ShapeAudit:
    passed: bool
    tolerance: float
    all_finite: bool
    min_slope: float
    max_slope: float
    max_butterfly_violation: float


@dataclass(frozen=True)
class DistributionAudit:
    passed: bool
    tolerance: float
    min_density: float
    max_mass_error: float
    max_mean_error: float


@dataclass(frozen=True)
class CalendarAudit:
    passed: bool
    tolerance: float
    max_violation: float
    checked_pairs: int


@dataclass(frozen=True)
class AmericanCalendarAudit:
    passed: Optional[bool]
    tolerance: float
    max_violation: Optional[float]
    total_pairs: int
    checked_pairs: int
    comparisons: int
    worst: Optional[AmericanCalendarWorst]


@dataclass(frozen=True)
class AmericanCalendarWorst:
    expiry_lo_index: int
    expiry_hi_index: int
    expiry_lo: Optional[str]
    expiry_hi: Optional[str]
    strike: float
    kind: OptionKind
    price_lo: float
    price_hi: float
    inversion: float


def diagnostics(data: dict[str, Any]) -> Diagnostics:
    data["quote_fit"] = QuoteFitMetrics(**data["quote_fit"])
    data["timing"] = Timing(**data["timing"])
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
