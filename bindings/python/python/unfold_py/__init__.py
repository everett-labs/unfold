"""Fit option bid/ask spreads and query the resulting surface."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Optional, Union, final

from . import _native, _reports
from ._native import (
    BlackGreeks,
    DeltaPoint,
    Distribution,
    DualGreeks,
    Expiry,
    InterpolatedExpiry,
    ModelFreeVariance,
    Moments,
    Pricer,
    Surface,
    SurfaceGreeks,
    VarianceBreakdown,
)
from ._reports import (
    AmericanCalendarAudit,
    AmericanCalendarWorst,
    AuditReport,
    CalendarAudit,
    CalibrationConfidence,
    CarryCurve,
    CarryPoint,
    CarrySource,
    ConfidenceLevel,
    ConfidenceReason,
    CounterfactualSensitivity,
    Diagnostics,
    DistributionAudit,
    ImpliedDividend,
    QuoteFitMetrics,
    ShapeAudit,
    SuspectStrike,
    Timing,
)
from ._types import (
    AmericanConfig,
    CarryConfig,
    ContractSpec,
    DeclaredDividend,
    DefaultEvaluation,
    DeltaBasis,
    DividendPolicy,
    Evaluation,
    EvaluationField,
    ExpiryQuotes,
    FitConfig,
    OptionChain,
    OptionKind,
    Quote,
    RatePoint,
    SelectedEvaluation,
    SplineConfig,
    SnapshotContractSpec,
    SurfaceSnapshot,
    call,
    put,
)

__all__ = [
    "AmericanCalendarAudit",
    "AmericanCalendarWorst",
    "AmericanConfig",
    "AuditReport",
    "BlackGreeks",
    "CalendarAudit",
    "CalibrationConfidence",
    "CarryConfig",
    "CarryCurve",
    "CarryPoint",
    "CarrySource",
    "ConfidenceLevel",
    "ConfidenceReason",
    "ContractSpec",
    "CounterfactualSensitivity",
    "DeclaredDividend",
    "DefaultEvaluation",
    "DeltaBasis",
    "DeltaPoint",
    "Diagnostics",
    "Distribution",
    "DistributionAudit",
    "DividendPolicy",
    "DualGreeks",
    "ErrorKind",
    "Evaluation",
    "EvaluationField",
    "Expiry",
    "ExpiryQuotes",
    "Fit",
    "FitConfig",
    "ImpliedDividend",
    "InsufficientQuotesError",
    "InterpolatedExpiry",
    "InvalidInputError",
    "ModelFreeVariance",
    "Moments",
    "OptionChain",
    "OptionKind",
    "Pricer",
    "Quote",
    "QuoteFitMetrics",
    "RatePoint",
    "SelectedEvaluation",
    "ShapeAudit",
    "SnapshotContractSpec",
    "SolverError",
    "SplineConfig",
    "Surface",
    "SurfaceGreeks",
    "SurfaceSnapshot",
    "SuspectStrike",
    "Timing",
    "UnfoldError",
    "VarianceBreakdown",
    "audit_surface",
    "call",
    "put",
    "score_quotes",
    "unfold",
]

# Keep the runtime alias a union, matching mypy's representation in stubtest.
ErrorKind = Union[Literal["InvalidInput"], Literal["InsufficientQuotes"], Literal["SolverFailure"]]  # noqa: PYI030


class UnfoldError(Exception):
    """A failure with the core's category, outer message and ordered causes.

    expiry_indices lists zero-based positions in the original input order,
    sorted and deduplicated. It is an empty tuple for non-expiry-specific errors.
    """

    kind: ErrorKind

    def __init__(
        self, message: str, causes: Iterable[str] = (), expiry_indices: Iterable[int] = ()
    ) -> None:
        self.message = message
        self.causes = tuple(causes)
        self.expiry_indices: tuple[int, ...] = tuple(expiry_indices)
        super().__init__(message, self.causes)

    def __str__(self) -> str:
        return ": ".join((self.message, *self.causes))


class InvalidInputError(UnfoldError, ValueError):
    kind: ErrorKind = "InvalidInput"


class InsufficientQuotesError(UnfoldError, ValueError):
    kind: ErrorKind = "InsufficientQuotes"


class SolverError(UnfoldError, RuntimeError):
    kind: ErrorKind = "SolverFailure"


@final
@dataclass(frozen=True)
class Fit:
    """The fitted surface and the reports from this fit."""

    surface: Surface
    diagnostics: Diagnostics
    audit: Optional[AuditReport]


def unfold(
    chain: OptionChain, *, config: Optional[FitConfig] = None, anchor: Optional[Surface] = None
) -> Fit:
    """Fit a complete option chain with optional overrides.

    Supply only the config fields you want to change, even in nested dicts.
    Omitted fields keep their defaults. To anchor to a previous surface, pass
    it as anchor with a matching contract spec and positive spline.anchor_weight.

    Use years for maturity and premium units for tick. The input is left
    untouched. Futures expiries share a forward and calendar comparisons only
    when they have the same explicit delivery. Read fit.diagnostics and
    fit.audit separately from fit.surface.
    """
    surface, diagnostics, audit = _native.unfold(chain, config, anchor)
    return Fit(
        surface,
        _reports.diagnostics(diagnostics),
        _reports.audit_report(audit) if audit is not None else None,
    )


def audit_surface(
    surface: Surface,
    chain: Optional[OptionChain] = None,
    *,
    tol: float = _native.SHAPE_TOL,
    american_tol: float = _native.AMERICAN_TOL,
) -> AuditReport:
    """Audit a fitted or restored surface without refitting.

    Supply the original chain to include quoted strikes in American calendar checks.
    """
    return _reports.audit_report(_native.audit_surface(surface, chain, tol, american_tol))


def score_quotes(
    surface: Surface, chain: OptionChain, *, tol_ticks: float = _native.TOL_TICKS
) -> QuoteFitMetrics:
    """Compare an existing surface with the chain's selected two-sided spreads.

    tol_ticks adds slack to the two percentages without changing the distances.
    """
    return QuoteFitMetrics(**_native.score_quotes(surface, chain, tol_ticks))
