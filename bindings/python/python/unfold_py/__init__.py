"""Fit option bid/ask spreads and query the resulting surface."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Optional, Union, final

from . import _native, _reports
from ._native import Distribution, Expiry, Moments, Pricer, Surface
from ._reports import (
    AmericanCalendarAudit,
    AmericanCalendarWorst,
    AuditReport,
    CalendarAudit,
    CarryCurve,
    CarrySource,
    Diagnostics,
    DistributionAudit,
    ImpliedDividend,
    QuoteFitMetrics,
    ShapeAudit,
    Timing,
)
from ._types import (
    ContractSpec,
    DefaultEvaluation,
    Evaluation,
    EvaluationField,
    ExpiryQuotes,
    OptionChain,
    OptionKind,
    Quote,
    SelectedEvaluation,
    call,
    put,
)

__all__ = [
    "AmericanCalendarAudit",
    "AmericanCalendarWorst",
    "AuditReport",
    "CalendarAudit",
    "CarryCurve",
    "CarrySource",
    "ContractSpec",
    "DefaultEvaluation",
    "Diagnostics",
    "Distribution",
    "DistributionAudit",
    "ErrorKind",
    "Evaluation",
    "EvaluationField",
    "Expiry",
    "ExpiryQuotes",
    "Fit",
    "ImpliedDividend",
    "InsufficientQuotesError",
    "InvalidInputError",
    "Moments",
    "OptionChain",
    "OptionKind",
    "Pricer",
    "Quote",
    "QuoteFitMetrics",
    "SelectedEvaluation",
    "ShapeAudit",
    "SolverError",
    "Surface",
    "Timing",
    "UnfoldError",
    "call",
    "put",
    "unfold",
]

# Keep the runtime alias a union, matching mypy's representation in stubtest.
ErrorKind = Union[Literal["InvalidInput"], Literal["InsufficientQuotes"], Literal["SolverFailure"]]  # noqa: PYI030


class UnfoldError(Exception):
    """A failure with the core's category, outer message and ordered causes."""

    kind: ErrorKind

    def __init__(self, message: str, causes: Iterable[str] = ()) -> None:
        self.message = message
        self.causes = tuple(causes)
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


def unfold(chain: OptionChain) -> Fit:
    """Fit a complete option chain with unfold-core's default settings.

    Use years for maturity and premium units for tick. The input is left
    untouched. Futures expiries share a forward and calendar comparisons only
    when they have the same explicit delivery. Read fit.diagnostics and
    fit.audit separately from fit.surface.
    """
    surface, diagnostics, audit = _native.unfold(chain)
    return Fit(
        surface,
        _reports.diagnostics(diagnostics),
        _reports.audit_report(audit) if audit is not None else None,
    )
