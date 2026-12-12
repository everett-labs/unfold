"""Named chain inputs and the columns returned by Expiry.sample."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, Optional, TypedDict, Union

# Keep the runtime alias a union, matching mypy's representation in stubtest.
OptionKind = Union[Literal["call"], Literal["put"]]  # noqa: PYI030
SampleField = Union[OptionKind, Literal["iv", "density", "cdf", "prob_above", "total_variance"]]


class _Spec(TypedDict):
    exercise: Literal["european", "american"]
    underlying: Literal["spot", "futures"]
    settlement: Literal["linear", "inverse"]


class ContractSpec(_Spec, total=False):
    premium_style: Literal["upfront", "futures_style"]


class _Contract(TypedDict):
    kind: OptionKind
    strike: float


class Quote(_Contract, total=False):
    bid: Optional[float]
    ask: Optional[float]
    tick: Optional[float]
    label: Optional[str]


class _ExpiryInput(TypedDict):
    maturity: float
    quotes: Iterable[Quote]


class ExpiryQuotes(_ExpiryInput, total=False):
    label: Optional[str]
    public_forward: Optional[float]


class _Chain(TypedDict):
    spec: ContractSpec
    tick: float
    expiries: Iterable[ExpiryQuotes]


class OptionChain(_Chain, total=False):
    spot_ref: Optional[float]
    label: Optional[str]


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


class DefaultSample(_Grid):
    call: list[float]
    put: list[float]
    iv: list[Optional[float]]
    density: list[float]


class SelectedSample(_Grid, total=False):
    call: list[float]
    put: list[float]
    iv: list[Optional[float]]
    density: list[float]
    cdf: list[float]
    prob_above: list[float]
    total_variance: list[Optional[float]]


Sample = Union[DefaultSample, SelectedSample]
