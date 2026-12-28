"""Python side of the local binding check. Read only finite fixture inputs via stdin."""

import json
import math
import platform
import sys
from copy import deepcopy
from dataclasses import asdict

from unfold_py import Surface, UnfoldError, audit_surface, call, put, score_quotes, unfold


def target():
    # Report the interpreter's active slice, including under Rosetta.
    machine = platform.machine().lower()
    arch = {"arm64": "aarch64", "amd64": "x86_64", "i686": "x86"}.get(machine, machine)
    system = {"darwin": "macos", "win32": "windows"}.get(sys.platform, sys.platform)
    return f"{arch}-{system}"


def variance(e):
    mf = e.model_free_variance()
    b = mf.breakdown
    f = e.forward
    return {
        "modelFreeVariance": {
            "variance": mf.variance, "vol": mf.vol,
            "quoted_vol": mf.quoted_vol, "tail_share": mf.tail_share,
            "breakdown": None if b is None else {
                "quoted": b.quoted, "left_tail": b.left_tail, "right_tail": b.right_tail,
            },
        },
        "modelFreeVarianceIn": {
            "puts": e.model_free_variance_in(high=f),
            "central": e.model_free_variance_in(low=0.9 * f, high=1.1 * f),
            "full": e.model_free_variance_in(),
        },
    }


def delta_point(p):
    if p is None:
        return None
    return dict(basis=p.basis, strike=p.strike, iv=p.iv, delta=p.delta)


def black_greeks(g):
    if g is None:
        return None
    return dict(
        basis=g.basis, iv=g.iv, delta=g.delta, gamma=g.gamma, vega=g.vega, theta=g.theta,
        vanna=g.vanna, volga=g.volga, premium_adjusted_delta=g.premium_adjusted_delta,
    )


def greeks(e, spec):
    bases = ["forward"]
    if spec["settlement"] == "linear":
        bases.append("discounted_forward")
        if spec["underlying"] == "spot":
            bases.append("spot")

    def sample(kind, delta, otm):
        def dual(strike):
            g = e.dual_greeks(kind, strike)
            return dict(delta=g.delta, gamma=g.gamma)

        def at(strike, basis):
            surface = e.surface_greeks(kind, strike, basis=basis)
            return {
                "black": black_greeks(e.black_greeks(kind, strike, basis=basis)),
                "surface": dict(
                    basis=surface.basis,
                    sticky_moneyness_delta=surface.sticky_moneyness_delta,
                    sticky_moneyness_gamma=surface.sticky_moneyness_gamma,
                ),
            }

        result = {"dual": {"atm": dual(e.forward), "otm": dual(otm)}}
        for basis in bases:
            result[basis] = {
                "smile": delta_point(e.smile_at_delta(kind, delta, basis=basis)),
                "strike": e.strike_for_delta(kind, delta, basis=basis),
                "iv": e.iv_at_delta(kind, delta, basis=basis),
                "atm": at(e.forward, basis),
                "otm": at(otm, basis),
            }
        return result

    return {
        "call": sample("call", 0.25, 1.025 * e.forward),
        "put": sample("put", -0.25, 0.975 * e.forward),
    }


def values(e, k):
    c, p = e.prices([("call", k), ("put", k)])
    d = e.distribution
    return {
        "variance": variance(e),
        "forward": e.forward, "zeroRate": e.zero_rate, "atmIv": e.atm_iv,
        "quotedStrikeRange": e.quoted_strike_range, "quotedMass": d.quoted_mass,
        "call": c, "put": p, "iv": e.iv(k), "totalVariance": e.total_variance(k),
        "density": d.density(e.forward), "cdf90": d.cdf(90), "probAbove": d.prob_above(k),
        "central": d.normalized().prob_between(0.9, 1.1), "median": d.quantile(0.5),
    }


def summary(fit):
    return {
        "spec": fit.surface.spec, "quote_selection": fit.surface.quote_selection,
        "status": fit.diagnostics.solver_status, "passed": fit.audit.passed,
        "quotes": fit.diagnostics.n_quotes, "evaluated": fit.diagnostics.quote_fit.n_evaluated_quotes,
    }


def queries(e, point):
    def premiums(view, k):
        prices = view.prices([("call", k), ("put", k), ("call", k)])
        if prices != [view.price("call", k), view.price("put", k), prices[0]]:
            raise AssertionError("Batch prices differ from scalar queries")
        return {
            "prices": prices,
            "european": [view.european_price("call", k), view.european_price("put", k)],
            "premium": [view.early_exercise_premium("call", k), view.early_exercise_premium("put", k)],
        }

    k = point["strike"]
    p = e.pricer(min_tree_steps=300)
    ratio = p.normalized()
    tree = premiums(p, k)
    normalized = premiums(ratio, point["ratio"])
    log = premiums(ratio.log_moneyness(), point["log"])
    original = premiums(e, k)
    if (p.price("put", k) != tree["prices"][1]
            or ratio.log_moneyness().normalized().price("call", point["ratio"]) != normalized["prices"][0]
            or e.pricer().price("put", k) != original["prices"][1]):
        raise AssertionError("Changing pricing views changed a previous result")
    return {
        "point": point, "default": original, "tree": tree, "normalized": normalized, "log": log,
        "discountFactor": e.discount_factor, "prepaidForward": e.prepaid_forward,
        "impliedYield": e.implied_yield, "carrySource": asdict(e.carry_source),
        "atmTotalVariance": e.atm_total_variance, "ivSmoothed": e.iv_smoothed(k),
    }


def fixture(data):
    fit = unfold(data["input"])
    return {**summary(fit), **read_surface(fit.surface, data)}


def restore(data):
    surface = Surface.from_snapshot(data["snapshot"])
    return {
        **read_surface(surface, data),
        "snapshot": surface.to_snapshot(),
        "audit": asdict(audit_surface(surface, chain=data["input"])),
        "score": asdict(score_quotes(surface, data["input"])),
    }


def read_surface(surface, data):
    def interpolated_variance(point):
        e = surface.interpolate_expiry(**point)
        return {
            **point, "variance": variance(e),
            "atmIv": e.atm_iv, "atmTotalVariance": e.atm_total_variance,
            "totalVariance": e.total_variance(1.025 * e.forward),
        }

    return {
        "carry": asdict(surface.carry),
        "interpolatedVariance": [interpolated_variance(point) for point in data["variancePoints"]],
        "expiries": [
            {
                "label": e.label, "maturity": e.maturity, "values": values(e, data["strikes"][i]),
                "pricing": queries(e, data["points"][i]),
                "greeks": greeks(e, surface.spec),
            }
            for i, e in enumerate(surface.expiries)
        ],
    }


def plot(e):
    points = [75 + i / 8 for i in range(401)]
    table = e.evaluate(points)
    smile = e.evaluate(points, fields=["iv", "density"])
    if list(table) != ["strike", "call", "put", "iv", "density"] or table["strike"] != points:
        raise AssertionError("Default grid shape or order changed")
    if list(smile) != ["strike", "iv", "density"] or any(smile[k] != table[k] for k in smile):
        raise AssertionError("Selected columns differ from default grid")
    return list(zip(table["call"], table["put"], table["iv"], table["density"]))


def error(fn):
    try:
        fn()
    except UnfoldError as err:
        return dict(kind=err.kind, message=err.message, causes=err.causes, expiry_indices=err.expiry_indices)
    raise AssertionError("Expected UnfoldError")


def interpolation(inputs):
    spot = unfold(inputs["spot"]).surface
    futures = unfold(inputs["futures"]).surface
    event = spot.carry.dividends[0]
    between = (event.earliest + event.estimated_time) / 2

    def sample(t, dividends="smooth"):
        point = spot.carry.interpolate(t, dividends=dividends)
        view = spot.interpolate_expiry(t, dividends=dividends)
        if point != view.carry:
            raise AssertionError("Interpolated carry mismatch")
        d = view.distribution
        log = d.log_returns().condition(-0.05, 0.1)
        m = d.moments()
        return {
            "greeks": greeks(view, spot.spec),
            "carry": asdict(point), "call": view.european_price("call", 100),
            "put": view.european_price("put", 100), "iv": view.iv(100), "mean": d.mean(),
            "moments": dict(mean=m.mean, variance=m.variance, skewness=m.skewness, excess_kurtosis=m.excess_kurtosis),
            "mode": d.mode(), "cdf": d.cdf(100), "median": d.quantile(0.5), "quotedMass": d.quoted_mass,
            "logMean": log.mean(), "logCdf": log.cdf(0),
        }

    t = futures.carry.maturities[1]
    view = futures.interpolate_expiry(t, delivery="A")

    def rejected(delivery):
        return {
            "carry": error(lambda: futures.carry.interpolate(t, delivery=delivery)),
            "expiry": error(lambda: futures.interpolate_expiry(t, delivery=delivery)),
        }

    return {
        "smooth": sample(between), "discrete": sample(between, "discrete_at_estimated_time"),
        "short": sample(spot.carry.maturities[0] / 2),
        "futures": {
            "greeks": greeks(view, futures.spec),
            "unsupportedBasis": error(lambda: view.black_greeks("call", 1e100, basis="spot")),
            "unsupportedEvaluateBasis": error(
                lambda: futures.expiry(0).evaluate([], fields=["black_call_delta"], basis="spot")
            ),
            "delivery": view.delivery, "carry": asdict(futures.carry.interpolate(t, delivery="A")),
            "expiry": asdict(view.carry), "missing": rejected(None), "unknown": rejected("unknown"),
        },
    }


def collect(data):
    if "snapshots" in data:
        return {"target": target(), "restored": [restore(item) for item in data["snapshots"]]}

    chain, k = data["input"], data["strike"]
    fit = unfold(chain)
    e = fit.surface.expiry(0)
    if fit.surface.expiry_by_label(None) is not None:
        raise AssertionError("Unlabelled expiry matched a null label")
    changed = deepcopy(chain)
    changed["expiries"][0]["quotes"][4] = call(100, 4.30, 4.40)
    edited = unfold(changed)
    config = {
        "quote_selection": "otm_only", "run_audit": False,
        "spline": {"max_intervals": 16, "anchor_weight": 2},
    }
    first = unfold(chain, config=config)
    next_fit = unfold(changed, config=config, anchor=first.surface)
    updated = edited.surface.expiry(0)

    def fail(change):
        c = deepcopy(chain)
        change(c, c["expiries"][0]["quotes"])
        return error(lambda: unfold(c))

    def same_maturity(c, _):
        expiry = c["expiries"][0]
        c["expiries"] = [expiry, dict(expiry, maturity=0.1), expiry]

    def missing_delivery_anchor(c, quotes):
        c["spec"]["underlying"] = "futures"
        expiry = c["expiries"][0]
        calls = [q for q in quotes if q["kind"] == "call"]
        c["expiries"] = [
            dict(expiry, maturity=0.5, delivery="A", quotes=calls),
            dict(expiry, maturity=0.1, delivery="B"),
            dict(expiry, maturity=0.75, delivery="A", quotes=calls),
        ]

    # Construct non-finite inputs and signed zero inside each runtime.
    normalized = e.pricer().normalized()
    log = e.pricer().log_moneyness()
    listed = fit.surface.interpolate_expiry(e.maturity)
    errors = {
        "badBasis": error(lambda: e.black_greeks("call", 1e100, basis="unknown")),
        "badEvaluateBasis": error(lambda: e.evaluate([], fields=["dual_gamma"], basis="unknown")),
        "badKind": error(lambda: e.surface_greeks("CALL", k)),
        "badDelta": error(lambda: e.smile_at_delta("put", 0.25)),
        "zeroDualStrike": error(lambda: listed.dual_greeks("call", 0)),
        "zeroMaturity": error(lambda: fit.surface.carry.interpolate(0)),
        "nanMaturity": error(lambda: fit.surface.interpolate_expiry(math.nan)),
        "pastLast": error(lambda: fit.surface.interpolate_expiry(e.maturity + 1)),
        "zeroSteps": error(lambda: e.pricer(min_tree_steps=0)),
        "oneStep": error(lambda: e.pricer(min_tree_steps=1)),
        "zeroSmoothed": error(lambda: e.iv_smoothed(0)),
        "tinySmoothed": error(lambda: e.iv_smoothed(math.ulp(0.0))),
        "badEuropean": error(lambda: e.european_price("call", -1)),
        "badPremium": error(lambda: e.early_exercise_premium("put", math.nan)),
        "negativeRatio": error(lambda: normalized.price("call", -0.2)),
        "ratioBatch": error(lambda: normalized.prices([("put", 1), ("call", -0.2), ("put", -5)])),
        "logOverflow": error(lambda: log.european_price("call", 1000)),
        "logUnderflow": error(lambda: log.early_exercise_premium("put", -1000)),
        "logBatch": error(lambda: log.prices([("call", -0.1), ("put", math.inf)])),
        "empty": fail(lambda c, q: c.update(expiries=[])),
        "emptyExpiry": fail(lambda c, q: q.clear()),
        "noPairs": fail(lambda c, q: c["expiries"][0].update(quotes=[x for x in q if x["kind"] == "call"])),
        "badTick": fail(lambda c, q: c.update(tick=0)),
        "crossed": fail(lambda c, q: q[4].update(bid=4.01)),
        "missing": fail(lambda c, q: q[2].update(bid=None, ask=None)),
        "nonfinite": fail(lambda c, q: q[6].update(ask=math.nan)),
        "duplicate": fail(lambda c, q: q.append(q[0])),
        "sameMaturity": fail(same_maturity),
        "missingDeliveryAnchor": fail(missing_delivery_anchor),
        "badSpec": fail(lambda c, q: c["spec"].update(exercise="american", settlement="inverse")),
        "solver": fail(lambda c, q: c["expiries"][0].update(quotes=[call(1e200, 1, 2), put(1e200, 1, 2)])),
        "negativeStrike": error(lambda: e.price("put", -1)),
        "infiniteStrike": error(lambda: e.price("call", math.inf)),
        "badBatch": error(lambda: e.prices([("call", 100), ("put", -2), ("call", -3)])),
        "zeroIv": error(lambda: e.iv(0)),
        "negativeZeroIv": error(lambda: e.iv(-0.0)),
        "nanIv": error(lambda: e.iv(math.nan)),
        "badVariance": error(lambda: e.total_variance(-1)),
        "negativeVarianceLow": error(lambda: e.model_free_variance_in(low=-1)),
        "negativeVarianceHigh": error(lambda: listed.model_free_variance_in(high=-1)),
        "reversedVariance": error(lambda: e.model_free_variance_in(110, 90)),
        "reversedListedVariance": error(lambda: listed.model_free_variance_in(110, 90)),
        "tinyStrike": error(lambda: e.iv(math.ulp(0.0))),
    }
    boundary = {
        "badPricerKind": error(lambda: log.prices([("call", 0), ("other", 0.4)])),
        "mixedRatioBatch": error(lambda: normalized.prices([("put", 1), ("call", -0.2), ("put", False)])),
        "badKind": error(lambda: e.prices([("put", 95), ("other", 100)])),
        "mixedBatch": error(lambda: e.prices([("call", 100), ("put", -2), ("other", 95)])),
        "mixedGrid": error(lambda: e.evaluate([100, 0, False])),
        "unknownColumn": error(lambda: e.evaluate([100], fields=["iv", "calls"])),
        "duplicateColumn": error(lambda: e.evaluate([], fields=["iv", "iv"])),
        "strikeColumn": error(lambda: e.evaluate([], fields=["strike"])),
        "badSelectedPoint": error(lambda: e.evaluate([100, 0], fields=["call"])),
        "tinySelectedPoint": error(lambda: e.evaluate([100, math.ulp(0.0)], fields=["density"])),
        "emptyFieldsBadPoint": error(lambda: e.evaluate([100, 0], fields=[])),
    }
    view = e.distribution.normalized().condition(0.9, 1.1).log_returns()
    m = view.moments()
    grid = [0.05, -0.03, 0.05]
    return {
        "interpolation": interpolation(data["interpolationInputs"]),
        "greeks": greeks(e, fit.surface.spec),
        "greekGrid": e.evaluate(
            [1, k, 400, k], basis="spot",
            fields=["black_call_delta", "black_put_theta", "sticky_moneyness_put_delta", "dual_gamma"],
        ),
        "greekWings": {
            "black": black_greeks(e.black_greeks("call", 1e100)),
            "smile": delta_point(e.smile_at_delta("call", 1e-300)),
            "strike": e.strike_for_delta("call", 1e-300),
            "iv": e.iv_at_delta("call", 1e-300),
        },
        "statistics": [view.mean(), view.mode(), m.mean, m.variance, m.skewness, m.excess_kurtosis,
                       *view.densities(grid), *view.cdfs(grid), *view.probs_above(grid), *view.quantiles(grid)],
        "python": sys.version.split()[0], "target": target(), **summary(fit),
        "overrides": {
            "audit": next_fit.audit,
            "standalone": asdict(audit_surface(next_fit.surface).shape),
            "selected": next_fit.diagnostics.quote_fit.n_evaluated_quotes,
            "price": next_fit.surface.expiry(0).price("call", 102.5),
            "score": asdict(score_quotes(fit.surface, changed)),
            "relaxed": asdict(score_quotes(fit.surface, changed, tol_ticks=100)),
        },
        "editedSummary": summary(edited),
        "carry": asdict(fit.surface.carry), "pricing": queries(e, data["point"]),
        "sparse": [asdict(unfold(chain).surface.carry) for chain in data["sparse"]],
        "smoothedWing": e.iv_smoothed(1),
        "ratioZeroPrices": normalized.prices([("call", 0), ("put", 0)]),
        "logAtForward": log.price("put", 0),
        "values": values(e, k), "edited": values(updated, k), "plots": [plot(e), plot(updated)],
        "edges": e.evaluate([1, k, 400, k], fields=["prob_above", "total_variance", "cdf", "iv"]),
        "oneSided": [call(90, 10.55), put(90, None, 0.75, label="90P", tick=0.01)],
        "errors": errors, "boundary": boundary,
        "rejected": [error(lambda: unfold(dict(chain, spec=spec))) for spec in data["rejected"]],
        "fixtures": [fixture(item) for item in data["fixtures"]],
    }


if __name__ == "__main__":
    json.dump(collect(json.load(sys.stdin)), sys.stdout, allow_nan=False)
