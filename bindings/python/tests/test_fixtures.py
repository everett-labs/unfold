"""Fit the repository's full option chains without a format adapter."""

import json
import math
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

import unfold_py
from unfold_py import (
    CalibrationConfidence,
    CarryCurve,
    CarryPoint,
    CarrySource,
    ConfidenceLevel,
    ConfidenceReason,
    CounterfactualSensitivity,
    DeclaredDividend,
    ImpliedDividend,
    InvalidInputError,
    Surface,
    SuspectStrike,
    audit_surface,
    score_quotes,
    unfold,
)

from _helpers import assert_parity_bounds, black76
from examples.quickstart import chain as quickstart

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"


def read(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def is_two_sided(quote):
    return quote.get("bid") is not None and quote.get("ask") is not None


class FixtureTests(unittest.TestCase):
    def test_inputs_in_reverse_order(self):
        fixtures = read("manifest.json")["fixtures"]
        self.assertTrue(fixtures)
        for item in fixtures:
            with self.subTest(name=item["name"]):
                chain = read(item["file"])["input"]
                expiries = chain["expiries"]
                expiries.reverse()
                before = deepcopy(chain)
                result = unfold(chain)
                self.assertEqual(chain, before)
                self.assertEqual(result.diagnostics.n_expiries, len(expiries))
                self.assertEqual(
                    result.diagnostics.n_quotes, sum(len(e["quotes"]) for e in expiries)
                )
                self.assertIn(result.diagnostics.solver_status, ("Solved", "AlmostSolved"))
                self.assertTrue(result.audit.passed)
                surface = result.surface
                carry = surface.carry
                self.assertEqual(len(surface.expiries), len(expiries))
                self.assertEqual(carry.labels, tuple(e.label for e in surface.expiries))
                self.assertEqual(carry.maturities, tuple(e.maturity for e in surface.expiries))
                self.assertEqual(carry.forwards, tuple(e.forward for e in surface.expiries))
                self.assertEqual(carry.sources, tuple(e.carry_source for e in surface.expiries))
                for column, key in (
                    (carry.discount_factors, "discount_factor"),
                    (carry.prepaid_forwards, "prepaid_forward"),
                    (carry.zero_rates, "zero_rate"),
                    (carry.implied_yields, "implied_yield"),
                ):
                    scalars = tuple(getattr(e, key) for e in surface.expiries)
                    self.assertEqual(column, None if all(v is None for v in scalars) else scalars)
                for i, expected in enumerate(sorted(expiries, key=lambda e: e["maturity"])):
                    e = surface.expiry(i)
                    self.assertEqual(e.maturity, expected["maturity"])
                    self.assertEqual(e.label, expected.get("label"))
                    if e.label is not None:
                        self.assertEqual(surface.expiry_by_label(e.label).maturity, e.maturity)
                    k = e.forward
                    data = e.evaluate([k])
                    self.assertEqual(data["iv"], [e.atm_iv])
                    self.assertEqual(e.total_variance(k), e.atm_total_variance)
                    self.assertEqual(data["density"], [e.distribution.density(k)])
                    self.assertEqual(data["call"], [e.price("call", k)])
                    self.assertEqual(data["put"], [e.price("put", k)])
                    self.assertEqual(
                        e.pricer().prices([("put", k), ("call", k)]),
                        [data["put"][0], data["call"][0]],
                    )

    def test_futures_deliveries(self):
        chain = read("syn_futures_style_margin.json")["input"]
        check = unfold(chain).audit.calendar
        self.assertEqual((check.passed, check.max_violation), (None, None))
        a, b, _ = chain["expiries"]
        a["delivery"], b["delivery"] = "A", "B"
        chain["expiries"] = [dict(a, maturity=0.6, label="late"), a, b]
        fit = unfold(chain)
        self.assertEqual(fit.surface.carry.deliveries, ("A", "B", "A"))
        self.assertEqual([e.delivery for e in fit.surface.expiries], ["A", "B", "A"])
        check = fit.audit.calendar
        self.assertEqual((check.checked_pairs, check.skipped_pairs), (1, 2))
        for value, error in [(" ", InvalidInputError), (42, TypeError)]:
            a["delivery"] = value
            with self.assertRaisesRegex(error, "delivery"):
                unfold(chain)

    def test_american_futures_calendar_follows_delivery(self):
        chain = read("syn_futures_style_margin.json")["input"]
        chain["spec"]["exercise"] = "american"
        self.assertIsNone(unfold(chain).audit.american_calendar)
        a, b, _ = chain["expiries"]
        a["delivery"], b["delivery"] = "A", "B"
        chain["expiries"] = [dict(a, maturity=0.6, label="late"), a, b]
        fit = unfold(chain)
        check = fit.audit.american_calendar
        self.assertEqual((check.total_pairs, check.checked_pairs), (1, 1))
        self.assertIs(check.passed, True)
        self.assertEqual(check.comparisons, 2 * len({q["strike"] for q in a["quotes"]}))
        self.assertEqual(audit_surface(fit.surface, chain), fit.audit)
        self.assertIsNone(audit_surface(fit.surface).american_calendar.passed)

    def test_unordered_error_indices_refer_to_input(self):
        chain = read("syn_american_discrete_div.json")["input"]
        chain["expiries"].reverse()
        chain["expiries"][1]["quotes"][2].update(bid=1, ask=0.5)
        with self.assertRaisesRegex(InvalidInputError, r"expiries\[1\]\.quotes\[2\]"):
            unfold(chain)

    def assert_quote_counts(self, chain, diagnostics):
        quotes = [q for expiry in chain["expiries"] for q in expiry["quotes"]]
        two_sided = sum(is_two_sided(q) for q in quotes)
        self.assertEqual(diagnostics.n_quotes, len(quotes))
        self.assertEqual(diagnostics.quote_fit.n_evaluated_quotes, two_sided)

    def test_distinct_audit_and_quote_fit_reports(self):
        american_chain = read("syn_american_discrete_div.json")["input"]
        american = unfold(american_chain)
        self.assert_quote_counts(american_chain, american.diagnostics)
        self.assertEqual(audit_surface(american.surface, american_chain), american.audit)
        bare = audit_surface(american.surface, tol=0, american_tol=1)
        self.assertEqual(bare.shape.tolerance, 0)
        self.assertEqual(bare.american_calendar.tolerance, 1)
        self.assertEqual(bare.american_calendar.comparisons, 0)
        check = american.audit.american_calendar
        self.assertTrue(check.passed)
        self.assertEqual((check.checked_pairs, check.total_pairs), (1, 4))

        dirty_chain = read("syn_dirty_parity_and_poison.json")["input"]
        dirty = unfold(dirty_chain)
        self.assert_quote_counts(dirty_chain, dirty.diagnostics)
        self.assertTrue(dirty.audit.passed)
        # The 108 call bid exceeds the 106 call ask, so a decreasing call curve
        # cannot hit every spread even when the surface passes its audit.
        metric = dirty.diagnostics.quote_fit
        self.assertEqual(score_quotes(dirty.surface, dirty_chain), metric)
        relaxed = score_quotes(dirty.surface, dirty_chain, tol_ticks=metric.max_outside_ticks)
        self.assertEqual(relaxed.inside_spread_pct, 100)
        self.assertGreaterEqual(metric.inside_spread_pct, 80.0)
        self.assertLess(metric.inside_spread_pct, 100.0)

        expiry = dirty.surface.expiry(0)
        (source,) = dirty_chain["expiries"]
        hits = evaluated = 0
        for q in source["quotes"]:
            if not is_two_sided(q):
                continue
            evaluated += 1
            tol = 1e-4 * (q.get("tick") or dirty_chain["tick"])
            price = expiry.price(q["kind"], q["strike"])
            if q["bid"] - tol <= price <= q["ask"] + tol:
                hits += 1
        self.assertAlmostEqual(metric.inside_spread_pct, 100.0 * hits / evaluated, delta=1e-12)


class CarryTests(unittest.TestCase):
    def test_empty_schedule_and_immutable_snapshot(self):
        curve = unfold(quickstart).surface.carry
        self.assertIsInstance(curve, CarryCurve)
        self.assertEqual(curve.labels, (None,))
        self.assertEqual(curve.dividends, ())
        self.assertEqual(curve.sources, (CarrySource("joint_fit", 5, None),))
        prepaid = curve.prepaid_forwards[0]
        df = curve.discount_factors[0]
        self.assertAlmostEqual(prepaid, df * curve.forwards[0], delta=1e-12)
        assert_parity_bounds(self, quickstart["expiries"][0]["quotes"], prepaid, df)
        self.assertAlmostEqual(curve.spot, prepaid, delta=1e-5)
        self.assertAlmostEqual(curve.implied_yields[0], 0.0, delta=1e-7)
        with self.assertRaises(FrozenInstanceError):
            curve.spot = 1
        with self.assertRaises(TypeError):
            curve.forwards[0] = 1
        with self.assertRaises(FrozenInstanceError):
            curve.sources[0].parity_pairs = 1

    def test_dividend_window_is_independent_of_expiry_indices(self):
        original = read("syn_american_discrete_div.json")["input"]
        reversed_chain = dict(original, expiries=original["expiries"][::-1])
        curve = unfold(reversed_chain).surface.carry
        self.assertEqual(unfold(original).surface.carry, curve)
        (event,) = curve.dividends
        self.assertIsInstance(event, ImpliedDividend)
        self.assertEqual((event.earliest, event.latest), curve.maturities[:2])
        midpoint = (event.earliest + event.latest) / 2
        self.assertAlmostEqual(event.estimated_time, midpoint, delta=1e-12)
        self.assertGreater(event.present_value, 0)
        self.assertLess(event.present_value, event.estimated_cash)
        mid_df = math.sqrt(math.prod(curve.discount_factors[:2]))
        self.assertAlmostEqual(event.present_value, event.estimated_cash * mid_df, delta=1e-12)
        self.assertLess(event.present_value, curve.prepaid_forwards[0])
        with self.assertRaises(FrozenInstanceError):
            event.estimated_cash = 0
        # The public records can be converted to the same JSON columns as JS.
        data = json.loads(json.dumps(asdict(curve), allow_nan=False))
        self.assertEqual(data["dividends"], [asdict(event)])

    def test_zero_weight_and_unavailable_columns(self):
        futures = unfold(read("ext_limit_up_fut.json")["input"]).surface.carry
        self.assertEqual(futures.sources[0], CarrySource("joint_fit", 9, 0.0))
        self.assertIsNone(futures.spot)
        self.assertIsNotNone(futures.discount_factors)
        self.assertIsNone(futures.implied_yields)
        self.assertIsNone(futures.dividends)
        for name in ("syn_crypto_inverse_pure", "syn_futures_style_margin"):
            result = unfold(read(name + ".json")["input"])
            self.assertEqual(result.surface.quote_selection, "otm_only")
            curve = result.surface.carry
            self.assertIsNone(curve.zero_rates)
            self.assertIsNone(curve.discount_factors)
            self.assertIsNone(curve.prepaid_forwards)
            self.assertIsNone(curve.implied_yields)
            self.assertIsNone(curve.dividends)
            if name == "syn_futures_style_margin":
                weight = curve.sources[0].public_forward_weight
                self.assertTrue(math.isfinite(weight))
                self.assertGreater(weight, 0)

    def test_inverse_forward_sources(self):
        chain = read("syn_crypto_inverse_pure.json")["input"]
        curve = unfold(chain).surface.carry
        self.assertEqual(curve.spot, chain["spot_ref"])
        self.assertEqual(curve.sources, (CarrySource("inverse_parity", None, None),) * 3)
        self.assertIsNone(unfold(dict(chain, spot_ref=None)).surface.carry.spot)

        for expiry in chain["expiries"]:
            expiry["quotes"] = [q for q in expiry["quotes"] if q["kind"] == "call"]
        for indices, kinds in [
            ((), ["spot_reference"] * 3),
            ((1,), ["flat_extrapolation", "public_forward", "flat_extrapolation"]),
            ((0, 2), ["public_forward", "interpolated", "public_forward"]),
        ]:
            with self.subTest(indices=indices):
                for i, expiry in enumerate(chain["expiries"]):
                    expiry["public_forward"] = curve.forwards[i] if i in indices else None
                carry = unfold(chain).surface.carry
                self.assertEqual(carry.sources, tuple(CarrySource(k, None, None) for k in kinds))
                if not indices:
                    self.assertEqual(carry.forwards, (carry.spot,) * 3)


class InterpolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = unfold(read("syn_american_discrete_div.json")["input"]).surface

    def test_listed_node_and_detached_snapshot(self):
        curve = self.surface.carry
        snapshot = replace(curve)
        self.assertEqual(snapshot, curve)
        self.assertEqual(repr(snapshot), repr(curve))
        listed = self.surface.expiries[-1]
        with self.assertRaises(RuntimeError):
            snapshot.interpolate(listed.maturity)
        point = curve.interpolate(listed.maturity)
        view = self.surface.interpolate_expiry(listed.maturity)
        self.assertEqual(point, view.carry)
        self.assertEqual(CarryPoint(**json.loads(json.dumps(asdict(point)))), point)
        for name, value in asdict(point).items():
            self.assertEqual(value, getattr(listed, name))
            self.assertEqual(getattr(view, name), value)
        with self.assertRaises(FrozenInstanceError):
            point.forward = 1
        k = listed.forward
        self.assertEqual(view.european_price("put", k), listed.european_price("put", k))
        self.assertEqual(view.iv(k), listed.iv(k))
        self.assertEqual(view.atm_iv, listed.atm_iv)
        self.assertEqual(view.atm_total_variance, listed.atm_total_variance)
        self.assertEqual(view.total_variance(1.05 * k), listed.total_variance(1.05 * k))
        self.assertEqual(view.distribution.cdf(k), listed.distribution.cdf(k))

    def test_unlisted_variance_reprices_calls_at_and_away_from_forward(self):
        lo, hi = self.surface.expiries[:2]
        for t in (lo.maturity / 2, (lo.maturity + hi.maturity) / 2):
            with self.subTest(maturity=t):
                view = self.surface.interpolate_expiry(t)
                f = view.forward
                self.assertEqual(view.atm_iv, view.iv(f))
                self.assertAlmostEqual(view.atm_total_variance, view.atm_iv**2 * t)
                k = 1.05 * f
                for strike, variance in (
                    (f, view.atm_total_variance),
                    (k, view.total_variance(k)),
                ):
                    call = black76(view, strike, math.sqrt(variance / t))[0]
                    self.assertAlmostEqual(call, view.european_price("call", strike))

    def test_dividend_step_and_smooth_midpoint(self):
        curve = self.surface.carry
        (event,) = curve.dividends
        t = event.estimated_time
        policy = "discrete_at_estimated_time"
        before = curve.interpolate(math.nextafter(t, 0), dividends=policy)
        after = curve.interpolate(t, dividends=policy)
        self.assertAlmostEqual(before.prepaid_forward - after.prepaid_forward, event.present_value)
        self.assertEqual(self.surface.interpolate_expiry(t, dividends=policy).carry, after)
        a, b = curve.prepaid_forwards[:2]
        self.assertAlmostEqual(curve.interpolate(t).prepaid_forward, math.sqrt(a * b))

    def test_blended_distribution(self):
        lo, hi = self.surface.expiries[:2]
        view = self.surface.interpolate_expiry((lo.maturity + hi.maturity) / 2)
        f = view.forward
        d = view.distribution
        self.assertIsNone(d.quoted_mass)
        self.assertAlmostEqual(d.mean(), f)
        self.assertGreater(d.mode(), 0)
        n = d.normalized()
        variances = [e.distribution.normalized().moments().variance for e in (lo, hi)]
        self.assertTrue(variances[0] < n.moments().variance < variances[1])
        self.assertAlmostEqual(n.density(1), f * d.density(f))
        self.assertAlmostEqual(d.log_returns().cdf(0), d.cdf(f))
        self.assertAlmostEqual(d.cdf(d.quantile(0.4)), 0.4)
        self.assertEqual(n.densities([1]), [n.density(1)])
        self.assertEqual(n.quantiles([0.5]), [n.quantile(0.5)])
        self.assertAlmostEqual(n.probs_above([1])[0], 1 - n.cdfs([1])[0])
        upper = d.condition(low=f).log_returns().condition(high=math.log(1.2)).normalized()
        self.assertAlmostEqual(upper.cdf(1.1), n.prob_between(1, 1.1) / n.prob_between(1, 1.2))
        self.assertAlmostEqual(n.prob_above(1), 1 - d.cdf(f))
        with self.assertRaises(AttributeError):
            d.quoted_mass = 1

    def test_short_end_contracts_toward_spot(self):
        chain = read("syn_crypto_inverse_pure.json")["input"]
        for surface in (self.surface, unfold(chain).surface):
            first = surface.expiry(0)
            t = first.maturity / 2
            short = surface.interpolate_expiry(t)
            self.assertEqual(short.carry, surface.carry.interpolate(t))
            self.assertTrue(surface.carry.spot < short.forward < first.forward)
            self.assertAlmostEqual(short.distribution.mean(), short.forward)
            self.assertAlmostEqual(
                short.distribution.log_returns().moments().variance,
                first.distribution.log_returns().moments().variance / 2,
            )
        unanchored = unfold(dict(chain, spot_ref=None)).surface
        for query in (unanchored.interpolate_expiry, unanchored.carry.interpolate):
            with self.assertRaises(InvalidInputError):
                query(unanchored.expiry(0).maturity / 2)

    def test_delivery_selects_forward_but_shares_intervening_discount(self):
        chain = read("syn_futures_style_margin.json")["input"]
        chain["spec"]["premium_style"] = "upfront"
        for expiry, delivery in zip(chain["expiries"], "ABA"):
            expiry["delivery"] = delivery
        surface = unfold(chain).surface
        a, b, _ = surface.expiries
        point = surface.carry.interpolate(b.maturity, delivery="A")
        self.assertNotEqual(a.forward, b.forward)
        self.assertEqual((point.forward, point.discount_factor), (a.forward, b.discount_factor))
        view = surface.interpolate_expiry(b.maturity, delivery="A")
        self.assertEqual((view.delivery, view.carry), ("A", point))
        for query in (surface.interpolate_expiry, surface.carry.interpolate):
            for delivery in (None, "unknown"):
                with self.assertRaises(InvalidInputError):
                    query(b.maturity, delivery=delivery)
            with self.assertRaises(InvalidInputError):
                query(a.maturity / 2, delivery="A")

    def test_invalid_queries_fail_immediately(self):
        t = self.surface.carry.maturities[-1]
        for query in (self.surface.interpolate_expiry, self.surface.carry.interpolate):
            for value in (0, math.nan, math.inf, math.nextafter(t, math.inf)):
                with self.assertRaises(InvalidInputError):
                    query(value)
            for kwargs in ({"delivery": "A"}, {"dividends": "other"}):
                with self.assertRaises(InvalidInputError):
                    query(t, **kwargs)
            for kwargs in ({"delivery": 1}, {"dividends": None}):
                with self.assertRaises(TypeError):
                    query(t, **kwargs)
            with self.assertRaises(TypeError):
                query(True)
        view = self.surface.interpolate_expiry(t)
        with self.assertRaises(InvalidInputError):
            view.european_price("CALL", 100)
        with self.assertRaises(TypeError):
            view.european_price("call", True)
        for query in (view.iv, view.total_variance):
            with self.assertRaises(TypeError):
                query(False)
            for strike in (-1, 0, math.nan, math.inf):
                with self.assertRaises(InvalidInputError):
                    query(strike)


class ModelFreeVarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = unfold(read("syn_american_discrete_div.json")["input"]).surface
        first, second = cls.surface.expiries[:2]
        cls.views = (
            first,
            cls.surface.interpolate_expiry(first.maturity),
            cls.surface.interpolate_expiry((first.maturity + second.maturity) / 2),
            cls.surface.interpolate_expiry(first.maturity / 2),
        )

    def test_quoted_span_and_frozen_results(self):
        first, listed, blended, short = self.views
        low, high = first.quoted_strike_range
        for view in (first, listed):
            mf = view.model_free_variance()
            self.assertIsInstance(mf, unfold_py.ModelFreeVariance)
            self.assertEqual(mf.variance, first.model_free_variance().variance)
            b = mf.breakdown
            self.assertIsInstance(b, unfold_py.VarianceBreakdown)
            self.assertEqual(b.quoted, view.model_free_variance_in(low=low, high=high))
            self.assertEqual(b.left_tail, view.model_free_variance_in(high=low))
            self.assertEqual(b.right_tail, view.model_free_variance_in(low=high))
            self.assertEqual(mf.variance, b.left_tail + b.quoted + b.right_tail)
            self.assertEqual(mf.quoted_vol, math.sqrt(b.quoted))
            self.assertEqual(mf.tail_share, (b.left_tail + b.right_tail) / mf.variance)
            with self.assertRaises(AttributeError):
                mf.vol = 0
            with self.assertRaises(AttributeError):
                b.quoted = 0
        for view in (blended, short):
            mf = view.model_free_variance()
            self.assertIsNone(mf.breakdown)
            self.assertIsNone(mf.quoted_vol)
            self.assertIsNone(mf.tail_share)

    def test_strike_contributions(self):
        for view in self.views:
            mf = view.model_free_variance()
            self.assertGreater(mf.variance, 0)
            self.assertEqual(mf.vol, math.sqrt(mf.variance))
            part = view.model_free_variance_in
            self.assertAlmostEqual(part(), mf.variance, delta=1e-14)
            self.assertEqual(part(low=0), part())
            self.assertEqual(part(high=0), 0)
            self.assertEqual(part(view.forward, view.forward), 0)
            lo, hi = 0.9 * view.forward, 1.1 * view.forward
            total = part(high=lo) + part(low=lo, high=hi) + part(low=hi)
            self.assertAlmostEqual(total, mf.variance, delta=1e-14)

    def test_invalid_bounds(self):
        for view in self.views:
            part = view.model_free_variance_in
            for key in ("low", "high"):
                for value in (-1, math.nan, math.inf, -math.inf):
                    with self.assertRaises(InvalidInputError):
                        part(**{key: value})
                for value in (True, False, "1", []):
                    with self.assertRaises(TypeError):
                        part(**{key: value})
            with self.assertRaises(InvalidInputError):
                part(110, 90)
            # Distinct positive strikes round to the same positive forward ratio.
            lo, hi = 100 * math.ulp(0.0), 101 * math.ulp(0.0)
            self.assertEqual(lo / view.forward, hi / view.forward)
            self.assertGreater(lo / view.forward, 0)
            with self.assertRaises(InvalidInputError):
                part(lo, hi)


def expiry_queries(expiry):
    strike = expiry.forward * 1.05
    dist = expiry.distribution
    moments = dist.moments()
    mf = expiry.model_free_variance()
    b = mf.breakdown
    return (
        mf.variance,
        mf.vol,
        mf.quoted_vol,
        mf.tail_share,
        None if b is None else (b.quoted, b.left_tail, b.right_tail),
        expiry.model_free_variance_in(high=strike),
        expiry.price("put", strike),
        expiry.european_price("put", strike),
        expiry.early_exercise_premium("put", strike),
        expiry.pricer(min_tree_steps=300).price("put", strike),
        expiry.iv(strike),
        expiry.iv_smoothed(strike),
        dist.density(strike),
        dist.cdf(strike),
        dist.quantile(0.75),
        dist.condition(high=expiry.forward).mean(),
        dist.mean(),
        moments.mean,
        moments.variance,
        moments.skewness,
        moments.excess_kurtosis,
        dist.mode(),
    )


class SnapshotTests(unittest.TestCase):
    def test_round_trip(self):
        for name in (
            "syn_dirty_parity_and_poison",
            "syn_american_discrete_div",
            "ext_limit_up_fut",
            "syn_futures_style_margin",
            "syn_crypto_inverse_pure",
        ):
            with self.subTest(fixture=name):
                chain = read(f"{name}.json")["input"]
                original = unfold(chain).surface
                snapshot = original.to_snapshot()
                perturbed = deepcopy(chain)
                quotes = perturbed["expiries"][0]["quotes"]
                next(q for q in quotes if is_two_sided(q))["ask"] += chain["tick"]
                config = {"spline": {"anchor_weight": 1}}
                anchored = unfold(perturbed, config=config, anchor=original).surface.to_snapshot()
                unanchored = unfold(perturbed, config=config).surface.to_snapshot()
                self.assertNotEqual(anchored, unanchored)
                for data in (snapshot, json.loads(json.dumps(snapshot, allow_nan=False))):
                    restored = Surface.from_snapshot(data)
                    self.assertEqual(restored.to_snapshot(), snapshot)
                    self.assertEqual(restored.spec, original.spec)
                    self.assertEqual(restored.quote_selection, original.quote_selection)
                    self.assertEqual(restored.carry, original.carry)
                    self.assertEqual(
                        [expiry_queries(e) for e in restored.expiries],
                        [expiry_queries(e) for e in original.expiries],
                    )
                    self.assertEqual(audit_surface(restored, chain), audit_surface(original, chain))
                    self.assertEqual(score_quotes(restored, chain), score_quotes(original, chain))
                    refit = unfold(perturbed, config=config, anchor=restored)
                    self.assertEqual(refit.surface.to_snapshot(), anchored)

    def test_independent_restorations(self):
        snapshot = unfold(quickstart).surface.to_snapshot()
        first = Surface.from_snapshot(snapshot)
        second = Surface.from_snapshot(snapshot)
        self.assertIsNot(first, second)
        snapshot["expiries"][0]["controls"].clear()
        price = first.expiry(0).price("call", 100)
        del first
        self.assertGreater(price, 0)
        self.assertEqual(second.expiry(0).price("call", 100), price)

    def assert_invalid(self, data, indices=()):
        with self.assertRaises(InvalidInputError) as caught:
            Surface.from_snapshot(data)
        self.assertEqual(caught.exception.kind, "InvalidInput")
        self.assertEqual(caught.exception.expiry_indices, indices)

    def test_snapshot_requires_premium_style(self):
        snapshot = unfold(read("syn_futures_style_margin.json")["input"]).surface.to_snapshot()
        del snapshot["spec"]["premium_style"]
        self.assert_invalid(snapshot)

    def test_snapshot_records_and_numbers(self):
        snapshot = unfold(quickstart).surface.to_snapshot()
        row = snapshot["expiries"][0]
        source = row["carry_source"]
        for value in (None, "1", list(snapshot.values())):
            with self.assertRaises(TypeError):
                Surface.from_snapshot(value)
        for value in (1.5, 0, 2, -1, 2**64, math.nan, math.inf, None):
            with self.subTest(version=value):
                self.assert_invalid(dict(snapshot, version=value))
        for value in (True, -1, 2**64):
            self.assert_invalid(dict(snapshot, default_min_tree_steps=value))
        self.assert_invalid(dict(snapshot, extra=1))
        self.assert_invalid(dict(snapshot, spec=list(snapshot["spec"].values())))
        self.assert_invalid(dict(snapshot, expiries=[tuple(row.values())]))
        for change in (
            {"extra": 1},
            {"forward": None},
            {"forward": math.inf},
            {"forward": math.nan},
            {"carry_source": list(source.values())},
            {"controls": [True, *row["controls"][1:]]},
        ):
            with self.subTest(change=change):
                self.assert_invalid(dict(snapshot, expiries=[dict(row, **change)]))

        row.update(forward=100, label=None, quoted_strike_range=None)
        restored = Surface.from_snapshot(snapshot).expiry(0)
        self.assertEqual(restored.forward, 100)
        self.assertIsNone(restored.quoted_strike_range)

    def test_snapshot_booleans_are_not_numbers(self):
        futures = unfold(read("syn_futures_style_margin.json")["input"]).surface.to_snapshot()
        inverse = unfold(read("syn_crypto_inverse_pure.json")["input"]).surface.to_snapshot()
        row = futures["expiries"][0]
        source = row["carry_source"]
        row["quoted_strike_range"] = list(row["quoted_strike_range"])
        for snapshot, record, key, number in (
            (futures, futures, "version", 1),
            (futures, source, "parity_pairs", 0),
            (futures, source, "public_forward_weight", 1),
            (futures, row, "width", 1),
            (futures, row["quoted_strike_range"], 0, 1),
            (inverse, inverse["expiries"][0], "forward", 1),
        ):
            with self.subTest(field=key):
                original = record[key]
                record[key] = number
                Surface.from_snapshot(snapshot)
                record[key] = bool(number)
                self.assert_invalid(snapshot)
                record[key] = original

    def test_snapshot_rejects_scalar_subclasses_before_conversion(self):
        snapshot = unfold(quickstart).surface.to_snapshot()
        row = snapshot["expiries"][0]
        strikes = row["quoted_strike_range"] = [90, 110]

        class Sneaky(str):
            def __index__(self):
                strikes[0] = True
                return 1

        class SneakyInt(int):
            def __float__(self):
                return 100.0

        class FloatSubclass(float):
            pass

        self.assert_invalid(dict(snapshot, version=Sneaky("1")))
        self.assertEqual(strikes, [90, 110])
        for value in (SneakyInt(100), FloatSubclass(row["forward"])):
            self.assert_invalid(dict(snapshot, expiries=[dict(row, forward=value)]))

    def test_snapshot_requires_builtin_containers_and_keys(self):
        class SneakyDict(dict):
            def values(self):
                return dict(self, version=True).values()

        class SneakyList(list):
            def __iter__(self):
                return iter([90, 110])

        class TupleSubclass(tuple):
            pass

        class StringSubclass(str):
            pass

        snapshot = unfold(quickstart).surface.to_snapshot()
        row = snapshot["expiries"][0]
        with self.assertRaises(TypeError):
            Surface.from_snapshot(SneakyDict(snapshot))
        self.assert_invalid(dict(snapshot, spec=SneakyDict(snapshot["spec"])))
        self.assert_invalid(dict(snapshot, expiries=[SneakyDict(row)]))
        self.assert_invalid(dict(snapshot, expiries=TupleSubclass([row])))
        self.assert_invalid({StringSubclass(k): v for k, v in snapshot.items()})
        self.assert_invalid({**snapshot, "\ud800": 1})
        for change in (
            {"carry_source": SneakyDict(row["carry_source"])},
            {"quoted_strike_range": SneakyList([True, 110])},
            {"controls": TupleSubclass(row["controls"])},
        ):
            self.assert_invalid(dict(snapshot, expiries=[dict(row, **change)]))

        snapshot["expiries"] = (row,)
        self.assertEqual(Surface.from_snapshot(snapshot).spec, snapshot["spec"])

    def test_cyclic_snapshot(self):
        snapshot = unfold(quickstart).surface.to_snapshot()
        snapshot["spec"] = snapshot
        self.assert_invalid(snapshot)

    def test_parity_pairs_preserves_full_u64_range(self):
        snapshot = unfold(quickstart).surface.to_snapshot()
        source = snapshot["expiries"][0]["carry_source"]
        for count in (0, 2**64 - 1):
            source["parity_pairs"] = count
            restored = Surface.from_snapshot(json.loads(json.dumps(snapshot, allow_nan=False)))
            self.assertEqual(restored.expiry(0).carry_source.parity_pairs, count)
        for count in (-1, 2**64):
            source["parity_pairs"] = count
            self.assert_invalid(snapshot)

    def test_fieldless_source_rejects_extra_fields(self):
        chain = read("syn_futures_style_margin.json")["input"]
        snapshot = unfold(chain).surface.to_snapshot()
        row = snapshot["expiries"][0]
        row["carry_source"] = {"kind": "spot_reference"}
        Surface.from_snapshot(snapshot)
        row["carry_source"]["parity_pairs"] = 1
        self.assert_invalid(snapshot)

    def test_unsafe_curve_reports_affected_expiry(self):
        chain = read("syn_american_discrete_div.json")["input"]
        snapshot = unfold(chain).surface.to_snapshot()
        controls = snapshot["expiries"][1]["controls"]
        controls[:] = [1.0] * len(controls)
        self.assert_invalid(snapshot, (1,))

    def test_declared_dividends_acceptance_and_validation(self):
        self.assertIn("DeclaredDividend", unfold_py.__all__)
        self.assertIs(unfold_py.DeclaredDividend, DeclaredDividend)

        american = read("syn_american_discrete_div.json")["input"]
        base = unfold(american).surface
        for empty in (None, []):
            surface = unfold(dict(american, declared_dividends=empty)).surface
            self.assertEqual(surface.carry.forwards, base.carry.forwards)
            self.assertEqual(surface.carry.discount_factors, base.carry.discount_factors)
            self.assertEqual(surface.carry.dividends, base.carry.dividends)

        # Window 1 spans (0.0384, 0.1370) with midpoint ~0.0877; 0.11 is clearly off-midpoint.
        ex_time = 0.11
        fitted_divs = {}
        for name, declared in (
            ("date_only", [{"ex_time": ex_time}]),
            ("none_amount", [{"ex_time": ex_time, "amount": None}]),
            ("cash", [{"ex_time": ex_time, "amount": 0.40}]),
        ):
            with self.subTest(case=name):
                fit = unfold(dict(american, declared_dividends=declared))
                self.assertTrue(fit.audit.passed)
                dividends = fit.surface.carry.dividends
                self.assertEqual(len(dividends), 1)
                self.assertEqual(dividends[0].estimated_time, ex_time)
                fitted_divs[name] = dividends[0]

                snapshot = fit.surface.to_snapshot()
                self.assertEqual(snapshot["expiries"][1]["dividend_ex_time"], ex_time)
                restored = Surface.from_snapshot(snapshot)
                self.assertEqual(restored.to_snapshot(), snapshot)
                self.assertEqual(restored.carry.dividends, dividends)
                for kind in ("call", "put"):
                    self.assertEqual(
                        restored.expiry(1).price(kind, 100.0),
                        fit.surface.expiry(1).price(kind, 100.0),
                    )
                for bad_ex in (True, "0.11", math.nan):
                    bad_snap = deepcopy(snapshot)
                    bad_snap["expiries"][1]["dividend_ex_time"] = bad_ex
                    self.assert_invalid(bad_snap)

        self.assertEqual(fitted_divs["none_amount"], fitted_divs["date_only"])
        self.assertLess(
            fitted_divs["cash"].estimated_cash, fitted_divs["date_only"].estimated_cash
        )

        # Order invariance across multiple windows.
        pair = [{"ex_time": ex_time}, {"ex_time": 0.20}]
        forward_fit = unfold(dict(american, declared_dividends=pair)).surface
        reverse_fit = unfold(dict(american, declared_dividends=reversed(pair))).surface
        self.assertEqual(forward_fit.carry.forwards, reverse_fit.carry.forwards)
        self.assertEqual(forward_fit.carry.dividends, reverse_fit.carry.dividends)

        for bad in ("not-a-list", b"bytes", {"ex_time": ex_time}, 123):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                unfold(dict(american, declared_dividends=bad))
        for bad_row in (
            {"ex_time": True},
            {"ex_time": ex_time, "amount": True},
            {"ex_time": ex_time, "amount": False},
        ):
            with self.subTest(bad_row=bad_row), self.assertRaises(TypeError):
                unfold(dict(american, declared_dividends=[bad_row]))
        for bad_value in (
            [{"ex_time": ex_time, "extra": 1}],
            [{"ex_time": math.nan}],
            [{"ex_time": math.inf}],
            [{"ex_time": ex_time, "amount": 0.0}],
            [{"ex_time": ex_time, "amount": -0.5}],
            [{"ex_time": ex_time, "amount": math.nan}],
            [{"ex_time": ex_time, "amount": math.inf}],
        ):
            with self.subTest(bad_value=bad_value), self.assertRaises(InvalidInputError):
                unfold(dict(american, declared_dividends=bad_value))
        with self.assertRaises(InvalidInputError):
            unfold(dict(quickstart, declared_dividends=[{"ex_time": 0.1}]))

    def test_calibration_confidence_diagnostics(self):
        for name, obj in (
            ("CalibrationConfidence", CalibrationConfidence),
            ("ConfidenceLevel", ConfidenceLevel),
            ("ConfidenceReason", ConfidenceReason),
            ("CounterfactualSensitivity", CounterfactualSensitivity),
            ("SuspectStrike", SuspectStrike),
        ):
            self.assertIn(name, unfold_py.__all__)
            self.assertIs(getattr(unfold_py, name), obj)

        bimodal = read("ext_bimodal_event.json")["input"]
        clean = unfold(bimodal)
        conf = clean.diagnostics.confidence
        self.assertIsInstance(conf, CalibrationConfidence)
        self.assertEqual(conf.level, "informational")
        self.assertEqual(conf.reasons, ())
        self.assertEqual(conf.weak_forwards, ())
        self.assertEqual(conf.weak_discounts, ())
        self.assertEqual(conf.rate_disagreement, ())
        self.assertIsNone(conf.max_rate_gap_bp)
        self.assertEqual(conf.dividend_disagreement, ())
        self.assertIsNone(conf.max_dividend_gap_ticks)
        self.assertIsNone(conf.suspect_strike)
        self.assertIsNone(conf.sensitivity)
        with self.assertRaises(FrozenInstanceError):
            conf.level = "investigate"

        # Severely wrong external rate curve flags rate_disagreement and escalates.
        wrong_rate = unfold(
            dict(
                bimodal,
                rate_curve=[
                    {"maturity": 0.1, "zero_rate": 0.20},
                    {"maturity": 1.0, "zero_rate": 0.20},
                ],
            )
        ).diagnostics.confidence
        self.assertEqual(wrong_rate.level, "investigate")
        self.assertEqual(wrong_rate.reasons, ("rate_disagreement",))
        self.assertTrue(wrong_rate.rate_disagreement)
        self.assertGreaterEqual(wrong_rate.max_rate_gap_bp, 200.0)

        # Severely wrong declared cash dividend flags dividend_disagreement on window 1.
        american = read("syn_american_discrete_div.json")["input"]
        wrong_div = unfold(
            dict(american, declared_dividends=[{"ex_time": 0.0877, "amount": 3.0}])
        ).diagnostics.confidence
        self.assertEqual(wrong_div.level, "investigate")
        self.assertIn("dividend_disagreement", wrong_div.reasons)
        self.assertEqual(wrong_div.dividend_disagreement, (1,))
        self.assertGreater(wrong_div.max_dividend_gap_ticks, 50.0)

        # Poisoned near-ATM quote flags quote_conflict at the exact strike.
        poisoned = deepcopy(bimodal)
        first_expiry = min(poisoned["expiries"], key=lambda e: e["maturity"])
        atm_strike = min(
            (
                q["strike"]
                for q in first_expiry["quotes"]
                if q["kind"] == "call" and is_two_sided(q)
            ),
            key=lambda k: abs(k - clean.surface.expiry(0).forward),
        )
        for q in first_expiry["quotes"]:
            if q["kind"] == "call" and q["strike"] == atm_strike:
                q["bid"] += 2.5
                q["ask"] += 2.5
        poison_conf = unfold(poisoned).diagnostics.confidence
        self.assertEqual(poison_conf.level, "investigate")
        self.assertEqual(poison_conf.reasons, ("quote_conflict",))
        self.assertIsInstance(poison_conf.suspect_strike, SuspectStrike)
        self.assertEqual(poison_conf.suspect_strike.expiry_index, 0)
        self.assertEqual(poison_conf.suspect_strike.strike, atm_strike)
        self.assertGreaterEqual(poison_conf.suspect_strike.score, 2.0)
        self.assertTrue(math.isfinite(poison_conf.suspect_strike.score))
        self.assertIsNone(poison_conf.sensitivity)

        # American stale-tight near-ATM conflict triggers counterfactual refit -> unresolved.
        american_poisoned = deepcopy(american)
        second = sorted(american_poisoned["expiries"], key=lambda e: e["maturity"])[1]
        keep = {88.8, 91.8, 94.9, 98.1, 101.5}
        second["quotes"] = [q for q in second["quotes"] if q["strike"] in keep]
        for q in second["quotes"]:
            if q["strike"] == 94.9:
                shift = 1.0 if q["kind"] == "call" else -1.0
                q["bid"] = max(american_poisoned["tick"], q["bid"] + shift)
                q["ask"] = max(american_poisoned["tick"], q["ask"] + shift)
            else:
                q["bid"] = max(american_poisoned["tick"], q["bid"] - 0.30)
                q["ask"] += 0.30
        american_conf = unfold(american_poisoned).diagnostics.confidence
        self.assertEqual(american_conf.level, "unresolved")
        self.assertIn("quote_conflict", american_conf.reasons)
        self.assertIn("excessive_strike_influence", american_conf.reasons)
        self.assertIsInstance(american_conf.suspect_strike, SuspectStrike)
        self.assertEqual(american_conf.suspect_strike.expiry_index, 1)
        self.assertEqual(american_conf.suspect_strike.strike, 94.9)
        sensitivity = american_conf.sensitivity
        self.assertIsInstance(sensitivity, CounterfactualSensitivity)
        for value in (
            sensitivity.forward_ticks,
            sensitivity.spot_ticks,
            sensitivity.discount_bp,
            sensitivity.dividend_ticks,
        ):
            self.assertTrue(math.isfinite(value) and value >= 0.0)
        self.assertIsInstance(sensitivity.unstable_dividends, bool)
        self.assertTrue(
            sensitivity.unstable_dividends
            or sensitivity.discount_bp >= 10.0
            or max(sensitivity.forward_ticks, sensitivity.spot_ticks) >= 5.0
        )
        with self.assertRaises(FrozenInstanceError):
            sensitivity.forward_ticks = 0.0
