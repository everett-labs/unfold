"""Fit the repository's full option chains without a format adapter."""

import json
import math
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

from unfold_py import (
    CarryCurve,
    CarrySource,
    ImpliedDividend,
    InvalidInputError,
    audit_surface,
    evaluate_quote_fit,
    unfold,
)

from _helpers import assert_parity_bounds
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
        self.assertEqual(evaluate_quote_fit(dirty.surface, dirty_chain), metric)
        relaxed = evaluate_quote_fit(dirty.surface, dirty_chain, tol_ticks=metric.max_outside_ticks)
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
        mid_df = sum(curve.discount_factors[:2]) / 2
        self.assertAlmostEqual(event.present_value, event.estimated_cash * mid_df, delta=1e-12)
        # Continuous carry can also contribute to the prepaid-forward drop.
        drop = curve.prepaid_forwards[0] - curve.prepaid_forwards[1]
        self.assertLessEqual(event.present_value, drop + original["tick"])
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
