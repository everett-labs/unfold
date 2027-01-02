"""Fit the repository's full option chains without a format adapter."""

import json
import math
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from typing import get_args

import unfold_py as uf
from unfold_py import InvalidInputError, Surface, audit_surface, score_quotes, unfold

from examples.quickstart import chain as quickstart

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"


def read(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FixtureTests(unittest.TestCase):
    def test_unsorted_chain_keeps_input_and_aligns_carry_columns(self):
        chain = read("syn_american_discrete_div.json")["input"]
        chain["expiries"].reverse()
        before = deepcopy(chain)
        fit = unfold(chain)
        self.assertEqual(chain, before)
        curve = fit.surface.carry
        expiries = fit.surface.expiries
        maturities = sorted(e["maturity"] for e in chain["expiries"])
        self.assertEqual(curve.maturities, tuple(maturities))
        for column, field in (
            ("labels", "label"), ("forwards", "forward"), ("sources", "carry_source"),
            ("discount_factors", "discount_factor"), ("prepaid_forwards", "prepaid_forward"),
            ("zero_rates", "zero_rate"), ("implied_yields", "implied_yield"),
        ):
            self.assertEqual(getattr(curve, column), tuple(getattr(e, field) for e in expiries))
        bare = audit_surface(fit.surface, tol=0, american_tol=1)
        self.assertEqual(bare.american_calendar.tolerance, 1)
        self.assertEqual(bare.american_calendar.comparisons, 0)
        self.assertIsNone(bare.american_calendar.passed)
        chain["expiries"][1]["quotes"][2].update(bid=1, ask=0.5)
        self.assertRaisesRegex(InvalidInputError, r"expiries\[1\]\.quotes\[2\]", unfold, chain)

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
        t = b["maturity"]
        point = fit.surface.carry.interpolate(t, delivery="A")
        view = fit.surface.interpolate_expiry(t, delivery="A")
        self.assertEqual((view.delivery, view.carry), ("A", point))
        for query in (fit.surface.interpolate_expiry, fit.surface.carry.interpolate):
            for delivery in (None, "unknown"):
                self.assertRaises(InvalidInputError, query, t, delivery=delivery)
        for value, error in [(" ", InvalidInputError), (42, TypeError)]:
            a["delivery"] = value
            self.assertRaisesRegex(error, "delivery", unfold, chain)

    def test_calibration_confidence_records(self):
        for name in ("CalibrationConfidence", "ConfidenceLevel", "ConfidenceReason",
                     "CounterfactualSensitivity", "SuspectStrike"):
            self.assertIn(name, uf.__all__)
        clean = unfold(read("ext_bimodal_event.json")["input"]).diagnostics.confidence
        self.assertIsInstance(clean, uf.CalibrationConfidence)
        self.assertEqual(asdict(clean), {
            "level": "informational", "reasons": (), "weak_forwards": (), "weak_discounts": (),
            "rate_disagreement": (), "max_rate_gap_bp": None, "dividend_disagreement": (),
            "max_dividend_gap_ticks": None, "suspect_strike": None, "sensitivity": None,
        })
        with self.assertRaises(FrozenInstanceError):
            clean.level = "investigate"

        # A tight conflicting pair gives us both optional nested records.
        chain = read("syn_american_discrete_div.json")["input"]
        second = chain["expiries"][1]
        keep = {88.8, 91.8, 94.9, 98.1, 101.5}
        second["quotes"] = [q for q in second["quotes"] if q["strike"] in keep]
        for q in second["quotes"]:
            if q["strike"] == 94.9:
                shift = 1.0 if q["kind"] == "call" else -1.0
                q["bid"] = max(chain["tick"], q["bid"] + shift)
                q["ask"] = max(chain["tick"], q["ask"] + shift)
            else:
                q["bid"] = max(chain["tick"], q["bid"] - 0.30)
                q["ask"] += 0.30
        flagged = unfold(chain).diagnostics.confidence
        self.assertEqual(flagged.level, "unresolved")
        levels = get_args(uf.ConfidenceLevel)
        self.assertCountEqual(levels, ("informational", "investigate", "unresolved"))
        self.assertIsInstance(flagged.reasons, tuple)
        self.assertIn("quote_conflict", flagged.reasons)
        self.assertIn("excessive_strike_influence", flagged.reasons)
        self.assertLessEqual(set(flagged.reasons), set(get_args(uf.ConfidenceReason)))
        suspect = flagged.suspect_strike
        self.assertIsInstance(suspect, uf.SuspectStrike)
        self.assertEqual((suspect.expiry_index, suspect.strike), (1, 94.9))
        self.assertIs(type(suspect.expiry_index), int)
        self.assertIsInstance(suspect.score, float)
        self.assertTrue(math.isfinite(suspect.score))
        sensitivity = flagged.sensitivity
        self.assertIsInstance(sensitivity, uf.CounterfactualSensitivity)
        for value in (sensitivity.forward_ticks, sensitivity.spot_ticks,
                      sensitivity.discount_bp, sensitivity.dividend_ticks):
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
        self.assertIsInstance(sensitivity.unstable_dividends, bool)
        with self.assertRaises(FrozenInstanceError):
            sensitivity.forward_ticks = 0.0


class CarryTests(unittest.TestCase):
    def test_empty_schedule_and_immutable_snapshot(self):
        curve = unfold(quickstart).surface.carry
        self.assertIsInstance(curve, uf.CarryCurve)
        self.assertEqual(curve.labels, (None,))
        self.assertEqual(curve.dividends, ())
        self.assertEqual(curve.sources, (uf.CarrySource("joint_fit", 5, None),))
        with self.assertRaises(FrozenInstanceError):
            curve.spot = 1
        with self.assertRaises(TypeError):
            curve.forwards[0] = 1
        with self.assertRaises(FrozenInstanceError):
            curve.sources[0].parity_pairs = 1

    def test_zero_weight_and_unavailable_columns(self):
        futures = unfold(read("ext_limit_up_fut.json")["input"]).surface.carry
        self.assertEqual(futures.sources[0], uf.CarrySource("joint_fit", 9, 0.0))
        self.assertIsNone(futures.spot)
        self.assertIsNotNone(futures.discount_factors)
        self.assertIsNone(futures.implied_yields)
        self.assertIsNone(futures.dividends)
        chain = read("syn_crypto_inverse_pure.json")["input"]
        inverse = unfold(chain).surface
        margin = unfold(read("syn_futures_style_margin.json")["input"]).surface
        for surface in (inverse, margin):
            self.assertEqual(surface.quote_selection, "otm_only")
            curve = surface.carry
            for values in (curve.zero_rates, curve.discount_factors, curve.prepaid_forwards,
                           curve.implied_yields, curve.dividends):
                self.assertIsNone(values)
        weight = margin.carry.sources[0].public_forward_weight
        self.assertTrue(math.isfinite(weight) and weight > 0)
        curve = inverse.carry
        self.assertEqual(curve.spot, chain["spot_ref"])
        self.assertEqual(curve.sources, (uf.CarrySource("inverse_parity", None, None),) * 3)
        self.assertIsNone(unfold(dict(chain, spot_ref=None)).surface.carry.spot)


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
        self.assertRaises(RuntimeError, snapshot.interpolate, listed.maturity)
        point = curve.interpolate(listed.maturity)
        view = self.surface.interpolate_expiry(listed.maturity)
        self.assertEqual(point, view.carry)
        self.assertEqual(uf.CarryPoint(**json.loads(json.dumps(asdict(point)))), point)
        for name, value in asdict(point).items():
            self.assertEqual(value, getattr(listed, name))
            self.assertEqual(getattr(view, name), value)
        with self.assertRaises(FrozenInstanceError):
            point.forward = 1
        self.assertEqual(view.european_price("put", 100), listed.european_price("put", 100))
        self.assertEqual(view.atm_iv, listed.atm_iv)
        self.assertEqual(view.atm_total_variance, listed.atm_total_variance)

    def test_interpolated_distribution_and_dividend_policy(self):
        (event,) = self.surface.carry.dividends
        t = event.estimated_time
        policy = "discrete_at_estimated_time"
        view = self.surface.interpolate_expiry(t, dividends=policy)
        self.assertEqual(view.carry, self.surface.carry.interpolate(t, dividends=policy))
        self.assertNotEqual(view.forward, self.surface.interpolate_expiry(t).forward)
        d = view.distribution
        self.assertIsNone(d.quoted_mass)
        self.assertIsInstance(d.mode(), float)
        self.assertIsInstance(d.log_returns().moments(), uf.Moments)
        with self.assertRaises(AttributeError):
            d.quoted_mass = 1

    def test_invalid_queries_fail_immediately(self):
        t = self.surface.carry.maturities[-1]
        for query in (self.surface.interpolate_expiry, self.surface.carry.interpolate):
            for value in (0, math.nan, math.inf, math.nextafter(t, math.inf)):
                self.assertRaises(InvalidInputError, query, value)
            for kwargs in ({"delivery": "A"}, {"dividends": "other"}):
                self.assertRaises(InvalidInputError, query, t, **kwargs)
            for kwargs in ({"delivery": 1}, {"dividends": None}):
                self.assertRaises(TypeError, query, t, **kwargs)
            self.assertRaises(TypeError, query, True)
        view = self.surface.interpolate_expiry(t)
        self.assertRaises(InvalidInputError, view.european_price, "CALL", 100)
        self.assertRaises(TypeError, view.european_price, "call", True)
        for query in (view.iv, view.total_variance):
            self.assertRaises(TypeError, query, False)
            for strike in (-1, 0, math.nan, math.inf):
                self.assertRaises(InvalidInputError, query, strike)

    def test_variance_records_and_bounds(self):
        first, second = self.surface.expiries[:2]
        blended = self.surface.interpolate_expiry((first.maturity + second.maturity) / 2)
        mf = first.model_free_variance()
        self.assertIsInstance(mf, uf.ModelFreeVariance)
        b = mf.breakdown
        self.assertIsInstance(b, uf.VarianceBreakdown)
        for value in (mf.variance, mf.vol, mf.quoted_vol, mf.tail_share,
                      b.quoted, b.left_tail, b.right_tail):
            self.assertIsInstance(value, float)
        low, high = first.quoted_strike_range
        self.assertEqual(b.quoted, first.model_free_variance_in(low=low, high=high))
        with self.assertRaises(AttributeError):
            mf.vol = 0
        with self.assertRaises(AttributeError):
            b.quoted = 0
        other = blended.model_free_variance()
        self.assertEqual((other.breakdown, other.quoted_vol, other.tail_share), (None, None, None))
        for view in (first, blended):
            part = view.model_free_variance_in
            self.assertGreater(part(high=view.forward), 0)
            self.assertRaises(InvalidInputError, part, 110, 90)
            for key in ("low", "high"):
                for value in (-1, math.nan, math.inf, -math.inf):
                    self.assertRaises(InvalidInputError, part, **{key: value})
                for value in (True, False, "1", []):
                    self.assertRaises(TypeError, part, **{key: value})


class SnapshotTests(unittest.TestCase):
    def test_declared_dividend_round_trip(self):
        self.assertIn("DeclaredDividend", uf.__all__)
        chain = read("syn_american_discrete_div.json")["input"]
        hint = uf.DeclaredDividend(ex_time=0.11, amount=0.4)
        fit = unfold(dict(chain, declared_dividends=iter([hint])))
        confidence = fit.diagnostics.confidence
        self.assertIn("dividend_disagreement", confidence.reasons)
        self.assertEqual(confidence.dividend_disagreement, (1,))
        self.assertIsInstance(confidence.max_dividend_gap_ticks, float)
        curve = fit.surface.carry
        (event,) = curve.dividends
        self.assertIsInstance(event, uf.ImpliedDividend)
        self.assertEqual(event.estimated_time, hint["ex_time"])
        self.assertEqual((event.earliest, event.latest), curve.maturities[:2])
        with self.assertRaises(FrozenInstanceError):
            event.estimated_cash = 0
        # The public records can be converted to the same JSON columns as JS.
        data = json.loads(json.dumps(asdict(curve), allow_nan=False))
        self.assertEqual(data["dividends"], [asdict(event)])

        snapshot = fit.surface.to_snapshot()
        self.assertEqual(snapshot["expiries"][1]["dividend_ex_time"], hint["ex_time"])
        price = fit.surface.expiry(1).price("put", 100)
        for data in (snapshot, json.loads(json.dumps(snapshot, allow_nan=False))):
            restored = Surface.from_snapshot(data)
            self.assertEqual(restored.to_snapshot(), snapshot)
            self.assertEqual(restored.carry, curve)
            self.assertEqual(restored.spec, fit.surface.spec)
            self.assertEqual(restored.expiry(1).price("put", 100), price)
            self.assertEqual(audit_surface(restored, chain), fit.audit)
            self.assertEqual(score_quotes(restored, chain), fit.diagnostics.quote_fit)
        for bad in (True, "0.11", math.nan):
            snapshot["expiries"][1]["dividend_ex_time"] = bad
            self.assert_invalid(snapshot)

    def test_declared_dividend_inputs(self):
        chain = read("syn_american_discrete_div.json")["input"]

        def carry(rows):
            return unfold(dict(chain, declared_dividends=rows)).surface.carry

        date = {"ex_time": 0.11}
        self.assertEqual(carry(None), carry([]))
        self.assertEqual(carry([date]), carry([dict(date, amount=None)]))
        for rows in ("bad", b"bytes", date, 123, [{"ex_time": True}],
                     [dict(date, amount=True)], [dict(date, amount=False)]):
            self.assertRaises(TypeError, carry, rows)
        for row in (dict(date, extra=1), {"ex_time": math.nan}, {"ex_time": math.inf}):
            self.assertRaises(InvalidInputError, carry, [row])
        for amount in (0, -0.5, math.nan, math.inf):
            self.assertRaises(InvalidInputError, carry, [dict(date, amount=amount)])
        self.assertRaises(InvalidInputError, unfold, dict(quickstart, declared_dividends=[date]))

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
            self.assertRaises(TypeError, Surface.from_snapshot, value)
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
        self.assertRaises(TypeError, Surface.from_snapshot, SneakyDict(snapshot))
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
