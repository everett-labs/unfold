"""The same strike grid, fields and edge cases as the Wasm binding."""

import gc
import math
import unittest
from copy import deepcopy

from unfold_py import InvalidInputError, call, unfold

from _helpers import black76
from examples.quickstart import chain
from test_fixtures import read


def unreadable():
    raise AssertionError("strike generator unexpectedly consumed")
    yield


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = unfold(chain).surface.expiry(0)
        cls.inverse = unfold(read("syn_crypto_inverse_pure.json")["input"]).surface.expiry(0)

    def test_default_columns_own_their_data(self):
        points = [102.5, 1, 400, 102.5]
        table = self.e.evaluate(points)
        self.assertEqual(list(table), ["strike", "call", "put", "iv", "density"])
        self.assertIsNone(table["iv"][1])
        self.assertIsNot(table["strike"], points)
        self.assertEqual(table["strike"], points)
        self.assertEqual(table["call"], self.e.prices(("call", k) for k in points))
        self.assertEqual(table["put"], self.e.prices(("put", k) for k in points))
        self.assertEqual(table["iv"], [self.e.iv(k) for k in points])
        self.assertEqual(table["density"], [self.e.distribution.density(k) for k in points])
        table["iv"].clear()
        points.clear()
        self.assertEqual(len(table["strike"]), 4)
        self.assertEqual(self.e.evaluate([1])["iv"], [None])

    def test_selected_columns_match_scalar_queries(self):
        points = [102.5, 1, 400, 102.5]
        e = self.e
        d = e.distribution
        fields = ["prob_above", "total_variance", "cdf", "iv", "density", "put", "call"]
        table = e.evaluate(iter(points), fields=fields)
        self.assertEqual(list(table), ["strike", *fields])
        self.assertEqual(table["total_variance"], [e.total_variance(k) for k in points])
        self.assertEqual(table["cdf"], [d.cdf(k) for k in points])
        self.assertEqual(table["prob_above"], [d.prob_above(k) for k in points])
        self.assertEqual(table["cdf"][2], 1)
        self.assertGreater(table["prob_above"][2], 0)
        for name, values in e.evaluate(points).items():
            self.assertEqual(table[name], values)

    def test_greek_columns_match_scalars_and_only_black_needs_iv(self):
        for e, basis in (
            (self.e, "forward"),
            (self.e, "discounted_forward"),
            (self.e, "spot"),
            (self.inverse, "forward"),
        ):
            k, far = e.forward * 1.012, e.forward * 1e100
            self.assertIsNone(e.iv(far))
            c = e.black_greeks("call", k, basis=basis)
            p = e.black_greeks("put", k, basis=basis)
            sc = e.surface_greeks("call", k, basis=basis)
            sp = e.surface_greeks("put", k, basis=basis)
            dc, dp = e.dual_greeks("call", k), e.dual_greeks("put", k)
            expected = {
                "black_call_delta": c.delta,
                "black_put_delta": p.delta,
                "black_gamma": c.gamma,
                "black_vega": c.vega,
                "black_call_theta": c.theta,
                "black_put_theta": p.theta,
                "black_vanna": c.vanna,
                "black_volga": c.volga,
                "black_call_premium_adjusted_delta": c.premium_adjusted_delta,
                "black_put_premium_adjusted_delta": p.premium_adjusted_delta,
                "sticky_moneyness_call_delta": sc.sticky_moneyness_delta,
                "sticky_moneyness_put_delta": sp.sticky_moneyness_delta,
                "sticky_moneyness_gamma": sc.sticky_moneyness_gamma,
                "dual_call_delta": dc.delta,
                "dual_put_delta": dp.delta,
                "dual_gamma": dc.gamma,
            }
            table = e.evaluate([k, far], fields=list(expected), basis=basis)
            if basis == "forward":
                self.assertEqual(table, e.evaluate([k, far], fields=list(expected)))
            for name, value in expected.items():
                with self.subTest(basis=basis, field=name, forward=e.forward):
                    actual, wing = table[name]
                    self.assertEqual(actual, value)
                    if name.startswith("black_"):
                        self.assertIsNone(wing)
                    else:
                        self.assertIsInstance(wing, float)
                        self.assertTrue(math.isfinite(wing), wing)

    def test_empty_grid_and_empty_selection(self):
        self.assertEqual(self.e.evaluate([], fields=["cdf"]), {"strike": [], "cdf": []})
        self.assertEqual(self.e.evaluate([95, 100], fields=[]), {"strike": [95, 100]})
        self.assertEqual(self.e.evaluate([], fields=[]), {"strike": []})
        self.assertEqual(list(self.e.evaluate([])), ["strike", "call", "put", "iv", "density"])

    def test_grid_uses_iv_domain_for_every_selection(self):
        for fields in (None, [], ["call"], ["density"], ["total_variance"]):
            for k in (0, -0.0, -1, math.nan, math.inf, math.ulp(0.0)):
                with self.subTest(k=k, fields=fields):
                    with self.assertRaises(InvalidInputError) as reason:
                        self.e.iv(k)
                    self.assertEqual(reason.exception.kind, "InvalidInput")
                    with self.assertRaises(InvalidInputError) as batch:
                        self.e.evaluate([100, k, False], fields=fields)
                    self.assertEqual(batch.exception.kind, "InvalidInput")
                    self.assertIn("strikes[1]", batch.exception.message)
                    self.assertEqual(len(batch.exception.causes), 1)
                    self.assertTrue(batch.exception.causes[0])
        with self.assertRaisesRegex(TypeError, r"strikes\[1\]"):
            self.e.evaluate([100, "5", -2])

    def test_invalid_selection_precedes_reading_the_grid(self):
        for fields, i in [(["iv", "calls"], 1), (["put", "put"], 1), (["strike"], 0)]:
            with self.assertRaisesRegex(InvalidInputError, rf"fields\[{i}\]"):
                self.e.evaluate(unreadable(), fields=fields)
        for bad in ["iv", b"call", {}, [False]]:
            with self.assertRaisesRegex(TypeError, "fields"):
                self.e.evaluate([], fields=bad)
        for bad in ["", 100, {}, b""]:
            with self.assertRaisesRegex(TypeError, "strikes"):
                self.e.evaluate(bad)

    def test_basis_validation_precedes_reading_the_grid(self):
        self.assertRaises(TypeError, self.e.evaluate, [], "spot")
        for fields in (None, [], ["dual_call_delta"]):
            for strikes in ([], unreadable()):
                with self.assertRaises(InvalidInputError):
                    self.e.evaluate(strikes, fields=fields, basis="unknown")

        futures = unfold(read("syn_futures_style_margin.json")["input"]).surface.expiry(0)
        for e, basis in (
            (futures, "spot"),
            (self.inverse, "spot"),
            (self.inverse, "discounted_forward"),
        ):
            for name in ("black_call_delta", "sticky_moneyness_gamma"):
                for strikes in ([], unreadable()):
                    with self.assertRaises(InvalidInputError):
                        e.evaluate(strikes, fields=["iv", name], basis=basis)
            for fields in (None, [], ["dual_call_delta"], ["dual_gamma", "cdf"]):
                self.assertEqual(
                    e.evaluate([e.forward], fields=fields, basis=basis),
                    e.evaluate([e.forward], fields=fields),
                )

    def test_first_error_when_a_generator_raises(self):
        def interrupted(*rows):
            yield from rows
            raise RuntimeError("source interrupted")

        e = self.e
        with self.assertRaisesRegex(InvalidInputError, r"strikes\[1\]"):
            e.evaluate(interrupted(100, 0))
        with self.assertRaisesRegex(RuntimeError, "source interrupted"):
            e.evaluate(interrupted(100))
        for view in (e, e.pricer().normalized()):
            with self.assertRaisesRegex(InvalidInputError, r"contracts\[1\]"):
                view.prices(interrupted(("call", 1), ("put", -1)))
            with self.assertRaisesRegex(RuntimeError, "source interrupted"):
                view.prices(interrupted(("call", 1)))

    def assert_price_edit(self, edited_fit):
        self.assertTrue(edited_fit.audit.passed)
        edited = edited_fit.surface.expiry(0)
        k = 102.5
        price = edited.price("call", k)
        iv = edited.iv(k)
        self.assertGreater(price, self.e.price("call", k))
        self.assertGreater(iv, self.e.iv(k))
        parity = edited.discount_factor * (edited.forward - k)
        self.assertAlmostEqual(price - edited.price("put", k), parity, delta=1e-12)
        expected_call, _ = black76(edited, k, iv)
        self.assertAlmostEqual(price, expected_call, delta=1e-10)

    def test_explorer_price_edit(self):
        data = deepcopy(chain)
        quotes = data["expiries"][0]["quotes"]
        quotes[4] = call(100, 4.30, 4.40)
        edited_fit = unfold(data)
        self.assert_price_edit(edited_fit)

        # The unchanged 100 put ask conflicts with the raised call bid and
        # parity at the other strikes. Remove just that ask to make a hit feasible.
        del quotes[5]["ask"]
        consistent = unfold(data)
        self.assert_price_edit(consistent)
        fitted = consistent.surface.expiry(0).price("call", 100)
        self.assertGreaterEqual(fitted, quotes[4]["bid"])
        self.assertLessEqual(fitted, quotes[4]["ask"])

        grid = [75 + i / 8 for i in range(401)]
        for expiry in (self.e, edited_fit.surface.expiry(0)):
            table = expiry.evaluate(grid)
            smile = expiry.evaluate(grid, fields=("iv", "density"))
            self.assertEqual(list(smile), ["strike", "iv", "density"])
            for name, values in smile.items():
                self.assertEqual(values, table[name])
        del edited_fit, expiry
        gc.collect()
        self.assertEqual(table["strike"], grid)
        self.assertEqual(smile["iv"][220], table["iv"][220])
