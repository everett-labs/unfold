"""The same strike grid, fields and edge cases as the Wasm binding."""

import gc
import math
import unittest
from copy import deepcopy

from unfold_py import InvalidInputError, call, unfold

from examples.quickstart import chain


class SampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = unfold(chain).surface.expiry(0)

    def test_default_columns_own_their_data(self):
        points = [102.5, 1, 400, 102.5]
        table = self.e.sample(points)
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
        self.assertEqual(self.e.sample([1])["iv"], [None])

    def test_selected_columns_match_scalar_queries(self):
        points = [102.5, 1, 400, 102.5]
        e = self.e
        d = e.distribution
        fields = ["prob_above", "total_variance", "cdf", "iv", "density", "put", "call"]
        table = e.sample(iter(points), fields=fields)
        self.assertEqual(list(table), ["strike", *fields])
        self.assertEqual(table["total_variance"], [e.total_variance(k) for k in points])
        self.assertEqual(table["cdf"], [d.cdf(k) for k in points])
        self.assertEqual(table["prob_above"], [d.prob_above(k) for k in points])
        self.assertEqual(table["cdf"][2], 1)
        self.assertGreater(table["prob_above"][2], 0)
        for name, values in e.sample(points).items():
            self.assertEqual(table[name], values)

    def test_empty_grid_and_empty_selection(self):
        self.assertEqual(self.e.sample([], fields=["cdf"]), {"strike": [], "cdf": []})
        self.assertEqual(self.e.sample([95, 100], fields=[]), {"strike": [95, 100]})
        self.assertEqual(self.e.sample([], fields=[]), {"strike": []})
        self.assertEqual(list(self.e.sample([])), ["strike", "call", "put", "iv", "density"])

    def test_grid_uses_iv_domain_for_every_selection(self):
        for fields in (None, [], ["call"], ["density"], ["total_variance"]):
            for k in (0, -0.0, -1, math.nan, math.inf, math.ulp(0.0)):
                with self.subTest(k=k, fields=fields):
                    with self.assertRaises(InvalidInputError) as reason:
                        self.e.iv(k)
                    with self.assertRaises(InvalidInputError) as batch:
                        self.e.sample([100, k, False], fields=fields)
                    self.assertTrue(batch.exception.message.startswith("strikes[1] (strike "))
                    self.assertEqual(
                        batch.exception.causes, ("invalid input: " + reason.exception.message,)
                    )
        with self.assertRaisesRegex(TypeError, r"strikes\[1\]"):
            self.e.sample([100, "5", -2])

    def test_invalid_selection_precedes_reading_the_grid(self):
        def unreadable():
            raise AssertionError("strike generator unexpectedly consumed")
            yield

        for fields, i in [(["iv", "calls"], 1), (["put", "put"], 1), (["strike"], 0)]:
            with self.assertRaisesRegex(InvalidInputError, rf"fields\[{i}\]"):
                self.e.sample(unreadable(), fields=fields)
        for bad in ["iv", b"call", {}, [False]]:
            with self.assertRaisesRegex(TypeError, "fields"):
                self.e.sample([], fields=bad)
        for bad in ["", 100, {}, b""]:
            with self.assertRaisesRegex(TypeError, "strikes"):
                self.e.sample(bad)

    def test_first_error_when_a_generator_raises(self):
        def interrupted(*rows):
            yield from rows
            raise RuntimeError("source interrupted")

        e = self.e
        with self.assertRaisesRegex(InvalidInputError, r"strikes\[1\]"):
            e.sample(interrupted(100, 0))
        with self.assertRaisesRegex(RuntimeError, "source interrupted"):
            e.sample(interrupted(100))
        for view in (e, e.pricer().normalized()):
            with self.assertRaisesRegex(InvalidInputError, r"contracts\[1\]"):
                view.prices(interrupted(("call", 1), ("put", -1)))
            with self.assertRaisesRegex(RuntimeError, "source interrupted"):
                view.prices(interrupted(("call", 1)))

    def test_explorer_price_edit(self):
        data = deepcopy(chain)
        data["expiries"][0]["quotes"][4] = call(100, 4.30, 4.40)
        edited = unfold(data).surface.expiry(0)
        k = 102.5
        price = edited.price("call", k)
        iv = edited.iv(k)
        self.assertGreater(price, self.e.price("call", k))
        self.assertGreater(iv, self.e.iv(k))
        self.assertAlmostEqual(price, 2.9295, delta=1e-4)
        self.assertAlmostEqual(iv, 0.2017, delta=1e-4)
        grid = [75 + i / 8 for i in range(401)]
        for expiry in (self.e, edited):
            table = expiry.sample(grid)
            smile = expiry.sample(grid, fields=("iv", "density"))
            self.assertEqual(list(smile), ["strike", "iv", "density"])
            for name, values in smile.items():
                self.assertEqual(values, table[name])
        del edited, expiry
        gc.collect()
        self.assertEqual(table["strike"], grid)
        self.assertEqual(smile["iv"][220], table["iv"][220])
