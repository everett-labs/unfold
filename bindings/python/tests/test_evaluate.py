"""Column ownership, buffer shapes and validation order at the Python boundary."""

import gc
import math
import unittest
from array import array

from unfold_py import InvalidInputError, unfold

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
        for column in table.values():
            self.assertIsInstance(column, list)
            self.assertEqual(len(column), len(points))
        table["iv"].clear()
        points.clear()
        self.assertEqual(len(table["strike"]), 4)
        self.assertEqual(self.e.evaluate([1])["iv"], [None])

    def test_selected_columns_outlive_the_expiry(self):
        e = unfold(chain).surface.expiry(0)
        fields = ("cdf", "black_call_delta", "dual_gamma", "total_variance")
        table = e.evaluate(iter([100, 1e100]), fields=fields, basis="spot")
        expected = e.black_greeks("call", 100, basis="spot").delta
        del e
        gc.collect()
        self.assertIsInstance(table, dict)
        self.assertEqual(list(table), ["strike", *fields])
        self.assertEqual(table["strike"], [100, 1e100])
        self.assertEqual(table["black_call_delta"], [expected, None])
        self.assertIsNone(table["total_variance"][1])
        self.assertEqual(table["cdf"][1], 1)
        self.assertIsInstance(table["dual_gamma"][1], float)

    def test_buffer_shape(self):
        strikes = array("d", [95, 100])
        for vector in (strikes, memoryview(strikes)):
            self.assertEqual(self.e.evaluate(vector), self.e.evaluate(list(strikes)))
        matrix = memoryview(bytearray(32)).cast("d", shape=[4, 1])
        for values in (matrix, matrix[::2]):
            self.assertRaises(TypeError, self.e.evaluate, values)
            self.assertRaises(TypeError, self.e.distribution.cdfs, values)

    def test_empty_grid_and_empty_selection(self):
        self.assertEqual(self.e.evaluate([], fields=["cdf"]), {"strike": [], "cdf": []})
        self.assertEqual(self.e.evaluate([95, 100], fields=[]), {"strike": [95, 100]})
        self.assertEqual(self.e.evaluate([], fields=[]), {"strike": []})
        self.assertEqual(list(self.e.evaluate([])), ["strike", "call", "put", "iv", "density"])

    def test_invalid_strike_precedes_later_type_error(self):
        for strike in (0, -0.0, -1, math.nan, math.inf, math.ulp(0.0)):
            with self.assertRaisesRegex(InvalidInputError, r"strikes\[1\]") as caught:
                self.e.evaluate([100, strike, False], fields=[])
            self.assertEqual(caught.exception.kind, "InvalidInput")
            self.assertEqual(len(caught.exception.causes), 1)
            self.assertTrue(caught.exception.causes[0])
        self.assertRaisesRegex(TypeError, r"strikes\[1\]", self.e.evaluate, [100, "5", -2])

    def test_invalid_selection_precedes_reading_the_grid(self):
        for fields, i in [(["iv", "calls"], 1), (["put", "put"], 1), (["strike"], 0)]:
            with self.assertRaisesRegex(InvalidInputError, rf"fields\[{i}\]"):
                self.e.evaluate(unreadable(), fields=fields)
        for bad in ["iv", b"call", {}, [False]]:
            self.assertRaisesRegex(TypeError, "fields", self.e.evaluate, [], fields=bad)
        for bad in ["", 100, {}, b""]:
            self.assertRaisesRegex(TypeError, "strikes", self.e.evaluate, bad)

    def test_basis_validation_precedes_reading_the_grid(self):
        self.assertRaises(TypeError, self.e.evaluate, [], "spot")
        for fields in (None, [], ["dual_call_delta"]):
            for strikes in ([], unreadable()):
                with self.assertRaises(InvalidInputError):
                    self.e.evaluate(strikes, fields=fields, basis="unknown")

        for name in ("black_call_delta", "sticky_moneyness_gamma"):
            for strikes in ([], unreadable()):
                with self.assertRaises(InvalidInputError):
                    self.inverse.evaluate(strikes, fields=["iv", name], basis="spot")
        e = self.inverse
        fields = ["dual_gamma", "cdf"]
        self.assertEqual(
            e.evaluate([100], fields=fields, basis="spot"), e.evaluate([100], fields=fields)
        )

    def test_first_error_when_a_generator_raises(self):
        def interrupted(*rows):
            yield from rows
            raise RuntimeError("source interrupted")

        e = self.e
        self.assertRaisesRegex(InvalidInputError, r"strikes\[1\]", e.evaluate, interrupted(100, 0))
        self.assertRaisesRegex(RuntimeError, "source interrupted", e.evaluate, interrupted(100))
        for view in (e, e.pricer().normalized()):
            with self.assertRaisesRegex(InvalidInputError, r"contracts\[1\]"):
                view.prices(interrupted(("call", 1), ("put", -1)))
            with self.assertRaisesRegex(RuntimeError, "source interrupted"):
                view.prices(interrupted(("call", 1)))
