"""Signed delta queries and European-equivalent Greeks on both expiry views."""

import math
import unittest

import unfold_py
from unfold_py import InvalidInputError, unfold

from test_fixtures import read


def basis_queries(e):
    return (
        (e.smile_at_delta, 0.25),
        (e.strike_for_delta, 0.25),
        (e.iv_at_delta, 0.25),
        (e.black_greeks, e.forward),
        (e.surface_greeks, e.forward),
    )


class GreekTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        linear = unfold(read("syn_american_discrete_div.json")["input"]).surface
        first, second = linear.expiries[:2]
        cls.linear = (first, linear.interpolate_expiry((first.maturity + second.maturity) / 2))
        cls.inverse = unfold(read("syn_crypto_inverse_pure.json")["input"]).surface

    def test_unrepresentable_delta_returns_none_for_all_three_queries(self):
        # At this maturity the quarter-delta strike rounds to the forward.
        tiny = self.inverse.interpolate_expiry(1e-34)
        self.assertEqual(tiny.strike_for_delta("call", 0.5), tiny.forward)
        self.assertIsNone(tiny.smile_at_delta("call", 0.25))
        self.assertIsNone(tiny.strike_for_delta("call", 0.25))
        self.assertIsNone(tiny.iv_at_delta("call", 0.25))

    def test_missing_wing_iv_only_suppresses_black_greeks(self):
        for e in self.linear:
            far = e.forward * 1e100
            self.assertIsNone(e.iv(far))
            self.assertIsNone(e.black_greeks("put", far))
            s = e.surface_greeks("put", far)
            d = e.dual_greeks("put", far)
            for value in (s.sticky_moneyness_delta, s.sticky_moneyness_gamma, d.delta, d.gamma):
                self.assertTrue(math.isfinite(value), value)

    def test_unsupported_basis_precedes_missing_iv(self):
        first = self.inverse.expiry(0)
        for e in (first, self.inverse.interpolate_expiry(first.maturity)):
            far = e.forward * 1e100
            self.assertIsNone(e.black_greeks("call", far))
            self.assertRaises(InvalidInputError, e.black_greeks, "call", far, basis="spot")
            for query, valid in basis_queries(e):
                with self.assertRaises(InvalidInputError) as unsupported:
                    query("call", valid, basis="discounted_forward")
                with self.assertRaises(InvalidInputError) as both:
                    query("call", 0, basis="discounted_forward")
                self.assertEqual(both.exception.message, unsupported.exception.message)

    def test_invalid_inputs_and_keyword_only_basis(self):
        for e in self.linear:
            queries = basis_queries(e)
            for query, valid in queries:
                self.assertRaises(TypeError, query, "call", valid, "forward")
                self.assertRaises(InvalidInputError, query, "call", valid, basis="unknown")
            self.assertRaises(TypeError, e.dual_greeks, "call", e.forward, basis="forward")
            for query, valid in (*queries, (e.dual_greeks, e.forward)):
                self.assertRaises(TypeError, query, "call", True)
                self.assertRaises(InvalidInputError, query, "CALL", valid)
                for bad in (0, -0.25, math.nan):
                    self.assertRaises(InvalidInputError, query, "call", bad)
            for query in (e.smile_at_delta, e.strike_for_delta, e.iv_at_delta):
                self.assertRaises(InvalidInputError, query, "call", 1)
                self.assertRaises(InvalidInputError, query, "put", -1)
                self.assertRaises(InvalidInputError, query, "put", 0.25)

    def test_smile_and_greek_records_are_public_and_frozen(self):
        self.assertIn("DeltaBasis", unfold_py.__all__)
        for e in self.linear:
            point = e.smile_at_delta("put", -0.25, basis="spot")
            self.assertEqual(point.basis, "spot")
            self.assertEqual(e.strike_for_delta("put", -0.25, basis="spot"), point.strike)
            self.assertEqual(e.iv_at_delta("put", -0.25, basis="spot"), point.iv)
            black = e.black_greeks("put", point.strike)
            surface = e.surface_greeks("put", point.strike, basis="discounted_forward")
            self.assertEqual(black.basis, "forward")
            self.assertEqual(surface.basis, "discounted_forward")
            black_fields = "iv delta gamma vega theta vanna volga premium_adjusted_delta"
            for cls, result, fields in (
                (unfold_py.DeltaPoint, point, "strike iv delta"),
                (unfold_py.BlackGreeks, black, black_fields),
                (unfold_py.SurfaceGreeks, surface, "sticky_moneyness_delta sticky_moneyness_gamma"),
                (unfold_py.DualGreeks, e.dual_greeks("put", point.strike), "delta gamma"),
            ):
                self.assertIn(cls.__name__, unfold_py.__all__)
                self.assertIsInstance(result, cls)
                for field in fields.split():
                    self.assertIsInstance(getattr(result, field), float)
                    self.assertRaises(AttributeError, setattr, result, field, 0)
            self.assertRaises(AttributeError, setattr, surface, "basis", "spot")
