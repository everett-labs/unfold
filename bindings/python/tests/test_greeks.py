"""Signed delta queries and European-equivalent Greeks on both expiry views."""

import math
import unittest

import unfold_py
from unfold_py import InvalidInputError, unfold

from test_fixtures import read


def views(surface):
    first, second = surface.expiries[:2]
    return (
        first,
        surface.interpolate_expiry(first.maturity),
        surface.interpolate_expiry((first.maturity + second.maturity) / 2),
        surface.interpolate_expiry(first.maturity / 2),
    )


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
        cls.spot = linear.carry.spot
        cls.linear = views(linear)
        cls.inverse = unfold(read("syn_crypto_inverse_pure.json")["input"]).surface

    def test_signed_quarter_delta_round_trip(self):
        for e in self.linear:
            for basis in ("forward", "discounted_forward", "spot"):
                for kind, target in (("call", 0.25), ("put", -0.25)):
                    with self.subTest(view=e, basis=basis, kind=kind):
                        p = e.smile_at_delta(kind, target, basis=basis)
                        self.assertEqual(p.basis, basis)
                        self.assertLess(abs(p.delta - target), 1e-9)
                        self.assertEqual(e.iv(p.strike), p.iv)
                        self.assertEqual(e.strike_for_delta(kind, target, basis=basis), p.strike)
                        self.assertEqual(e.iv_at_delta(kind, target, basis=basis), p.iv)
                        black = e.black_greeks(kind, p.strike, basis=basis)
                        self.assertAlmostEqual(black.delta, target, delta=1e-9)

    def test_unrepresentable_delta_returns_none_for_all_three_queries(self):
        # At this maturity the quarter-delta strike rounds to the forward.
        tiny = self.inverse.interpolate_expiry(1e-34)
        self.assertEqual(tiny.strike_for_delta("call", 0.5), tiny.forward)
        self.assertIsNone(tiny.smile_at_delta("call", 0.25))
        self.assertIsNone(tiny.strike_for_delta("call", 0.25))
        self.assertIsNone(tiny.iv_at_delta("call", 0.25))

    def test_exact_node_preserves_all_scalars_and_forward_defaults(self):
        listed, node = self.linear[:2]

        def scalars(e, **kwargs):
            p = e.smile_at_delta("put", -0.25, **kwargs)
            b = e.black_greeks("put", p.strike, **kwargs)
            s = e.surface_greeks("put", p.strike, **kwargs)
            d = e.dual_greeks("put", p.strike)
            return (
                (p.basis, p.strike, p.iv, p.delta),
                e.strike_for_delta("put", -0.25, **kwargs),
                e.iv_at_delta("put", -0.25, **kwargs),
                (b.basis, b.iv, b.delta, b.gamma, b.vega, b.theta, b.vanna, b.volga),
                b.premium_adjusted_delta,
                (s.basis, s.sticky_moneyness_delta, s.sticky_moneyness_gamma),
                (d.delta, d.gamma),
            )

        expected = scalars(listed, basis="forward")
        self.assertEqual(scalars(listed), expected)
        self.assertEqual(scalars(node), expected)
        self.assertEqual(scalars(node, basis="spot"), scalars(listed, basis="spot"))

    def test_call_put_parity_in_each_basis(self):
        for e in self.linear:
            k = 1.012 * e.forward
            for basis, m in (
                ("forward", 1),
                ("discounted_forward", e.discount_factor),
                ("spot", e.prepaid_forward / self.spot),
            ):
                with self.subTest(view=e, basis=basis):
                    c = e.black_greeks("call", k, basis=basis)
                    p = e.black_greeks("put", k, basis=basis)
                    self.assertEqual((c.basis, p.basis), (basis, basis))
                    self.assertEqual(c.iv, e.iv(k))
                    self.assertAlmostEqual(c.delta - p.delta, m, delta=1e-13)
                    adjusted = c.premium_adjusted_delta - p.premium_adjusted_delta
                    self.assertAlmostEqual(adjusted, m * k / e.forward, delta=1e-13)
                    self.assertEqual((c.gamma, c.vega), (p.gamma, p.vega))
                    self.assertEqual((c.vanna, c.volga), (p.vanna, p.volga))

                    c = e.surface_greeks("call", k, basis=basis)
                    p = e.surface_greeks("put", k, basis=basis)
                    self.assertEqual((c.basis, p.basis), (basis, basis))
                    diff = c.sticky_moneyness_delta - p.sticky_moneyness_delta
                    self.assertAlmostEqual(diff, m, delta=1e-13)
                    self.assertEqual(c.sticky_moneyness_gamma, p.sticky_moneyness_gamma)
                    self.assertGreaterEqual(c.sticky_moneyness_gamma, 0)

    def test_forward_atm_black_fields_in_natural_units(self):
        for e in self.linear:
            f, t = e.forward, e.maturity
            iv = e.iv(f)
            # At the forward d1 = -d2 = iv * sqrt(t) / 2.
            vega = f * math.sqrt(t / (2 * math.pi)) * math.exp(-iv**2 * t / 8)
            g = e.black_greeks("call", f)
            self.assertAlmostEqual(g.vega, vega)
            self.assertAlmostEqual(g.gamma, vega / (f**2 * iv * t))
            self.assertAlmostEqual(g.theta, -vega * iv / (2 * t))
            self.assertAlmostEqual(g.vanna, vega / (2 * f))
            self.assertAlmostEqual(g.volga, -vega * iv * t / 4)

    def test_dual_greeks_differentiate_native_premiums_including_coins(self):
        for e in (*self.linear, *views(self.inverse)):
            k = 1.012 * e.forward
            h = k * 1e-5
            for kind in ("call", "put"):
                with self.subTest(view=e, kind=kind):
                    lo, mid, hi = (e.european_price(kind, x) for x in (k - h, k, k + h))
                    delta = (hi - lo) / (2 * h)
                    gamma = (hi - 2 * mid + lo) / h**2
                    g = e.dual_greeks(kind, k)
                    self.assertAlmostEqual(g.delta, delta, delta=1e-6 * abs(delta))
                    self.assertAlmostEqual(g.gamma, gamma, delta=1e-5 * abs(gamma))
            # Inverse put-call parity has slope 1/F in underlying coins.
            slope = e.dual_greeks("put", k).delta - e.dual_greeks("call", k).delta
            scale = 1 if e.prepaid_forward is None else e.prepaid_forward
            self.assertAlmostEqual(e.forward * slope, scale, delta=1e-12)

    def test_missing_wing_iv_only_suppresses_black_greeks(self):
        for e in self.linear:
            far = e.forward * 1e100
            self.assertIsNone(e.iv(far))
            self.assertIsNone(e.black_greeks("put", far))
            s = e.surface_greeks("put", far)
            d = e.dual_greeks("put", far)
            for value in (s.sticky_moneyness_delta, s.sticky_moneyness_gamma, d.delta, d.gamma):
                self.assertTrue(math.isfinite(value), value)

    def test_unsupported_basis_wins_over_invalid_coordinates_and_missing_iv(self):
        futures = unfold(read("syn_futures_style_margin.json")["input"]).surface
        for surface, basis in (
            (futures, "spot"),
            (self.inverse, "spot"),
            (self.inverse, "discounted_forward"),
        ):
            first = surface.expiry(0)
            for e in (first, surface.interpolate_expiry(first.maturity)):
                far = e.forward * 1e100
                self.assertIsNone(e.iv(far))
                self.assertRaises(InvalidInputError, e.black_greeks, "call", far, basis=basis)
                for query, valid in basis_queries(e):
                    with self.assertRaises(InvalidInputError) as unsupported:
                        query("call", valid, basis=basis)
                    with self.assertRaises(InvalidInputError) as both:
                        query("call", 0, basis=basis)
                    self.assertEqual(both.exception.message, unsupported.exception.message)

    def test_invalid_inputs_and_keyword_only_basis(self):
        for e in self.linear[:2]:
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

    def test_results_are_public_and_frozen(self):
        e = self.linear[0]
        self.assertIn("DeltaBasis", unfold_py.__all__)
        for cls, result, field in (
            (unfold_py.DeltaPoint, e.smile_at_delta("call", 0.25), "strike"),
            (unfold_py.BlackGreeks, e.black_greeks("call", e.forward), "vega"),
            (unfold_py.SurfaceGreeks, e.surface_greeks("call", e.forward), "basis"),
            (unfold_py.DualGreeks, e.dual_greeks("call", e.forward), "gamma"),
        ):
            self.assertIn(cls.__name__, unfold_py.__all__)
            self.assertIsInstance(result, cls)
            with self.assertRaises(AttributeError):
                setattr(result, field, 0)
