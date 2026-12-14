"""Exercise the same contracts in price, K / F and ln(K / F) coordinates."""

import gc
import json
import math
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

from unfold_py import InvalidInputError, Pricer, unfold

from _helpers import black76
from examples.carry import DEFAULT_FIXTURE
from examples.quickstart import chain


class PricerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.european = unfold(chain).surface.expiry(0)
        cls.american_chain = json.loads(DEFAULT_FIXTURE.read_text(encoding="utf-8"))["input"]
        cls.american = unfold(cls.american_chain).surface.expiry(0)

    def test_european_and_smoothed_iv(self):
        e = self.european
        self.assertIsNone(e.iv(1))
        self.assertIsNone(e.total_variance(1))
        wing = e.iv_smoothed(1)
        self.assertTrue(math.isfinite(wing) and wing > 0)
        self.assertNotAlmostEqual(wing, e.atm_iv)

        k = 102.5
        iv = e.iv(k)
        self.assertIsNotNone(iv)
        smooth_iv = e.iv_smoothed(k)
        self.assertAlmostEqual(smooth_iv, iv, delta=1e-12)
        call, put = black76(e, k, smooth_iv)
        self.assertAlmostEqual(call, e.price("call", k), delta=1e-10)
        self.assertAlmostEqual(put, e.price("put", k), delta=1e-10)
        self.assertAlmostEqual(e.atm_total_variance, e.atm_iv**2 * e.maturity, delta=1e-12)

        # Bracket the left edge of strict IV without fixing its strike.
        outside, inside = 1, k
        for _ in range(16):
            mid = (outside + inside) / 2
            if e.iv(mid) is None:
                outside = mid
            else:
                inside = mid
        self.assertAlmostEqual(e.iv_smoothed(outside), e.iv_smoothed(inside), delta=1e-4)

        for strike in (0, -0.0, -1, math.inf, math.nan, math.ulp(0.0)):
            with self.assertRaises(InvalidInputError) as strict:
                e.iv(strike)
            with self.assertRaises(InvalidInputError) as smooth:
                e.iv_smoothed(strike)
            self.assertEqual(strict.exception.kind, "InvalidInput")
            self.assertEqual(smooth.exception.kind, "InvalidInput")
        for view in (e, e.pricer(), e.pricer(min_tree_steps=300)):
            self.assertEqual(view.european_price("call", k), e.price("call", k))
            self.assertEqual(view.early_exercise_premium("put", k), 0)
            with self.assertRaises(InvalidInputError):
                view.early_exercise_premium("put", -1)

    def test_american_put_and_independent_tree_settings(self):
        # At the forward a two-step tree can miss the early exercise premium.
        # Also test an in-the-money put where even the coarse tree sees it.
        for k in (self.american.forward, 105):
            with self.subTest(strike=k):
                self.assert_american_put(k)

    def assert_american_put(self, k):
        e = self.american
        default = e.price("put", k)
        european = e.european_price("put", k)
        premium = e.early_exercise_premium("put", k)
        self.assertTrue(math.isfinite(default) and math.isfinite(european))
        self.assertGreater(european, 0)
        self.assertGreater(default, european)
        self.assertGreater(premium, 0)
        self.assertAlmostEqual(premium, default - european, delta=1e-12)

        quotes = self.american_chain["expiries"][0]["quotes"]
        puts = {q["strike"]: q for q in quotes if q["kind"] == "put"}
        lower = max(strike for strike in puts if strike < k)
        upper = min(strike for strike in puts if strike > k)
        self.assertGreater(default, puts[lower]["ask"])
        self.assertLess(default, puts[upper]["bid"])

        p = e.pricer(min_tree_steps=300)
        self.assertIsInstance(p, Pricer)
        coarse = e.pricer(min_tree_steps=2).price("put", k)
        refined = p.price("put", k)
        self.assertNotEqual(coarse, refined)
        if k > e.forward:
            self.assertGreater(coarse, european)
        else:
            self.assertGreaterEqual(coarse, european)
        self.assertLess(abs(refined - default), 1e-3)
        self.assertGreater(refined, european)
        self.assertEqual(p.european_price("put", k), european)
        self.assertAlmostEqual(p.early_exercise_premium("put", k), refined - european, delta=1e-12)
        self.assertEqual(e.pricer(min_tree_steps=None).price("put", k), default)
        self.assertEqual(e.price("put", k), default)

    def test_new_views_retain_tree_settings_and_premium_units(self):
        e = self.american
        p = e.pricer(min_tree_steps=300)
        refined = p.price("put", e.forward)
        ratio = p.normalized()
        log = ratio.log_moneyness()
        for x in (0.95, 1, 1.05):
            for method in ("price", "european_price", "early_exercise_premium"):
                expected = getattr(p, method)("put", x * e.forward) / e.prepaid_forward
                self.assertAlmostEqual(getattr(ratio, method)("put", x), expected, places=12)
                self.assertAlmostEqual(
                    getattr(log, method)("put", math.log(x)), expected, places=12
                )
        self.assertEqual(log.normalized().price("put", 1), ratio.price("put", 1))
        self.assertEqual(log.price("put", 0), ratio.price("put", 1))
        self.assertEqual(ratio.price("put", -0.0), 0)
        self.assertAlmostEqual(p.price("put", e.forward), refined, delta=1e-12)

    def test_view_owns_surface_and_supports_concurrent_first_use(self):
        e = unfold(self.american_chain).surface.expiries[-1]
        view = e.pricer(min_tree_steps=300).normalized().log_moneyness()
        expected = e.pricer(min_tree_steps=300).normalized().price("put", 1)
        del e
        gc.collect()
        with ThreadPoolExecutor(max_workers=4) as pool:
            values = list(pool.map(lambda _: view.price("put", 0), range(12)))
        self.assertEqual(values, [expected] * len(values))

    def test_iterables_repeats_and_first_error(self):
        p = self.american.pricer().normalized()
        contracts = [("call", 1), ("put", 0), ("call", 1)]
        self.assertEqual(p.prices(iter(contracts)), [p.price(*c) for c in contracts])
        self.assertEqual(p.prices([]), [])
        for later in [("call", False), ("other", 1), ("put",)]:
            with self.assertRaises(InvalidInputError) as caught:
                p.prices([("put", 1), ("call", -0.2), later])
            self.assertIn("contracts[1]", caught.exception.message)
            self.assertTrue(caught.exception.causes)
        log = p.log_moneyness()
        for x in (-1000, 1000, math.inf, math.nan):
            with self.assertRaises(InvalidInputError) as caught:
                log.prices([("call", -0.1), ("put", x)])
            self.assertIn("contracts[1]", caught.exception.message)
            self.assertTrue(caught.exception.causes)

    def test_minimum_steps_checks_conversion_and_core_validation(self):
        e = self.european
        with self.assertRaises(TypeError):
            e.pricer(300)
        for value in (True, False, "300", 300.0, 2.5):
            with self.assertRaises(TypeError):
                e.pricer(min_tree_steps=value)
        for value in (-1, 2 * sys.maxsize + 2):
            with self.assertRaises(OverflowError):
                e.pricer(min_tree_steps=value)
        for value in (0, 1, 2 * sys.maxsize + 1):
            with self.assertRaises(InvalidInputError) as caught:
                e.pricer(min_tree_steps=value)
            self.assertEqual(caught.exception.kind, "InvalidInput")
            self.assertIn("min_tree_steps", caught.exception.message)
        self.assertEqual(e.pricer(min_tree_steps=2).price("put", 100), e.price("put", 100))
