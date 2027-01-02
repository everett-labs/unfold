"""Exercise the same contracts in price, K / F and ln(K / F) coordinates."""

import gc
import json
import math
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

from unfold_py import InvalidInputError, Pricer, unfold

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
        for strike in (0, -0.0, -1, math.inf, math.nan, math.ulp(0.0)):
            with self.assertRaises(InvalidInputError) as caught:
                e.iv_smoothed(strike)
            self.assertEqual(caught.exception.kind, "InvalidInput")
        for view in (e, e.pricer(), e.pricer(min_tree_steps=300)):
            self.assertEqual(view.european_price("call", 100), e.price("call", 100))
            self.assertEqual(view.early_exercise_premium("put", 100), 0)
            self.assertRaises(InvalidInputError, view.early_exercise_premium, "put", -1)

    def test_independent_tree_settings_and_views(self):
        e = self.american
        default = e.price("put", 105)
        p = e.pricer(min_tree_steps=300)
        self.assertIsInstance(p, Pricer)
        self.assertNotEqual(e.pricer(min_tree_steps=2).price("put", 105), p.price("put", 105))
        self.assertEqual(e.pricer(min_tree_steps=None).price("put", 105), default)
        self.assertGreater(p.early_exercise_premium("put", 105), 0)
        ratio = p.normalized()
        log = ratio.log_moneyness()
        for method in ("price", "european_price", "early_exercise_premium"):
            expected = getattr(p, method)("put", e.forward) / e.prepaid_forward
            self.assertAlmostEqual(getattr(ratio, method)("put", 1), expected)
            self.assertAlmostEqual(getattr(log, method)("put", 0), expected)
        self.assertEqual(log.normalized().price("put", 1), ratio.price("put", 1))
        self.assertEqual(ratio.price("put", -0.0), 0)
        self.assertEqual(e.price("put", 105), default)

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
        self.assertRaises(TypeError, e.pricer, 300)
        for value in (True, False, "300", 300.0, 2.5):
            self.assertRaises(TypeError, e.pricer, min_tree_steps=value)
        for value in (-1, 2 * sys.maxsize + 2):
            self.assertRaises(OverflowError, e.pricer, min_tree_steps=value)
        for value in (0, 1, 2 * sys.maxsize + 1):
            with self.assertRaises(InvalidInputError) as caught:
                e.pricer(min_tree_steps=value)
            self.assertEqual(caught.exception.kind, "InvalidInput")
            self.assertIn("min_tree_steps", caught.exception.message)
        self.assertEqual(e.pricer(min_tree_steps=2).price("put", 100), e.price("put", 100))
