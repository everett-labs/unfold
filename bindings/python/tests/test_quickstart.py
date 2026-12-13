"""Documented quickstart results and Python-specific boundary checks."""

import gc
import math
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError
from decimal import Decimal
from fractions import Fraction
from importlib.metadata import metadata
from itertools import product

import unfold_py as uf

from examples.quickstart import chain


def fit(rows=None, *, maturity=90 / 365, tick=0.01):
    expiry = dict(chain["expiries"][0], maturity=maturity)
    if rows is not None:
        expiry["quotes"] = rows
    return uf.unfold(dict(chain, tick=tick, expiries=[expiry]))


quotes = chain["expiries"][0]["quotes"]


class QuickstartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expiry = uf.unfold(chain).surface.expiry(0)

    def test_public_package(self):
        self.assertEqual(metadata("unfold-py")["Name"], "unfold-py")
        for cls in (uf.Surface, uf.Expiry, uf.Pricer, uf.Distribution):
            self.assertEqual(cls.__module__, uf.__name__)

    def test_rust_quickstart(self):
        e = self.expiry
        d = e.distribution
        k = 102.5
        call, put = e.prices([("call", k), ("put", k)])
        iv = e.iv(k)
        variance = e.total_variance(k)
        # Use the most precise value shown in either README. Percentages
        # printed to two places have four decimal places as fractions.
        checks = [
            ("forward", e.forward, 100.00, 2),
            ("zero_rate", e.zero_rate, 0.0408, 4),
            ("atm_iv", e.atm_iv, 0.1998, 4),
            ("call", call, 2.853987, 6),
            ("put", put, 5.33, 2),
            ("iv", iv, 0.199986, 6),
            ("total_variance", variance, 0.00986, 5),
            ("density", d.density(e.forward), 0.0423, 4),
            ("cdf", d.cdf(90), 0.1546, 4),
            ("prob_above", d.prob_above(k), 0.378786, 6),
            ("prob_between", d.normalized().prob_between(0.9, 1.1), 0.6925, 4),
            ("quantile", d.quantile(0.50), 99.56, 2),
        ]
        for name, actual, expected, places in checks:
            with self.subTest(name=name):
                self.assertIsInstance(actual, float)
                self.assertAlmostEqual(actual, expected, places=places)

        self.assertAlmostEqual(call - put, e.discount_factor * (e.forward - k), delta=1e-12)
        self.assertAlmostEqual(variance, iv**2 * e.maturity, delta=1e-12)
        self.assertAlmostEqual(e.atm_total_variance, e.atm_iv**2 * e.maturity, delta=1e-12)
        self.assertAlmostEqual(d.cdf(k) + d.prob_above(k), 1.0, delta=1e-12)

    def test_views_outlive_their_parents(self):
        result = fit()
        self.assertIsInstance(result, uf.Fit)
        surface = result.surface
        del result
        gc.collect()
        self.assertIsInstance(surface, uf.Surface)
        e = surface.expiry(0)
        del surface
        gc.collect()
        self.assertIsInstance(e, uf.Expiry)
        forward = e.forward
        d = e.distribution
        del e
        gc.collect()
        self.assertIsInstance(d, uf.Distribution)
        median = d.quantile(0.50)
        normalized = d.normalized()
        self.assertEqual(d.cdf(forward), normalized.cdf(1))
        self.assertEqual(d.prob_between(110, 90), 0)
        del d
        gc.collect()
        self.assertAlmostEqual(normalized.quantile(0.50), median / forward, places=12)

    def test_batch_order_repeats_and_zero_strike(self):
        e = self.expiry
        call, put = ("call", 102.5), ("put", 102.5)
        c, p = e.prices([call, put])
        self.assertEqual(e.prices([put, call, put]), [p, c, p])
        self.assertEqual(e.prices([]), [])
        self.assertEqual(e.prices([("put", 0)]), [0.0])
        self.assertEqual(e.price(*call), c)
        self.assertEqual(e.price(*put), p)
        self.assertEqual(e.price("put", 0), 0.0)

    def test_unavailable_is_none(self):
        e = self.expiry
        self.assertIsNone(e.iv(1e6))
        self.assertIsNone(e.total_variance(1e6))
        for p in (0, 1, -0.1, math.nan):
            self.assertIsNone(e.distribution.quantile(p))

    def test_invalid_queries(self):
        e = self.expiry
        for strike in (0, -1, math.inf, math.nan):
            for query in (e.iv, e.total_variance):
                with (
                    self.subTest(query=query.__name__, strike=strike),
                    self.assertRaisesRegex(ValueError, "strike"),
                ):
                    query(strike)
        with self.assertRaisesRegex(ValueError, r"contracts\[1\].*non-negative"):
            e.prices([("call", 102.5), ("put", -1)])
        with self.assertRaisesRegex(ValueError, r"contracts\[0\].*kind"):
            e.prices([("other", 100)])

    def test_malformed_python_rows(self):
        for row in ((90, 1), {}, uf.call(90, "1", 2), uf.put(90, 1, 2, label=b"bad")):
            with self.assertRaisesRegex(TypeError, r"quotes\[1\]"):
                fit([quotes[0], row])
        with self.assertRaisesRegex(TypeError, r"contracts\[0\]"):
            self.expiry.prices([("call",)])

    def test_conversion_failures(self):
        class BrokenNumber:
            def __float__(self):
                raise RuntimeError("source unavailable")

        with self.assertRaisesRegex(RuntimeError, "source unavailable"):
            fit([uf.call(90, BrokenNumber(), 10.65)])
        with self.assertRaises(OverflowError):
            self.expiry.prices([("call", 10**1000)])

    def test_invalid_chain(self):
        for rows, reason in [
            ([], "no quotes"),
            (quotes + [quotes[0]], r"quotes\[10\].*duplicate contract"),
            ([uf.call(90, math.nan, 10.65)], r"quotes\[0\].*finite"),
            (quotes[:3] + [uf.put(95, 5, 1.92)], r"quotes\[3\].*Put.*95.*bid exceeds ask"),
            (quotes[:2] + [uf.call(95)], r"quotes\[2\].*missing both"),
        ]:
            with self.assertRaisesRegex(ValueError, reason) as exc:
                fit(rows)
            self.assertIs(type(exc.exception), uf.InvalidInputError)
            self.assertEqual(exc.exception.kind, "InvalidInput")
            self.assertEqual(exc.exception.causes, ())
        with self.assertRaisesRegex(ValueError, "maturity"):
            fit(maturity=-90 / 365)
        with self.assertRaisesRegex(ValueError, "tick"):
            fit(tick=0)

    def test_insufficient_quotes(self):
        # The only pair implies a non-positive forward, so carry has no anchor.
        with self.assertRaisesRegex(
            uf.InsufficientQuotesError, "carry estimation.*insufficient quotes"
        ) as exc:
            fit([uf.call(1, 1, 2), uf.put(1, 50, 51)])
        self.assertIsInstance(exc.exception, ValueError)
        self.assertIsInstance(exc.exception, uf.UnfoldError)
        self.assertEqual(exc.exception.kind, "InsufficientQuotes")
        self.assertIn("carry estimation", exc.exception.message)
        self.assertTrue(exc.exception.causes[0].startswith("insufficient quotes:"))
        with self.assertRaises(uf.InsufficientQuotesError) as exc:
            uf.unfold(dict(chain, expiries=[]))
        self.assertEqual(exc.exception.message, "empty option chain")
        self.assertEqual(exc.exception.causes, ())

    def test_solver_failure(self):
        # This extreme premium scale triggers SolverFailure in v0.1.0.
        rows = [uf.call(90, 1e8, 1e8), *quotes[1:]]
        with self.assertRaisesRegex(uf.SolverError, "solver failed") as exc:
            fit(rows)
        self.assertIsInstance(exc.exception, RuntimeError)
        self.assertIsInstance(exc.exception, uf.UnfoldError)
        self.assertEqual(exc.exception.kind, "SolverFailure")
        self.assertTrue(exc.exception.causes[0].startswith("solver failure:"))
        self.assertNotIn(".rs:", str(exc.exception))

    def test_boolean_inputs_are_not_prices_or_probabilities(self):
        e = self.expiry
        d = e.distribution
        for flag in (False, True):
            for method in (e.iv, e.total_variance, d.cdf, d.density, d.prob_above, d.quantile):
                with self.subTest(method=method.__name__, flag=flag), self.assertRaises(TypeError):
                    method(flag)
            with self.assertRaises(TypeError):
                d.prob_between(90, flag)
            with self.assertRaises(TypeError):
                fit(tick=flag)
            with self.assertRaises(TypeError):
                fit(maturity=flag)
            with self.assertRaisesRegex(TypeError, r"contracts\[1\]"):
                e.prices([("call", 100), ("put", flag)])
            with self.assertRaises(TypeError):
                e.price("put", flag)
            with self.assertRaisesRegex(TypeError, r"strikes\[1\]"):
                e.sample([100, flag])
            for column in ("strike", "bid", "ask", "tick"):
                row = dict(quotes[0])
                row[column] = flag
                with self.assertRaisesRegex(TypeError, r"quotes\[0\]"):
                    fit([row])

    def test_row_containers(self):
        for bad in ("", b"", bytearray(), {}, {"bad": 1}):
            with self.assertRaisesRegex(TypeError, "contracts"):
                self.expiry.prices(bad)
            with self.assertRaisesRegex(TypeError, "quotes"):
                fit(bad)
        self.assertEqual(self.expiry.prices(iter(())), [])
        self.assertEqual(fit(iter(quotes)).surface.expiry(0).forward, self.expiry.forward)

    def test_tails_signed_zero_and_nan(self):
        e = self.expiry
        d = e.distribution
        self.assertEqual(e.prices([("call", -0.0)]), e.prices([("call", 0)]))
        with self.assertRaisesRegex(ValueError, "got -0"):
            e.iv(-0.0)
        with self.assertRaisesRegex(ValueError, "K / F"):
            e.iv(math.ulp(0.0))
        self.assertTrue(0 < d.prob_above(400) < 1e-15)
        self.assertEqual(d.cdf(400), 1.0)
        for result in (
            d.cdf(math.nan),
            d.prob_above(math.nan),
            d.density(math.nan),
            d.prob_between(0, math.nan),
        ):
            self.assertTrue(math.isnan(result))

    def test_first_invalid_contract_across_conversion_and_pricing(self):
        e = self.expiry
        for later in [("CALL", 100), ("put", False), ("call",)]:
            with (
                self.subTest(later=later),
                self.assertRaisesRegex(ValueError, r"contracts\[1\].*non-negative"),
            ):
                e.prices([("put", 100), ("call", -2), later])
        with self.assertRaisesRegex(TypeError, r"contracts\[0\]"):
            e.prices([("call", True), ("put", -2)])
        with self.assertRaisesRegex(ValueError, r"contracts\[0\].*K / F"):
            e.prices([("put", math.ulp(0.0)), ("bad", 100)])

    def test_structured_batch_error(self):
        with self.assertRaises(uf.UnfoldError) as caught:
            self.expiry.prices([("call", 100), ("put", -2), ("call", -3)])
        err = caught.exception
        self.assertIsInstance(err, ValueError)
        self.assertEqual(err.kind, "InvalidInput")
        self.assertEqual(err.message, "contracts[1] (Put, strike -2)")
        self.assertEqual(
            err.causes, ("invalid input: strike must be finite and non-negative, got -2",)
        )

    def test_default_fit_reports_are_read_only(self):
        result = uf.unfold(chain)
        self.assertEqual(result.surface.quote_selection, "all")
        self.assertEqual(result.surface.spec, dict(chain["spec"], premium_style="upfront"))
        result.surface.spec["exercise"] = "american"
        self.assertEqual(result.surface.spec["exercise"], "european")
        self.assertEqual(result.diagnostics.n_quotes, 10)
        self.assertEqual(result.diagnostics.n_expiries, 1)
        self.assertEqual(result.diagnostics.quote_fit.inside_spread_pct, 100.0)
        self.assertEqual(result.diagnostics.solver_status, "Solved")
        self.assertGreaterEqual(result.diagnostics.timing.total_ms, 0)
        self.assertTrue(result.audit.passed)
        self.assertTrue(result.audit.shape.all_finite)
        self.assertTrue(result.audit.distribution.passed)
        self.assertIsNone(result.audit.calendar)
        self.assertIsNone(result.audit.american_calendar)
        with self.assertRaises(FrozenInstanceError):
            result.diagnostics.quote_fit.inside_spread_pct = 0
        with self.assertRaises(AttributeError):
            self.expiry.forward = 0

    def test_one_sided_quotes_and_expiry_labels(self):
        data = deepcopy(chain)
        expiry = data["expiries"][0]
        expiry["label"] = "90天合约"
        expiry["quotes"][0] = uf.call(90, bid=10.55, label="90C")
        expiry["quotes"][1] = uf.put(90, ask=0.75, tick=0.01)
        del expiry["quotes"][1]["bid"]
        before = deepcopy(data)
        result = uf.unfold(data)
        self.assertEqual(data, before)
        e = result.surface.expiry_by_label("90天合约")
        self.assertEqual(e.label, "90天合约")
        self.assertAlmostEqual(e.maturity, 90 / 365, delta=1e-12)
        self.assertIsNone(result.surface.expiry_by_label("90天合約"))
        self.assertIsNone(result.surface.expiry_by_label(None))
        self.assertEqual(result.diagnostics.n_quotes, 10)
        self.assertEqual(result.diagnostics.quote_fit.n_evaluated_quotes, 8)

    def test_invalid_spec_and_schema(self):
        spec = dict(chain["spec"], exercise="american", settlement="inverse")
        with self.assertRaisesRegex(uf.InvalidInputError, "inverse settlement with American"):
            uf.unfold(dict(chain, spec=spec))
        for path in [(), ("spec",), ("expiries", 0), ("expiries", 0, "quotes", 0)]:
            data = deepcopy(chain)
            row = data
            for key in path:
                row = row[key]
            row["typo"] = "unused"
            with self.assertRaisesRegex(uf.InvalidInputError, "unknown field"):
                uf.unfold(data)
        with self.assertRaisesRegex(TypeError, "spec.exercise"):
            uf.unfold(dict(chain, spec=dict(spec, exercise={"european": None})))
        with self.assertRaisesRegex(TypeError, "tick"):
            uf.unfold({"spec": chain["spec"], "expiries": []})

    def test_contract_spec_matrix(self):
        for style, underlying, settlement, premium in product(
            ("european", "american"),
            ("spot", "futures"),
            ("linear", "inverse"),
            ("upfront", "futures_style"),
        ):
            spec = {
                "exercise": style,
                "underlying": underlying,
                "settlement": settlement,
                "premium_style": premium,
            }
            data = dict(deepcopy(chain), spec=spec)
            with self.subTest(**spec):
                if settlement == "inverse":
                    if (style, underlying, premium) != ("european", "spot", "upfront"):
                        with self.assertRaises(uf.InvalidInputError):
                            uf.unfold(data)
                        continue
                    data["tick"] /= 100
                    data["expiries"][0]["public_forward"] = 100
                    for q in data["expiries"][0]["quotes"]:
                        q["bid"] /= 100
                        q["ask"] /= 100
                elif underlying == "spot" and premium == "futures_style":
                    with self.assertRaises(uf.InvalidInputError):
                        uf.unfold(data)
                    continue
                surface = uf.unfold(data).surface
                self.assertEqual(surface.spec, spec)
                expected = (
                    "otm_only" if underlying == "futures" or settlement == "inverse" else "all"
                )
                self.assertEqual(surface.quote_selection, expected)

    def test_log_view_does_not_change_price_or_normalized_views(self):
        e = self.expiry
        d = e.distribution
        log = d.normalized().log_returns()
        self.assertEqual(log.cdf(0), d.cdf(e.forward))
        self.assertAlmostEqual(log.quantile(0.8), math.log(d.normalized().quantile(0.8)))
        self.assertEqual(log.normalized().density(1), d.normalized().density(1))

    def test_surface_lookup(self):
        result = uf.unfold(chain)
        surface = result.surface
        self.assertIsNone(surface.expiry_by_label(None))
        self.assertIsNone(surface.expiry_by_label(""))
        for i in (-1, 1, 2**128, False, 0.5, math.nan):
            self.assertIsNone(surface.expiry(i))
        self.assertIsNone(surface.expiry(0).label)
        surface.expiries.clear()
        self.assertEqual(len(surface.expiries), 1)
        self.assertEqual(surface.expiries[0].forward, surface.expiry(0).forward)

    def test_scalar_protocol_and_array_shape(self):
        e = self.expiry
        self.assertEqual(e.iv(Decimal("102.5")), e.iv(Fraction(205, 2)))
        matrix = memoryview(bytearray(16)).cast("d", shape=[2, 1])
        with self.assertRaisesRegex(TypeError, "one-dimensional"):
            e.sample(matrix)
