"""Quickstart behavior and Python-specific boundary checks."""

import gc
import math
import unittest
from array import array
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import FrozenInstanceError
from decimal import Decimal
from fractions import Fraction
from importlib.metadata import metadata
from itertools import product

import unfold_py as uf

from _helpers import assert_parity_bounds, black76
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

    @contextmanager
    def assert_invalid_input(self, locator=None):
        with self.assertRaises(uf.InvalidInputError) as caught:
            yield caught
        self.assertEqual(caught.exception.kind, "InvalidInput")
        if locator is not None:
            self.assertIn(locator, caught.exception.message)

    def test_fit_overrides_and_anchor_contract(self):
        first = uf.unfold(chain, config={"run_audit": False})
        self.assertIsNone(first.audit)
        config = {"spline": {"anchor_weight": 1, "max_intervals": 16}}
        anchored = uf.unfold(chain, config=config, anchor=first.surface)
        self.assertEqual(anchored.audit, uf.audit_surface(anchored.surface))
        with self.assert_invalid_input():
            uf.unfold(chain, anchor=first.surface)
        other = dict(chain, spec=dict(chain["spec"], exercise="american"))
        with self.assert_invalid_input():
            uf.unfold(other, config=config, anchor=first.surface)

    def test_invalid_overrides(self):
        unknown = {"typo": 0}
        for config in (unknown, {"carry": unknown}, {"american": unknown}, {"spline": unknown}):
            with self.subTest(config=config), self.assert_invalid_input():
                uf.unfold(chain, config=config)
        for config in (
            {"spline": {"max_cal_refinements": True}},
            {"spline": {"density_smooth": False}},
            {"carry": {"allow_negative_rates": 1}},
            {"run_audit": "false"},
        ):
            with self.subTest(config=config), self.assertRaises(TypeError):
                uf.unfold(chain, config=config)
        with self.assert_invalid_input():
            uf.unfold(chain, config={"spline": {"max_intervals": 16.5}})

    def test_standalone_tolerances(self):
        fit = uf.unfold(chain)
        surface = fit.surface
        report = uf.audit_surface(surface, tol=0, american_tol=0)
        self.assertEqual(report.shape.tolerance, 0)
        # Place the bid half the default slack above the fitted price.
        bid = surface.expiry(0).price("call", 100) + chain["tick"] * 5e-5
        probe = deepcopy(chain)
        probe["expiries"][0]["quotes"] = [uf.call(100, bid, bid + chain["tick"])]
        self.assertEqual(uf.score_quotes(surface, probe).inside_spread_pct, 100)
        self.assertEqual(uf.score_quotes(surface, probe, tol_ticks=0).inside_spread_pct, 0)
        for value in (-1, math.nan, math.inf, True):
            error = TypeError if value is True else uf.InvalidInputError
            with self.subTest(value=value):
                with self.assertRaises(error):
                    uf.audit_surface(surface, tol=value)
                with self.assertRaises(error):
                    uf.audit_surface(surface, american_tol=value)
                with self.assertRaises(error):
                    uf.score_quotes(surface, chain, tol_ticks=value)

    def test_public_package(self):
        self.assertEqual(metadata("unfold-py")["Name"], "unfold-py")
        for cls in (uf.Surface, uf.Expiry, uf.Pricer, uf.Distribution):
            self.assertEqual(cls.__module__, uf.__name__)

    def test_rust_quickstart(self):
        e = self.expiry
        forward, df = e.forward, e.discount_factor
        self.assertAlmostEqual(df, math.exp(-e.zero_rate * e.maturity), delta=1e-12)
        assert_parity_bounds(self, quotes, df * forward, df)
        for q in quotes:
            with self.subTest(kind=q["kind"], strike=q["strike"]):
                price = e.price(q["kind"], q["strike"])
                self.assertGreaterEqual(price, q["bid"])
                self.assertLessEqual(price, q["ask"])

        k = 102.5
        call, put = e.price("call", k), e.price("put", k)
        self.assertTrue(e.price("call", 100) > call > e.price("call", 105))
        self.assertTrue(e.price("put", 100) < put < e.price("put", 105))
        self.assertAlmostEqual(call - put, df * (forward - k), delta=1e-12)

        iv = e.iv(k)
        self.assertAlmostEqual(e.atm_iv, e.iv(forward), delta=1e-12)
        for strike, sigma in ((k, iv), (forward, e.atm_iv)):
            with self.subTest(strike=strike):
                self.assertGreater(sigma, 0)
                expected_call, expected_put = black76(e, strike, sigma)
                self.assertAlmostEqual(e.price("call", strike), expected_call, delta=1e-10)
                self.assertAlmostEqual(e.price("put", strike), expected_put, delta=1e-10)
        self.assertAlmostEqual(e.total_variance(k), iv**2 * e.maturity, delta=1e-12)
        self.assertAlmostEqual(e.atm_total_variance, e.atm_iv**2 * e.maturity, delta=1e-12)

        d = e.distribution
        density = d.density(forward)
        self.assertGreater(density, 0)
        h = 1e-3 * forward
        approx_density = (d.cdf(forward + h) - d.cdf(forward - h)) / (2 * h)
        self.assertAlmostEqual(density, approx_density, delta=0.01 * approx_density)
        self.assertTrue(0 < d.cdf(90) < 0.5)
        self.assertAlmostEqual(d.cdf(k) + d.prob_above(k), 1.0, delta=1e-12)
        central = d.normalized().prob_between(0.9, 1.1)
        self.assertTrue(0 < central < 1)
        self.assertAlmostEqual(central, d.cdf(1.1 * forward) - d.cdf(0.9 * forward), delta=1e-12)
        median = d.quantile(0.5)
        self.assertAlmostEqual(d.cdf(median), 0.5, delta=1e-10)
        self.assertTrue(d.quantile(0.25) < median < d.quantile(0.75))

    def test_conditional_grids_and_bounds(self):
        expiry = fit().surface.expiry(0)
        d = expiry.distribution.normalized()
        price = expiry.distribution.condition(low=0.9 * expiry.forward)
        view = price.log_returns().condition(low=math.log(0.8), high=0)
        expected = d.prob_between(0.9, 0.95) / d.prob_between(0.9, 1)
        self.assertAlmostEqual(view.normalized().cdf(0.95), expected, places=12)
        self.assertIsInstance(view.moments(), uf.Moments)
        self.assertLess(view.mean(), 0)
        self.assertEqual(view.normalized().cdf(1), 1)
        for low in (-1, 0):
            self.assertEqual(d.condition(low).cdf(1), d.condition().cdf(1))
        for value in (-math.inf, math.inf, math.nan):
            with self.assertRaises(uf.InvalidInputError):
                d.condition(high=value)
            with self.assertRaises(uf.InvalidInputError):
                d.condition(low=value)
        for low in (0, 1):
            with self.assertRaises(uf.InvalidInputError):
                view.condition(low)
        with self.assertRaises(TypeError):
            view.condition(True)
        values = [0.75, -0.05, math.nan, -1, 0.75]
        for batch, scalar in ((view.cdfs, view.cdf), (view.probs_above, view.prob_above),
                              (view.densities, view.density), (view.quantiles, view.quantile)):
            self.assertEqual(batch([]), [])
            with self.assertRaises(TypeError):
                batch(0.5)
            actual = batch(iter(values))
            self.assertEqual(len(actual), len(values))
            for x, y in zip(values, actual):
                expected = scalar(x)
                if expected is not None and math.isnan(expected):
                    self.assertTrue(math.isnan(y))
                else:
                    self.assertEqual(y, expected)
            with self.assertRaises(TypeError):
                batch([0.5, False])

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
                with self.subTest(query=query.__name__, strike=strike), self.assert_invalid_input():
                    query(strike)
        with self.assert_invalid_input("contracts[1]"):
            e.prices([("call", 102.5), ("put", -1)])
        with self.assert_invalid_input("contracts[0]"):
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
        for locator, kwargs in [
            ("expiries[0]", {"rows": []}),
            ("quotes[10]", {"rows": quotes + [quotes[0]]}),
            ("quotes[0]", {"rows": [uf.call(90, math.nan, 10.65)]}),
            ("quotes[3]", {"rows": quotes[:3] + [uf.put(95, 5, 1.92)]}),
            ("quotes[2]", {"rows": quotes[:2] + [uf.call(95)]}),
            ("maturity", {"maturity": -90 / 365}),
            ("tick", {"tick": 0}),
        ]:
            with self.subTest(locator=locator):
                with self.assert_invalid_input(locator) as caught:
                    fit(**kwargs)
                self.assertEqual(caught.exception.causes, ())

    def test_error_indices_follow_input_order(self):
        expiry = chain["expiries"][0]
        with self.assert_invalid_input() as caught:
            uf.unfold(dict(chain, expiries=[expiry, dict(expiry, maturity=0.1), expiry]))
        indices = caught.exception.expiry_indices
        self.assertEqual(indices, (0, 2))
        self.assertTrue(all(type(i) is int for i in indices))

    def test_insufficient_quotes(self):
        # The only pair implies a non-positive forward, so carry has no anchor.
        with self.assertRaises(uf.InsufficientQuotesError) as carry:
            fit([uf.call(1, 1, 2), uf.put(1, 50, 51)])
        with self.assertRaises(uf.InsufficientQuotesError) as empty:
            uf.unfold(dict(chain, expiries=[]))
        for err in (carry.exception, empty.exception):
            self.assertIsInstance(err, ValueError)
            self.assertIsInstance(err, uf.UnfoldError)
            self.assertEqual(err.kind, "InsufficientQuotes")
            self.assertTrue(err.message)
        self.assertEqual(carry.exception.expiry_indices, ())
        self.assertEqual(empty.exception.expiry_indices, ())
        self.assertTrue(carry.exception.causes)
        self.assertEqual(empty.exception.causes, ())

    def test_solver_failure(self):
        # At this strike, squaring the scaled spread underflows in the carry fit.
        rows = [uf.call(1e200, 1, 2), uf.put(1e200, 1, 2)]
        with self.assertRaises(uf.SolverError) as exc:
            fit(rows)
        self.assertIsInstance(exc.exception, RuntimeError)
        self.assertIsInstance(exc.exception, uf.UnfoldError)
        self.assertEqual(exc.exception.kind, "SolverFailure")
        self.assertTrue(exc.exception.message)
        self.assertTrue(exc.exception.causes)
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
                e.evaluate([100, flag])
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
        with self.assert_invalid_input():
            e.iv(-0.0)
        with self.assert_invalid_input():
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
            with self.subTest(later=later), self.assert_invalid_input("contracts[1]"):
                e.prices([("put", 100), ("call", -2), later])
        with self.assertRaisesRegex(TypeError, r"contracts\[0\]"):
            e.prices([("call", True), ("put", -2)])
        with self.assert_invalid_input("contracts[0]"):
            e.prices([("put", math.ulp(0.0)), ("bad", 100)])

    def test_structured_batch_error(self):
        with self.assert_invalid_input("contracts[1]") as caught:
            self.expiry.prices([("call", 100), ("put", -2), ("call", -3)])
        err = caught.exception
        self.assertIsInstance(err, uf.UnfoldError)
        self.assertIsInstance(err, ValueError)
        self.assertEqual(err.expiry_indices, ())
        self.assertEqual(len(err.causes), 1)
        self.assertTrue(err.causes[0])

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
        self.assertGreaterEqual(result.diagnostics.timing.probe_ms, 0)
        self.assertLessEqual(result.diagnostics.timing.probe_ms, result.diagnostics.timing.total_ms)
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
        self.assertEqual(e.quoted_strike_range, (95, 110))
        d = e.distribution
        expected = d.cdf(110) - d.cdf(95)
        self.assertTrue(0 < expected < 1)
        for view in (d, d.normalized(), d.log_returns()):
            self.assertAlmostEqual(view.quoted_mass, expected, delta=1e-12)

    def test_invalid_spec_and_schema(self):
        spec = dict(chain["spec"], exercise="american", settlement="inverse")
        with self.assert_invalid_input():
            uf.unfold(dict(chain, spec=spec))
        for path in [(), ("spec",), ("expiries", 0), ("expiries", 0, "quotes", 0)]:
            data = deepcopy(chain)
            row = data
            for key in path:
                row = row[key]
            row["typo"] = "unused"
            with self.assert_invalid_input("typo"):
                uf.unfold(data)
        with self.assertRaisesRegex(TypeError, r"spec\.exercise"):
            uf.unfold(dict(chain, spec=dict(spec, exercise={"european": None})))
        with self.assertRaisesRegex(TypeError, "tick"):
            uf.unfold({"spec": chain["spec"], "expiries": []})

    def test_mixed_delivery_quote_selection(self):
        spec = dict(chain["spec"], exercise="american", underlying="futures", premium_style="upfront")
        # The first ITM call is excluded only when A also has an OTM quote.
        for deliveries, expected, first_range, first_mass in [
            ("ABAC", 3, None, None),
            ("ABDC", 4, (99, 99), 0.0),
        ]:
            expiries = [
                dict(maturity=i / 4, delivery=d, public_forward=100, quotes=[uf.call(k, 4, 4.1)])
                for i, (d, k) in enumerate(zip(deliveries, (99, 99, 101, 99)), 1)
            ]
            for books in (expiries, expiries[::-1]):
                fit = uf.unfold(dict(spec=spec, tick=0.01, expiries=books))
                self.assertEqual(fit.surface.quote_selection, "contract_default")
                self.assertEqual(fit.diagnostics.quote_fit.n_evaluated_quotes, expected)
                first = fit.surface.expiry(0)
                self.assertEqual(first.quoted_strike_range, first_range)
                self.assertEqual(first.distribution.quoted_mass, first_mass)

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
        strikes = [95.0, 100.0]
        vector = memoryview(array("d", strikes))
        table = e.evaluate(vector)
        self.assertEqual(table["strike"], strikes)
        self.assertEqual(table, e.evaluate(strikes))
        matrix = memoryview(bytearray(16)).cast("d", shape=[2, 1])
        with self.assertRaises(TypeError):
            e.evaluate(matrix)

    def test_rate_curve_acceptance_and_validation(self):
        base = uf.unfold(chain).surface
        for empty in (None, []):
            candidate = dict(chain, rate_curve=empty)
            surface = uf.unfold(candidate).surface
            self.assertEqual(surface.carry.forwards, base.carry.forwards)
            self.assertEqual(surface.carry.discount_factors, base.carry.discount_factors)

        sorted_pts = [{"maturity": 0.1, "zero_rate": 0.04}, {"maturity": 0.5, "zero_rate": 0.045}]
        a = uf.unfold(dict(chain, rate_curve=sorted_pts)).surface
        b = uf.unfold(dict(chain, rate_curve=reversed(sorted_pts))).surface
        self.assertEqual(a.carry.forwards, b.carry.forwards)
        self.assertEqual(a.carry.discount_factors, b.carry.discount_factors)

        low = uf.unfold(
            dict(
                chain,
                rate_curve=[
                    {"maturity": 0.1, "zero_rate": 0.01},
                    {"maturity": 0.5, "zero_rate": 0.012},
                ],
            )
        ).surface
        high = uf.unfold(
            dict(
                chain,
                rate_curve=[
                    {"maturity": 0.1, "zero_rate": 0.07},
                    {"maturity": 0.5, "zero_rate": 0.075},
                ],
            )
        ).surface
        self.assertLess(low.carry.zero_rates[0], base.carry.zero_rates[0])
        self.assertLess(base.carry.zero_rates[0], high.carry.zero_rates[0])
        self.assertLess(high.carry.discount_factors[0], base.carry.discount_factors[0])
        self.assertLess(base.carry.discount_factors[0], low.carry.discount_factors[0])

        for bad in ("not-a-list", {"maturity": 0.5, "zero_rate": 0.04}, 123):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                uf.unfold(dict(chain, rate_curve=bad))
        with self.assertRaises(TypeError):
            uf.unfold(dict(chain, rate_curve=[{"maturity": True, "zero_rate": 0.04}]))
        with self.assert_invalid_input():
            uf.unfold(
                dict(
                    chain,
                    rate_curve=[{"maturity": 0.5, "zero_rate": 0.04, "extra": 1}],
                )
            )
        daily_futures = deepcopy(chain)
        daily_futures["spec"] = {
            "exercise": "european",
            "underlying": "futures",
            "settlement": "linear",
            "premium_style": "futures_style",
        }
        daily_futures["rate_curve"] = sorted_pts
        with self.assert_invalid_input():
            uf.unfold(daily_futures)
