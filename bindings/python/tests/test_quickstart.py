"""Quickstart behavior and Python-specific boundary checks."""

import gc
import math
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError
from decimal import Decimal
from fractions import Fraction
from importlib.metadata import metadata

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

    def assert_invalid_input(self, func, *args, **kwargs):
        with self.assertRaises(uf.InvalidInputError) as caught:
            func(*args, **kwargs)
        error = caught.exception
        self.assertEqual(error.kind, "InvalidInput")
        self.assertIsInstance(error, uf.UnfoldError)
        self.assertIsInstance(error, ValueError)
        return error

    def test_fit_overrides_and_anchor_contract(self):
        first = uf.unfold(chain, config={"run_audit": False})
        self.assertIsNone(first.audit)
        config = {"spline": {"anchor_weight": 1, "max_intervals": 16}}
        anchored = uf.unfold(chain, config=config, anchor=first.surface)
        self.assertEqual(anchored.audit, uf.audit_surface(anchored.surface))
        self.assert_invalid_input(uf.unfold, chain, anchor=first.surface)
        other = dict(chain, spec=dict(chain["spec"], exercise="american"))
        self.assert_invalid_input(uf.unfold, other, config=config, anchor=first.surface)

    def test_invalid_overrides(self):
        unknown = {"typo": 0}
        for config in (unknown, {"carry": unknown}, {"american": unknown}, {"spline": unknown}):
            self.assert_invalid_input(uf.unfold, chain, config=config)
        for config in (
            {"spline": {"max_cal_refinements": True}},
            {"spline": {"density_smooth": False}},
            {"carry": {"allow_negative_rates": 1}},
            {"run_audit": "false"},
        ):
            self.assertRaises(TypeError, uf.unfold, chain, config=config)
        self.assert_invalid_input(uf.unfold, chain, config={"spline": {"max_intervals": 16.5}})

    def test_standalone_tolerances(self):
        surface = uf.unfold(chain).surface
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
                self.assertRaises(error, uf.audit_surface, surface, tol=value)
                self.assertRaises(error, uf.audit_surface, surface, american_tol=value)
                self.assertRaises(error, uf.score_quotes, surface, chain, tol_ticks=value)

    def test_public_package(self):
        self.assertEqual(metadata("unfold-py")["Name"], "unfold-py")
        for cls in (uf.Surface, uf.Expiry, uf.Pricer, uf.Distribution):
            self.assertEqual(cls.__module__, uf.__name__)

    def test_conditional_distribution(self):
        d = self.expiry.distribution.normalized()
        view = d.condition(low=0.9).log_returns().condition(high=0)
        self.assertIsInstance(view.moments(), uf.Moments)
        self.assertLess(view.mean(), 0)
        self.assertEqual(view.normalized().cdf(1), 1)
        for value in (-math.inf, math.inf, math.nan):
            self.assertRaises(uf.InvalidInputError, d.condition, high=value)
            self.assertRaises(uf.InvalidInputError, d.condition, low=value)
        self.assertRaises(uf.InvalidInputError, view.condition, 0)
        self.assertRaises(TypeError, view.condition, True)
        for batch in (view.cdfs, view.probs_above, view.densities, view.quantiles):
            self.assertEqual(batch([]), [])
            self.assertRaises(TypeError, batch, 0.5)
            self.assertRaises(TypeError, batch, [0.5, False])
            value, missing = batch(iter([0.5, math.nan]))
            self.assertIsInstance(value, float)
            if batch == view.quantiles:
                self.assertIsNone(missing)
            else:
                self.assertTrue(math.isnan(missing))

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
        contracts = [put, call, put, ("put", 0)]
        self.assertEqual(e.prices(contracts), [e.price(*c) for c in contracts])
        self.assertEqual(e.prices([("call", -0.0)]), e.prices([("call", 0)]))
        self.assertEqual(e.prices([]), [])
        self.assertIn("contracts[0]", self.assert_invalid_input(e.prices, [("other", 100)]).message)

    def test_unavailable_and_invalid_queries(self):
        e = self.expiry
        for query in (e.iv, e.total_variance):
            self.assertIsNone(query(1e6))
            for strike in (0, -0.0, -1, math.inf, math.nan, math.ulp(0.0)):
                self.assertRaises(uf.InvalidInputError, query, strike)
        d = e.distribution
        for p in (0, 1, -0.1, math.nan):
            self.assertIsNone(d.quantile(p))
        for query in (d.cdf, d.prob_above, d.density):
            self.assertTrue(math.isnan(query(math.nan)))
        self.assertTrue(math.isnan(d.prob_between(0, math.nan)))

    def test_malformed_python_rows(self):
        for row in ((90, 1), {}, uf.call(90, "1", 2), uf.put(90, 1, 2, label=b"bad")):
            self.assertRaisesRegex(TypeError, r"quotes\[1\]", fit, [quotes[0], row])
        self.assertRaisesRegex(TypeError, r"contracts\[0\]", self.expiry.prices, [("call",)])

    def test_conversion_failures(self):
        class BrokenNumber:
            def __float__(self):
                raise RuntimeError("source unavailable")

        with self.assertRaisesRegex(RuntimeError, "source unavailable"):
            fit([uf.call(90, BrokenNumber(), 10.65)])
        self.assertRaises(OverflowError, self.expiry.prices, [("call", 10**1000)])

    def test_invalid_chain(self):
        for locator, kwargs in [
            ("expiries[0]", {"rows": []}),
            ("quotes[0]", {"rows": [uf.call(90, math.nan, 10.65)]}),
            ("quotes[2]", {"rows": quotes[:2] + [uf.call(95)]}),
            ("maturity", {"maturity": -90 / 365}),
            ("tick", {"tick": 0}),
        ]:
            error = self.assert_invalid_input(fit, **kwargs)
            self.assertIn(locator, error.message)
            self.assertEqual(error.causes, ())

    def test_error_indices_follow_input_order(self):
        expiry = chain["expiries"][0]
        expiries = [expiry, dict(expiry, maturity=0.1), expiry]
        error = self.assert_invalid_input(uf.unfold, dict(chain, expiries=expiries))
        self.assertEqual(error.expiry_indices, (0, 2))
        self.assertTrue(all(type(i) is int for i in error.expiry_indices))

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
            self.assertEqual(err.expiry_indices, ())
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
            self.assertRaises(TypeError, d.prob_between, 90, flag)
            self.assertRaises(TypeError, fit, tick=flag)
            self.assertRaises(TypeError, fit, maturity=flag)
            with self.assertRaisesRegex(TypeError, r"contracts\[1\]"):
                e.prices([("call", 100), ("put", flag)])
            self.assertRaises(TypeError, e.price, "put", flag)
            self.assertRaisesRegex(TypeError, r"strikes\[1\]", e.evaluate, [100, flag])
            for column in ("strike", "bid", "ask", "tick"):
                row = dict(quotes[0])
                row[column] = flag
                self.assertRaisesRegex(TypeError, r"quotes\[0\]", fit, [row])

    def test_row_containers(self):
        for bad in ("", b"", bytearray(), {}, {"bad": 1}):
            self.assertRaisesRegex(TypeError, "contracts", self.expiry.prices, bad)
            self.assertRaisesRegex(TypeError, "quotes", fit, bad)
        self.assertEqual(self.expiry.prices(iter(())), [])
        self.assertEqual(fit(iter(quotes)).surface.expiry(0).forward, self.expiry.forward)

    def test_first_invalid_contract_across_conversion_and_pricing(self):
        e = self.expiry
        for later in [("CALL", 100), ("put", False), ("call",), ("call", -3)]:
            err = self.assert_invalid_input(e.prices, [("put", 100), ("call", -2), later])
            self.assertIn("contracts[1]", err.message)
            self.assertEqual(err.expiry_indices, ())
            self.assertEqual(len(err.causes), 1)
            self.assertTrue(err.causes[0])
        with self.assertRaisesRegex(TypeError, r"contracts\[0\]"):
            e.prices([("call", True), ("put", -2)])
        err = self.assert_invalid_input(e.prices, [("put", math.ulp(0.0)), ("bad", 100)])
        self.assertIn("contracts[0]", err.message)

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
        self.assertEqual(result.diagnostics.n_quotes, 10)
        self.assertEqual(result.diagnostics.quote_fit.n_evaluated_quotes, 8)
        self.assertEqual(e.quoted_strike_range, (95, 110))
        d = e.distribution
        for view in (d, d.normalized(), d.log_returns()):
            self.assertTrue(0 < view.quoted_mass < 1)

    def test_invalid_spec_and_schema(self):
        spec = dict(chain["spec"], exercise="american", settlement="inverse")
        self.assert_invalid_input(uf.unfold, dict(chain, spec=spec))
        for path in [(), ("spec",), ("expiries", 0), ("expiries", 0, "quotes", 0)]:
            data = deepcopy(chain)
            row = data
            for key in path:
                row = row[key]
            row["typo"] = "unused"
            self.assertIn("typo", self.assert_invalid_input(uf.unfold, data).message)
        with self.assertRaisesRegex(TypeError, r"spec\.exercise"):
            uf.unfold(dict(chain, spec=dict(spec, exercise={"european": None})))
        with self.assertRaisesRegex(TypeError, "tick"):
            uf.unfold({"spec": chain["spec"], "expiries": []})

    def test_surface_lookup(self):
        surface = uf.unfold(chain).surface
        self.assertIsNone(surface.expiry_by_label(None))
        self.assertIsNone(surface.expiry_by_label(""))
        for i in (-1, 1, 2**128, False, 0.5, math.nan):
            self.assertIsNone(surface.expiry(i))
        self.assertIsNone(surface.expiry(0).label)
        surface.expiries.clear()
        self.assertEqual(len(surface.expiries), 1)
        self.assertEqual(surface.expiries[0].forward, surface.expiry(0).forward)

    def test_scalar_protocol(self):
        self.assertEqual(self.expiry.iv(Decimal("102.5")), self.expiry.iv(Fraction(205, 2)))

    def test_rate_curve_acceptance_and_validation(self):
        point = {"maturity": 0.5, "zero_rate": 0.2}
        base = uf.unfold(chain).surface.carry
        for empty in (None, []):
            self.assertEqual(uf.unfold(dict(chain, rate_curve=empty)).surface.carry, base)
        result = uf.unfold(dict(chain, rate_curve=iter([point])))
        confidence = result.diagnostics.confidence
        self.assertEqual(confidence.level, "investigate")
        self.assertIn("rate_disagreement", confidence.reasons)
        self.assertEqual(confidence.rate_disagreement, (0,))
        self.assertIsInstance(confidence.max_rate_gap_bp, float)
        for bad in ("not-a-list", point, 123, [dict(point, maturity=True)],
                    [dict(point, zero_rate=False)]):
            self.assertRaises(TypeError, uf.unfold, dict(chain, rate_curve=bad))
        extra = dict(chain, rate_curve=[dict(point, extra=1)])
        self.assertIn("extra", self.assert_invalid_input(uf.unfold, extra).message)
        spec = dict(chain["spec"], underlying="futures", premium_style="futures_style")
        self.assert_invalid_input(uf.unfold, dict(chain, spec=spec, rate_curve=[point]))
