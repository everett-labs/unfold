import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { checkNative, checkSummary, checkWasmGreeks, close, wasmAmountTolerance, WASM_FACTOR_TOLERANCE, WASM_IV_TOLERANCE } from "./limits.mjs";
import { comparePricing } from "./pricing.mjs";

export function nativeReference() {
  const native = JSON.parse(execFileSync("cargo", [
    "run", "--quiet", "--locked", "--release", "--example", "reference", "--", "--checks",
  ], { encoding: "utf8", cwd: fileURLToPath(new URL("../", import.meta.url)) }));
  for (const item of native.fixtures) {
    item.input = JSON.parse(readFileSync(new URL(`../../../fixtures/${item.file}`, import.meta.url))).input;
    // Check sorted expiry views, not accidental input order.
    item.input.expiries.reverse();
  }
  native.fixtures.push(...native.additional);
  delete native.additional;
  return native;
}

function snapshotCases(native) {
  const { input, pricing, values, strike, carry, restore, interpolatedVariance } = native;
  const expiries = [{ label: null, maturity: input.expiries[0].maturity, pricing, values, greeks: native.checks.greeks }];
  return [{ file: "Quick start", input, carry, restore, expiries, strike, interpolatedVariance }, ...native.fixtures];
}

export function variancePoints(item) {
  return item.interpolatedVariance.map(({ maturity, delivery }) => ({ maturity, delivery }));
}

export function snapshotInputs(native) {
  return snapshotCases(native).map(item => {
    const { input, expiries, restore, strike } = item;
    return {
      input, snapshot: structuredClone(restore.snapshot),
      strikes: expiries.map(e => strike ?? e.values.forward),
      points: expiries.map(e => e.pricing.point),
      variancePoints: variancePoints(item),
    };
  });
}

export function compareSnapshots(actual, native, runtime) {
  const cases = snapshotCases(native);
  assert.equal(actual.length, cases.length);
  cases.forEach(({ file, carry, expiries, restore, interpolatedVariance }, i) => {
    const label = runtime + " " + file;
    const { snapshot, ...queries } = actual[i];
    assert.deepEqual(snapshot, restore.snapshot, label + " snapshot");
    checkNative(queries, { carry, expiries, interpolatedVariance, audit: restore.audit, score: restore.score }, label);
  });
  assert.ok(actual.some(({ audit }) => audit.american_calendar?.comparisons > 0),
    runtime + " restored audits ran no American calendar comparisons");
  console.log(runtime, cases.length, "snapshot checks passed");
}

// Self-contained so the exact same JS cases run in Node and a browser.
export async function collect({ input, strike, fixtures, rejected, sparse, pricing, interpolationInputs, snapshots }) {
  const { init, unfold, surfaceFromSnapshot, auditSurface, scoreQuotes, call, put, UnfoldError } = await import("@everett-labs/unfold-js");
  await Promise.all([init(), init()]);
  function variance(e) {
    const f = e.forward();
    return {
      modelFreeVariance: e.modelFreeVariance(),
      modelFreeVarianceIn: {
        puts: e.modelFreeVarianceIn({ high: f }),
        central: e.modelFreeVarianceIn({ low: 0.9 * f, high: 1.1 * f }),
        full: e.modelFreeVarianceIn(),
      },
    };
  }
  function greeks(e, spec) {
    const bases = ["forward"];
    if (spec.settlement === "linear") {
      bases.push("discounted_forward");
      if (spec.underlying === "spot") bases.push("spot");
    }
    const f = e.forward();
    function sample(kind, delta, otm) {
      const result = {
        dual: { atm: e.dualGreeks(kind, f), otm: e.dualGreeks(kind, otm) },
      };
      for (const basis of bases) {
        const options = basis === "forward" ? undefined : { basis };
        const at = strike => ({
          black: e.blackGreeks(kind, strike, options),
          surface: e.surfaceGreeks(kind, strike, options),
        });
        result[basis] = {
          smile: e.smileAtDelta(kind, delta, options),
          strike: e.strikeForDelta(kind, delta, options),
          iv: e.ivAtDelta(kind, delta, options),
          atm: at(f),
          otm: at(otm),
        };
      }
      return result;
    }
    return {
      call: sample("call", 0.25, 1.025 * f),
      put: sample("put", -0.25, 0.975 * f),
    };
  }
  function values(e, k) {
    const forward = e.forward();
    const [call, put] = e.prices([["call", k], ["put", k]]);
    const d = e.distribution();
    return {
      variance: variance(e), forward, zeroRate: e.zeroRate(), atmIv: e.atmIv(), call, put, iv: e.iv(k),
      quotedStrikeRange: e.quotedStrikeRange(), quotedMass: d.quotedMass(),
      totalVariance: e.totalVariance(k), density: d.density(forward), cdf90: d.cdf(90),
      probAbove: d.probAbove(k), central: d.normalized().probBetween(0.9, 1.1),
      median: d.quantile(0.5),
    };
  }
  function queries(expiry, point) {
    function premiums(view, k) {
      const prices = view.prices([["call", k], ["put", k], ["call", k]]);
      if (prices[0] !== view.price("call", k) || prices[1] !== view.price("put", k) || prices[2] !== prices[0]) {
        throw Error("Batch prices differ from scalar queries");
      }
      return {
        prices,
        european: [view.europeanPrice("call", k), view.europeanPrice("put", k)],
        premium: [view.earlyExercisePremium("call", k), view.earlyExercisePremium("put", k)],
      };
    }
    const p = expiry.pricer({ min_tree_steps: 300 });
    const ratio = p.normalized();
    const tree = premiums(p, point.strike);
    const normalized = premiums(ratio, point.ratio);
    const log = premiums(ratio.logMoneyness(), point.log);
    const original = premiums(expiry, point.strike);
    if (p.price("put", point.strike) !== tree.prices[1] ||
        ratio.logMoneyness().normalized().price("call", point.ratio) !== normalized.prices[0] ||
        expiry.pricer().price("put", point.strike) !== original.prices[1]) {
      throw Error("Changing pricing views changed a previous result");
    }
    return {
      point, default: original, tree, normalized, log,
      discountFactor: expiry.discountFactor(), prepaidForward: expiry.prepaidForward(),
      impliedYield: expiry.impliedYield(), carrySource: expiry.carrySource(),
      atmTotalVariance: expiry.atmTotalVariance(), ivSmoothed: expiry.ivSmoothed(point.strike),
    };
  }
  function readSurface(surface, strikes, points, variancePoints) {
    return {
      carry: surface.carry(),
      interpolatedVariance: variancePoints.map(({ maturity, delivery }) => {
        const e = surface.interpolateExpiry(maturity, { delivery });
        return {
          maturity, delivery, variance: variance(e),
          atmIv: e.atmIv(), atmTotalVariance: e.atmTotalVariance(),
          totalVariance: e.totalVariance(1.025 * e.forward()),
        };
      }),
      expiries: surface.expiries().map((expiry, i) => ({
        label: expiry.label(), maturity: expiry.maturity(),
        pricing: queries(expiry, points[i]), values: values(expiry, strikes[i]),
        greeks: greeks(expiry, surface.spec()),
      })),
    };
  }
  if (snapshots) {
    return snapshots.map(({ input, snapshot, strikes, points, variancePoints }) => {
      const surface = surfaceFromSnapshot(snapshot);
      try {
        return {
          ...readSurface(surface, strikes, points, variancePoints), snapshot: surface.toSnapshot(),
          audit: auditSurface(surface, { chain: input }), score: scoreQuotes(surface, input),
        };
      } finally {
        surface.free();
      }
    });
  }
  const fit = unfold(input);
  const e = fit.surface.expiry(0);
  const d = e.distribution();
  const attempt = fn => {
    try {
      fn();
    } catch (err) {
      if (!(err instanceof UnfoldError)) throw err;
      return { kind: err.kind, message: err.message, causes: err.causes, expiry_indices: err.expiryIndices };
    }
    throw Error("Expected UnfoldError");
  };
  const fail = change => attempt(() => {
    const c = structuredClone(input);
    change(c, c.expiries[0].quotes);
    unfold(c).free();
  });
  const normalized = e.pricer().normalized();
  const log = e.pricer().logMoneyness();
  const listed = fit.surface.interpolateExpiry(e.maturity());
  const errors = {
    badBasis: attempt(() => e.blackGreeks("call", 1e100, { basis: "unknown" })),
    badEvaluateBasis: attempt(() => e.evaluate([], { fields: ["dual_gamma"], basis: "unknown" })),
    badKind: attempt(() => e.surfaceGreeks("CALL", strike)),
    badDelta: attempt(() => e.smileAtDelta("put", 0.25)),
    zeroDualStrike: attempt(() => listed.dualGreeks("call", 0)),
    zeroMaturity: attempt(() => fit.surface.carry().interpolate(0)),
    nanMaturity: attempt(() => fit.surface.interpolateExpiry(NaN)),
    pastLast: attempt(() => fit.surface.interpolateExpiry(e.maturity() + 1)),
    zeroSteps: attempt(() => e.pricer({ min_tree_steps: 0 })),
    oneStep: attempt(() => e.pricer({ min_tree_steps: 1 })),
    zeroSmoothed: attempt(() => e.ivSmoothed(0)),
    tinySmoothed: attempt(() => e.ivSmoothed(Number.MIN_VALUE)),
    badEuropean: attempt(() => e.europeanPrice("call", -1)),
    badPremium: attempt(() => e.earlyExercisePremium("put", NaN)),
    negativeRatio: attempt(() => normalized.price("call", -0.2)),
    ratioBatch: attempt(() => normalized.prices([["put", 1], ["call", -0.2], ["put", -5]])),
    logOverflow: attempt(() => log.europeanPrice("call", 1000)),
    logUnderflow: attempt(() => log.earlyExercisePremium("put", -1000)),
    logBatch: attempt(() => log.prices([["call", -0.1], ["put", Infinity]])),
    empty: fail(c => c.expiries = []),
    emptyExpiry: fail(c => c.expiries[0].quotes = []),
    noPairs: fail((c, q) => c.expiries[0].quotes = q.filter(x => x.kind === "call")),
    badTick: fail(c => c.tick = 0),
    crossed: fail((_, q) => q[4].bid = 4.01),
    missing: fail((_, q) => q[2] = call(95, null, null)),
    nonfinite: fail((_, q) => q[6].ask = NaN),
    duplicate: fail((_, q) => q.push(q[0])),
    sameMaturity: fail(c => c.expiries.push({ ...c.expiries[0], maturity: 0.1 }, c.expiries[0])),
    missingDeliveryAnchor: fail((c, q) => {
      c.spec.underlying = "futures";
      const [expiry] = c.expiries;
      const quotes = q.filter(x => x.kind === "call");
      c.expiries = [
        { ...expiry, maturity: 0.5, delivery: "A", quotes },
        { ...expiry, maturity: 0.1, delivery: "B" },
        { ...expiry, maturity: 0.75, delivery: "A", quotes },
      ];
    }),
    badSpec: fail(c => Object.assign(c.spec, { exercise: "american", settlement: "inverse" })),
    solver: fail(c => c.expiries[0].quotes = [call(1e200, 1, 2), put(1e200, 1, 2)]),
    negativeStrike: attempt(() => e.price("put", -1)),
    infiniteStrike: attempt(() => e.price("call", Infinity)),
    badBatch: attempt(() => e.prices([["call", 100], ["put", -2], ["call", -3]])),
    zeroIv: attempt(() => e.iv(0)),
    negativeZeroIv: attempt(() => e.iv(-0)),
    nanIv: attempt(() => e.iv(NaN)),
    badVariance: attempt(() => e.totalVariance(-1)),
    negativeVarianceLow: attempt(() => e.modelFreeVarianceIn({ low: -1 })),
    negativeVarianceHigh: attempt(() => listed.modelFreeVarianceIn({ high: -1 })),
    reversedVariance: attempt(() => e.modelFreeVarianceIn({ low: 110, high: 90 })),
    reversedListedVariance: attempt(() => listed.modelFreeVarianceIn({ low: 110, high: 90 })),
    tinyStrike: attempt(() => e.iv(Number.MIN_VALUE)),
  };
  // These malformed JS values have no typed equivalent in the Rust API.
  const boundary = {
    badSteps: attempt(() => e.pricer({ min_tree_steps: true })),
    fractionalSteps: attempt(() => e.pricer({ min_tree_steps: 2.25 })),
    negativeSteps: attempt(() => e.pricer({ min_tree_steps: -1 })),
    overflowSteps: attempt(() => e.pricer({ min_tree_steps: 2 ** 32 })),
    invalidLayout: attempt(() => e.pricer({ min_tree_steps: 2 ** 32 - 1 })),
    misspelledSteps: attempt(() => e.pricer({ minTreeSteps: 300 })),
    badPricerKind: attempt(() => log.prices([["call", 0], ["other", 0.4]])),
    mixedRatioBatch: attempt(() => normalized.prices([["put", 1], ["call", -0.2], ["put", false]])),
    badKind: attempt(() => e.prices([["put", 95], ["other", 100]])),
    badPair: attempt(() => e.prices([["call", 95], ["put"]])),
    badPriceType: attempt(() => e.prices([["call", "95"]])),
    scalar: attempt(() => e.evaluate(100)),
    object: attempt(() => e.evaluate({})),
    badGridType: attempt(() => e.evaluate([100, "90"])),
    badGridValue: attempt(() => e.evaluate(Float64Array.of(100, 0, -1))),
    positional: fail((_, q) => q[2] = [95, "call", 6.77, 6.87, null, null]),
    stringBid: fail((_, q) => q[4].bid = "3.90"),
    booleanBid: fail((_, q) => q[4].bid = true),
    booleanStrike: attempt(() => e.iv(true)),
    mapKind: attempt(() => e.price({ call: null }, 100)),
    mapExercise: fail(c => c.spec.exercise = { european: null }),
    binaryLabel: fail(c => c.expiries[0].label = new TextEncoder().encode("90D")),
    unknownField: fail((_, q) => q[0].bid_price = 10.55),
    mixedBatch: attempt(() => e.prices([["call", 100], ["put", -2], ["other", 95]])),
    mixedGrid: attempt(() => e.evaluate([100, 0, false])),
    unknownColumn: attempt(() => e.evaluate([100], { fields: ["iv", "calls"] })),
    duplicateColumn: attempt(() => e.evaluate([], { fields: ["iv", "iv"] })),
    strikeColumn: attempt(() => e.evaluate([], { fields: ["strike"] })),
    stringFields: attempt(() => e.evaluate([], { fields: "iv" })),
    misspelledOption: attempt(() => e.evaluate([], { field: ["iv"] })),
    badSelectedPoint: attempt(() => e.evaluate([100, 0], { fields: ["call"] })),
    tinySelectedPoint: attempt(() => e.evaluate([100, Number.MIN_VALUE], { fields: ["density"] })),
    emptyFieldsBadPoint: attempt(() => e.evaluate([100, 0], { fields: [] })),
  };
  if (fit.surface.expiryByLabel(null) !== null) throw Error("Null label matched an unlabelled expiry");
  if (e.evaluate([]).iv.length !== 0) throw Error("Empty evaluation must have empty columns");
  const view = d.normalized().condition({ low: 0.9, high: 1.1 }).logReturns();
  const m = view.moments();
  const grid = [0.05, -0.03, 0.05];
  const edges = {
    statistics: [view.mean(), view.mode(), m.mean, m.variance, m.skewness, m.excess_kurtosis,
      ...view.densities(grid), ...view.cdfs(grid), ...view.probsAbove(grid), ...view.quantiles(grid)],
    smoothedWing: e.ivSmoothed(1),
    ratioZeroPrices: normalized.prices([["call", 0], ["put", 0]]),
    logAtForward: log.price("put", 0),
    zeroPrices: e.prices([["call", 0], ["put", 0]]),
    repeats: e.prices([["put", 100], ["call", 95], ["put", 100]]),
    farIv: e.iv(1), farVariance: e.totalVariance(1),
    quantiles: [0, 1, -1, NaN].map(p => d.quantile(p)),
    tails: [d.cdf(-1), d.cdf(Infinity), d.probAbove(-Infinity), d.density(0), d.probBetween(102, 99)],
    rightTail: d.probAbove(400),
    nan: [d.cdf(NaN), d.density(NaN), d.probAbove(NaN), d.probBetween(1, NaN)].map(Number.isNaN),
    normalized: [d.normalized().cdf(1), d.normalized().density(1), d.normalized().quantile(0.8)],
    log: [d.logReturns().cdf(0), d.logReturns().density(0), d.logReturns().quantile(0.8)],
  };
  function plot(expiry) {
    const strikes = Float64Array.from({ length: 401 }, (_, i) => 75 + i / 8);
    const grid = expiry.evaluate(strikes);
    const smile = expiry.evaluate(strikes, { fields: ["iv", "density"] });
    if (Object.keys(grid).join() !== "strike,call,put,iv,density" ||
        Object.keys(smile).join() !== "strike,iv,density") throw Error("Unexpected evaluation columns");
    return Array.from(strikes, (k, i) => {
      if (grid.strike[i] !== k || smile.strike[i] !== k ||
          grid.iv[i] !== smile.iv[i] || grid.density[i] !== smile.density[i]) {
        throw Error("Selected columns do not match the default evaluation");
      }
      return [grid.call[i], grid.put[i], grid.iv[i], grid.density[i]];
    });
  }
  function checkFields(expiry, points) {
    const fields = ["prob_above", "total_variance", "cdf", "iv", "density", "put", "call"];
    const table = expiry.evaluate(points, { fields });
    if (Object.keys(table).join() !== ["strike", ...fields].join()) throw Error("Column order changed");
    const dist = expiry.distribution();
    for (const [i, k] of points.entries()) {
      const expected = {
        strike: k, call: expiry.price("call", k), put: expiry.price("put", k), iv: expiry.iv(k),
        density: dist.density(k), cdf: dist.cdf(k), prob_above: dist.probAbove(k),
        total_variance: expiry.totalVariance(k),
      };
      for (const [field, value] of Object.entries(expected)) {
        if (table[field][i] !== value) throw Error(`evaluate ${field}[${i}] differs from scalar query`);
      }
    }
  }
  checkFields(e, [102.5, 1, 400, 102.5]);
  checkFields(e, []);
  const onlyStrikes = e.evaluate([100, 101], { fields: [] });
  if (Object.keys(onlyStrikes).join() !== "strike" || onlyStrikes.strike.join() !== "100,101") {
    throw Error("Empty field selection should preserve strikes");
  }
  const changed = structuredClone(input);
  changed.expiries[0].quotes[4] = call(100, 4.30, 4.40);
  const edited = unfold(changed);
  const config = {
    quote_selection: "otm_only", run_audit: false,
    spline: { max_intervals: 16, anchor_weight: 2 },
  };
  const first = unfold(input, { config });
  const next = unfold(changed, { config, anchor: first.surface });
  first.free();
  function interpolation({ spot, futures }) {
    const spotFit = unfold(spot);
    const futuresFit = unfold(futures);
    try {
      const curve = spotFit.surface.carry();
      const [event] = curve.dividends;
      const between = (event.earliest + event.estimated_time) / 2;
      function sample(t, dividends) {
        const carry = curve.interpolate(t, { dividends });
        const view = spotFit.surface.interpolateExpiry(t, { dividends });
        for (const [key, value] of Object.entries(carry)) {
          if (view.carry()[key] !== value) throw Error("Interpolated carry mismatch: " + key);
        }
        const d = view.distribution();
        const log = d.logReturns().condition({ low: -0.05, high: 0.1 });
        return {
          greeks: greeks(view, spotFit.surface.spec()),
          carry, call: view.europeanPrice("call", 100), put: view.europeanPrice("put", 100),
          iv: view.iv(100), mean: d.mean(), moments: d.moments(), mode: d.mode(),
          cdf: d.cdf(100), median: d.quantile(0.5), quotedMass: d.quotedMass(),
          logMean: log.mean(), logCdf: log.cdf(0),
        };
      }
      const t = futuresFit.surface.carry().maturities[1];
      const options = { delivery: "A" };
      const view = futuresFit.surface.interpolateExpiry(t, options);
      const rejected = delivery => ({
        carry: attempt(() => futuresFit.surface.carry().interpolate(t, { delivery })),
        expiry: attempt(() => futuresFit.surface.interpolateExpiry(t, { delivery })),
      });
      return {
        smooth: sample(between, "smooth"),
        discrete: sample(between, "discrete_at_estimated_time"),
        short: sample(curve.maturities[0] / 2),
        futures: {
          greeks: greeks(view, futuresFit.surface.spec()),
          unsupportedBasis: attempt(() => view.blackGreeks("call", 1e100, { basis: "spot" })),
          unsupportedEvaluateBasis: attempt(() => futuresFit.surface.expiry(0).evaluate([], {
            fields: ["black_call_delta"], basis: "spot",
          })),
          delivery: view.delivery(), carry: futuresFit.surface.carry().interpolate(t, options),
          expiry: view.carry(), missing: rejected(), unknown: rejected("unknown"),
        },
      };
    } finally {
      spotFit.free();
      futuresFit.free();
    }
  }
  function summary(f) {
    return {
      spec: f.surface.spec(), quote_selection: f.surface.quoteSelection(),
      status: f.diagnostics.solver_status, passed: f.audit.passed,
      quotes: f.diagnostics.n_quotes, evaluated: f.diagnostics.quote_fit.n_evaluated_quotes,
    };
  }
  const scenarioResults = fixtures.map(({ input, expiries, interpolatedVariance }) => {
    const f = unfold(input);
    try {
      for (const expiry of f.surface.expiries()) {
        checkFields(expiry, [expiry.forward()]);
        if (expiry.label() !== null && f.surface.expiryByLabel(expiry.label()) !== expiry) {
          throw Error("Exact label did not locate the expected expiry");
        }
      }
      return {
        ...summary(f),
        ...readSurface(f.surface, expiries.map(e => e.values.forward),
          expiries.map(e => e.pricing.point), interpolatedVariance),
      };
    } finally {
      f.free();
    }
  });
  function evaluate(fields, basis) {
    const table = e.evaluate([1, strike, 400, strike], { fields, basis });
    return Object.fromEntries(Object.entries(table).map(([k, v]) => [k, Array.from(v)]));
  }
  const result = {
    interpolation: interpolation(interpolationInputs),
    carry: fit.surface.carry(), pricing: queries(e, pricing.point),
    sparse: sparse.map(({ input }) => {
      const f = unfold(input);
      try { return f.surface.carry(); } finally { f.free(); }
    }),
    rejected: rejected.map(({ spec }) => fail(c => { c.spec = spec; })),
    selected: evaluate(["prob_above", "total_variance", "cdf", "iv"]),
    oneSided: [call(90, 10.55), put(90, null, 0.75, { label: "90P", tick: 0.01 })],
    values: values(e, strike), ...summary(fit),
    checks: {
      greeks: greeks(e, fit.surface.spec()),
      greekGrid: evaluate(["black_call_delta", "black_put_theta", "sticky_moneyness_put_delta", "dual_gamma"], "spot"),
      greekWings: {
        black: e.blackGreeks("call", 1e100),
        smile: e.smileAtDelta("call", 1e-300),
        strike: e.strikeForDelta("call", 1e-300),
        iv: e.ivAtDelta("call", 1e-300),
      },
      overrides: {
        audit: next.audit,
        standalone: auditSurface(next.surface).shape,
        selected: next.diagnostics.quote_fit.n_evaluated_quotes,
        price: next.surface.expiry(0).price("call", strike),
        score: scoreQuotes(fit.surface, changed),
        relaxed: scoreQuotes(fit.surface, changed, { tol_ticks: 100 }),
      },
      errors, boundary, edges, edited: values(edited.surface.expiry(0), strike), editedSummary: summary(edited),
      plots: [plot(e), plot(edited.surface.expiry(0))],
    },
    fixtures: scenarioResults,
  };
  next.free();
  edited.free();
  fit.free();
  return result;
}

function compareInterpolation(actual, expected, path = "interpolation") {
  if (path.endsWith(".greeks")) {
    checkWasmGreeks(actual, expected, path);
  } else if (expected && typeof expected === "object") {
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), path);
    for (const [key, value] of Object.entries(expected)) {
      compareInterpolation(actual[key], value, path + "." + key);
    }
  } else if (typeof expected !== "number" || /\.maturity$/.test(path)) {
    assert.equal(actual, expected, path);
  } else if (/\.(iv|atmIv)$/.test(path)) {
    close(actual, expected, path, WASM_IV_TOLERANCE);
  } else if (/\.(discount_factor|zero_rate|implied_yield)$/.test(path)) {
    close(actual, expected, path, WASM_FACTOR_TOLERANCE);
  } else {
    close(actual, expected, path, wasmAmountTolerance(expected));
  }
}

export function compare(actual, native) {
  compareInterpolation(actual.interpolation, native.interpolation);
  assert.notEqual(actual.interpolation.smooth.carry.forward, actual.interpolation.discrete.carry.forward);
  for (const key of ["smooth", "discrete", "short"]) assert.equal(actual.interpolation[key].quotedMass, null);
  checkSummary(actual, native.summary, "Quick start");
  checkWasmGreeks(actual.checks.greeks, native.checks.greeks, "Quick start Greeks");
  assert.equal(native.checks.greekGrid.black_call_delta[0], null);
  assert.equal(native.checks.greekGrid.black_put_theta[0], null);
  checkWasmGreeks(actual.checks.greekGrid, native.checks.greekGrid, "Quick start Greek columns");
  assert.deepEqual(native.checks.greekWings, { black: null, smile: null, strike: null, iv: null });
  assert.deepEqual(actual.checks.greekWings, native.checks.greekWings);
  checkSummary(actual.checks.editedSummary, native.checks.editedSummary, "Edited quotes");
  const overrides = actual.checks.overrides;
  const expected = native.checks.overrides;
  assert.equal(overrides.audit, expected.audit);
  assert.equal(overrides.selected, expected.selected);
  close(overrides.price, expected.price, "Anchored call");
  for (const name of ["standalone", "score", "relaxed"]) {
    for (const [field, value] of Object.entries(expected[name])) {
      close(overrides[name][field], value, name + "." + field, name === "standalone" ? WASM_FACTOR_TOLERANCE : wasmAmountTolerance(value));
    }
  }
  assert.deepEqual(actual.checks.errors, native.checks.errors);
  assert.deepEqual(actual.checks.errors.missingDeliveryAnchor.expiry_indices, [0, 2]);
  assert.equal(native.rejected.length, 9);
  assert.deepEqual(actual.rejected, native.rejected.map(item => item.error));
  const { boundary } = actual.checks;
  const paths = {
    badSteps: "min_tree_steps", fractionalSteps: "min_tree_steps", negativeSteps: "min_tree_steps",
    overflowSteps: "min_tree_steps", invalidLayout: "american.min_tree_steps",
    misspelledSteps: "pricer options", badPricerKind: "contracts[1]", mixedRatioBatch: "contracts[1]",
    badKind: "contracts[1]", badPair: "contracts[1]", badPriceType: "contracts[0]",
    scalar: "strikes", object: "strikes", badGridType: "strikes[1]", badGridValue: "strikes[1]",
    positional: "expiries[0].quotes[2]", stringBid: "expiries[0].quotes[4].bid",
    booleanBid: "expiries[0].quotes[4].bid",
    mapKind: "kind", mapExercise: "spec.exercise", binaryLabel: "expiries[0].label",
    mixedBatch: "contracts[1]", mixedGrid: "strikes[1]",
    unknownColumn: "fields[1]", duplicateColumn: "fields[1]", strikeColumn: "fields[0]",
    stringFields: "fields", misspelledOption: "evaluate options", badSelectedPoint: "strikes[1]",
    tinySelectedPoint: "strikes[1]", emptyFieldsBadPoint: "strikes[1]",
  };
  for (const [name, path] of Object.entries(paths)) {
    const err = boundary[name];
    assert.equal(err.kind, "InvalidInput");
    assert.ok(err.message.startsWith(path), err.message);
  }
  assert.equal(boundary.booleanStrike.kind, "InvalidInput");
  assert.match(boundary.booleanStrike.message, /\S/);
  assert.equal(boundary.unknownField.kind, "InvalidInput");
  assert.ok(boundary.unknownField.message.includes("bid_price"), boundary.unknownField.message);
  for (const [name, source] of [["badGridValue", "zeroIv"], ["tinySelectedPoint", "tinyStrike"]]) {
    const { causes } = boundary[name];
    assert.equal(causes.length, 1, name);
    assert.ok(causes[0].includes(native.checks.errors[source].message), causes[0]);
  }
  assert.deepEqual(boundary.mixedRatioBatch, native.checks.errors.ratioBatch);
  assert.deepEqual(boundary.mixedBatch, native.checks.errors.badBatch);
  assert.deepEqual(boundary.mixedGrid, boundary.badGridValue);
  assert.deepEqual(boundary.badSelectedPoint, boundary.badGridValue);
  assert.deepEqual(boundary.emptyFieldsBadPoint, boundary.badGridValue);
  for (const [name, expected] of Object.entries(native.checks.edges)) {
    const result = actual.checks.edges[name];
    if (Array.isArray(expected)) {
      assert.equal(result.length, expected.length);
      expected.forEach((x, i) => close(result[i], x, `${name}[${i}]`, wasmAmountTolerance(x)));
    } else close(result, expected, name, name === "smoothedWing" ? 1e-6 : 1e-7);
  }
  // The analytic right tail remains positive even when 1 - cdf rounds to zero.
  assert.ok(Math.abs(actual.checks.edges.rightTail / native.checks.edges.rightTail - 1) < 1e-4);
  for (const [scenario, points] of native.checks.plots.entries()) {
    const plot = actual.checks.plots[scenario];
    assert.equal(plot.length, points.length);
    points.forEach((point, i) => point.forEach((expected, j) => {
      const value = plot[i][j];
      const k = 75 + i / 8;
      // Separately bound extrapolation outside the five quoted strikes.
      const tolerance = (k < 90 || k > 110) && j !== 3 ? 1e-6 : 1e-7;
      close(value, expected, `plot ${scenario} strike ${k} column ${j}`, tolerance);
    }));
  }
  function valueLimits(values) {
    return {
      median: wasmAmountTolerance(values.median),
      forward: wasmAmountTolerance(values.forward),
      zeroRate: WASM_FACTOR_TOLERANCE,
    };
  }
  const quickstart = valueLimits(native.values);
  const edited = valueLimits(native.checks.edited);
  for (const [name, rust] of Object.entries(native.values)) {
    close(actual.values[name], rust, name, quickstart[name]);
    close(actual.checks.edited[name], native.checks.edited[name], `edited ${name}`, edited[name]);
  }
  assert.equal(actual.fixtures.length, native.fixtures.length);
  comparePricing(actual, native);
  let count = 0;
  let interpolated = 0;
  for (const [i, { file, expiries, input }] of native.fixtures.entries()) {
    const result = actual.fixtures[i];
    checkSummary(result, native.fixtures[i], file);
    interpolated += result.interpolatedVariance.length;
    compareInterpolation(result.interpolatedVariance, native.fixtures[i].interpolatedVariance, file + ".interpolatedVariance");
    assert.equal(result.expiries.length, expiries.length, file);
    for (const [j, { label, maturity, values, greeks }] of expiries.entries()) {
      count++;
      const e = result.expiries[j];
      assert.equal(e.label, label, file);
      assert.equal(e.maturity, maturity, file);
      checkWasmGreeks(e.greeks, greeks, `${file}[${j}].greeks`);
      // Fixture scales range from FX to BTC. Use premium ticks for prices,
      // decimal volatility for IV, and relative bounds for scale-dependent units.
      const tolerance = {
        ...valueLimits(values),
        call: input.tick / 100, put: input.tick / 100,
        atmIv: WASM_IV_TOLERANCE, iv: WASM_IV_TOLERANCE,
        density: 1e-5 * Math.max(1, values.density),
        cdf90: 1e-6, probAbove: 1e-6, central: 1e-6, quotedMass: 1e-6,
      };
      for (const [key, value] of Object.entries(values)) {
        close(e.values[key], value, `${file}[${j}].${key}`, tolerance[key]);
      }
    }
  }
  const specs = new Set(actual.fixtures.map(item => JSON.stringify(item.spec)));
  assert.equal(specs.size, 7, "All supported contract combinations should be covered");
  console.log(`Wasm passed against Rust ${native.target} · ${count} expiries · ${interpolated} interpolated variance queries · ${Object.keys(native.checks.errors).length} Rust errors · ${Object.keys(boundary).length} input checks`);
}
