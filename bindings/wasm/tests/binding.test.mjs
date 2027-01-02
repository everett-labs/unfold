import assert from "node:assert/strict";
import { test } from "node:test";
import { auditSurface, scoreQuotes, call, init, put, surfaceFromSnapshot, unfold, UnfoldError } from "@everett-labs/unfold-js";
import { close } from "./limits.mjs";
import { nativeReference, collect, compare } from "./parity.mjs";

const native = nativeReference();
const { input } = native;
const invalidInput = err => err instanceof UnfoldError && err.kind === "InvalidInput";
const fixture = file => native.fixtures.find(x => x.file === file).input;
const margin = fixture("syn_futures_style_margin.json");
const inverse = fixture("syn_crypto_inverse_pure.json");
const unsupported = err => invalidInput(err) && err.message === native.interpolation.futures.unsupportedBasis.message;
const american = fixture("syn_american_discrete_div.json");

async function fitFor(t, chain = input) {
  await init();
  const fit = unfold(chain);
  t.after(fit.free);
  return fit;
}

test("explicit initialization, native Rust parity and recovery from errors", async () => {
  assert.throws(() => unfold(input), err => err.constructor === Error && /init/.test(err.message));
  const actual = await collect(native);
  compare(actual, native);
});

test("error indices are frozen input positions, empty for whole-chain and query errors", async t => {
  const fit = await fitFor(t);
  const indices = expected => err => {
    assert.ok(invalidInput(err));
    assert.deepEqual(err.expiryIndices, expected);
    assert.ok(Object.isFrozen(err.expiryIndices));
    return true;
  };
  const [expiry] = input.expiries;
  const expiries = [expiry, { ...expiry, maturity: 0.1 }, expiry];
  assert.throws(() => unfold({ ...input, expiries }), indices([0, 2]));
  assert.throws(() => unfold({ ...input, tick: 0 }), indices([]));
  assert.throws(() => fit.surface.expiry(0).iv(-1), indices([]));
});

test("borrowed views share a lifetime, copied results survive free and memory growth", async () => {
  await init();
  const f = unfold(input);
  const e = f.surface.expiry(0);
  const d = e.distribution();
  const strikes = Float64Array.of(1, 100, 102.5, 100);
  const grid = e.evaluate(strikes);
  assert.deepEqual(Object.keys(grid), ["strike", "call", "put", "iv", "density"]);
  assert.deepEqual(grid.strike, strikes);
  assert.notEqual(grid.strike.buffer, strikes.buffer);
  assert.ok(grid.call instanceof Float64Array);
  assert.ok(grid.put instanceof Float64Array);
  assert.ok(Array.isArray(grid.iv));
  assert.equal(grid.call[1], e.price("call", 100));
  assert.ok(grid.density instanceof Float64Array);
  assert.equal(grid.iv[0], null);
  assert.equal(e.evaluate(new Float64Array(32_768).fill(100)).iv.at(-1), grid.iv[1]);
  assert.deepEqual(e.prices([]), []);
  assert.equal(f.surface.expiryByLabel("missing"), null);
  for (const i of [-1, 0.5, NaN, 1, 2**32]) assert.equal(f.surface.expiry(i), null);
  assert.equal(e.label(), null);
  close(e.maturity(), 90 / 365, "maturity", 1e-12);
  assert.equal(f.diagnostics.n_quotes, 10);
  const { probe_ms, total_ms } = f.diagnostics.timing;
  assert.ok(probe_ms >= 0 && probe_ms <= total_ms);
  f.free();
  f.free();
  for (const query of [() => f.surface.expiry(0), e.forward, e.quotedStrikeRange,
                       d.quotedMass, () => d.cdf(90), () => e.evaluate([])]) {
    assert.throws(query, ReferenceError);
  }
  assert.ok(Math.abs(grid.call[2] - native.values.call) < 1e-7);
});

test("fit overrides reject unknown fields and lossy integer conversions", async () => {
  await init();
  for (const typo of [0, undefined]) {
    const unknown = { typo };
    for (const config of [unknown, { carry: unknown }, { american: unknown }, { spline: unknown }]) {
      assert.throws(() => unfold(input, { config }), invalidInput);
    }
  }
  unfold(input, { config: {
    run_audit: undefined, carry: { max_rate: undefined },
    american: { min_tree_steps: undefined }, spline: { solver_tol: undefined },
  } }).free();
  for (const max_cal_refinements of [NaN, Infinity, -1, 0.5, 2 ** 32, Number.MAX_SAFE_INTEGER, true]) {
    assert.throws(() => unfold(input, { config: { spline: { max_cal_refinements } } }), invalidInput);
  }
  for (const max_cal_refinements of [0, -0, 2 ** 32 - 1]) {
    unfold(input, { config: { spline: { max_cal_refinements } } }).free();
  }
});

test("standalone reports accept zero and reject negative or nonfinite tolerances", async t => {
  const { surface } = await fitFor(t);
  const fit = await fitFor(t, american);
  assert.deepEqual(auditSurface(fit.surface, { chain: american }), fit.audit);
  assert.ok(fit.audit.american_calendar.comparisons > 0);
  const bare = auditSurface(fit.surface, { tol: 0, american_tol: 1 });
  assert.equal(bare.american_calendar.comparisons, 0);
  assert.equal(bare.american_calendar.tolerance, 1);
  assert.equal(bare.shape.tolerance, 0);
  // Place the bid half the default slack above the fitted price.
  const bid = surface.expiry(0).price("call", 100) + input.tick * 5e-5;
  const probe = structuredClone(input);
  probe.expiries[0].quotes = [call(100, bid, bid + input.tick)];
  assert.equal(scoreQuotes(surface, probe).inside_spread_pct, 100);
  assert.equal(scoreQuotes(surface, probe, { tol_ticks: 0 }).inside_spread_pct, 0);
  for (const value of [-1, NaN, Infinity]) {
    assert.throws(() => auditSurface(surface, { tol: value }), invalidInput);
    assert.throws(() => auditSurface(surface, { american_tol: value }), invalidInput);
    assert.throws(() => scoreQuotes(surface, input, { tol_ticks: value }), invalidInput);
  }
});

test("only live surfaces with matching specs and a positive weight can anchor fits", async () => {
  await init();
  const fit = unfold(input);
  const config = { spline: { anchor_weight: 1 } };
  const other = { ...input, spec: { ...input.spec, exercise: "american" } };
  assert.throws(() => unfold(input, { anchor: fit.surface }), invalidInput);
  assert.throws(() => unfold(other, { config, anchor: fit.surface }), invalidInput);
  const operations = [
    anchor => unfold(input, { config, anchor }),
    surface => auditSurface(surface),
    surface => scoreQuotes(surface, input),
  ];
  for (const run of operations) assert.throws(() => run({ ...fit.surface }), invalidInput);
  fit.free();
  for (const run of operations) assert.throws(() => run(fit.surface), ReferenceError);
});

test("futures deliveries survive sorting and select independent views", async t => {
  const chain = structuredClone(native.interpolationInputs.futures);
  [chain.expiries[0], chain.expiries[1]] = [chain.expiries[1], chain.expiries[0]];
  const { surface } = await fitFor(t, chain);
  assert.deepEqual(surface.expiries().map(e => e.delivery()), ["A", "B", "A"]);
  assert.deepEqual(surface.carry().deliveries, ["A", "B", "A"]);
  const maturity = surface.carry().maturities[1];
  const a = surface.interpolateExpiry(maturity, { delivery: "A" });
  const b = surface.interpolateExpiry(maturity, { delivery: "B" });
  assert.equal(a.delivery(), "A");
  assert.notEqual(a.forward(), b.forward());
  assert.equal(a.distribution().quotedMass(), null);
  assert.ok(b.distribution().quotedMass() > 0);
  for (const delivery of [" ", 42]) {
    chain.expiries[0].delivery = delivery;
    assert.throws(() => unfold(chain), err => invalidInput(err) && /delivery/.test(err.message));
  }
});

test("typed helpers, one-sided quotes, labels, missing fields and unknown variants", async () => {
  await init();
  const c = structuredClone(input);
  delete c.spec.premium_style;
  c.expiries[0].label = "90天合约";
  c.expiries[0].quotes[0] = call(90, 10.55);
  c.expiries[0].quotes[1] = put(90, null, 0.75, { tick: 0.01, label: "90P" });
  assert.deepEqual(c.expiries[0].quotes[1], {
    kind: "put", strike: 90, bid: null, ask: 0.75, tick: 0.01, label: "90P",
  });
  const fit = unfold(c);
  const spec = fit.surface.spec();
  assert.equal(spec.premium_style, "upfront");
  assert.equal(fit.surface.toSnapshot().spec.premium_style, "upfront");
  spec.exercise = "american";
  assert.equal(fit.surface.spec().exercise, "european");
  assert.equal(fit.surface.quoteSelection(), "all");
  const e = fit.surface.expiryByLabel("90天合约");
  const range = e.quotedStrikeRange();
  assert.deepEqual(range, [95, 110]);
  range[0] = 90;
  assert.deepEqual(e.quotedStrikeRange(), [95, 110]);
  const d = e.distribution();
  const mass = d.probBetween(95, 110);
  for (const view of [d, d.normalized(), d.logReturns()]) close(view.quotedMass(), mass, "quoted mass");
  assert.equal(e.label(), "90天合约");
  assert.equal(fit.surface.expiryByLabel("90天合約"), null);
  assert.throws(() => call(90, 1, 2, { kind: "put" }), invalidInput);
  assert.throws(() => unfold({ ...c, extra: 0 }), invalidInput);
  assert.throws(() => unfold({ ...c, tick: "0.01" }), invalidInput);
  assert.throws(() => unfold({ ...c, tick: undefined }), invalidInput);
  assert.throws(() => e.iv("100"), invalidInput);
  assert.throws(() => e.price(0, 100), invalidInput);
  assert.throws(() => e.price("CALL", 100), invalidInput);
  assert.throws(() => e.evaluate([100, 0]), invalidInput);
  fit.free();
});

test("interpolation validates own options and keeps dividend policies independent", async t => {
  const { surface } = await fitFor(t, native.interpolationInputs.spot);
  const curve = surface.carry();
  const [{ estimated_time: time }] = curve.dividends;
  const last = curve.maturities.at(-1);
  for (const query of [curve.interpolate, surface.interpolateExpiry]) {
    query(last, { delivery: null, dividends: "smooth" });
    for (const maturity of ["0.1", 0, NaN, last + Number.EPSILON]) {
      assert.throws(() => query(maturity), invalidInput);
    }
    for (const options of [
      { typo: undefined }, { [Symbol("x")]: 1 }, Object.defineProperty({}, "hidden", { value: 1 }),
      { delivery: 1 }, { dividends: null }, { dividends: "step" },
    ]) {
      assert.throws(() => query(time, options), invalidInput);
    }
  }

  const inherited = Object.create({ dividends: "discrete_at_estimated_time" });
  const smooth = surface.interpolateExpiry(time);
  assert.equal(curve.interpolate(time, inherited).forward, curve.interpolate(time).forward);
  assert.equal(surface.interpolateExpiry(time, inherited).forward(), smooth.forward());
  const discrete = surface.interpolateExpiry(time, { dividends: "discrete_at_estimated_time" });
  assert.ok(smooth.forward() > discrete.forward());
  assert.ok(smooth.europeanPrice("call", 100) > discrete.europeanPrice("call", 100));
  assert.throws(() => smooth.europeanPrice("CALL", 100), invalidInput);
  assert.throws(() => smooth.europeanPrice("put", "100"), invalidInput);
  assert.throws(() => smooth.iv("100"), invalidInput);
  assert.ok(smooth.iv(100) > 0);
  assert.equal(smooth.totalVariance(1e100), null);
  for (const strike of ["100", 100n, 0, -1, NaN, Infinity, Number.MIN_VALUE]) {
    assert.throws(() => smooth.totalVariance(strike), invalidInput);
  }
});

test("interpolation rechecks the fit after reading options", async t => {
  for (const select of [s => s.carry().interpolate, s => s.interpolateExpiry]) {
    const fit = await fitFor(t);
    const query = select(fit.surface);
    const options = { get delivery() { fit.free(); return null; } };
    assert.throws(() => query(input.expiries[0].maturity, options), ReferenceError);
  }
});

test("immutable carry snapshots outlive the fit, borrowed views share its lifetime", async t => {
  const fit = await fitFor(t, american);
  const e = fit.surface.expiry(2);
  const carry = fit.surface.carry();
  const source = e.carrySource();
  const before = structuredClone(carry);
  const time = carry.maturities[0] / 2;
  const point = carry.interpolate(time);
  const interp = fit.surface.interpolateExpiry(time);
  const copied = interp.carry();
  const short = interp.distribution();
  const conditioned = short.logReturns().condition({ low: 0 });
  assert.throws(() => { point.forward = 0; }, TypeError);
  assert.throws(() => { copied.forward = 0; }, TypeError);
  const k = 105;
  const defaultPremium = e.earlyExercisePremium("put", k);
  const coarse = e.pricer({ min_tree_steps: 2 });
  const p = e.pricer({ min_tree_steps: 300 });
  const log = p.logMoneyness();
  const dist = e.distribution();
  assert.ok(carry.dividends.length > 0);
  assert.equal(source, carry.sources[2]);
  assert.throws(() => { carry.forwards[2] = 0; }, TypeError);
  assert.throws(() => { carry.dividends[0].estimated_cash = 0; }, TypeError);
  assert.throws(() => { source.kind = "public_forward"; }, TypeError);
  assert.throws(() => { carry.spot = 0; }, TypeError);
  assert.throws(() => carry.labels.pop(), TypeError);
  const coarsePremium = coarse.earlyExercisePremium("put", k);
  const premium = p.earlyExercisePremium("put", k);
  assert.ok(coarsePremium > 0 && premium > 0);
  assert.notEqual(coarsePremium, defaultPremium);
  assert.notEqual(coarsePremium, premium);
  assert.equal(e.earlyExercisePremium("put", k), defaultPremium);
  assert.equal(e.pricer().earlyExercisePremium("put", k), defaultPremium);
  const another = await fitFor(t, american);
  fit.free();
  fit.free();
  for (const query of [
    () => carry.interpolate(time), () => fit.surface.interpolateExpiry(time),
    interp.carry, interp.delivery, interp.maturity, interp.forward, interp.discountFactor,
    interp.prepaidForward, interp.zeroRate, interp.impliedYield, interp.distribution,
    () => interp.europeanPrice("put", k), () => interp.iv(k),
    interp.atmIv, interp.atmTotalVariance, () => interp.totalVariance(k),
    short.normalized, short.logReturns, () => short.condition({ low: k }), conditioned.mean,
    () => fit.surface.carry(), () => e.carrySource(), () => e.discountFactor(), () => e.impliedYield(),
    () => e.prepaidForward(), () => e.atmTotalVariance(), () => e.ivSmoothed(k), () => e.pricer(),
    () => coarse.earlyExercisePremium("put", k),
    () => p.normalized(), () => log.logMoneyness(), () => p.price("put", k), () => p.prices([]),
    () => log.europeanPrice("call", 0), () => p.earlyExercisePremium("put", k), () => dist.normalized(),
  ]) assert.throws(query, ReferenceError);
  const other = another.surface.expiry(2).pricer({ min_tree_steps: 300 });
  assert.equal(other.earlyExercisePremium("put", k), premium);
  assert.deepEqual(another.surface.carry(), before);
  assert.deepEqual(carry, before);
  assert.deepEqual(structuredClone(carry), before);
  assert.deepEqual(copied, point);
});

test("tree validation happens at construction and never truncates or changes a live view", async t => {
  const e = (await fitFor(t)).surface.expiry(0);
  const p = e.pricer({ min_tree_steps: 2 });
  for (const n of [true, false, "300", -1, 2.5, NaN, Infinity, 2**32, 2n, [], {}]) {
    assert.throws(() => e.pricer({ min_tree_steps: n }), invalidInput);
  }
  for (const options of [300, null, [], new Map([["min_tree_steps", 1]]), { minTreeSteps: 2 }]) {
    assert.throws(() => e.pricer(options), invalidInput);
  }
  assert.doesNotThrow(() => e.pricer({ min_tree_steps: 4096 }));
  assert.throws(() => e.pricer({ min_tree_steps: 4097 }), invalidInput);
  for (const options of [undefined, {}, { min_tree_steps: null }]) {
    assert.equal(e.pricer(options).price("call", 100), p.price("call", 100));
  }
  assert.deepEqual(p.prices([]), []);
  assert.throws(() => p.europeanPrice("put", false), invalidInput);
  assert.throws(() => p.earlyExercisePremium("CALL", 100), invalidInput);
  assert.throws(() => e.ivSmoothed(true), invalidInput);
  assert.equal(p.earlyExercisePremium("call", 100), 0);
});

test("variance bounds are validated and copied results survive release", async t => {
  const fit = await fitFor(t, native.interpolationInputs.spot);
  const [first, second] = fit.surface.expiries();
  const blended = fit.surface.interpolateExpiry((first.maturity() + second.maturity()) / 2);
  const views = [first, blended, fit.surface.interpolateExpiry(first.maturity()),
                 fit.surface.interpolateExpiry(first.maturity() / 2)];
  const results = views.map(e => e.modelFreeVariance());
  const [mf, other] = results;
  const [low, high] = first.quotedStrikeRange();
  assert.equal(mf.breakdown.quoted, first.modelFreeVarianceIn({ low, high }));
  for (const value of [mf.variance, mf.vol, mf.quoted_vol, mf.tail_share,
                       mf.breakdown.left_tail, mf.breakdown.right_tail]) assert.ok(Number.isFinite(value));
  assert.deepEqual([other.breakdown, other.quoted_vol, other.tail_share], [null, null, null]);
  for (const { modelFreeVarianceIn: part } of views) {
    assert.equal(part({ low: undefined, high: undefined }), part());
    assert.equal(part({ high: 0 }), 0);
    for (const bounds of [null, 1, [], { lo: 90 }, { typo: undefined }, { [Symbol()]: 1 },
                          { low: 110, high: 90 }]) {
      assert.throws(() => part(bounds), invalidInput);
    }
    for (const value of [null, true, false, "1", -1, NaN, Infinity, -Infinity]) {
      assert.throws(() => part({ low: value }), invalidInput);
      assert.throws(() => part({ high: value }), invalidInput);
    }
  }
  const expected = structuredClone(results);
  results[0].breakdown.quoted = -1;
  results[0] = first.modelFreeVariance();
  fit.free();
  assert.deepEqual(results, expected);
  for (const e of views) {
    assert.throws(() => e.modelFreeVariance(), ReferenceError);
    assert.throws(() => e.modelFreeVarianceIn(), ReferenceError);
  }
});

test("conditional views validate bounds and preserve typed grid order", async t => {
  const d = (await fitFor(t)).surface.expiry(0).distribution().normalized();
  for (const bounds of [null, [], { lo: 1 }, { low: null }, { low: true }, { low: "1" },
                        { typo: undefined }, { low: 1, high: 0.9 }]) {
    assert.throws(() => d.condition(bounds), invalidInput);
  }
  for (const value of [NaN, Infinity, -Infinity]) {
    assert.throws(() => d.condition({ low: value }), invalidInput);
    assert.throws(() => d.condition({ high: value }), invalidInput);
  }
  assert.equal(d.condition({ low: undefined, high: undefined }).cdf(1), d.condition().cdf(1));
  const view = d.condition({ low: 0.9 }).logReturns().condition({ high: 0 });
  assert.throws(() => view.condition({ low: 0 }), invalidInput);
  assert.ok(view.mean() < 0);
  const values = Float64Array.of(0.75, -0.05, NaN, 0.75);
  for (const [batch, scalar] of [[view.densities, view.density], [view.cdfs, view.cdf],
                                  [view.probsAbove, view.probAbove]]) {
    assert.deepEqual(batch(values), values.map(scalar));
    assert.throws(() => batch([false]), invalidInput);
  }
  for (const batch of [view.densities, view.cdfs, view.probsAbove, view.quantiles]) {
    assert.equal(batch([]).length, 0);
    assert.throws(() => batch(0.5), invalidInput);
  }
  assert.deepEqual(view.quantiles([...values]), Array.from(values, view.quantile));
});

test("selected columns preserve order and use arrays for nullable values", async t => {
  const e = (await fitFor(t)).surface.expiry(0);
  const fields = ["black_call_delta", "sticky_moneyness_gamma", "dual_gamma", "total_variance"];
  const grid = e.evaluate([100, 1e100], { fields, basis: "spot" });
  assert.deepEqual(Object.keys(grid), ["strike", ...fields]);
  assert.deepEqual(grid.black_call_delta, [e.blackGreeks("call", 100, { basis: "spot" }).delta, null]);
  assert.deepEqual(grid.total_variance, [e.totalVariance(100), null]);
  for (const column of [grid.strike, grid.sticky_moneyness_gamma, grid.dual_gamma]) {
    assert.ok(column instanceof Float64Array);
    assert.ok(Number.isFinite(column[1]));
  }
});

test("evaluation validates own options and basis before the first malformed strike", async t => {
  const fit = await fitFor(t, inverse);
  const e = fit.surface.expiry(0);
  const k = e.forward();
  for (const options of [{ basis: "spot" }, { fields: undefined }, Object.create({ fields: [], basis: "bad" })]) {
    assert.deepEqual(e.evaluate([k], options), e.evaluate([k]));
  }
  for (const options of [{ typo: undefined }, { [Symbol()]: 1 }, { fields: null }, { fields: 123 },
                         { basis: null }, { basis: false }]) {
    assert.throws(() => e.evaluate([], options), invalidInput);
  }
  const fields = ["dual_call_delta"];
  assert.deepEqual(e.evaluate([k], { fields, basis: "spot" }), e.evaluate([k], { fields }));
  const unreadable = Object.defineProperty([], 0, { get() { throw Error("unexpected strike read"); } });
  for (const strikes of [[], null, unreadable, ["bad"], [k, "bad"]]) {
    assert.throws(() => e.evaluate(strikes, { fields: ["unknown"] }), /fields\[0\]/);
    for (const selection of [undefined, [], fields]) {
      assert.throws(() => e.evaluate(strikes, { fields: selection, basis: "bad" }), /basis/);
    }
    for (const field of ["black_call_delta", "sticky_moneyness_gamma"]) {
      assert.throws(() => e.evaluate(strikes, { fields: [field], basis: "spot" }), unsupported);
    }
  }
  assert.throws(() => e.evaluate(["bad"], { fields }), /strikes\[0\]/);
  fit.free();
  assert.throws(() => e.evaluate([], { basis: null }), ReferenceError);
});

test("evaluation reports a freed surface before validating values returned by getters", async () => {
  await init();
  for (const args of [
    fit => [["bad"], { get basis() { fit.free(); return undefined; } }],
    fit => [[], { get basis() { fit.free(); return null; } }],
    fit => [null, { get fields() { fit.free(); return undefined; } }],
    fit => [[], { fields: Object.defineProperty([], 0, { get() { fit.free(); return null; } }) }],
    fit => [Object.defineProperty([], 0, { get() { fit.free(); return "bad"; } })],
  ]) {
    const fit = unfold(input);
    const e = fit.surface.expiry(0);
    assert.throws(() => e.evaluate(...args(fit)), ReferenceError);
  }
});

test("smile and Greek records preserve basis and numeric fields", async t => {
  const e = (await fitFor(t)).surface.expiry(0);
  const options = { basis: "spot" };
  const point = e.smileAtDelta("put", -0.25, options);
  assert.equal(point.basis, "spot");
  assert.equal(e.strikeForDelta("put", -0.25, options), point.strike);
  assert.equal(e.ivAtDelta("put", -0.25, options), point.iv);
  const black = e.blackGreeks("put", point.strike, options);
  const surface = e.surfaceGreeks("put", point.strike, options);
  const dual = e.dualGreeks("put", point.strike);
  assert.equal(black.basis, "spot");
  assert.equal(surface.basis, "spot");
  for (const value of [point.delta, point.iv, point.strike, black.iv, black.delta, black.gamma,
                       black.theta, black.vega, black.vanna, black.volga, black.premium_adjusted_delta,
                       surface.sticky_moneyness_delta, surface.sticky_moneyness_gamma, dual.delta, dual.gamma]) {
    assert.ok(Number.isFinite(value));
  }
});

test("missing smile values are null and unsupported bases precede invalid coordinates", async t => {
  const { surface } = await fitFor(t, inverse);
  const tiny = surface.interpolateExpiry(1e-34);
  assert.equal(tiny.strikeForDelta("call", 0.5), tiny.forward());
  assert.equal(tiny.smileAtDelta("call", 0.25), null);
  assert.equal(tiny.strikeForDelta("call", 0.25), null);
  assert.equal(tiny.ivAtDelta("call", 0.25), null);
  const first = surface.expiry(0);
  for (const e of [first, surface.interpolateExpiry(first.maturity())]) {
    const far = e.forward() * 1e100;
    assert.equal(e.blackGreeks("call", far), null);
    assert.throws(() => e.blackGreeks("call", far, { basis: "spot" }), unsupported);
    for (const query of [e.smileAtDelta, e.strikeForDelta, e.ivAtDelta, e.blackGreeks, e.surfaceGreeks]) {
      assert.throws(() => query("call", 0, { basis: "discounted_forward" }), unsupported);
    }
  }
});

test("smile queries validate own options and arguments only while the fit is live", async t => {
  const fit = await fitFor(t);
  const e = fit.surface.expiry(0);
  const views = [e, fit.surface.interpolateExpiry(e.maturity())];
  for (const view of views) {
    for (const options of [null, 1, [], { deltaBasis: "spot" }, { [Symbol()]: undefined },
                           { basis: null }, { basis: true }, { basis: "unknown" }]) {
      assert.throws(() => view.smileAtDelta("call", 0.25, options), invalidInput);
    }
    for (const options of [undefined, { basis: undefined }, Object.create({ basis: "spot" })]) {
      assert.equal(view.blackGreeks("call", 100, options).basis, "forward");
    }
    assert.throws(() => view.ivAtDelta("CALL", 0.25), invalidInput);
    assert.throws(() => view.strikeForDelta("put", "-0.25"), invalidInput);
    assert.throws(() => view.surfaceGreeks("put", true), invalidInput);
    assert.throws(() => view.dualGreeks("call", 100, { basis: "forward" }), invalidInput);
  }
  assert.throws(() => e.blackGreeks("call", 100, { get basis() { fit.free(); return "spot"; } }), ReferenceError);
  for (const view of views) {
    assert.throws(() => view.smileAtDelta("CALL", false, null), ReferenceError);
    assert.throws(() => view.dualGreeks("put", "100"), ReferenceError);
  }
});

function snapshotOf(chain, options) {
  const fit = unfold(chain, options);
  try {
    return fit.surface.toSnapshot();
  } finally {
    fit.free();
  }
}

test("JSON snapshots preserve leading BOMs, label lookup and anchor behavior", async t => {
  const chain = structuredClone(input);
  const label = "\uFEFF" + "合约".repeat(40);
  chain.expiries[0].label = label;
  const fit = await fitFor(t, chain);
  const snapshot = fit.surface.toSnapshot();
  assert.equal(snapshot.expiries[0].label, label);
  assert.equal(fit.surface.expiryByLabel(label).label(), label);
  chain.expiries[0].quotes[0].ask += chain.tick;
  const config = { spline: { anchor_weight: 1 } };
  const anchored = anchor => snapshotOf(chain, { config, anchor });
  const expected = anchored(fit.surface);
  assert.notDeepEqual(expected, snapshotOf(chain, { config }));
  fit.free();
  const restored = surfaceFromSnapshot(JSON.parse(JSON.stringify(snapshot)));
  t.after(restored.free);
  assert.deepEqual(restored.toSnapshot(), snapshot);
  assert.equal(restored.expiryByLabel(label).label(), label);
  assert.deepEqual(anchored(restored), expected);
});

test("restorations own independent handles and only borrowed views expire", async t => {
  await init();
  const snapshot = snapshotOf(input);
  const owned = surfaceFromSnapshot(snapshot);
  const other = surfaceFromSnapshot(snapshot);
  t.after(other.free);
  const e = owned.expiry(0);
  const p = e.pricer();
  const d = e.distribution();
  const carry = owned.carry();
  const copy = owned.toSnapshot();
  const price = p.price("call", 100);
  owned.free();
  owned.free();
  for (const query of [
    e.forward, () => p.price("call", 100), d.mean, owned.toSnapshot,
    () => auditSurface(owned), () => scoreQuotes(owned, input),
    () => unfold(input, { anchor: owned, config: { spline: { anchor_weight: 1 } } }),
  ]) assert.throws(query, ReferenceError);
  assert.deepEqual(copy, snapshot);
  assert.deepEqual(carry, other.carry());
  assert.equal(other.expiry(0).price("call", 100), price);
});

test("snapshot restoration rejects positional structs, invalid counts and malformed curves", async () => {
  await init();
  const snap = snapshotOf(input);
  const [e] = snap.expiries;
  const row = fields => ({ ...snap, expiries: [{ ...e, ...fields }] });
  const reject = value => assert.throws(() => surfaceFromSnapshot(value), invalidInput);
  for (const value of [
    null, 1, Object.values(snap), { ...snap, spec: Object.values(snap.spec) },
    { ...snap, expiries: {} }, { ...snap, expiries: [Object.values(e)] },
    row({ carry_source: Object.values(e.carry_source) }),
    { ...snap, spec: { ...snap.spec, exercise: 0 } },
    row({ quote_selection: 0 }), row({ label: new TextEncoder().encode("label") }),
    row({ carry_source: { ...e.carry_source, kind: 0 } }),
    { ...snap, extra: true }, row({ extra: true }),
    { ...snap, solver_tol: NaN }, row({ forward: Infinity }),
    row({ breakpoints: Uint8Array.of(1, 2) }), row({ controls: Uint8Array.of(1, 2) }),
    row({ quoted_strike_range: Uint8Array.of(1, 2) }),
    row({ quoted_strike_range: new Uint16Array([513]) }),
    row({ breakpoints: [...e.breakpoints].reverse() }),
    row({ controls: e.controls.map(() => -1) }),
  ]) reject(value);
  for (const version of [0, 2, 1.5]) reject({ ...snap, version });
  for (const default_min_tree_steps of [-1, 1.5, 2 ** 32]) reject({ ...snap, default_min_tree_steps });
  const pairs = parity_pairs => row({ carry_source: { ...e.carry_source, parity_pairs } });
  for (const n of [-1, 2.5, 2 ** 32]) reject(pairs(n));
  const max = surfaceFromSnapshot(pairs(2 ** 32 - 1));
  assert.equal(max.expiry(0).carrySource().parity_pairs, 2 ** 32 - 1);
  max.free();

  const fieldless = snapshotOf(inverse);
  fieldless.expiries[0].carry_source.extra = true;
  reject(fieldless);
  const missingStyle = snapshotOf(margin);
  delete missingStyle.spec.premium_style;
  reject(missingStyle);
});

test("futures snapshots distinguish disabled and absent public forward weights", async () => {
  await init();
  const snap = snapshotOf(margin);
  for (const weight of [0, null]) {
    snap.expiries[0].carry_source.public_forward_weight = weight;
    const restored = surfaceFromSnapshot(snap);
    assert.equal(restored.expiry(0).carrySource().public_forward_weight, weight);
    assert.equal(restored.toSnapshot().expiries[0].carry_source.public_forward_weight, weight);
    restored.free();
  }
});

test("snapshot strings reject lone surrogates before UTF-8 encoding", async t => {
  await init();
  for (const key of ["label", "delivery"]) {
    const snap = snapshotOf(margin);
    const row = snap.expiries[0];
    for (const prefix of ["", "a".repeat(100)]) {
      for (const lone of ["\ud800", "\udfff"]) {
        row[key] = prefix + lone;
        assert.throws(() => surfaceFromSnapshot(snap), invalidInput);
      }
      row[key] = "\ufeff" + prefix + "\ud83d\ude80\0";
      const restored = surfaceFromSnapshot(snap);
      t.after(restored.free);
      assert.equal(restored.toSnapshot().expiries[0][key], row[key]);
    }
  }
});

test("UTF-16 delivery names cannot alias a genuine replacement character", async t => {
  await init();
  const chain = structuredClone(native.interpolationInputs.futures);
  const [first, middle, last] = chain.expiries;
  const prefix = "a".repeat(100);
  first.delivery = prefix + "\ud800";
  last.delivery = prefix + "\udfff";
  assert.throws(() => unfold(chain), invalidInput);

  const delivery = prefix + "\ufffd";
  first.delivery = last.delivery = delivery;
  const restored = surfaceFromSnapshot(snapshotOf(chain));
  t.after(restored.free);
  const time = middle.maturity;
  assert.equal(restored.interpolateExpiry(time, { delivery }).delivery(), delivery);
  for (const query of [restored.interpolateExpiry, restored.carry().interpolate]) {
    assert.throws(() => query(time, { delivery: prefix + "\ud800" }), invalidInput);
  }
});

test("inherited fields and array elements cannot complete a snapshot", async () => {
  await init();
  for (const key of ["spec", "expiries", "carry_source"]) {
    const snap = snapshotOf(input);
    const parent = key === "carry_source" ? snap.expiries[0] : snap;
    Object.defineProperty(Object.prototype, key, { value: parent[key], configurable: true, writable: true });
    try {
      delete parent[key];
      assert.throws(() => surfaceFromSnapshot(snap), invalidInput);
    } finally {
      delete Object.prototype[key];
    }
  }
  const original = snapshotOf(input);
  for (const key of ["expiries", "breakpoints", "controls", "quoted_strike_range"]) {
    const snap = structuredClone(original);
    const parent = key === "expiries" ? snap : snap.expiries[0];
    const values = parent[key];
    Object.setPrototypeOf(values, { __proto__: Array.prototype, 0: values[0] });
    delete values[0];
    assert.throws(() => surfaceFromSnapshot(snap), invalidInput);
    parent[key] = [...values];
    const restored = surfaceFromSnapshot(snap);
    assert.deepEqual(restored.toSnapshot(), original);
    restored.free();
  }
});

test("rate points reach the fit and reject malformed records", async t => {
  const point = { maturity: 0.5, zero_rate: 0.2 };
  const { confidence } = (await fitFor(t, { ...input, rate_curve: [point] })).diagnostics;
  assert.equal(confidence.level, "investigate");
  assert.ok(confidence.reasons.includes("rate_disagreement"));
  assert.deepEqual(confidence.rate_disagreement, [0]);
  assert.ok(Number.isFinite(confidence.max_rate_gap_bp));
  for (const rate_curve of [null, []]) unfold({ ...input, rate_curve }).free();
  for (const rate_curve of ["bad", {}, [null], [[0.5, 0.04]], [{ ...point, maturity: "0.5" }],
                            [{ ...point, extra: 1 }]]) {
    assert.throws(() => unfold({ ...input, rate_curve }), invalidInput);
  }
  assert.throws(() => unfold({ ...margin, rate_curve: [point] }), invalidInput);
});

test("declared cash dividends round-trip and malformed hints fail", async t => {
  const ex_time = 0.11;
  const fit = await fitFor(t, { ...american, declared_dividends: [{ ex_time, amount: 0.4 }] });
  const { confidence } = fit.diagnostics;
  assert.ok(confidence.reasons.includes("dividend_disagreement"));
  assert.deepEqual(confidence.dividend_disagreement, [1]);
  assert.ok(Number.isFinite(confidence.max_dividend_gap_ticks));
  const snapshot = fit.surface.toSnapshot();
  assert.equal(snapshot.expiries[1].dividend_ex_time, ex_time);
  const restored = surfaceFromSnapshot(snapshot);
  t.after(restored.free);
  assert.deepEqual(restored.toSnapshot(), snapshot);
  assert.equal(restored.carry().dividends[0].estimated_time, ex_time);
  for (const bad of [true, "0.11", NaN]) {
    snapshot.expiries[1].dividend_ex_time = bad;
    assert.throws(() => surfaceFromSnapshot(snapshot), invalidInput);
  }
  const hints = declared_dividends => snapshotOf({ ...american, declared_dividends });
  assert.deepEqual(hints(null), hints([]));
  assert.deepEqual(hints([{ ex_time }]), hints([{ ex_time, amount: null }]));
  for (const rows of ["bad", {}, [null], [[ex_time]], [{ ex_time, extra: 1 }]]) {
    assert.throws(() => hints(rows), invalidInput);
  }
  for (const bad of ["0.11", true, NaN, Infinity, 0, -0.5]) {
    assert.throws(() => hints([{ ex_time: bad }]), invalidInput);
    assert.throws(() => hints([{ ex_time, amount: bad }]), invalidInput);
  }
  assert.throws(() => unfold({ ...input, declared_dividends: [{ ex_time }] }), invalidInput);
});

test("confidence exposes empty evidence and nested conflict records", async t => {
  const clean = await fitFor(t, fixture("ext_bimodal_event.json"));
  assert.deepEqual(clean.diagnostics.confidence, {
    level: "informational", reasons: [], weak_forwards: [], weak_discounts: [],
    rate_disagreement: [], max_rate_gap_bp: null, dividend_disagreement: [],
    max_dividend_gap_ticks: null, suspect_strike: null, sensitivity: null,
  });

  // A tight conflicting pair gives us both optional nested records.
  const chain = structuredClone(american);
  const second = [...chain.expiries].sort((a, b) => a.maturity - b.maturity)[1];
  const keep = new Set([88.8, 91.8, 94.9, 98.1, 101.5]);
  second.quotes = second.quotes.filter(quote => keep.has(quote.strike));
  for (const quote of second.quotes) {
    if (quote.strike === 94.9) {
      const shift = quote.kind === "call" ? 1.0 : -1.0;
      quote.bid = Math.max(chain.tick, quote.bid + shift);
      quote.ask = Math.max(chain.tick, quote.ask + shift);
    } else {
      quote.bid = Math.max(chain.tick, quote.bid - 0.3);
      quote.ask += 0.3;
    }
  }
  const { level, reasons, suspect_strike, sensitivity } = (await fitFor(t, chain)).diagnostics.confidence;
  assert.equal(level, "unresolved");
  assert.ok(reasons.includes("quote_conflict"));
  assert.ok(reasons.includes("excessive_strike_influence"));
  assert.equal(suspect_strike.expiry_index, 1);
  assert.equal(suspect_strike.strike, 94.9);
  assert.ok(Number.isFinite(suspect_strike.score));
  for (const field of ["forward_ticks", "spot_ticks", "discount_bp", "dividend_ticks"]) {
    assert.ok(Number.isFinite(sensitivity[field]), field);
  }
  assert.equal(typeof sensitivity.unstable_dividends, "boolean");
});
