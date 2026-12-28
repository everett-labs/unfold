import assert from "node:assert/strict";
import { test } from "node:test";
import { auditSurface, scoreQuotes, call, init, put, surfaceFromSnapshot, unfold, UnfoldError } from "@everett-labs/unfold-js";
import { close } from "./limits.mjs";
import { nativeReference, collect, compare } from "./parity.mjs";

const native = nativeReference();
const { input } = native;
const invalidInput = err => err instanceof UnfoldError && err.kind === "InvalidInput";

test("explicit initialization, native Rust parity and recovery from errors", async () => {
  assert.throws(() => unfold(input), err => err.constructor === Error && /init/.test(err.message));
  const actual = await collect(native);
  compare(actual, native);
});

test("error indices are frozen input positions, empty for whole-chain and query errors", async () => {
  await init();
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
  const fit = unfold(input);
  try {
    assert.throws(() => fit.surface.expiry(0).iv(-1), indices([]));
  } finally {
    fit.free();
  }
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
  assert.ok(grid.density instanceof Float64Array);
  assert.equal(grid.iv[0], null);
  for (const [i, k] of strikes.entries()) {
    assert.equal(grid.call[i], e.price("call", k));
    assert.equal(grid.put[i], e.price("put", k));
    assert.equal(grid.iv[i], e.iv(k));
    assert.equal(grid.density[i], d.density(k));
  }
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
  assert.throws(() => f.surface.expiry(0), ReferenceError);
  assert.throws(() => e.forward(), ReferenceError);
  assert.throws(() => e.quotedStrikeRange(), ReferenceError);
  assert.throws(() => d.quotedMass(), ReferenceError);
  assert.throws(() => d.cdf(90), ReferenceError);
  assert.throws(() => e.evaluate([]), ReferenceError);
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

test("standalone reports accept zero and reject negative or nonfinite tolerances", async () => {
  await init();
  const fit = unfold(input);
  try {
    const { surface } = fit;
    assert.equal(auditSurface(surface, { tol: 0, american_tol: 0 }).shape.tolerance, 0);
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
  } finally {
    fit.free();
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

test("the American audit needs the chain to compare quoted strikes", async () => {
  await init();
  const { input } = native.fixtures.find(x => x.file === "syn_american_discrete_div.json");
  const fit = unfold(input);
  try {
    const report = auditSurface(fit.surface, { chain: input });
    assert.deepEqual(report, fit.audit);
    assert.ok(report.american_calendar.comparisons > 0);
    const bare = auditSurface(fit.surface, { tol: 0, american_tol: 1 });
    assert.equal(bare.american_calendar.comparisons, 0);
    assert.equal(bare.american_calendar.tolerance, 1);
    assert.equal(bare.shape.tolerance, 0);
  } finally {
    fit.free();
  }
});

test("mixed American deliveries preserve the contract default", async () => {
  await init();
  const spec = { ...input.spec, exercise: "american", underlying: "futures", premium_style: "upfront" };
  // Sharing A with the 101 call excludes the first expiry's 99 call under OTM selection.
  for (const [ids, expected, range, mass] of [["ABAC", 3, null, null], ["ABDC", 4, [99, 99], 0]]) {
    const expiries = [99, 99, 101, 99].map((k, i) => ({
      maturity: (i + 1) / 4, delivery: ids[i], public_forward: 100, quotes: [call(k, 4, 4.1)],
    }));
    for (const books of [expiries, [...expiries].reverse()]) {
      const fit = unfold({ spec, tick: 0.01, expiries: books });
      assert.equal(fit.surface.quoteSelection(), "contract_default");
      assert.equal(fit.diagnostics.quote_fit.n_evaluated_quotes, expected);
      const first = fit.surface.expiry(0);
      assert.deepEqual(first.quotedStrikeRange(), range);
      assert.equal(first.distribution().quotedMass(), mass);
      fit.free();
    }
  }
});

test("futures calendars compare only expiries on the same delivery", async () => {
  await init();
  const spec = { ...input.spec, underlying: "futures", premium_style: "futures_style" };
  const expiries = [0.5, 0.75, 0.25].map(maturity => ({ ...input.expiries[0], maturity }));
  const chain = { ...input, spec, expiries };
  const independent = unfold(chain);
  const { passed, max_violation } = independent.audit.calendar;
  assert.deepEqual([passed, max_violation], [null, null]);
  independent.free();

  expiries.forEach((e, i) => { e.delivery = i === 0 ? "B" : "A"; });
  const fit = unfold(chain);
  assert.deepEqual(fit.surface.expiries().map(e => e.delivery()), ["A", "B", "A"]);
  assert.deepEqual(fit.surface.carry().deliveries, ["A", "B", "A"]);
  const { checked_pairs, skipped_pairs } = fit.audit.calendar;
  assert.deepEqual([checked_pairs, skipped_pairs], [1, 2]);
  fit.free();
  for (const delivery of [" ", 42]) {
    chain.expiries[0].delivery = delivery;
    assert.throws(() => unfold(chain), err => invalidInput(err) && /delivery/.test(err.message));
  }
});

test("American futures compare both rights only within an explicit delivery", async () => {
  await init();
  const spec = { ...input.spec, underlying: "futures", exercise: "american", premium_style: "upfront" };
  const expiries = [0.5, 0.75, 0.25].map(maturity => ({ ...input.expiries[0], maturity }));
  const chain = { ...input, spec, expiries };
  const independent = unfold(chain);
  assert.equal(independent.audit.american_calendar, null);
  independent.free();

  expiries.forEach((e, i) => { e.delivery = i === 0 ? "B" : "A"; });
  const fit = unfold(chain);
  try {
    const check = fit.audit.american_calendar;
    assert.deepEqual([check.total_pairs, check.checked_pairs, check.passed], [1, 1, true]);
    assert.equal(check.comparisons, 2 * new Set(expiries[1].quotes.map(q => q.strike)).size);
    assert.deepEqual(auditSurface(fit.surface, { chain }), fit.audit);
    assert.equal(auditSurface(fit.surface).american_calendar.passed, null);
  } finally {
    fit.free();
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
  assert.ok(mass > 0 && mass < 1);
  for (const view of [d, d.normalized(), d.logReturns()]) close(view.quotedMass(), mass, 1e-12);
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

test("interpolation validates eagerly and keeps alternating dividend policies independent", async () => {
  await init();
  const fit = unfold(native.interpolationInputs.spot);
  try {
    const surface = fit.surface;
    const curve = surface.carry();
    const [{ estimated_time: t }] = curve.dividends;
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
        assert.throws(() => query(t, options), invalidInput);
      }
    }

    const inherited = Object.create({ dividends: "discrete_at_estimated_time" });
    const smooth = surface.interpolateExpiry(t);
    assert.equal(curve.interpolate(t, inherited).forward, curve.interpolate(t).forward);
    assert.equal(surface.interpolateExpiry(t, inherited).forward(), smooth.forward());
    const discrete = surface.interpolateExpiry(t, { dividends: "discrete_at_estimated_time" });
    const d = smooth.distribution();
    assert.ok(smooth.forward() > discrete.forward());
    assert.ok(smooth.europeanPrice("call", 100) > discrete.europeanPrice("call", 100));
    close(d.mean(), smooth.forward(), "smooth after discrete");
    close(discrete.distribution().mean(), discrete.forward(), "discrete after smooth");
    assert.throws(() => smooth.europeanPrice("CALL", 100), invalidInput);
    assert.throws(() => smooth.europeanPrice("put", "100"), invalidInput);
    assert.throws(() => smooth.iv("100"), invalidInput);
    assert.ok(smooth.iv(100) > 0);

    const short = surface.interpolateExpiry(curve.maturities[0] / 2);
    assert.ok(short.distribution().moments().variance < d.moments().variance);
    close(short.distribution().mean(), short.forward(), "short after smooth");
  } finally {
    fit.free();
  }
});

test("interpolation rechecks the fit after reading options", async () => {
  await init();
  for (const select of [s => s.carry().interpolate, s => s.interpolateExpiry]) {
    const fit = unfold(input);
    try {
      const query = select(fit.surface);
      const options = { get delivery() { fit.free(); return null; } };
      assert.throws(() => query(input.expiries[0].maturity, options), ReferenceError);
    } finally {
      fit.free();
    }
  }
});

test("switching deliveries at one maturity preserves the blended and listed views", async () => {
  await init();
  const fit = unfold(native.interpolationInputs.futures);
  try {
    const t = fit.surface.carry().maturities[1];
    function sample(delivery) {
      const view = fit.surface.interpolateExpiry(t, { delivery });
      return {
        forward: view.forward(), call: view.europeanPrice("call", 80),
        mass: view.distribution().quotedMass(),
      };
    }
    const a = sample("A");
    const b = sample("B");
    assert.notEqual(a.forward, b.forward);
    assert.notEqual(a.call, b.call);
    assert.equal(a.mass, null);
    assert.ok(b.mass > 0);
    assert.deepEqual(sample("A"), a);
  } finally {
    fit.free();
  }
});

test("immutable carry snapshots outlive the fit, borrowed views share its lifetime", async () => {
  await init();
  const { input } = native.fixtures.find(x => x.file === "syn_american_discrete_div.json");
  const fit = unfold(input);
  const e = fit.surface.expiry(2);
  const carry = fit.surface.carry();
  const source = e.carrySource();
  const before = structuredClone(carry);
  const t = carry.maturities[0] / 2;
  const point = carry.interpolate(t);
  const interp = fit.surface.interpolateExpiry(t);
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
  assert.ok(coarsePremium > 0);
  assert.ok(premium > 0);
  assert.notEqual(coarsePremium, defaultPremium);
  assert.notEqual(coarsePremium, premium);
  assert.equal(e.earlyExercisePremium("put", k), defaultPremium);
  assert.equal(e.pricer().earlyExercisePremium("put", k), defaultPremium);
  const another = unfold(input);
  try {
    fit.free();
    fit.free();
    for (const query of [
      () => carry.interpolate(t), () => fit.surface.interpolateExpiry(t),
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
    assert.ok(before.spot < point.forward && point.forward < before.forwards[0]);
  } finally {
    another.free();
  }
});

test("tree validation happens at construction and never truncates or changes a live view", async () => {
  await init();
  const f = unfold(input);
  try {
    const e = f.surface.expiry(0);
    const p = e.pricer({ min_tree_steps: 2 });
    for (const n of [true, false, "300", -1, 2.5, NaN, Infinity, 2**32, 2n, [], {}]) {
      assert.throws(() => e.pricer({ min_tree_steps: n }), invalidInput);
    }
    for (const options of [300, null, [], new Map([["min_tree_steps", 1]]), { minTreeSteps: 2 }]) {
      assert.throws(() => e.pricer(options), invalidInput);
    }
    // Layout::array::<f64>(n + 1) on wasm32. Validate only, never price a huge tree.
    assert.doesNotThrow(() => e.pricer({ min_tree_steps: 2**28 - 2 }));
    assert.throws(() => e.pricer({ min_tree_steps: 2**28 - 1 }), invalidInput);
    for (const options of [undefined, {}, { min_tree_steps: null }]) {
      assert.equal(e.pricer(options).price("call", 100), p.price("call", 100));
    }
    assert.deepEqual(p.prices([]), []);
    assert.throws(() => p.europeanPrice("put", false), invalidInput);
    assert.throws(() => p.earlyExercisePremium("CALL", 100), invalidInput);
    assert.throws(() => e.ivSmoothed(true), invalidInput);
    assert.equal(p.earlyExercisePremium("call", 100), 0);
  } finally {
    f.free();
  }
});

function expiryViews(surface) {
  const [first, second] = surface.expiries();
  return [
    first,
    surface.interpolateExpiry(first.maturity()),
    surface.interpolateExpiry((first.maturity() + second.maturity()) / 2),
    surface.interpolateExpiry(first.maturity() / 2),
  ];
}

test("interpolated total variance uses strict IV at the forward and requested strike", async t => {
  await init();
  const fit = unfold(native.interpolationInputs.spot);
  t.after(fit.free);
  const [first, listed, blended, short] = expiryViews(fit.surface);
  assert.equal(listed.atmIv(), first.atmIv());
  assert.equal(listed.atmTotalVariance(), first.atmTotalVariance());
  assert.equal(listed.totalVariance(105), first.totalVariance(105));
  for (const view of [blended, short]) {
    const f = view.forward(), k = 1.02 * f;
    const atm = view.iv(f), iv = view.iv(k);
    assert.ok(atm > 0 && iv > 0);
    assert.equal(view.atmIv(), atm);
    assert.equal(view.atmTotalVariance(), atm ** 2 * view.maturity());
    assert.equal(view.totalVariance(k), iv ** 2 * view.maturity());
    assert.equal(view.totalVariance(f * 1e100), null);
  }
  for (const strike of ["100", 100n, 0, -1, NaN, Infinity, Number.MIN_VALUE]) {
    assert.throws(() => blended.totalVariance(strike), invalidInput);
  }
});

test("model-free variance splits the quoted span only at listed maturities", async t => {
  await init();
  const fit = unfold(native.interpolationInputs.spot);
  t.after(fit.free);
  const [first, listed, blended, short] = expiryViews(fit.surface);
  const [low, high] = first.quotedStrikeRange();
  const mf = first.modelFreeVariance();
  assert.deepEqual(listed.modelFreeVariance(), mf);
  assert.deepEqual(mf.breakdown, {
    quoted: first.modelFreeVarianceIn({ low, high }),
    left_tail: first.modelFreeVarianceIn({ high: low }),
    right_tail: first.modelFreeVarianceIn({ low: high }),
  });
  const { quoted, left_tail, right_tail } = mf.breakdown;
  assert.equal(mf.variance, left_tail + quoted + right_tail);
  assert.equal(mf.quoted_vol, Math.sqrt(quoted));
  assert.equal(mf.tail_share, (left_tail + right_tail) / mf.variance);
  for (const e of [blended, short]) {
    const value = e.modelFreeVariance();
    assert.equal(value.breakdown, null);
    assert.equal(value.quoted_vol, null);
    assert.equal(value.tail_share, null);
  }
});

test("variance ranges partition the full result and copied data survives release", async t => {
  await init();
  const fit = unfold(native.interpolationInputs.spot);
  t.after(fit.free);
  const views = expiryViews(fit.surface);
  const results = views.map(e => {
    const mf = e.modelFreeVariance();
    const part = e.modelFreeVarianceIn;
    assert.ok(mf.variance > 0);
    assert.equal(mf.vol, Math.sqrt(mf.variance));
    close(part(), mf.variance, "unbounded", 1e-14);
    assert.equal(part({ low: undefined, high: undefined }), part());
    assert.equal(part({ low: 0 }), part());
    assert.equal(part({ high: 0 }), 0);
    const low = e.forward() * 0.9, high = e.forward() * 1.1;
    assert.equal(part({ low, high: low }), 0);
    const sum = part({ high: low }) + part({ low, high }) + part({ low: high });
    close(sum, mf.variance, "partition", 1e-14);
    return mf;
  });
  const expected = structuredClone(results);
  results[0].breakdown.quoted = -1;
  assert.deepEqual(views[0].modelFreeVariance(), expected[0]);
  results[0] = views[0].modelFreeVariance();
  fit.free();
  assert.deepEqual(results, expected);
  for (const e of views) {
    assert.throws(() => e.modelFreeVariance(), ReferenceError);
    assert.throws(() => e.modelFreeVarianceIn(), ReferenceError);
  }
});

test("variance bounds reject malformed objects, invalid strikes and collapsed ratios", async t => {
  await init();
  const fit = unfold(native.interpolationInputs.spot);
  t.after(fit.free);
  for (const e of expiryViews(fit.surface)) {
    const part = e.modelFreeVarianceIn;
    for (const bounds of [null, 1, [], { lo: 90 }, { typo: undefined }, { [Symbol()]: 1 },
                          { low: 110, high: 90 }]) {
      assert.throws(() => part(bounds), invalidInput);
    }
    for (const value of [null, true, false, "1", -1, NaN, Infinity, -Infinity]) {
      assert.throws(() => part({ low: value }), invalidInput);
      assert.throws(() => part({ high: value }), invalidInput);
    }
    const low = 100 * Number.MIN_VALUE, high = 101 * Number.MIN_VALUE;
    assert.equal(low / e.forward(), high / e.forward());
    assert.ok(low / e.forward() > 0);
    assert.throws(() => part({ low, high }), invalidInput);
  }
});

test("conditional views validate bounds and preserve typed grid order", async () => {
  await init();
  const fit = unfold(input);
  try {
    const d = fit.surface.expiry(0).distribution().normalized();
    for (const bounds of [null, [], { lo: 1 }, { low: null }, { low: true }, { low: "1" },
                          { typo: undefined }, { low: 1, high: 0.9 }]) {
      assert.throws(() => d.condition(bounds), invalidInput);
    }
    for (const value of [NaN, Infinity, -Infinity]) {
      assert.throws(() => d.condition({ low: value }), invalidInput);
      assert.throws(() => d.condition({ high: value }), invalidInput);
    }
    for (const low of [-1, 0, undefined]) {
      assert.equal(d.condition({ low, high: undefined }).cdf(1), d.condition().cdf(1));
    }
    const expiry = fit.surface.expiry(0);
    const price = expiry.distribution().condition({ low: 0.9 * expiry.forward() });
    const view = price.logReturns().condition({ low: Math.log(0.8), high: 0 });
    const expected = d.probBetween(0.9, 0.95) / d.probBetween(0.9, 1);
    close(view.normalized().cdf(0.95), expected, "intersected bounds", 1e-12);
    assert.throws(() => view.condition({ low: 0 }), invalidInput);
    assert.ok(view.mean() < 0);
    assert.equal(view.normalized().cdf(1), 1);
    const values = Float64Array.of(0.75, -0.05, NaN, -1, 0.75);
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
  } finally {
    fit.free();
  }
});

const fixture = file => native.fixtures.find(x => x.file === file).input;
const margin = fixture("syn_futures_style_margin.json");
const inverse = fixture("syn_crypto_inverse_pure.json");
const unsupported = err => invalidInput(err) && err.message === native.interpolation.futures.unsupportedBasis.message;

test("evaluation matches scalar Greeks and preserves unavailable Black columns as null", async t => {
  await init();
  for (const [chain, bases] of [[input, ["forward", "discounted_forward", "spot"]], [inverse, ["forward"]]]) {
    const fit = unfold(chain);
    t.after(fit.free);
    const e = fit.surface.expiry(0);
    const k = e.forward();
    const far = k * 1e100;
    assert.equal(e.iv(far), null);
    for (const basis of bases) {
      const c = e.blackGreeks("call", k, { basis });
      const p = e.blackGreeks("put", k, { basis });
      const expected = {
        black_call_delta: c.delta, black_put_delta: p.delta, black_gamma: c.gamma, black_vega: c.vega,
        black_call_theta: c.theta, black_put_theta: p.theta, black_vanna: c.vanna, black_volga: c.volga,
        black_call_premium_adjusted_delta: c.premium_adjusted_delta,
        black_put_premium_adjusted_delta: p.premium_adjusted_delta,
        sticky_moneyness_call_delta: e.surfaceGreeks("call", k, { basis }).sticky_moneyness_delta,
        sticky_moneyness_put_delta: e.surfaceGreeks("put", k, { basis }).sticky_moneyness_delta,
        sticky_moneyness_gamma: e.surfaceGreeks("call", k, { basis }).sticky_moneyness_gamma,
        dual_call_delta: e.dualGreeks("call", k).delta, dual_put_delta: e.dualGreeks("put", k).delta,
        dual_gamma: e.dualGreeks("call", k).gamma,
      };
      const fields = Object.keys(expected);
      const grid = e.evaluate([k, far], { fields, basis });
      assert.deepEqual(Object.keys(grid), ["strike", ...fields]);
      for (const field of fields) {
        const column = grid[field];
        assert.equal(column[0], expected[field], field);
        if (field.startsWith("black_")) {
          assert.ok(Array.isArray(column), field);
          assert.equal(column[1], null, field);
        } else {
          assert.ok(column instanceof Float64Array, field);
          assert.ok(Number.isFinite(column[1]), field);
        }
      }
    }
  }
});

test("evaluation validates own options and basis before the first malformed strike", async t => {
  await init();
  const fit = unfold(inverse);
  t.after(fit.free);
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

test("signed quarter deltas round-trip on listed, exact, blended and contracted expiries", async t => {
  await init();
  const fit = unfold(native.interpolationInputs.spot);
  t.after(fit.free);
  for (const e of expiryViews(fit.surface)) {
    const f = e.forward();
    for (const [basis, multiplier] of [
      ["forward", 1], ["discounted_forward", e.discountFactor()],
      ["spot", e.prepaidForward() / fit.surface.carry().spot],
    ]) {
      const options = { basis };
      for (const [kind, target] of [["call", 0.25], ["put", -0.25]]) {
        const point = e.smileAtDelta(kind, target, options);
        assert.equal(point.basis, basis);
        close(point.delta, target, "achieved delta", 1e-9);
        assert.equal(point.iv, e.iv(point.strike));
        assert.equal(e.strikeForDelta(kind, target, options), point.strike);
        assert.equal(e.ivAtDelta(kind, target, options), point.iv);
        const black = e.blackGreeks(kind, point.strike, options);
        assert.equal(black.basis, basis);
        close(black.delta, target, "Black delta", 1e-9);
      }
      const call = e.surfaceGreeks("call", f, options);
      const put = e.surfaceGreeks("put", f, options);
      assert.equal(call.basis, basis);
      close(call.sticky_moneyness_delta - put.sticky_moneyness_delta, multiplier, basis, 1e-13);
      assert.equal(call.sticky_moneyness_gamma, put.sticky_moneyness_gamma);
    }
    const far = f * 1e100;
    assert.equal(e.iv(far), null);
    assert.equal(e.blackGreeks("put", far), null);
    close(e.surfaceGreeks("put", far).sticky_moneyness_delta, -1, "far put", 1e-12);
    close(e.dualGreeks("put", far).delta, e.discountFactor(), "far put strike slope", 1e-12);
  }
});

test("inverse dual Greeks differentiate coin premiums even with a spot reference", async t => {
  await init();
  const fit = unfold(inverse);
  t.after(fit.free);
  for (const e of expiryViews(fit.surface)) {
    const f = e.forward();
    const call = e.dualGreeks("call", f);
    const put = e.dualGreeks("put", f);
    close(f * (put.delta - call.delta), 1, "inverse put-call slope", 1e-12);
    assert.ok(call.gamma > 0);
    assert.equal(put.gamma, call.gamma);
  }
  const tiny = fit.surface.interpolateExpiry(1e-34);
  assert.equal(tiny.strikeForDelta("call", 0.5), tiny.forward());
  assert.equal(tiny.smileAtDelta("call", 0.25), null);
  assert.equal(tiny.strikeForDelta("call", 0.25), null);
  assert.equal(tiny.ivAtDelta("call", 0.25), null);
});

test("unsupported bases take precedence over invalid coordinates and unavailable wing IV", async t => {
  await init();
  for (const [chain, bases] of [[margin, ["spot"]], [inverse, ["spot", "discounted_forward"]]]) {
    const fit = unfold(chain);
    t.after(fit.free);
    const first = fit.surface.expiry(0);
    for (const e of [first, fit.surface.interpolateExpiry(first.maturity())]) {
      const f = e.forward();
      assert.equal(e.blackGreeks("call", f * 1e100), null);
      for (const basis of bases) {
        assert.throws(() => e.blackGreeks("call", f * 1e100, { basis }), unsupported);
        for (const [query, valid] of [
          [e.smileAtDelta, 0.25], [e.strikeForDelta, 0.25], [e.ivAtDelta, 0.25],
          [e.blackGreeks, f], [e.surfaceGreeks, f],
        ]) {
          assert.throws(() => query("call", valid, { basis }), unsupported);
          assert.throws(() => query("call", 0, { basis }), unsupported);
        }
      }
    }
  }
});

test("smile queries validate own options and arguments only while the fit is live", async t => {
  await init();
  const fit = unfold(input);
  t.after(fit.free);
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

function snapshotQueries(surface, chain, perturbed) {
  const config = { spline: { anchor_weight: 1 } };
  return {
    spec: surface.spec(), selection: surface.quoteSelection(), carry: surface.carry(),
    audit: auditSurface(surface, { chain }), score: scoreQuotes(surface, chain),
    anchored: snapshotOf(perturbed, { config, anchor: surface }),
    expiries: surface.expiries().map(e => {
      const k = e.forward() * 1.05;
      const d = e.distribution();
      return {
        price: e.price("put", k), european: e.europeanPrice("put", k),
        premium: e.earlyExercisePremium("put", k),
        tree: e.pricer({ min_tree_steps: 300 }).price("put", k),
        iv: e.iv(k), smoothed: e.ivSmoothed(k),
        variance: e.modelFreeVariance(), partial: e.modelFreeVarianceIn({ high: k }),
        density: d.density(k), cdf: d.cdf(k), quantile: d.quantile(0.75),
        conditional: d.condition({ low: k }).mean(),
        mean: d.mean(), moments: d.moments(), mode: d.mode(),
      };
    }),
  };
}

for (const [name, chain] of [
  ["European spot", input],
  ["American discrete dividends", fixture("syn_american_discrete_div.json")],
  ["upfront futures", fixture("American futures, upfront")],
  ["daily margin futures", margin],
  ["inverse spot", inverse],
]) {
  test(`object and JSON snapshots preserve pricing, reports and anchors for ${name}`, async t => {
    await init();
    const fit = unfold(chain);
    t.after(fit.free);
    const perturbed = structuredClone(chain);
    for (const q of perturbed.expiries[0].quotes) {
      if (q.ask != null) q.ask += chain.tick;
    }
    const expected = snapshotQueries(fit.surface, chain, perturbed);
    assert.notDeepEqual(expected.anchored, snapshotOf(perturbed));
    const snapshot = fit.surface.toSnapshot();
    fit.free();
    for (const value of [snapshot, JSON.parse(JSON.stringify(snapshot))]) {
      const restored = surfaceFromSnapshot(value);
      t.after(restored.free);
      assert.deepEqual(restored.toSnapshot(), snapshot);
      assert.deepEqual(snapshotQueries(restored, chain, perturbed), expected);
    }
  });
}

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

test("snapshot strings reject lone surrogates before UTF-8 encoding", async () => {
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
      try {
        assert.equal(restored.toSnapshot().expiries[0][key], row[key]);
      } finally {
        restored.free();
      }
    }
  }
});

test("UTF-16 delivery names cannot alias a genuine replacement character", async () => {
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
  try {
    const t = middle.maturity;
    assert.equal(restored.interpolateExpiry(t, { delivery }).delivery(), delivery);
    for (const query of [restored.interpolateExpiry, restored.carry().interpolate]) {
      assert.throws(() => query(t, { delivery: prefix + "\ud800" }), invalidInput);
    }
  } finally {
    restored.free();
  }
});

test("only chains may omit premium style", async () => {
  await init();
  const snap = snapshotOf(margin);
  delete snap.spec.premium_style;
  assert.throws(() => surfaceFromSnapshot(snap), invalidInput);
  const chain = structuredClone(input);
  delete chain.spec.premium_style;
  assert.equal(snapshotOf(chain).spec.premium_style, "upfront");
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

test("long expiry labels preserve leading BOMs in summaries and snapshots", async t => {
  await init();
  const chain = structuredClone(input);
  const label = "\uFEFF" + "合约".repeat(40);
  chain.expiries[0].label = label;
  const fit = unfold(chain);
  t.after(fit.free);
  const snapshot = fit.surface.toSnapshot();
  assert.equal(snapshot.expiries[0].label, label);
  const restored = surfaceFromSnapshot(snapshot);
  t.after(restored.free);
  for (const surface of [fit.surface, restored]) {
    assert.equal(surface.expiryByLabel(label).label(), label);
    assert.equal(surface.toSnapshot().expiries[0].label, label);
  }
});

test("rate_curve accepts null, empty and unsorted points and rejects malformed inputs", async t => {
  await init();
  const base = unfold(input);
  t.after(base.free);
  for (const rate_curve of [null, []]) {
    const fit = unfold({ ...input, rate_curve });
    t.after(fit.free);
    assert.deepEqual(fit.surface.carry().forwards, base.surface.carry().forwards);
    assert.deepEqual(fit.surface.carry().discount_factors, base.surface.carry().discount_factors);
  }
  const points = [{ maturity: 0.1, zero_rate: 0.04 }, { maturity: 0.5, zero_rate: 0.045 }];
  const sorted = unfold({ ...input, rate_curve: points });
  const reversed = unfold({ ...input, rate_curve: [...points].reverse() });
  t.after(sorted.free);
  t.after(reversed.free);
  assert.deepEqual(sorted.surface.carry().forwards, reversed.surface.carry().forwards);
  assert.deepEqual(sorted.surface.carry().discount_factors, reversed.surface.carry().discount_factors);

  const low = unfold({
    ...input,
    rate_curve: [{ maturity: 0.1, zero_rate: 0.01 }, { maturity: 0.5, zero_rate: 0.012 }],
  });
  const high = unfold({
    ...input,
    rate_curve: [{ maturity: 0.1, zero_rate: 0.07 }, { maturity: 0.5, zero_rate: 0.075 }],
  });
  t.after(low.free);
  t.after(high.free);
  assert.ok(low.surface.carry().zero_rates[0] < base.surface.carry().zero_rates[0]);
  assert.ok(base.surface.carry().zero_rates[0] < high.surface.carry().zero_rates[0]);
  assert.ok(high.surface.carry().discount_factors[0] < base.surface.carry().discount_factors[0]);
  assert.ok(base.surface.carry().discount_factors[0] < low.surface.carry().discount_factors[0]);

  for (const bad of [
    "bad",
    {},
    [null],
    [[0.5, 0.04]],
    [{ maturity: "0.5", zero_rate: 0.04 }],
    [{ maturity: 0.5, zero_rate: 0.04, extra: 1 }],
  ]) {
    assert.throws(() => unfold({ ...input, rate_curve: bad }), invalidInput);
  }
  assert.throws(() => unfold({
    ...input,
    spec: { exercise: "european", underlying: "futures", settlement: "linear", premium_style: "futures_style" },
    rate_curve: points,
  }), invalidInput);
});

test("declared_dividends accepts date-only and cash hints, round-trips snapshots and rejects malformed inputs", async t => {
  await init();
  const { input: american } = native.fixtures.find(x => x.file === "syn_american_discrete_div.json");
  const base = unfold(american);
  t.after(base.free);
  for (const declared_dividends of [null, []]) {
    const fit = unfold({ ...american, declared_dividends });
    t.after(fit.free);
    assert.deepEqual(fit.surface.carry().forwards, base.surface.carry().forwards);
    assert.deepEqual(fit.surface.carry().discount_factors, base.surface.carry().discount_factors);
    assert.deepEqual(fit.surface.carry().dividends, base.surface.carry().dividends);
  }

  // Window 1 spans (0.0384, 0.1370) with midpoint ~0.0877; 0.11 is clearly off-midpoint.
  const ex_time = 0.11;
  const fittedDivs = {};
  for (const [name, declared_dividends] of [
    ["dateOnly", [{ ex_time }]],
    ["nullAmount", [{ ex_time, amount: null }]],
    ["cash", [{ ex_time, amount: 0.4 }]],
  ]) {
    const fit = unfold({ ...american, declared_dividends });
    t.after(fit.free);
    assert.equal(fit.audit.passed, true);
    const dividends = fit.surface.carry().dividends;
    assert.equal(dividends.length, 1);
    assert.equal(dividends[0].estimated_time, ex_time);
    fittedDivs[name] = dividends[0];

    const snapshot = fit.surface.toSnapshot();
    assert.equal(snapshot.expiries[1].dividend_ex_time, ex_time);
    const restored = surfaceFromSnapshot(snapshot);
    t.after(restored.free);
    assert.deepEqual(restored.toSnapshot(), snapshot);
    assert.deepEqual(restored.carry().dividends, dividends);
    for (const kind of ["call", "put"]) {
      assert.equal(restored.expiry(1).price(kind, 100), fit.surface.expiry(1).price(kind, 100));
    }
    for (const badEx of [true, "0.11", Number.NaN]) {
      const badSnap = structuredClone(snapshot);
      badSnap.expiries[1].dividend_ex_time = badEx;
      assert.throws(() => surfaceFromSnapshot(badSnap), invalidInput);
    }
  }
  assert.deepEqual(fittedDivs.nullAmount, fittedDivs.dateOnly);
  assert.ok(fittedDivs.cash.estimated_cash < fittedDivs.dateOnly.estimated_cash);

  const pair = [{ ex_time }, { ex_time: 0.2 }];
  const sorted = unfold({ ...american, declared_dividends: pair });
  const reversed = unfold({ ...american, declared_dividends: [...pair].reverse() });
  t.after(sorted.free);
  t.after(reversed.free);
  assert.deepEqual(sorted.surface.carry().forwards, reversed.surface.carry().forwards);
  assert.deepEqual(sorted.surface.carry().dividends, reversed.surface.carry().dividends);

  for (const bad of [
    "bad",
    {},
    [null],
    [[ex_time]],
    [{ ex_time: "0.11" }],
    [{ ex_time: true }],
    [{ ex_time: Number.NaN }],
    [{ ex_time: Number.POSITIVE_INFINITY }],
    [{ ex_time, amount: "0.4" }],
    [{ ex_time, amount: true }],
    [{ ex_time, extra: 1 }],
    [{ ex_time, amount: 0 }],
    [{ ex_time, amount: -0.5 }],
    [{ ex_time, amount: Number.NaN }],
    [{ ex_time, amount: Number.POSITIVE_INFINITY }],
  ]) {
    assert.throws(() => unfold({ ...american, declared_dividends: bad }), invalidInput);
  }
  assert.throws(() => unfold({ ...input, declared_dividends: [{ ex_time: 0.1 }] }), invalidInput);
});

test("diagnostics.confidence reports static evidence for clean, disagreeing and poisoned chains", async t => {
  await init();
  const bimodal = fixture("ext_bimodal_event.json");
  const clean = unfold(bimodal);
  t.after(clean.free);
  assert.deepEqual(clean.diagnostics.confidence, {
    level: "informational",
    reasons: [],
    weak_forwards: [],
    weak_discounts: [],
    rate_disagreement: [],
    max_rate_gap_bp: null,
    dividend_disagreement: [],
    max_dividend_gap_ticks: null,
    suspect_strike: null,
    sensitivity: null,
  });

  // Severely wrong external rate curve flags rate_disagreement and escalates.
  const wrongRate = unfold({
    ...bimodal,
    rate_curve: [{ maturity: 0.1, zero_rate: 0.2 }, { maturity: 1.0, zero_rate: 0.2 }],
  });
  t.after(wrongRate.free);
  assert.equal(wrongRate.diagnostics.confidence.level, "investigate");
  assert.deepEqual(wrongRate.diagnostics.confidence.reasons, ["rate_disagreement"]);
  assert.ok(wrongRate.diagnostics.confidence.rate_disagreement.length > 0);
  assert.ok(wrongRate.diagnostics.confidence.max_rate_gap_bp >= 200);

  // Severely wrong declared cash dividend flags dividend_disagreement on window 1.
  const american = fixture("syn_american_discrete_div.json");
  const wrongDiv = unfold({
    ...american,
    declared_dividends: [{ ex_time: 0.0877, amount: 3.0 }],
  });
  t.after(wrongDiv.free);
  assert.equal(wrongDiv.diagnostics.confidence.level, "investigate");
  assert.ok(wrongDiv.diagnostics.confidence.reasons.includes("dividend_disagreement"));
  assert.deepEqual(wrongDiv.diagnostics.confidence.dividend_disagreement, [1]);
  assert.ok(wrongDiv.diagnostics.confidence.max_dividend_gap_ticks > 50);

  // Poisoned near-ATM quote flags quote_conflict at the exact strike.
  const poisoned = structuredClone(bimodal);
  const frontForward = clean.surface.expiry(0).forward();
  const sortedExpiries = [...poisoned.expiries].sort((a, b) => a.maturity - b.maturity);
  const firstExpiry = sortedExpiries[0];
  let atmQuote = null;
  for (const quote of firstExpiry.quotes) {
    if (quote.kind === "call" && quote.bid != null && quote.ask != null) {
      if (atmQuote === null || Math.abs(quote.strike - frontForward) < Math.abs(atmQuote.strike - frontForward)) {
        atmQuote = quote;
      }
    }
  }
  atmQuote.bid += 2.5;
  atmQuote.ask += 2.5;
  const poisonFit = unfold(poisoned);
  t.after(poisonFit.free);
  const poisonConf = poisonFit.diagnostics.confidence;
  assert.equal(poisonConf.level, "investigate");
  assert.deepEqual(poisonConf.reasons, ["quote_conflict"]);
  assert.equal(poisonConf.suspect_strike?.expiry_index, 0);
  assert.equal(poisonConf.suspect_strike?.strike, atmQuote.strike);
  assert.ok(Number.isFinite(poisonConf.suspect_strike?.score) && poisonConf.suspect_strike.score >= 2);
  assert.equal(poisonConf.sensitivity, null);

  // American stale-tight near-ATM conflict triggers counterfactual refit -> unresolved.
  const americanPoisoned = structuredClone(american);
  const second = [...americanPoisoned.expiries].sort((a, b) => a.maturity - b.maturity)[1];
  const keep = new Set([88.8, 91.8, 94.9, 98.1, 101.5]);
  second.quotes = second.quotes.filter(quote => keep.has(quote.strike));
  for (const quote of second.quotes) {
    if (quote.strike === 94.9) {
      const shift = quote.kind === "call" ? 1.0 : -1.0;
      quote.bid = Math.max(americanPoisoned.tick, quote.bid + shift);
      quote.ask = Math.max(americanPoisoned.tick, quote.ask + shift);
    } else {
      quote.bid = Math.max(americanPoisoned.tick, quote.bid - 0.3);
      quote.ask += 0.3;
    }
  }
  const americanFit = unfold(americanPoisoned);
  t.after(americanFit.free);
  const americanConf = americanFit.diagnostics.confidence;
  assert.equal(americanConf.level, "unresolved");
  assert.ok(americanConf.reasons.includes("quote_conflict"));
  assert.ok(americanConf.reasons.includes("excessive_strike_influence"));
  assert.equal(americanConf.suspect_strike?.expiry_index, 1);
  assert.equal(americanConf.suspect_strike?.strike, 94.9);
  const sensitivity = americanConf.sensitivity;
  assert.ok(sensitivity !== null && typeof sensitivity === "object");
  for (const value of [
    sensitivity.forward_ticks,
    sensitivity.spot_ticks,
    sensitivity.discount_bp,
    sensitivity.dividend_ticks,
  ]) {
    assert.ok(Number.isFinite(value) && value >= 0);
  }
  assert.equal(typeof sensitivity.unstable_dividends, "boolean");
  assert.ok(
    sensitivity.unstable_dividends
      || sensitivity.discount_bp >= 10
      || Math.max(sensitivity.forward_ticks, sensitivity.spot_ticks) >= 5,
  );
});
