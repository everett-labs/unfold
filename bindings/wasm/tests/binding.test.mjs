import assert from "node:assert/strict";
import { test } from "node:test";
import { call, init, put, unfold, UnfoldError } from "@everett-labs/unfold-js";
import { close } from "./limits.mjs";
import { nativeReference, collect, compare } from "./parity.mjs";

const native = nativeReference();
const { input } = native;

test("explicit initialization, native Rust parity and recovery from errors", async () => {
  assert.throws(() => unfold(input), /await init/);
  const actual = await collect(native);
  compare(actual, native);
});

test("borrowed views share a lifetime, copied results survive free and memory growth", async () => {
  await init();
  const f = unfold(input);
  const e = f.surface.expiry(0);
  const d = e.distribution();
  const strikes = Float64Array.of(1, 100, 102.5, 100);
  const sample = e.sample(strikes);
  assert.deepEqual(Object.keys(sample), ["strike", "call", "put", "iv", "density"]);
  assert.deepEqual(sample.strike, strikes);
  assert.notEqual(sample.strike.buffer, strikes.buffer);
  assert.ok(sample.call instanceof Float64Array);
  assert.ok(sample.put instanceof Float64Array);
  assert.ok(sample.density instanceof Float64Array);
  assert.equal(sample.iv[0], null);
  for (const [i, k] of strikes.entries()) {
    assert.equal(sample.call[i], e.price("call", k));
    assert.equal(sample.put[i], e.price("put", k));
    assert.equal(sample.iv[i], e.iv(k));
    assert.equal(sample.density[i], d.density(k));
  }
  assert.equal(e.sample(new Float64Array(32_768).fill(100)).iv.at(-1), sample.iv[1]);
  assert.deepEqual(e.prices([]), []);
  assert.equal(f.surface.expiryByLabel("missing"), null);
  for (const i of [-1, 0.5, NaN, 1, 2**32]) assert.equal(f.surface.expiry(i), null);
  assert.equal(e.label(), null);
  close(e.maturity(), 90 / 365, "maturity", 1e-12);
  assert.equal(f.diagnostics.n_quotes, 10);
  assert.ok(f.diagnostics.timing.total_ms >= 0);
  f.free();
  f.free();
  assert.throws(() => f.surface.expiry(0), ReferenceError);
  assert.throws(() => e.forward(), ReferenceError);
  assert.throws(() => d.cdf(90), ReferenceError);
  assert.throws(() => e.sample([]), ReferenceError);
  assert.ok(Math.abs(sample.call[2] - native.values.call) < 1e-7);
});

test("futures calendars compare only expiries on the same delivery", async () => {
  await init();
  const spec = { ...input.spec, underlying: "futures", premium_style: "futures_style" };
  const expiry = maturity => ({ ...input.expiries[0], maturity, public_forward: 100 });
  const chain = { ...input, spec, expiries: [expiry(0.5), expiry(0.75), expiry(0.25)] };
  const independent = unfold(chain);
  assert.deepEqual(independent.surface.carry().deliveries, [null, null, null]);
  assert.equal(independent.audit.passed, true);
  const check = independent.audit.calendar;
  assert.equal(check.passed, null);
  assert.equal(check.max_violation, null);
  assert.deepEqual([check.checked_pairs, check.skipped_pairs], [0, 2]);
  independent.free();

  chain.expiries.forEach((e, i) => { e.delivery = i === 0 ? "B" : "A"; });
  const fit = unfold(chain);
  const views = fit.surface.expiries();
  assert.deepEqual(views.map(e => e.delivery()), ["A", "B", "A"]);
  assert.deepEqual(fit.surface.carry().deliveries, ["A", "B", "A"]);
  assert.equal(views[0].forward(), views[2].forward());
  const calendar = fit.audit.calendar;
  assert.equal(calendar.passed, true);
  assert.deepEqual([calendar.checked_pairs, calendar.skipped_pairs], [1, 2]);
  fit.free();
  assert.throws(() => views[0].delivery(), ReferenceError);
  for (const delivery of [" ", 42]) {
    chain.expiries[0].delivery = delivery;
    assert.throws(() => unfold(chain), /delivery/);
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
  assert.equal(e.label(), "90天合约");
  assert.equal(fit.surface.expiryByLabel("90天合約"), null);
  const invalid = err => err instanceof UnfoldError && err.kind === "InvalidInput";
  assert.throws(() => call(90, 1, 2, { kind: "put" }), invalid);
  assert.throws(() => unfold({ ...c, extra: 0 }), invalid);
  assert.throws(() => unfold({ ...c, tick: "0.01" }), invalid);
  assert.throws(() => unfold({ ...c, tick: undefined }), invalid);
  assert.throws(() => e.iv("100"), invalid);
  assert.throws(() => e.price(0, 100), invalid);
  assert.throws(() => e.price("CALL", 100), invalid);
  assert.throws(() => e.sample([100, 0]), invalid);
  fit.free();
});

test("immutable carry snapshots outlive the fit, borrowed views share its lifetime", async () => {
  await init();
  const { input } = native.fixtures.find(x => x.file === "syn_american_discrete_div.json");
  const fit = unfold(input);
  const e = fit.surface.expiry(2);
  const carry = fit.surface.carry();
  const source = e.carrySource();
  const p = e.pricer({ min_tree_steps: 300 });
  const log = p.logMoneyness();
  const dist = e.distribution();
  const before = structuredClone(carry);
  assert.ok(carry.dividends.length > 0);
  assert.equal(source, carry.sources[2]);
  assert.throws(() => { carry.forwards[2] = 0; }, TypeError);
  assert.throws(() => { carry.dividends[0].estimated_cash = 0; }, TypeError);
  assert.throws(() => { source.kind = "public_forward"; }, TypeError);
  assert.throws(() => { carry.spot = 0; }, TypeError);
  assert.throws(() => carry.labels.pop(), TypeError);
  const k = 105;
  const premium = p.earlyExercisePremium("put", k);
  assert.ok(premium > 0);
  assert.notEqual(premium, e.earlyExercisePremium("put", k));
  const another = unfold(input);
  try {
    fit.free();
    fit.free();
    for (const query of [
      () => fit.surface.carry(), () => e.carrySource(), () => e.discountFactor(), () => e.impliedYield(),
      () => e.prepaidForward(), () => e.atmTotalVariance(), () => e.ivSmoothed(k), () => e.pricer(),
      () => p.normalized(), () => log.logMoneyness(), () => p.price("put", k), () => p.prices([]),
      () => log.europeanPrice("call", 0), () => p.earlyExercisePremium("put", k), () => dist.normalized(),
    ]) assert.throws(query, ReferenceError);
    const other = another.surface.expiry(2).pricer({ min_tree_steps: 300 });
    assert.equal(other.earlyExercisePremium("put", k), premium);
    assert.deepEqual(carry, before);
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
      assert.throws(() => e.pricer({ min_tree_steps: n }), UnfoldError);
    }
    for (const options of [300, null, [], new Map([["min_tree_steps", 1]]), { minTreeSteps: 2 }]) {
      assert.throws(() => e.pricer(options), UnfoldError);
    }
    // Layout::array::<f64>(n + 1) on wasm32. Validate only, never price a huge tree.
    assert.doesNotThrow(() => e.pricer({ min_tree_steps: 2**28 - 2 }));
    assert.throws(() => e.pricer({ min_tree_steps: 2**28 - 1 }), /too large for the time grid/);
    for (const options of [undefined, {}, { min_tree_steps: null }]) {
      assert.equal(e.pricer(options).price("call", 100), p.price("call", 100));
    }
    assert.deepEqual(p.prices([]), []);
    assert.throws(() => p.europeanPrice("put", false), UnfoldError);
    assert.throws(() => p.earlyExercisePremium("CALL", 100), UnfoldError);
    assert.throws(() => e.ivSmoothed(true), UnfoldError);
    assert.equal(p.earlyExercisePremium("call", 100), 0);
  } finally {
    f.free();
  }
});
