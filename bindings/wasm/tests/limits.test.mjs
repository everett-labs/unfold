import assert from "node:assert/strict";
import { test } from "node:test";
import { checkSummary, checkNative, wasmCarryTolerance, wasmLimits } from "./limits.mjs";

const reference = {
  file: "ext_5min_0dte.json", status: "AlmostSolved", passed: true,
  expiries: [{ label: "2026-12-10-5M" }, { label: "next" }],
};
const solved = { ...reference, status: "Solved" };
const ordinary = { iv: 1e-4, density: 1e-5, probAbove: 1e-6 };

test("Wasm carry tolerances scale only amounts in underlying units", () => {
  for (const field of ["spot", "forwards", "prepaid_forwards", "present_value", "estimated_cash"]) {
    assert.equal(wasmCarryTolerance(field, 0.25), 1e-7, field);
    assert.equal(wasmCarryTolerance(field, 50_000), 5e-3, field);
    assert.equal(wasmCarryTolerance(field, -50_000), 5e-3, field);
  }
  for (const field of ["discount_factors", "zero_rates", "implied_yields"]) {
    assert.equal(wasmCarryTolerance(field, 0.25), 1e-8, field);
    assert.equal(wasmCarryTolerance(field, 50_000), 1e-8, field);
  }
});

test("a native binding must retain the exact solver status and native precision", () => {
  checkSummary(reference, reference, "Python");
  assert.throws(() => checkSummary(solved, reference, "Python"), /Python.status/);
  assert.throws(() => checkNative(1.954501, 1.954647, "IV"), /IV/);
  assert.throws(() => checkNative(1 + 2e-10, 1, "price"), /price/);
  assert.doesNotThrow(() => checkNative(1 + 1e-11, 1, "price"));
});

test("cross-target allowances require the audited five-minute case in the observed direction", () => {
  const check = (actual, expected) => checkSummary(actual, expected, "Wasm", { wasm: true });
  check(solved, reference);
  assert.deepEqual(wasmLimits(solved, reference, 0), { iv: 2e-4, density: 2e-5, probAbove: 2e-6 });
  assert.deepEqual(wasmLimits(solved, reference, 1), ordinary);
  assert.deepEqual(wasmLimits(solved, solved, 0), ordinary);
  assert.throws(() => check(reference, solved), /Wasm.status/);
  assert.throws(() => check({ ...solved, passed: false }, reference), /Wasm.passed/);
  for (const change of [{ passed: false }, { file: "other.json" }, { expiries: [{ label: "other" }] }]) {
    const other = { ...reference, ...change };
    const result = { ...solved, ...change };
    assert.throws(() => check(result, other), /Wasm.status/);
    assert.deepEqual(wasmLimits(result, other, 0), ordinary);
  }
});
