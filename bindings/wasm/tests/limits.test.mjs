import assert from "node:assert/strict";
import { test } from "node:test";
import { checkSummary, checkNative, checkWasmGreeks, wasmCarryTolerance } from "./limits.mjs";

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

test("Wasm Greeks tolerate scaled rounding but preserve coin gamma and missing IV", () => {
  const reference = { smile: { strike: 50_000 }, black: null, dual: { gamma: 2e-9 } };
  const rounded = { ...reference, smile: { strike: 50_000.001 } };
  checkWasmGreeks(rounded, reference, "inverse");
  for (const change of [
    { smile: { strike: 50_001 } }, { black: 0 }, { black: undefined },
    { dual: { gamma: 0 } }, { dual: { gamma: null } },
  ]) {
    assert.throws(() => checkWasmGreeks({ ...rounded, ...change }, reference, "inverse"), assert.AssertionError);
  }
});

test("a passing audit cannot hide a different solver status", () => {
  const reference = {
    file: "ext_5min_0dte.json", status: "AlmostSolved", passed: true,
    expiries: [{ label: "2026-12-10-5M" }],
  };
  const solved = { ...reference, status: "Solved" };
  checkSummary(reference, reference, reference.file);
  assert.throws(() => checkSummary(solved, reference, reference.file), assert.AssertionError);
});

test("a native binding must retain native precision", () => {
  assert.throws(() => checkNative(1.954501, 1.954647, "IV"), /IV/);
  assert.throws(() => checkNative(1 + 2e-10, 1, "price"), /price/);
  assert.doesNotThrow(() => checkNative(1 + 1e-11, 1, "price"));
});
