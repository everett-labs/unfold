import assert from "node:assert/strict";

export function close(actual, expected, label, tolerance = 1e-7) {
  if (expected && typeof expected === "object" && !Array.isArray(expected)) {
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), label);
    for (const [key, value] of Object.entries(expected)) close(actual[key], value, `${label}.${key}`, tolerance);
    return;
  }
  if (typeof expected !== "number") return assert.deepEqual(actual, expected, label);
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
    `${label}: got ${actual}, expected ${expected} ± ${tolerance}`);
}

// Underlying amounts range from FX to BTC. Rates, factors and variance
// have an absolute error budget regardless of the underlying's scale.
export function wasmAmountTolerance(expected) {
  return 1e-7 * Math.max(1, Math.abs(expected));
}

export const WASM_IV_TOLERANCE = 1e-4;
export const WASM_FACTOR_TOLERANCE = 1e-8;
const carryAmounts = new Set(["spot", "forwards", "prepaid_forwards", "present_value", "estimated_cash"]);

export function wasmCarryTolerance(field, expected) {
  return carryAmounts.has(field) ? wasmAmountTolerance(expected) : WASM_FACTOR_TOLERANCE;
}

// The Python wheel and native reference must run on the same target.
export function checkNative(actual, expected, label) {
  if (typeof expected === "number") {
    close(actual, expected, label, 1e-12 + 1e-10 * Math.abs(expected));
  } else if (expected && typeof expected === "object") {
    assert.equal(Array.isArray(actual), Array.isArray(expected), label);
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), label);
    for (const [key, value] of Object.entries(expected)) checkNative(actual[key], value, `${label}.${key}`);
  } else {
    assert.equal(actual, expected, label);
  }
}

export function checkSummary(actual, expected, name) {
  for (const key of ["status", "passed", "spec", "quote_selection", "quotes", "evaluated"]) {
    assert.deepEqual(actual[key], expected[key], `${name}.${key}`);
  }
}
