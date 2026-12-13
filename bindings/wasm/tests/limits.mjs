import assert from "node:assert/strict";

export function close(actual, expected, label, tolerance = 1e-7) {
  if (typeof expected !== "number") return assert.deepEqual(actual, expected, label);
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
    `${label}: got ${actual}, expected ${expected} ± ${tolerance}`);
}

// Underlying amounts range from FX to BTC. Rates, factors and variance
// have an absolute error budget regardless of the underlying's scale.
export function wasmAmountTolerance(expected) {
  return 1e-7 * Math.max(1, Math.abs(expected));
}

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

// The five-minute chain can reach the relaxed convergence threshold on
// native x86_64 while Wasm reaches the requested one. Keep the raw statuses.
// The reverse transition, audit failures and other fixtures remain errors.
function fiveMinuteSolve(actual, expected) {
  return expected.file === "ext_5min_0dte.json" &&
    expected.status === "AlmostSolved" && actual.status === "Solved" &&
    expected.passed === true && actual.passed === true &&
    expected.expiries[0]?.label === "2026-12-10-5M";
}

export function checkSummary(actual, expected, name, { wasm = false } = {}) {
  for (const key of ["passed", "spec", "quote_selection", "quotes", "evaluated"]) {
    assert.deepEqual(actual[key], expected[key], `${name}.${key}`);
  }
  if (!wasm || !fiveMinuteSolve(actual, expected)) {
    assert.equal(actual.status, expected.status, `${name}.status`);
  }
}

// Give each of the two solver termination levels one ordinary error budget
// only for the sensitive first expiry. Price and variance bounds stay fixed.
export function wasmLimits(actual, expected, index) {
  const factor = index === 0 && fiveMinuteSolve(actual, expected) ? 2 : 1;
  return { iv: factor * 1e-4, density: factor * 1e-5, probAbove: factor * 1e-6 };
}
