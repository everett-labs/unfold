// Optional integration check. The two packages still build and test independently.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { checkSummary, checkNative, checkWasmGreeks } from "../wasm/tests/limits.mjs";
import { comparePricing } from "../wasm/tests/pricing.mjs";
import { collect, compare, compareSnapshots, nativeReference, snapshotInputs, variancePoints } from "../wasm/tests/parity.mjs";

const python = process.env.PYTHON || fileURLToPath(new URL("../python/.venv/bin/python", import.meta.url));
const native = nativeReference();

// The Python process receives inputs and query coordinates only, never expected values.
function collectPython(input) {
  const script = fileURLToPath(new URL("./collect.py", import.meta.url));
  const py = JSON.parse(execFileSync(python, ["-I", "-B", script], {
    input: JSON.stringify(input), encoding: "utf8", maxBuffer: 4 * 1024 * 1024,
  }));
  assert.equal(py.target, native.target,
    `Python (${py.target}) and Rust (${native.target}) must run on the same target. Check PYTHON and CARGO_BUILD_TARGET.`);
  return py;
}

const snapshots = snapshotInputs(native);
const { restored } = collectPython({ snapshots });
compareSnapshots(restored, native, "Rust → Python");
compareSnapshots(await collect({ snapshots }), native, "Rust → Node");
const exported = snapshots.map((item, i) => ({ ...item, snapshot: restored[i].snapshot }));
compareSnapshots(await collect({ snapshots: exported }), native, "Python → Node");

const py = collectPython({
  input: native.input,
  interpolationInputs: native.interpolationInputs,
  strike: native.strike,
  point: native.pricing.point,
  sparse: native.sparse.map(item => item.input),
  rejected: native.rejected.map(item => item.spec),
  fixtures: native.fixtures.map(item => ({
    input: item.input, strikes: item.expiries.map(e => e.values.forward),
    points: item.expiries.map(e => e.pricing.point), variancePoints: variancePoints(item),
  })),
});
assert.deepEqual(py.errors, native.checks.errors, "Python error kind, message, causes and expiry indices");
assert.deepEqual(py.rejected, native.rejected.map(item => item.error), "Unsupported contract combinations");
checkNative(py.overrides, native.checks.overrides, "Configured fit and score_quotes");
checkSummary(py, native.summary, "Quick start");
checkNative(py.greeks, native.checks.greeks, "Quick start Greeks");
checkNative(py.greekGrid, native.checks.greekGrid, "Quick start Greek columns");
checkNative(py.greekWings, native.checks.greekWings, "Quick start wings");
checkSummary(py.editedSummary, native.checks.editedSummary, "Edited quotes");
assert.equal(py.fixtures.length, native.fixtures.length);
for (const [i, item] of native.fixtures.entries()) {
  const actual = py.fixtures[i];
  checkSummary(actual, item, item.file);
  checkNative(actual.interpolatedVariance, item.interpolatedVariance, item.file + ".interpolatedVariance");
  assert.equal(actual.expiries.length, item.expiries.length);
  item.expiries.forEach(({ label, maturity, values, greeks }, j) => {
    const e = actual.expiries[j];
    assert.equal(e.label, label, item.file);
    assert.equal(e.maturity, maturity, item.file);
    checkNative(e.values, values, `${item.file}[${j}]`);
    checkNative(e.greeks, greeks, `${item.file}[${j}].greeks`);
  });
}
checkNative(py.interpolation, native.interpolation, "interpolation");
comparePricing(py, native, { python: true });

const wasm = await collect(native);
compare(wasm, native);
checkWasmGreeks(wasm.checks.greekGrid, py.greekGrid, "Python and Wasm Greek columns");
checkNative(py.statistics, native.checks.edges.statistics, "conditional statistics");
for (const [name, err] of Object.entries(py.boundary)) {
  assert.deepEqual(err, wasm.checks.boundary[name], name);
}
assert.deepEqual(py.oneSided, wasm.oneSided);
assert.deepEqual(Object.keys(py.edges), Object.keys(wasm.selected));
checkNative(py.edges, native.checks.selected, "selected");
for (const [key, column] of Object.entries(py.edges)) {
  assert.equal(column.length, wasm.selected[key].length);
  column.forEach((value, i) => {
    const actual = wasm.selected[key][i];
    if (value === null || value === 0 || key === "strike") assert.equal(actual, value);
    else assert.ok(Number.isFinite(actual) && Math.abs(actual / value - 1) <= 1e-4, `${key}[${i}]`);
  });
}

checkNative(py.smoothedWing, native.checks.edges.smoothedWing, "smoothedWing");
checkNative(py.logAtForward, native.checks.edges.logAtForward, "logAtForward");
checkNative(py.ratioZeroPrices, native.checks.edges.ratioZeroPrices, "ratioZeroPrices");
checkNative(py.values, native.values, "Quick start");
checkNative(py.edited, native.checks.edited, "Edited quotes");
checkNative(py.plots, native.checks.plots, "Grid");
console.log(`Python ${py.python} and Rust ${native.target} passed`);
