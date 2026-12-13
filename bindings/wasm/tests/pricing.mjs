import assert from "node:assert/strict";
import { checkNative, close, wasmCarryTolerance, WASM_FACTOR_TOLERANCE, wasmLimits } from "./limits.mjs";

// Both the native Python package and Wasm are measured against the Rust
// example. Price tolerances below are in the units returned by each view.
export function comparePricing(actual, native, { python = false } = {}) {
  const check = python ? checkNative : close;
  const checkCarryValue = python ? checkNative : (value, expected, label, field) =>
    close(value, expected, label, wasmCarryTolerance(field, expected));
  const sources = new Set();
  let hasDividends = false;
  function checkCarry(curve, expected, name) {
    assert.deepEqual(Object.keys(curve).sort(), Object.keys(expected).sort(), name);
    for (const s of curve.sources) sources.add(s.kind);
    for (const [field, values] of Object.entries(expected)) {
      const col = curve[field];
      if (values === null || ["sources", "labels", "deliveries", "maturities"].includes(field)) {
        assert.deepEqual(col, values, name + "." + field);
      } else if (field === "spot") {
        checkCarryValue(col, values, name + "." + field, field);
      } else {
        assert.equal(col.length, values.length, name + "." + field);
        values.forEach((v, i) => {
          if (field !== "dividends") {
            return checkCarryValue(col[i], v, `${name}.${field}[${i}]`, field);
          }
          hasDividends = true;
          assert.deepEqual(Object.keys(col[i]).sort(), Object.keys(v).sort());
          for (const key of ["earliest", "latest", "estimated_time"]) {
            assert.equal(col[i][key], v[key], `${name}.dividends[${i}].${key}`);
          }
          for (const key of ["present_value", "estimated_cash"]) {
            checkCarryValue(col[i][key], v[key], `${name}.dividends[${i}].${key}`, key);
          }
        });
      }
    }
  }
  function expiry(q, ref, curve, index, { spec, tick }, name, ivLimit = 1e-4) {
    const path = `${name}[${index}]`;
    assert.deepEqual(Object.keys(q).sort(), Object.keys(ref).sort(), path);
    assert.deepEqual(q.point, ref.point, path + ".point");
    const fields = {
      discountFactor: "discount_factors", prepaidForward: "prepaid_forwards",
      impliedYield: "implied_yields", carrySource: "sources",
    };
    for (const [key, column] of Object.entries(fields)) {
      assert.deepEqual(q[key], curve[column]?.[index] ?? null, path + "." + column);
      checkCarryValue(q[key], ref[key], path + "." + key, column);
    }
    check(q.atmTotalVariance, ref.atmTotalVariance, path + ".atmTotalVariance", WASM_FACTOR_TOLERANCE);
    check(q.ivSmoothed, ref.ivSmoothed, path + ".ivSmoothed", ivLimit);
    const scale = spec.settlement === "inverse" ? 1 : ref.prepaidForward ?? curve.forwards[index];
    for (const view of ["default", "tree", "normalized", "log"]) {
      const unit = view === "normalized" || view === "log" ? scale : 1;
      for (const key of ["prices", "european", "premium"]) {
        const got = q[view][key], expected = ref[view][key];
        assert.equal(got.length, expected.length);
        expected.forEach((v, i) => {
          const label = `${path}.${view}.${key}[${i}]`;
          check(got[i], v, label, (key === "premium" ? 1e-8 : tick / 100) / unit);
        });
      }
      for (const i of [0, 1]) {
        assert.equal(q[view].prices[i] - q[view].european[i], q[view].premium[i], path + "." + view);
      }
    }
  }
  checkCarry(actual.carry, native.carry, "quickstart");
  assert.deepEqual(actual.carry.dividends, []);
  expiry(actual.pricing, native.pricing, actual.carry, 0, native.input, "quickstart");
  assert.equal(actual.sparse.length, native.sparse.length);
  native.sparse.forEach(({ carry }, i) => checkCarry(actual.sparse[i], carry, `sparse[${i}]`));
  native.fixtures.forEach(({ file, carry, expiries, input }, i) => {
    const fit = actual.fixtures[i];
    checkCarry(fit.carry, carry, file);
    expiries.forEach(({ pricing }, j) => {
      const ivLimit = python ? undefined : wasmLimits(fit, native.fixtures[i], j).iv;
      expiry(fit.expiries[j].pricing, pricing, fit.carry, j, input, file, ivLimit);
    });
  });
  assert.ok(hasDividends, "Expected at least one inferred window");
  assert.deepEqual(sources, new Set(["joint_fit", "public_forward", "inverse_parity",
    "interpolated", "flat_extrapolation", "spot_reference"]));
}
