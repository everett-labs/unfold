import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { close, wasmAmountTolerance, wasmCarryTolerance, WASM_FACTOR_TOLERANCE } from "./limits.mjs";
import { nativeReference } from "./parity.mjs";

function printedNumber(output, label) {
  const start = output.indexOf(label);
  assert.notEqual(start, -1, `Missing ${label} in example output`);
  const [token] = output.slice(start + label.length).trimStart().split(/[\s,}]/, 1);
  const value = Number(token);
  assert.ok(token && Number.isFinite(value), `Expected a number after ${label}, got "${token}"`);
  return value;
}

function checkBracket(quotes, kind, strike, price) {
  const side = quotes.filter(q => q.kind === kind).sort((a, b) => a.strike - b.strike);
  const left = side.findLast(q => q.strike < strike);
  const right = side.find(q => q.strike > strike);
  assert.ok(left && right, `Missing neighboring ${kind} quotes at ${strike}`);
  const [low, high] = kind === "put" ? [left, right] : [right, left];
  assert.ok(Number.isFinite(low.ask) && Number.isFinite(high.bid), `Missing ${kind} spread bounds at ${strike}`);
  assert.ok(low.ask < price && price < high.bid, `${kind} at ${strike}: expected ${low.ask} < ${price} < ${high.bid}`);
}

function checkQuickstartExample(dir, { input, strike, values }) {
  const output = execFileSync(process.execPath, ["quickstart.ts"], { cwd: dir, encoding: "utf8" });
  const forward = printedNumber(output, "forward:");
  const zeroRate = printedNumber(output, "zeroRate:");
  const call = printedNumber(output, "call:");
  const put = printedNumber(output, "put:");
  close(forward, values.forward, "forward", wasmAmountTolerance(values.forward));
  close(zeroRate, values.zeroRate, "zeroRate", WASM_FACTOR_TOLERANCE);
  close(call, values.call, "call");
  close(put, values.put, "put");
  close(printedNumber(output, "iv:"), values.iv, "iv");

  const [{ quotes, maturity }] = input.expiries;
  close(call - put, Math.exp(-zeroRate * maturity) * (forward - strike), "put-call parity");
  checkBracket(quotes, "call", strike, call);
  checkBracket(quotes, "put", strike, put);
}

function checkCarryExample(dir, { file, input, carry, expiries }) {
  const fixture = resolve("../../fixtures", file);
  const output = execFileSync(process.execPath, ["carry.ts", fixture], { cwd: dir, encoding: "utf8" });
  // Add half a unit in the last printed decimal to the Wasm vs Rust budget.
  const fixed6 = 5e-7, fixed9 = 5e-10;
  function checkPrinted(label, expected, tolerance, rounding = fixed6) {
    const value = printedNumber(output, label);
    close(value, expected, label, tolerance + rounding);
    return value;
  }

  const [event] = carry.dividends;
  const dividend = (label, field) => checkPrinted(label, event[field], wasmCarryTolerance(field, event[field]));
  const earliest = dividend("Window ", "earliest");
  const latest = dividend(" to ", "latest");
  const midpoint = dividend("midpoint", "estimated_time");
  const pv = dividend("PV", "present_value");
  const cash = dividend("estimated cash", "estimated_cash");
  assert.ok(earliest < midpoint && midpoint < latest);
  close(midpoint, (earliest + latest) / 2, "dividend midpoint", 2 * fixed6);
  assert.ok(cash > pv && pv > 0, "Estimated cash must exceed positive present value");

  const [{ label, values, pricing }] = expiries;
  const { quotes } = input.expiries.find(e => e.label === label);
  const priceTolerance = input.tick / 100;
  const forward = checkPrinted("forward =", values.forward, wasmAmountTolerance(values.forward));
  const americanPut = checkPrinted("American put =", pricing.default.prices[1], priceTolerance);
  const europeanPut = checkPrinted("European equivalent =", pricing.default.european[1], priceTolerance);
  const premium = checkPrinted("Early exercise premium =", pricing.default.premium[1], 1e-8);
  assert.ok(americanPut > europeanPut && europeanPut > 0);
  assert.ok(premium > 0, "Expected a positive early exercise premium");
  close(premium, americanPut - europeanPut, "early exercise premium", 3 * fixed6);
  checkBracket(quotes, "put", forward, americanPut);

  const refined = checkPrinted("Put with at least 300 steps =", pricing.tree.prices[1], priceTolerance);
  close(refined - europeanPut, pricing.tree.premium[1], "300-step early exercise premium", 1e-8 + 2 * fixed6);
  const scale = pricing.prepaidForward;
  const normalizedTolerance = priceTolerance / scale;
  const ratio = checkPrinted("Normalized at K/F = 1", pricing.normalized.prices[1], normalizedTolerance, fixed9);
  const log = checkPrinted("Normalized at ln(K/F) = 0", pricing.log.prices[1], normalizedTolerance, fixed9);
  close(log, ratio, "normalized put at log moneyness zero", 2 * fixed9);
  // Both printed prices use the same tree. Only the scale comes from Rust.
  close(refined, ratio * scale, "normalized put in cash units",
    fixed6 + fixed9 * scale + ratio * wasmAmountTolerance(scale));
}

// A self-import inside the repo can succeed even when npm omitted dist/.
test("install the archive offline, check public types and run both Node examples", t => {
  const dir = mkdtempSync(join(tmpdir(), "unfold-consumer-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const npm = ["--offline", "--ignore-scripts", "--no-audit", "--no-fund", "--cache", join(dir, "cache")];
  const archive = process.env.UNFOLD_TARBALL ? resolve(process.env.UNFOLD_TARBALL) : undefined;
  const [pkg] = JSON.parse(execFileSync("npm", [
    "pack", archive ?? ".", ...npm, "--json", "--pack-destination", dir,
  ], { encoding: "utf8" }));
  assert.equal(pkg.name, "@everett-labs/unfold-js");
  assert.equal(pkg.version, JSON.parse(readFileSync("package.json", "utf8")).version);
  for (const entry of ["index.js", "node.js", "index.d.ts", "unfold.wasm", "LICENSE", "THIRD-PARTY-NOTICES"]) {
    assert.ok(pkg.files.some(f => f.path === "dist/" + entry), entry);
  }
  writeFileSync(join(dir, "package.json"), '{"private":true,"type":"module"}');
  execFileSync("npm", ["install", ...npm, archive ?? "./" + pkg.filename], { cwd: dir });
  const root = join(dir, "node_modules", pkg.name);
  const installed = file => readFileSync(join(root, file));
  for (const { path } of pkg.files) {
    assert.match(path, /^(?:README\.md|package\.json|dist\/(?:index\.js|node\.js|[a-z]+\.d\.ts|unfold\.wasm|LICENSE|THIRD-PARTY-NOTICES))$/);
    const bytes = installed(path);
    assert.ok(!bytes.includes(homedir()) && !bytes.includes(resolve("../..")), `Local path in ${path}`);
  }
  // The installed entry points and Wasm must match the files used for parity.
  for (const path of ["dist/index.js", "dist/node.js", "dist/unfold.wasm"]) {
    assert.ok(installed(path).equals(readFileSync(path)), path);
  }
  const notices = installed("dist/THIRD-PARTY-NOTICES").toString();
  for (const dependency of ["@msgpack/msgpack", "amd", "libm", "clarabel", "rmp-serde", "self_cell"]) {
    assert.ok(notices.includes(dependency + " "), dependency);
  }
  for (const example of ["quickstart.ts", "carry.ts"]) copyFileSync("examples/" + example, join(dir, example));
  for (const file of ["evaluate.types.ts", "pricing.types.ts"]) copyFileSync("tests/" + file, join(dir, file));
  // The public types must also work without DOM or Node ambient declarations.
  execFileSync(process.execPath, [
    resolve("node_modules/typescript/bin/tsc"), "--strict", "--target", "es2022", "--lib", "es2022",
    "--module", "nodenext", "--noEmit", "evaluate.types.ts", "pricing.types.ts",
  ], { cwd: dir });
  execFileSync(process.execPath, [
    resolve("node_modules/typescript/bin/tsc"), "--strict", "--target", "es2022",
    "--module", "nodenext", "--noEmit", "quickstart.ts",
  ], { cwd: dir });
  const native = nativeReference();
  checkQuickstartExample(dir, native);
  checkCarryExample(dir, native.fixtures.find(x => x.file === "syn_american_discrete_div.json"));
});
