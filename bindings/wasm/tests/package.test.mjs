import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";
import { close } from "./limits.mjs";

function printedNumber(output, label) {
  const start = output.indexOf(label);
  assert.notEqual(start, -1, `Missing ${label} in example output`);
  const [token] = output.slice(start + label.length).trimStart().split(/[\s,}]/, 1);
  const value = Number(token);
  assert.ok(token && Number.isFinite(value), `Expected a number after ${label}, got "${token}"`);
  return value;
}

async function checkCarryExample(dir, packageName) {
  const fixture = resolve("../../fixtures/syn_american_discrete_div.json");
  const output = execFileSync(process.execPath, ["carry.ts", fixture], { cwd: dir, encoding: "utf8" });
  // Allow half a unit in the last decimal printed by toFixed(6) or toFixed(9).
  function checkPrinted(label, expected, tolerance = 5e-7) {
    const value = printedNumber(output, label);
    close(value, expected, label, tolerance);
    return value;
  }

  const entry = createRequire(join(dir, "package.json")).resolve(packageName);
  const { init, unfold } = await import(pathToFileURL(entry));
  await init();
  const fit = unfold(JSON.parse(readFileSync(fixture, "utf8")).input);
  try {
    const [event] = fit.surface.carry().dividends;
    checkPrinted("Window ", event.earliest);
    checkPrinted(" to ", event.latest);
    checkPrinted("midpoint", event.estimated_time);
    const pv = checkPrinted("PV", event.present_value);
    const cash = checkPrinted("estimated cash", event.estimated_cash);
    assert.ok(cash > pv && pv > 0, "Estimated cash must exceed positive present value");

    const e = fit.surface.expiry(0);
    const k = e.forward();
    checkPrinted("forward =", k);
    checkPrinted("American put =", e.price("put", k));
    checkPrinted("European equivalent =", e.europeanPrice("put", k));
    const premium = checkPrinted("Early exercise premium =", e.earlyExercisePremium("put", k));
    assert.ok(premium > 0, "Expected a positive early exercise premium");

    const p = e.pricer({ min_tree_steps: 300 });
    checkPrinted("Put with at least 300 steps =", p.price("put", k));
    const ratio = checkPrinted("Normalized at K/F = 1", p.normalized().price("put", 1), 5e-10);
    const log = checkPrinted("Normalized at ln(K/F) = 0", p.logMoneyness().price("put", 0), 5e-10);
    close(log, ratio, "normalized put at log moneyness zero", 1e-9);
  } finally {
    fit.free();
  }
}

// A self-import inside the repo can succeed even when npm omitted dist/.
test("install the archive offline, check public types and run both Node examples", async t => {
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
  for (const file of ["sample.types.ts", "pricing.types.ts"]) copyFileSync("tests/" + file, join(dir, file));
  // The public types must also work without DOM or Node ambient declarations.
  execFileSync(process.execPath, [
    resolve("node_modules/typescript/bin/tsc"), "--strict", "--target", "es2022", "--lib", "es2022",
    "--module", "nodenext", "--noEmit", "sample.types.ts", "pricing.types.ts",
  ], { cwd: dir });
  execFileSync(process.execPath, [
    resolve("node_modules/typescript/bin/tsc"), "--strict", "--target", "es2022",
    "--module", "nodenext", "--noEmit", "quickstart.ts",
  ], { cwd: dir });
  const output = execFileSync(process.execPath, ["quickstart.ts"], { cwd: dir, encoding: "utf8" });
  close(printedNumber(output, "call:"), 2.853987, "call", 1e-5);
  close(printedNumber(output, "iv:"), 0.199986, "iv", 1e-5);
  await checkCarryExample(dir, pkg.name);
});
