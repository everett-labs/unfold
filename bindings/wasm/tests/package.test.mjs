import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { close } from "./limits.mjs";

function printedNumber(output, label) {
  const start = output.indexOf(label);
  assert.notEqual(start, -1, `Missing ${label} in example output`);
  const [token] = output.slice(start + label.length).trimStart().split(/[\s,}]/, 1);
  const value = Number(token);
  assert.ok(token && Number.isFinite(value), `Expected a number after ${label}, got "${token}"`);
  return value;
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
  const carry = execFileSync(process.execPath, [
    "carry.ts", resolve("../../fixtures/syn_american_discrete_div.json"),
  ], { cwd: dir, encoding: "utf8" });
  close(printedNumber(carry, "estimated cash"), 0.387734, "estimated cash", 1e-5);
  close(printedNumber(carry, "Early exercise premium ="), 0.001408, "early exercise premium", 1e-5);
  const ratio = printedNumber(carry, "Normalized at K/F = 1");
  const log = printedNumber(carry, "Normalized at ln(K/F) = 0");
  close(ratio, 0.020355, "normalized put", 1e-6);
  close(log, ratio, "normalized put at log moneyness zero", 1e-9);
});
