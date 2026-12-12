import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { resolve } from "node:path";
import { build } from "esbuild";
import { notices } from "./notices.mjs";

const cargo = (args, options) => execFileSync("cargo", [...args, "--locked", "--release"], options);
const check = config => execFileSync(process.execPath, ["node_modules/typescript/bin/tsc", "-p", config], { stdio: "inherit" });

const target = "wasm32-wasip1";
const metadata = JSON.parse(execFileSync("cargo", [
  "metadata", "--format-version=1", "--locked", "--filter-platform", target,
], { encoding: "utf8" }));
const pkg = JSON.parse(readFileSync("package.json", "utf8"));
const core = metadata.packages.filter(p => p.name === "unfold-core");
if (pkg.private !== true &&
    (core.length !== 1 || core[0].source !== "registry+https://github.com/rust-lang/crates.io-index")) {
  throw new Error("A publishable npm package requires unfold-core from crates.io");
}

mkdirSync("dist", { recursive: true });
copyFileSync("../../LICENSE", "dist/LICENSE");
// Even a stripped binary can embed absolute paths in Rust panic locations.
// Cargo's encoded flags keep checkout paths containing spaces intact.
const flags = [
  process.env.CARGO_ENCODED_RUSTFLAGS ?? process.env.RUSTFLAGS?.trim().split(/\s+/).join("\x1f"),
  `--remap-path-prefix=${homedir()}=/home`,
  `--remap-path-prefix=${process.env.CARGO_HOME || resolve(homedir(), ".cargo")}=/cargo`,
  `--remap-path-prefix=${execFileSync("rustc", ["--print", "sysroot"], { encoding: "utf8" }).trim()}=/rust`,
  `--remap-path-prefix=${resolve("../..")}=/unfold`,
].filter(Boolean).join("\x1f");
cargo(["build", "--target", target], {
  stdio: "inherit", env: { ...process.env, CARGO_ENCODED_RUSTFLAGS: flags },
});
copyFileSync(resolve(metadata.target_directory, target, "release/unfold_wasm.wasm"), "dist/unfold.wasm");
writeFileSync("dist/THIRD-PARTY-NOTICES", notices(metadata));
check("tsconfig.json");
await build({
  entryPoints: ["src/index.ts", "src/node.ts"], outdir: "dist",
  target: "es2022", format: "esm", bundle: true, minify: true,
  keepNames: true, external: ["node:fs/promises"],
});

if (!process.argv.includes("--package")) {
  check("tsconfig.examples.json");
  writeFileSync("dist/reference.json", cargo(["run", "--quiet", "--example", "reference"]));
  await build({
    entryPoints: ["explorer/app.ts"], outdir: "dist", target: "es2022",
    format: "esm", bundle: true, external: ["@everett-labs/unfold-core"],
  });
  for (const file of ["index.html", "style.css"]) copyFileSync("explorer/" + file, "dist/" + file);
}
