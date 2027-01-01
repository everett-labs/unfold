import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";

// Walk the resolved target graph. Build scripts, procedural macros and the
// native reference program are not linked into the distributed Wasm module.
function runtimeCrates({ packages, resolve }) {
  const nodes = new Map(resolve.nodes.map(n => [n.id, n]));
  const byId = new Map(packages.map(p => [p.id, p]));
  const seen = new Set();
  function visit(id) {
    const pkg = byId.get(id);
    if (seen.has(id) || pkg.targets.some(t => t.kind.includes("proc-macro"))) return;
    seen.add(id);
    for (const dep of nodes.get(id).deps) {
      if (dep.dep_kinds.some(k => k.kind === null)) visit(dep.pkg);
    }
  }
  visit(resolve.root);
  const firstParty = new Set(["unfold-core", "unfold-pricing", "unfold-math"]);
  return [...seen].sort().map(id => byId.get(id)).filter(pkg => pkg.source && !firstParty.has(pkg.name));
}

export function notices(metadata) {
  const read = path => readFileSync(path, "utf8").trimEnd();
  const msgpack = JSON.parse(read("node_modules/@msgpack/msgpack/package.json"));
  const sections = [
    "Unfold third-party notices",
    `${msgpack.name} ${msgpack.version} (${msgpack.license})`,
    read("node_modules/@msgpack/msgpack/LICENSE"),
    "Rust dependencies\nThe Apache License, Version 2.0 is included in LICENSE.",
  ];
  for (const pkg of runtimeCrates(metadata)) {
    const dir = dirname(pkg.manifest_path);
    const files = readdirSync(dir);
    const apache = pkg.license.split(/ OR |\//).some(x => x.trim() === "Apache-2.0");
    sections.push(`${pkg.name} ${pkg.version} (${apache ? "Apache-2.0" : pkg.license})`);
    if (!apache) {
      const file = ["LICENSE-MIT", "LICENSE", "LICENSE.txt", "LICENSE.md"].find(f => files.includes(f));
      if (!file) throw Error(`Missing license text for ${pkg.name} ${pkg.version}`);
      sections.push(read(join(dir, file)));
    }
    for (const file of files.filter(f => /^NOTICE(\..*)?$/i.test(f))) sections.push(read(join(dir, file)));
  }
  return sections.join("\n\n") + "\n";
}
