"""Regenerate the notices shipped with wheels and source distributions."""

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "THIRD_PARTY_NOTICES.txt"
FIRST_PARTY = ("unfold-core", "unfold-pricing", "unfold-math")


def dependencies():
    # Ship a common file across targets. Include conditional dependencies but
    # omit build scripts, procedural macros and test-only dependencies.
    data = json.loads(
        subprocess.check_output(["cargo", "metadata", "--locked", "--format-version=1"], cwd=ROOT)
    )
    packages = {p["id"]: p for p in data["packages"]}
    nodes = {n["id"]: n for n in data["resolve"]["nodes"]}
    pending = [data["resolve"]["root"]]
    seen = set()
    while pending:
        key = pending.pop()
        pkg = packages[key]
        if key in seen or any("proc-macro" in t["kind"] for t in pkg["targets"]):
            continue
        seen.add(key)
        for dep in nodes[key]["deps"]:
            if any(k["kind"] is None for k in dep["dep_kinds"]):
                pending.append(dep["pkg"])
    runtime = (packages[key] for key in seen)
    return sorted(
        (p for p in runtime if p["source"] and p["name"] not in FIRST_PARTY),
        key=lambda p: (p["name"], p["version"]),
    )


def notices():
    sections = [
        "Unfold for Python — third-party notices",
        "The following Rust dependencies cover all targets in Cargo.lock.",
        "The Apache License, Version 2.0 is included in LICENSE.",
    ]
    for pkg in dependencies():
        name = f"{pkg['name']} {pkg['version']}"
        root = Path(pkg["manifest_path"]).parent
        choices = pkg["license"].replace("/", " OR ").split(" OR ")
        files = []
        if "Apache-2.0" in choices:
            terms = "Apache-2.0"
        elif pkg["license"] == "(MIT OR Apache-2.0) AND Unicode-3.0":
            terms = "Apache-2.0 AND Unicode-3.0"
            files.append(root / "LICENSE-UNICODE")
        elif "MIT" in choices or "BSD-3-Clause" in choices:
            terms = "MIT" if "MIT" in choices else "BSD-3-Clause"
            candidates = ("LICENSE-MIT", "LICENSE", "LICENSE.txt", "LICENSE.md")
            license_file = next((root / f for f in candidates if (root / f).is_file()), None)
            if license_file is None:
                raise FileNotFoundError(f"Missing license text for {name}")
            files.append(license_file)
        else:
            raise ValueError(f"Review license for {name}: {pkg['license']}")

        lines = [f"{name} ({terms})"]
        if "Apache-2.0" in terms:
            for path in sorted(root.glob("LICENSE*")):
                if path.name in ("LICENSE-APACHE", "LICENSE.md", "LICENSE"):
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if line.strip().startswith("Copyright ") and "yyyy" not in line:
                            lines.append(line.strip())
        sections.append("\n".join(lines))
        files.extend(sorted(f for f in root.iterdir() if f.stem.upper() == "NOTICE"))
        sections.extend(f.read_text(encoding="utf-8").rstrip() for f in files)
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if notices are stale")
    text = notices()
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf-8") != text:
            raise SystemExit("Run python scripts/notices.py after updating Cargo.lock")
    else:
        OUTPUT.write_text(text, encoding="utf-8")
