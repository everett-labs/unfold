"""Stage both bindings against the published Rust crates. Requires Python 3.11+."""

import argparse
import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATES_IO = "registry+https://github.com/rust-lang/crates.io-index"
FIRST_PARTY = ("unfold-core", "unfold-pricing", "unfold-math")


def package(packages, name):
    matches = [p for p in packages if p["name"] == name]
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly one {name} dependency")
    return matches[0]


def stage(output):
    # Copy tracked sources only. Never rewrite a developer's manifests or lockfiles.
    output.mkdir(parents=True)
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "LICENSE", "bindings", "fixtures"], cwd=ROOT
    )
    for name in files.decode().rstrip("\0").split("\0"):
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)

    return output / "bindings"


def prepare(bindings):
    locks = [bindings / name / "Cargo.lock" for name in ("python", "wasm")]
    original = {p: tomllib.loads(p.read_text(encoding="utf-8")) for p in locks}
    versions = {
        package(lock["package"], name)["version"]
        for lock in original.values()
        for name in FIRST_PARTY
    }
    if len(versions) != 1:
        raise SystemExit("Python and Wasm must lock all first-party crates at the same version")
    version = versions.pop()

    for name in ("shared", "python", "wasm"):
        path = bindings / name / "Cargo.toml"
        text = path.read_text(encoding="utf-8")
        local = 'unfold-core = { path = "../../crates/unfold-core" }'
        if text.count(local) != 1:
            raise SystemExit(f"Unexpected unfold-core dependency in {path}")
        path.write_text(text.replace(local, f'unfold-core = "={version}"'), encoding="utf-8")

    checksums = {name: set() for name in FIRST_PARTY}
    for path, before in original.items():
        graph = json.loads(
            subprocess.check_output(["cargo", "metadata", "--format-version=1"], cwd=path.parent)
        )
        after = tomllib.loads(path.read_text(encoding="utf-8"))
        for name in FIRST_PARTY:
            if package(graph["packages"], name)["source"] != CRATES_IO:
                raise SystemExit(f"{path} did not resolve {name} from crates.io")
            dep = package(after["package"], name)
            checksum = dep.pop("checksum", "")
            if dep.pop("source", None) != CRATES_IO or not re.fullmatch("[0-9a-f]{64}", checksum):
                raise SystemExit(f"Invalid registry lock for {name} in {path}")
            checksums[name].add(checksum)
        if before != after:
            raise SystemExit(f"{path} changed beyond first-party sources and checksums")

    for name, values in checksums.items():
        if len(values) != 1:
            raise SystemExit(f"Python and Wasm resolved different {name} checksums")
    print(f"Staged {bindings} with {', '.join(FIRST_PARTY)} {version} from crates.io")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the release build")
    prepare(stage(parser.parse_args().output))
