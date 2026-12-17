"""Inspect implied dividends and decompose an American put at the forward."""

import argparse
import json
from pathlib import Path

from unfold_py import OptionChain, unfold

DEFAULT_FIXTURE = (
    Path(__file__).resolve().parents[3] / "fixtures" / "syn_american_discrete_div.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", nargs="?", type=Path, default=DEFAULT_FIXTURE)
    path: Path = parser.parse_args().fixture
    chain: OptionChain = json.loads(path.read_text(encoding="utf-8"))["input"]
    surface = unfold(chain).surface
    curve = surface.carry
    print("Implied dividends (years from snapshot)")
    for event in curve.dividends or ():
        print(
            f"  Window {event.earliest:.6f} to {event.latest:.6f}, "
            f"midpoint {event.estimated_time:.6f}, "
            f"PV {event.present_value:.6f}, estimated cash {event.estimated_cash:.6f}"
        )

    if len(curve.maturities) >= 2 and surface.spec["underlying"] == "spot":
        t = (curve.maturities[0] + curve.maturities[1]) / 2
        forward = curve.interpolate(t).forward
        median = surface.interpolate_expiry(t).distribution().quantile(0.5)
        print(f"Between expiries at {t:.4f} years: forward {forward:.6f}, median {median}")

    e = surface.expiries[0]
    k = e.forward
    print(f"{e.label} forward = {k:.6f} ({e.carry_source.kind})")
    print(f"{surface.spec['exercise'].capitalize()} put = {e.price('put', k):.6f}")
    print(f"European equivalent = {e.european_price('put', k):.6f}")
    print(f"Early exercise premium = {e.early_exercise_premium('put', k):.6f}")

    # Refine just this query. The fitted expiry keeps its original tree settings.
    pricer = e.pricer(min_tree_steps=300)
    print(f"Put with at least 300 steps = {pricer.price('put', k):.6f}")
    print(f"Normalized at K/F = 1 {pricer.normalized().price('put', 1):.9f}")
    print(f"Normalized at ln(K/F) = 0 {pricer.log_moneyness().price('put', 0):.9f}")


if __name__ == "__main__":
    main()
