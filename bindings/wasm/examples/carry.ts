import { readFile } from "node:fs/promises";
import { init, unfold, type OptionChain } from "@everett-labs/unfold-js";

const fixture = process.argv[2] ?? new URL("../../../fixtures/syn_american_discrete_div.json", import.meta.url);
const { input }: { input: OptionChain } = JSON.parse(await readFile(fixture, "utf8"));

await init();
const fit = unfold(input);
try {
  const curve = fit.surface.carry();
  console.log("Implied dividends (years from snapshot)");
  for (const event of curve.dividends ?? []) {
    console.log(
      `  Window ${event.earliest.toFixed(6)} to ${event.latest.toFixed(6)}, ` +
      `midpoint ${event.estimated_time.toFixed(6)}, ` +
      `PV ${event.present_value.toFixed(6)}, estimated cash ${event.estimated_cash.toFixed(6)}`
    );
  }

  if (curve.maturities.length >= 2 && fit.surface.spec().underlying === "spot") {
    const t = (curve.maturities[0] + curve.maturities[1]) / 2;
    const { forward } = curve.interpolate(t);
    const median = fit.surface.interpolateExpiry(t).distribution().quantile(0.5);
    console.log(`Between expiries at ${t.toFixed(4)} years: forward ${forward.toFixed(6)}, median ${median}`);
  }

  const e = fit.surface.expiries()[0];
  const k = e.forward();
  const exercise = fit.surface.spec().exercise === "american" ? "American" : "European";
  console.log(`${e.label()} forward = ${k.toFixed(6)} (${e.carrySource().kind})`);
  console.log(`${exercise} put =`, e.price("put", k).toFixed(6));
  console.log("European equivalent =", e.europeanPrice("put", k).toFixed(6));
  console.log("Early exercise premium =", e.earlyExercisePremium("put", k).toFixed(6));

  // Refine this view without changing the fit or converting premiums by hand.
  const p = e.pricer({ min_tree_steps: 300 });
  console.log("Put with at least 300 steps =", p.price("put", k).toFixed(6));
  console.log("Normalized at K/F = 1", p.normalized().price("put", 1).toFixed(9));
  console.log("Normalized at ln(K/F) = 0", p.logMoneyness().price("put", 0).toFixed(9));
} finally {
  fit.free();
}
