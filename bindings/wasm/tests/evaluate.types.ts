// Compile against the generated package declarations during npm run build.
import type { Expiry, Evaluation, EvaluationField } from "@everett-labs/unfold-js";

declare const e: Expiry;
declare const fields: EvaluationField[];
const full: Evaluation = e.evaluate([100]);
const price: number = full.call[0];
const smile = e.evaluate(Float64Array.of(100), { fields: ["iv", "density"] });
const strikes: Float64Array = smile.strike;
const vol: number | null = smile.iv[0];
const dynamic = e.evaluate([100], { fields });
const probability: Float64Array | undefined = dynamic.prob_above;
const defaults: Evaluation = e.evaluate([100], { basis: "spot" });
const black = [
  "black_call_delta", "black_put_delta", "black_gamma", "black_vega",
  "black_call_theta", "black_put_theta", "black_vanna", "black_volga",
  "black_call_premium_adjusted_delta", "black_put_premium_adjusted_delta",
] as const;
const native = [
  "sticky_moneyness_call_delta", "sticky_moneyness_put_delta", "sticky_moneyness_gamma",
  "dual_call_delta", "dual_put_delta", "dual_gamma",
] as const;
const options = { fields: [...black, ...native], basis: "spot" } as const;
const greeks = e.evaluate([100], options);
declare const expected: Record<typeof black[number], (number | null)[]> &
  Record<typeof native[number] | "strike", Float64Array>;
const readColumns: typeof expected = greeks;
const writeColumns: typeof greeks = expected;

// @ts-expect-error Black Greeks require strict IV.
const delta: number = greeks.black_call_delta[0];
// @ts-expect-error Basis does not add unselected columns.
greeks.iv;
// @ts-expect-error Unknown basis.
e.evaluate([], { fields: ["dual_gamma"], basis: "unknown" });
// @ts-expect-error Unknown evaluate option.
e.evaluate([], { basis: "spot", typo: true });
const invalidSelection = { basis: "spot", fields: ["missing"] } as const;
// @ts-expect-error A variable with fields cannot fall back to the default overload.
e.evaluate([], invalidSelection);
// @ts-expect-error A literal selection excludes every other column.
smile.call;
// @ts-expect-error No guarantee that a dynamic field list includes cdf.
dynamic.cdf[0];
// @ts-expect-error Strict IV can be unavailable.
const definite: number = smile.iv[0];
// @ts-expect-error The strike column is implicit.
e.evaluate([], { fields: ["strike"] });
// @ts-expect-error Column names use snake_case in both bindings.
e.evaluate([], { fields: ["probAbove"] });
