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
