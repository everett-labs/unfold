import type { Query } from "./runtime.js";
import { batch, invalid, record } from "./validation.js";

/** Positive, finite strikes to evaluate in input order, including duplicates. */
export type StrikeGrid = readonly number[] | Float64Array;
interface EvaluationColumns {
  call: Float64Array;
  put: Float64Array;
  iv: (number | null)[];
  density: Float64Array;
  cdf: Float64Array;
  prob_above: Float64Array;
  total_variance: (number | null)[];
}

/** A selectable `evaluate()` column. The result always includes `strike` separately. */
export type EvaluationField = keyof EvaluationColumns;
const defaultFields = ["call", "put", "iv", "density"] as const;

/**
 * Copied columns that outlive the fit. Each column is a `Float64Array` except
 * `iv` and `total_variance`, whose arrays can contain `null` values.
 * Literal field lists infer exact columns. Dynamic selections have optional columns.
 */
export type Evaluation<F extends readonly EvaluationField[] = typeof defaultFields> =
  { strike: Float64Array } & (number extends F["length"]
    ? Partial<Pick<EvaluationColumns, F[number]>>
    : Pick<EvaluationColumns, F[number]>);

/** @internal */
export function evaluateGrid(query: Query, strikes: StrikeGrid, options?: { fields: readonly EvaluationField[] }) {
  query.check();
  if (options !== undefined) {
    record(options, "evaluate options");
    if (Object.keys(options).some(key => key !== "fields")) invalid("evaluate options only accept fields");
  }
  const fields = options === undefined ? defaultFields : options.fields;
  if (!Array.isArray(strikes) && !(strikes instanceof Float64Array)) {
    invalid("strikes must be an array of numbers or Float64Array");
  }
  if (!Array.isArray(fields)) invalid("fields must be an array of column names");
  // Names and duplicate selections are checked by the shared Rust binding.
  for (const [i, field] of fields.entries()) {
    if (typeof field !== "string") invalid(`fields[${i}] must be a string`);
  }
  const points = Array.from(strikes);
  const columns = batch("strikes", points, k => typeof k === "number" ? undefined : "must be a number",
    rows => query.ask<(number | null)[][]>({ evaluate: { strikes: rows, fields } }));
  const result: Evaluation<readonly EvaluationField[]> = { strike: Float64Array.from(points) };
  for (let i = 0; i < fields.length; i++) {
    const field: EvaluationField = fields[i];
    if (field === "iv" || field === "total_variance") result[field] = columns[i];
    else result[field] = Float64Array.from(columns[i] as number[]);
  }
  return result;
}
