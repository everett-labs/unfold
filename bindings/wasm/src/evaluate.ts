import type { DeltaBasis } from "./api.js";
import type { Query } from "./runtime.js";
import { batch, invalid, record } from "./validation.js";

/** Positive, finite strikes to evaluate in input order, including duplicates. */
export type StrikeGrid = readonly number[] | Float64Array;

const nullable = [
  "iv", "total_variance",
  "black_call_delta", "black_put_delta", "black_gamma", "black_vega",
  "black_call_theta", "black_put_theta", "black_vanna", "black_volga",
  "black_call_premium_adjusted_delta", "black_put_premium_adjusted_delta",
] as const;
type NullableField = typeof nullable[number];
type EvaluationColumns = Record<NullableField, (number | null)[]> & {
  call: Float64Array;
  put: Float64Array;
  density: Float64Array;
  cdf: Float64Array;
  prob_above: Float64Array;
  sticky_moneyness_call_delta: Float64Array;
  sticky_moneyness_put_delta: Float64Array;
  sticky_moneyness_gamma: Float64Array;
  dual_call_delta: Float64Array;
  dual_put_delta: Float64Array;
  dual_gamma: Float64Array;
};

/** A selectable `evaluate()` column. The result always includes `strike` separately. */
export type EvaluationField = keyof EvaluationColumns;
const defaultFields = ["call", "put", "iv", "density"] as const;
const nullableFields = new Set<EvaluationField>(nullable);
const isNullable = (field: EvaluationField): field is NullableField => nullableFields.has(field);

/**
 * Copied columns that outlive the fit. Each column is a `Float64Array` except
 * IV, total variance and Black Greeks, whose arrays can contain `null` values.
 * Literal field lists infer exact columns. Dynamic selections have optional columns.
 */
export type Evaluation<F extends readonly EvaluationField[] = typeof defaultFields> =
  { strike: Float64Array } & (number extends F["length"]
    ? Partial<Pick<EvaluationColumns, F[number]>>
    : Pick<EvaluationColumns, F[number]>);

/** @internal */
export function evaluateGrid(query: Query, strikes: StrikeGrid, options?: {
  fields?: readonly EvaluationField[];
  basis?: DeltaBasis;
}) {
  query.check();
  let fields: readonly EvaluationField[] | undefined;
  let basis: DeltaBasis | undefined;
  if (options !== undefined) {
    record(options, "evaluate options");
    for (const key of Reflect.ownKeys(options)) {
      if (key !== "fields" && key !== "basis") invalid("evaluate options only accept fields and basis");
      if (!Object.hasOwn(options, key)) continue;
      if (key === "fields") fields = options.fields;
      else basis = options.basis;
      query.check();
    }
  }
  if (basis !== undefined && typeof basis !== "string") invalid("basis must be a string");
  if (fields !== undefined && !Array.isArray(fields)) invalid("fields must be an array of column names");
  fields = fields === undefined ? defaultFields : Array.from(fields);
  query.check();
  // Names and duplicate selections are checked by the shared Rust binding.
  for (const [i, field] of fields.entries()) {
    if (typeof field !== "string") invalid(`fields[${i}] must be a string`);
  }
  const run = (rows: readonly unknown[]) =>
    query.ask<(number | null)[][]>({ evaluate: { strikes: rows, fields, basis } });
  // Validate explicit options in Rust before even a strike array getter can run.
  if (fields !== defaultFields || basis !== undefined) run([]);
  if (!Array.isArray(strikes) && !(strikes instanceof Float64Array)) {
    invalid("strikes must be an array of numbers or Float64Array");
  }
  const points = Array.from(strikes);
  query.check();
  const columns = batch("strikes", points, k => typeof k === "number" ? undefined : "must be a number", run);
  const result: Evaluation<readonly EvaluationField[]> = { strike: Float64Array.from(points) };
  for (let i = 0; i < fields.length; i++) {
    const field: EvaluationField = fields[i];
    if (isNullable(field)) result[field] = columns[i];
    else result[field] = Float64Array.from(columns[i] as number[]);
  }
  return result;
}
