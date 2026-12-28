import { type CarryCurve, type CarryPoint, type CarrySource, type InterpolationOptions, snapshot } from "./carry.js";
import { type ContractSpec, type OptionChain, type OptionKind, checkOptionalString, checkShape, checkSpec } from "./chain.js";
import { type Evaluation, type EvaluationField, type StrikeGrid, evaluateGrid } from "./evaluate.js";
import { type Pricer, type PricerOptions, type Pricing, pricer } from "./pricer.js";
import type { AuditReport, Diagnostics } from "./reports.js";
import { invalid, record } from "./validation.js";
import { type Query, invoke } from "./runtime.js";

export type { CarryCurve, CarryPoint, CarrySource, DividendPolicy, ImpliedDividend, InterpolationOptions } from "./carry.js";
export { call, put, type ContractSpec, type DeclaredDividend, type ExpiryQuotes, type OptionChain, type OptionKind, type Quote, type RatePoint } from "./chain.js";
export type { Evaluation, EvaluationField } from "./evaluate.js";
export type { Pricer, PricerOptions } from "./pricer.js";
export type {
  AuditReport,
  CalendarAudit,
  CalibrationConfidence,
  ConfidenceLevel,
  ConfidenceReason,
  CounterfactualSensitivity,
  Diagnostics,
  SuspectStrike,
} from "./reports.js";
export { UnfoldError, type ErrorKind } from "./runtime.js";

/** Owns a fitted surface in Wasm. Release it in a `finally` block. */
export interface Fit {
  /** Borrow this view for as long as the fit is live. */
  readonly surface: Surface;
  /** A copy of the solver status, timings and quote errors. */
  readonly diagnostics: Diagnostics;
  /** A copy of the surface checks, or `null` if no audit ran. */
  readonly audit: AuditReport | null;
  /**
   * Release this fit's Wasm memory. Repeated calls are safe.
   * Borrowed views now throw `ReferenceError`, but copied data remains usable.
   */
  free(): void;
}

/** A restored surface owns its Wasm allocation. */
export interface OwnedSurface extends Surface {
  /** Release once or repeatedly. Borrowed views then throw ReferenceError.
   * Copied carry data and snapshots survive, but carry interpolation needs a live surface. */
  free(): void;
}

/** Schema v1. Breakpoints use K / F and controls are normalized call prices. */
export type SurfaceSnapshot = {
  version: 1;
  spec: Required<ContractSpec>;
  spot: number | null;
  default_min_tree_steps: number;
  solver_tol: number;
  expiries: {
    maturity: number;
    label: string | null;
    delivery: string | null;
    quote_selection: "all" | "otm_only";
    forward: number;
    prepaid_forward: number | null;
    discount_factor: number | null;
    dividend_pv_step: number | null;
    dividend_ex_time?: number | null;
    carry_source:
      | { kind: "joint_fit"; parity_pairs: number; public_forward_weight: number | null }
      | { kind: Exclude<CarrySource["kind"], "joint_fit"> };
    width: number;
    quoted_strike_range: [number, number] | null;
    breakpoints: number[];
    left_tail_alpha: number;
    right_tail_lambda: number;
    left_tail_put: number;
    controls: number[];
  }[];
};

/** A borrowed view of all fitted expiries, ordered by increasing maturity. */
export interface Surface {
  /** Copy the fitted surface into a JSON-compatible value independent of Wasm. */
  toSnapshot(): SurfaceSnapshot;
  /** Copy the resolved contract conventions, including `premium_style`. */
  spec(): Required<ContractSpec>;
  /** The fitting and scoring rule. `contract_default` means deliveries use different rules. */
  quoteSelection(): "all" | "otm_only" | "contract_default";
  /** The data columns survive `fit.free()`. Interpolation requires a live fit. */
  carry(): CarryCurve;
  /**
   * Borrow a European-only view at a maturity in years.
   * Before the first expiry, linear spot uses the fitted spot and inverse spot
   * requires `spot_ref`. Futures queries stay within one delivery's range.
   */
  interpolateExpiry(maturity: number, options?: InterpolationOptions): InterpolatedExpiry;
  /** Look up a zero-based maturity index, returning `null` for an invalid index. */
  expiry(index: number): Expiry | null;
  /** Find an exact, case-sensitive label, returning `null` if there is no match. */
  expiryByLabel(label: string): Expiry | null;
  /** Return all borrowed expiry views, including those without labels. */
  expiries(): readonly Expiry[];
}

/** Annualized variance contributions inside and outside the quoted strike span. */
export interface VarianceBreakdown {
  quoted: number;
  left_tail: number;
  right_tail: number;
}

/** Copied model-free implied variance from the European-equivalent distribution. */
export interface ModelFreeVariance {
  /** Full annualized variance in decimal squared units. */
  variance: number;
  /** Annualized decimal volatility. */
  vol: number;
  /** Square root of the quoted contribution, or null without a breakdown. */
  quoted_vol: number | null;
  /** Fraction outside the quoted span, or null without a breakdown or at zero variance. */
  tail_share: number | null;
  /** Exact listed maturities retain coverage. Blends and contractions have no quoted span. */
  breakdown: VarianceBreakdown | null;
}

interface VarianceQueries {
  /** Copy annualized model-free implied variance and any quoted-span breakdown. */
  modelFreeVariance(): ModelFreeVariance;
  /** Return the annualized contribution between nonnegative strikes in price units.
   * Omitted endpoints extend to zero and infinity. Equal strikes give zero. */
  modelFreeVarianceIn(bounds?: { low?: number; high?: number }): number;
}

/**
 * All contracts support forward delta. Linear contracts also support
 * discounted forward delta, identical to forward for daily margining.
 * Spot delta uses the total implied yield of a linear spot contract.
 */
export type DeltaBasis = "forward" | "discounted_forward" | "spot";

export interface DeltaBasisOptions {
  /** Defaults to undiscounted forward delta. */
  basis?: DeltaBasis;
}

/** A strict IV and the signed delta achieved at the resolved strike. */
export interface DeltaPoint {
  basis: DeltaBasis;
  /** Strike in contract units. */
  strike: number;
  /** Annualized decimal volatility at this strike. */
  iv: number;
  /** Signed Black delta recomputed at the returned strike and IV. */
  delta: number;
}

/**
 * European-equivalent sensitivities in decimal volatility and years.
 * Inverse contracts use the quote-currency equivalent of the premium.
 * Gamma, vanna and volga differentiate the ordinary option value.
 */
export interface BlackGreeks {
  basis: DeltaBasis;
  iv: number;
  delta: number;
  gamma: number;
  /** Price change per unit of decimal volatility. */
  vega: number;
  /** Negative maturity derivative at fixed volatility and strike. */
  theta: number;
  /** Volatility derivative of delta. */
  vanna: number;
  /** Volatility derivative of vega. */
  volga: number;
  /** Delta less premium divided by the underlying price in this basis. */
  premium_adjusted_delta: number;
}

export interface SurfaceGreeks {
  basis: DeltaBasis;
  sticky_moneyness_delta: number;
  sticky_moneyness_gamma: number;
}

/** Strike derivatives in native premium units, including coins for inverse contracts. */
export interface DualGreeks {
  delta: number;
  gamma: number;
}

interface SmileQueries {
  /** Resolve positive call or negative put delta. Returns null if strict IV is unavailable. */
  smileAtDelta(kind: OptionKind, delta: number, options?: DeltaBasisOptions): DeltaPoint | null;
  /** Return the strike of the resolved smile point, or null. */
  strikeForDelta(kind: OptionKind, delta: number, options?: DeltaBasisOptions): number | null;
  /** Return the strict IV of the resolved smile point, or null. */
  ivAtDelta(kind: OptionKind, delta: number, options?: DeltaBasisOptions): number | null;
  /** Evaluate analytic Black Greeks at a positive strike, or null without strict IV. */
  blackGreeks(kind: OptionKind, strike: number, options?: DeltaBasisOptions): BlackGreeks | null;
  /** Hold the normalized smile fixed and differentiate at a fixed strike, without requiring IV. */
  surfaceGreeks(kind: OptionKind, strike: number, options?: DeltaBasisOptions): SurfaceGreeks;
  /** Differentiate the European-equivalent premium with respect to strike. */
  dualGreeks(kind: OptionKind, strike: number): DualGreeks;
}

/** Price contracts and query the fitted curve for one maturity in strike units. */
export interface Expiry extends Pricing, VarianceQueries, SmileQueries {
  /** Return the supplied expiry label, or `null` if omitted. */
  label(): string | null;
  /** Return the futures delivery identifier, or `null` if omitted. */
  delivery(): string | null;
  /** Return the time to expiry in years. */
  maturity(): number;
  /** Return the forward price in strike units. */
  forward(): number;
  /** Copy the lowest and highest selected two-sided strikes, or return `null` if none qualify. */
  quotedStrikeRange(): [number, number] | null;
  /** Describe how the forward was obtained. */
  carrySource(): CarrySource;
  /** Return the discount factor for upfront linear contracts, otherwise `null`. */
  discountFactor(): number | null;
  /** Return the discounted forward for upfront linear contracts, otherwise `null`. */
  prepaidForward(): number | null;
  /** Return the continuously compounded annual zero rate for upfront linear contracts, otherwise `null`. */
  zeroRate(): number | null;
  /** Return the total implied yield including dividends for linear spot, otherwise `null`. */
  impliedYield(): number | null;
  /** Evaluate `iv()` at the forward strike. */
  atmIv(): number | null;
  /** Evaluate `totalVariance()` at the forward strike. */
  atmTotalVariance(): number | null;
  /** Create a strike-based pricer with its own tree settings, leaving the fit unchanged. */
  pricer(options?: PricerOptions): Pricer;
  /**
   * Return annualized Black-76 IV as a decimal for a positive strike.
   * Uses the European-equivalent price and returns `null` when inversion fails
   * or the time value is negligible.
   */
  iv(strike: number): number | null;
  /**
   * Return European-equivalent IV for a positive strike. At low time value,
   * it blends toward a flat wing IV adjusted to the fitted smile where possible.
   */
  ivSmoothed(strike: number): number;
  /** Return `iv(strike) ** 2 * maturity()`, or `null` when IV is unavailable. */
  totalVariance(strike: number): number | null;
  /** Query the risk-neutral terminal distribution in price units. */
  distribution(): Distribution;
  /** Copy the selected columns once each. Basis affects only Black and sticky-moneyness Greeks. */
  evaluate<const F extends readonly EvaluationField[]>(strikes: StrikeGrid, options: { fields: F; basis?: DeltaBasis }): Evaluation<F>;
  /** Copy positive strikes and their call, put, IV and density columns in input order. */
  evaluate(strikes: StrikeGrid, options?: DeltaBasisOptions & { fields?: undefined }): Evaluation;
}

/** A borrowed European view. Its immutable carry point survives `fit.free()`. */
export interface InterpolatedExpiry extends VarianceQueries, SmileQueries {
  /** Futures delivery name, or null for spot or an unnamed delivery. */
  delivery(): string | null;
  /** Copy of the carry values that remains usable after release. */
  carry(): CarryPoint;
  maturity(): number;
  forward(): number;
  discountFactor(): number | null;
  prepaidForward(): number | null;
  zeroRate(): number | null;
  impliedYield(): number | null;
  /** Price without an early exercise premium. */
  europeanPrice(kind: OptionKind, strike: number): number;
  /** European implied volatility as a decimal, or null if unavailable. */
  iv(strike: number): number | null;
  /** Evaluate `iv()` at the forward strike. */
  atmIv(): number | null;
  /** Return `iv(strike) ** 2 * maturity()`, or `null` when IV is unavailable. */
  totalVariance(strike: number): number | null;
  /** Evaluate `totalVariance()` at the forward strike. */
  atmTotalVariance(): number | null;
  /** Borrow the terminal distribution for this maturity. */
  distribution(): Distribution;
}

/** Statistics in the active coordinate, after any conditioning. */
export interface Moments {
  mean: number;
  variance: number;
  skewness: number | null;
  excess_kurtosis: number | null;
}

/** A borrowed risk-neutral distribution derived from the European-equivalent curve. */
export interface Distribution {
  /** Intersect the current support with bounds in this view's units. */
  condition(bounds?: { low?: number; high?: number }): Distribution;
  /** Return the expected value in the current units. */
  mean(): number;
  /** Compute the mean, variance, skewness and excess kurtosis of this view. */
  moments(): Moments;
  /** Leftmost density maximum, or null for an unattained supremum. */
  mode(): number | null;
  /** Evaluate density at each value in input order. */
  densities(values: StrikeGrid): Float64Array;
  /** Return probabilities at or below each value in input order. */
  cdfs(values: StrikeGrid): Float64Array;
  /** Return probabilities strictly above each value in input order. */
  probsAbove(values: StrikeGrid): Float64Array;
  /** Return quantiles in input order, with null for probabilities outside (0, 1). */
  quantiles(probs: StrikeGrid): (number | null)[];
  /**
   * Return the probability density per unit of the current coordinate.
   * Each fitted component is normalized by its total resolved mass before blending.
   */
  density(value: number): number;
  /** Return the probability of finishing at or below `value`. */
  cdf(value: number): number;
  /** Return the probability of finishing strictly above `value`. */
  probAbove(value: number): number;
  /** Return the probability of `(lo, hi]`, or zero for an empty or reversed interval. */
  probBetween(lo: number, hi: number): number;
  /**
   * Return the fitted probability in `(lo, hi]` from `quotedStrikeRange()` in any coordinate.
   * Exact listed maturities retain coverage. Blends and short-end interpolations return `null`.
   * Return zero for a single strike and `null` if no strikes qualify.
   */
  quotedMass(): number | null;
  /** Return the smallest value whose CDF reaches `p`, or `null` unless `0 < p < 1`. */
  quantile(p: number): number | null;
  /** Express terminal prices as ratios to the forward. */
  normalized(): Distribution;
  /** Express terminal prices as natural log returns relative to the forward. */
  logReturns(): Distribution;
}

interface ExpiryInfo {
  quoted_strike_range: [number, number] | null;
  atm_iv: number | null;
  atm_total_variance: number | null;
}

interface SurfaceSummary {
  id: number;
  spec: Required<ContractSpec>;
  quote_selection: "all" | "otm_only" | "contract_default";
  carry: Omit<CarryCurve, "interpolate">;
  expiries: ExpiryInfo[];
}

function points(values: StrikeGrid): number[] {
  if (!Array.isArray(values) && !(values instanceof Float64Array)) invalid("expected an array or Float64Array");
  const rows = Array.from(values);
  if (rows.some(x => typeof x !== "number")) invalid("expected numbers");
  return rows;
}

function parseBounds(range: { low?: number; high?: number } = {}) {
  record(range, "bounds");
  const endpoints: [number | undefined, number | undefined] = [undefined, undefined];
  for (const key of Reflect.ownKeys(range)) {
    if (key !== "low" && key !== "high") invalid("bounds only accept low and high");
    if (!Object.hasOwn(range, key)) continue;
    const value = range[key];
    if (value !== undefined && !Number.isFinite(value)) invalid("bounds must be finite numbers");
    endpoints[key === "low" ? 0 : 1] = value;
  }
  return endpoints;
}

function varianceQueries(query: Query): VarianceQueries {
  return {
    modelFreeVariance: () => query.ask("modelFreeVariance"),
    modelFreeVarianceIn(bounds) {
      query.check();
      return query.ask({ modelFreeVarianceIn: parseBounds(bounds) });
    },
  };
}

function parseBasis(options: DeltaBasisOptions = {}) {
  record(options, "options");
  let basis: DeltaBasis | undefined;
  for (const key of Reflect.ownKeys(options)) {
    if (key !== "basis") invalid("options only accept basis");
    if (Object.hasOwn(options, key)) basis = options[key];
  }
  if (basis !== undefined && typeof basis !== "string") invalid("basis must be a string");
  return basis;
}

function smileQueries(query: Query): SmileQueries {
  function check(kind: OptionKind, value: number, name: "delta" | "strike") {
    query.check();
    if (kind !== "call" && kind !== "put") invalid("kind must be 'call' or 'put'");
    if (typeof value !== "number") invalid(`${name} must be a number`);
  }
  function scalar<K extends Exclude<keyof SmileQueries, "dualGreeks">>(
    op: K, kind: OptionKind, value: number, options?: DeltaBasisOptions,
  ): ReturnType<SmileQueries[K]> {
    check(kind, value, op === "blackGreeks" || op === "surfaceGreeks" ? "strike" : "delta");
    return query.ask({ smile: { [op]: [kind, value, parseBasis(options)] } });
  }
  return {
    smileAtDelta: (kind, d, options) => scalar("smileAtDelta", kind, d, options),
    strikeForDelta: (kind, d, options) => scalar("strikeForDelta", kind, d, options),
    ivAtDelta: (kind, d, options) => scalar("ivAtDelta", kind, d, options),
    blackGreeks: (kind, k, options) => scalar("blackGreeks", kind, k, options),
    surfaceGreeks: (kind, k, options) => scalar("surfaceGreeks", kind, k, options),
    dualGreeks(kind, strike) {
      check(kind, strike, "strike");
      if (arguments.length > 2) invalid("dualGreeks does not accept options");
      return query.ask({ smile: { dualGreeks: [kind, strike] } });
    },
  };
}

function distribution(query: Query, coordinate = "price", bounds: unknown = null): Distribution {
  query.check();
  const ask = <T>(op: object | string): T => query.ask({ distribution: [coordinate, bounds, op] });
  return {
    condition: range => {
      query.check();
      const next = query.ask({ condition: [coordinate, bounds, ...parseBounds(range)] });
      return distribution(query, coordinate, next);
    },
    mean: () => ask("mean"),
    moments: () => ask("moments"),
    mode: () => ask("mode"),
    densities: values => Float64Array.from(ask<number[]>({ densities: points(values) })),
    cdfs: values => Float64Array.from(ask<number[]>({ cdfs: points(values) })),
    probsAbove: values => Float64Array.from(ask<number[]>({ probsAbove: points(values) })),
    quantiles: probs => ask({ quantiles: points(probs) }),
    density: x => ask({ density: x }),
    cdf: x => ask({ cdf: x }),
    probAbove: x => ask({ probAbove: x }),
    probBetween: (lo, hi) => ask({ probBetween: [lo, hi] }),
    quotedMass: () => ask("quotedMass"),
    quantile: p => ask({ quantile: p }),
    normalized: () => distribution(query, "normalized", bounds),
    logReturns: () => distribution(query, "logReturns", bounds),
  };
}

const cleanup = new FinalizationRegistry<number>(id => invoke("free", id));

/** Partial overrides. Omitted fields retain their defaults at every level. */
export interface FitConfig {
  quote_selection?: "all" | "otm_only" | "contract_default";
  carry?: { allow_negative_rates?: boolean; max_rate?: number };
  american?: { max_iterations?: number; tolerance_ticks?: number; min_tree_steps?: number };
  spline?: {
    max_intervals?: number;
    density_smooth?: number;
    tenor_smooth?: number;
    noise_floor_vp?: number;
    anchor_weight?: number;
    solver_tol?: number;
    max_cal_refinements?: number;
    left_tail_alpha?: number | null;
    right_tail_lambda?: number | null;
  };
  run_audit?: boolean;
}

export type QuoteFitMetrics = Diagnostics["quote_fit"];

const handles = new WeakMap<Surface, () => number>();

function surfaceId(surface: Surface): number {
  const handle = handles.get(surface);
  if (!handle) invalid("Expected a Surface from this module");
  return handle();
}

function only(options: object, keys: string[], path = "options") {
  record(options, path);
  for (const key of Object.keys(options)) {
    if (!keys.includes(key)) invalid(`Unknown field ${path}.${key}`);
  }
}

function parseInterpolation(maturity: number, options: InterpolationOptions = {}) {
  if (typeof maturity !== "number") invalid("maturity must be a number");
  record(options, "interpolation options");
  let delivery: InterpolationOptions["delivery"];
  let dividends: InterpolationOptions["dividends"];
  for (const key of Reflect.ownKeys(options)) {
    if (key !== "delivery" && key !== "dividends") invalid("interpolation options only accept delivery and dividends");
    // An earlier getter may have deleted this property, exposing a prototype value.
    if (!Object.hasOwn(options, key)) continue;
    if (key === "delivery") delivery = options.delivery;
    else dividends = options.dividends;
  }
  checkOptionalString(delivery, "delivery");
  if (dividends !== undefined && typeof dividends !== "string") invalid("dividends must be a string");
  return { maturity, delivery, dividends };
}

function interpolatedExpiry(id: number, check: () => void, args: ReturnType<typeof parseInterpolation>): InterpolatedExpiry {
  const { delivery, carry } = invoke<{ delivery: string | null; carry: CarryPoint }>(
    { interpolated: { ...args, op: "summary" } }, id,
  );
  Object.freeze(carry);
  const query: Query = {
    check,
    ask(op) {
      check();
      return invoke({ interpolated: { ...args, op } }, id);
    },
  };
  function implied(op: "iv" | "totalVariance", strike: number): number | null {
    check();
    if (typeof strike !== "number") invalid("strike must be a number");
    return query.ask({ [op]: strike });
  }
  return {
    delivery() { check(); return delivery; },
    carry() { check(); return carry; },
    maturity() { check(); return carry.maturity; },
    forward() { check(); return carry.forward; },
    discountFactor() { check(); return carry.discount_factor; },
    prepaidForward() { check(); return carry.prepaid_forward; },
    zeroRate() { check(); return carry.zero_rate; },
    impliedYield() { check(); return carry.implied_yield; },
    europeanPrice(kind, strike) {
      check();
      if (kind !== "call" && kind !== "put") invalid("kind must be 'call' or 'put'");
      if (typeof strike !== "number") invalid("strike must be a number");
      return query.ask({ europeanPrice: [kind, strike] });
    },
    iv: strike => implied("iv", strike),
    atmIv: () => query.ask("atmIv"),
    totalVariance: strike => implied("totalVariance", strike),
    atmTotalVariance: () => query.ask("atmTotalVariance"),
    ...varianceQueries(query),
    ...smileQueries(query),
    distribution: () => distribution(query),
  };
}

/** Include the chain to check quoted strikes in the American calendar audit. */
export function auditSurface(surface: Surface, options: {
  chain?: OptionChain; tol?: number; american_tol?: number;
} = {}): AuditReport {
  only(options, ["chain", "tol", "american_tol"]);
  const { chain, tol, american_tol } = options;
  if (chain !== undefined) checkShape(chain);
  if (tol !== undefined && typeof tol !== "number") invalid("tol must be a number");
  if (american_tol !== undefined && typeof american_tol !== "number") invalid("american_tol must be a number");
  return invoke({ audit: { chain, tol, american_tol } }, surfaceId(surface));
}

/** Score selected spreads with extra slack in ticks for the two percentages. */
export function scoreQuotes(surface: Surface, chain: OptionChain, options: {
  tol_ticks?: number;
} = {}): QuoteFitMetrics {
  only(options, ["tol_ticks"]);
  checkShape(chain);
  const { tol_ticks } = options;
  if (tol_ticks !== undefined && typeof tol_ticks !== "number") invalid("tol_ticks must be a number");
  return invoke({ scoreQuotes: { chain, tol_ticks } }, surfaceId(surface));
}

/**
 * Fit synchronously. An anchor requires a positive spline.anchor_weight and matching specs.
 * Await init() first and call fit.free() when finished.
 */
export function unfold(chain: OptionChain, options: { config?: FitConfig; anchor?: Surface } = {}): Fit {
  only(options, ["config", "anchor"]);
  checkShape(chain);
  const { config, anchor } = options;
  if (config !== undefined) {
    // MessagePack omits undefined values, so check field names before encoding.
    only(config, ["quote_selection", "carry", "american", "spline", "run_audit"], "config");
    const { carry, american, spline } = config;
    if (carry !== undefined) only(carry, ["allow_negative_rates", "max_rate"], "config.carry");
    if (american !== undefined) {
      only(american, ["max_iterations", "tolerance_ticks", "min_tree_steps"], "config.american");
    }
    if (spline !== undefined) {
      only(spline, [
        "max_intervals", "density_smooth", "tenor_smooth", "noise_floor_vp", "anchor_weight",
        "solver_tol", "max_cal_refinements", "left_tail_alpha", "right_tail_lambda",
      ], "config.spline");
    }
    if (config.quote_selection !== undefined && typeof config.quote_selection !== "string") {
      invalid("config.quote_selection must be a string");
    }
  }
  const anchorId = anchor === undefined ? 0 : surfaceId(anchor);
  const { surface, diagnostics, audit } = invoke<{
    surface: SurfaceSummary; diagnostics: Diagnostics; audit: AuditReport | null;
  }>({ fit: { chain, config } }, anchorId);
  return { diagnostics, audit, ...createSurface(surface) };
}

// Copy each named record once so accessors cannot swap in positional arrays after validation.
function snapshotRecord<T extends object>(value: T, path: string): T {
  record(value, path);
  const proto = Object.getPrototypeOf(value);
  if (Array.isArray(value) || (proto !== null && Object.getPrototypeOf(proto) !== null)) {
    invalid(`${path} must be a plain object`);
  }
  return Object.assign(Object.create(null), value);
}

function denseArray<T extends unknown[]>(value: T, path: string): T;
function denseArray(value: unknown, path: string): unknown[] {
  if (!Array.isArray(value)) invalid(`${path} must be an array`);
  const copy = new Array<unknown>(value.length);
  for (let i = 0; i < copy.length; i++) {
    if (!Object.hasOwn(value, i)) invalid(`${path}[${i}] is missing`);
    copy[i] = value[i];
  }
  return copy;
}

/** Validate schema v1 and restore an owned surface without refitting or running a full audit. */
export function surfaceFromSnapshot(snapshot: SurfaceSnapshot): OwnedSurface {
  const data = snapshotRecord(snapshot, "snapshot");
  data.spec = snapshotRecord(data.spec, "snapshot.spec");
  checkSpec(data.spec);
  // Only input chains may default to upfront premiums.
  if (typeof data.spec.premium_style !== "string") invalid("snapshot.spec.premium_style is required");
  data.expiries = denseArray(data.expiries, "snapshot.expiries").map((row, i) => {
    const path = `snapshot.expiries[${i}]`;
    const expiry = snapshotRecord(row, path);
    checkOptionalString(expiry.label, `${path}.label`);
    checkOptionalString(expiry.delivery, `${path}.delivery`);
    if (typeof expiry.quote_selection !== "string") invalid(`${path}.quote_selection must be a string`);
    expiry.breakpoints = denseArray(expiry.breakpoints, `${path}.breakpoints`);
    expiry.controls = denseArray(expiry.controls, `${path}.controls`);
    if (expiry.quoted_strike_range != null) {
      expiry.quoted_strike_range = denseArray(expiry.quoted_strike_range, `${path}.quoted_strike_range`);
    }
    expiry.carry_source = snapshotRecord(expiry.carry_source, `${path}.carry_source`);
    if (typeof expiry.carry_source.kind !== "string") invalid(`${path}.carry_source.kind must be a string`);
    return expiry;
  });
  const summary = invoke<SurfaceSummary>({ fromSnapshot: { snapshot: data } });
  const { surface, free } = createSurface(summary);
  return Object.assign(surface, { free });
}

function createSurface({ id, expiries, spec, quote_selection, carry }: SurfaceSummary) {
  // All borrowed views, including standalone pricers and distributions, retain this token.
  const token = { freed: false };
  cleanup.register(token, id, token);
  const check = () => {
    if (token.freed) throw new ReferenceError("Surface has been freed");
  };
  const curve = snapshot(carry, (maturity, options) => {
    check();
    const interpolateCarry = parseInterpolation(maturity, options);
    check();
    return Object.freeze(invoke<CarryPoint>({ interpolateCarry }, id));
  });
  const views = Object.freeze(expiries.map((info, index): Expiry => {
    const query: Query = {
      check,
      ask(operation) {
        check();
        return invoke({ query: operation }, id, index);
      },
    };
    const base = pricer(query);
    function evaluate<const F extends readonly EvaluationField[]>(strikes: StrikeGrid, options: { fields: F; basis?: DeltaBasis }): Evaluation<F>;
    function evaluate(strikes: StrikeGrid, options?: DeltaBasisOptions & { fields?: undefined }): Evaluation;
    function evaluate(strikes: StrikeGrid, options?: { fields?: readonly EvaluationField[]; basis?: DeltaBasis }) {
      return evaluateGrid(query, strikes, options);
    }
    return {
      label() { check(); return curve.labels[index]; },
      delivery() { check(); return curve.deliveries[index]; },
      maturity() { check(); return curve.maturities[index]; },
      forward() { check(); return curve.forwards[index]; },
      quotedStrikeRange() {
        check();
        return info.quoted_strike_range === null ? null : [...info.quoted_strike_range];
      },
      carrySource() { check(); return curve.sources[index]; },
      discountFactor() { check(); return curve.discount_factors?.[index] ?? null; },
      prepaidForward() { check(); return curve.prepaid_forwards?.[index] ?? null; },
      zeroRate() { check(); return curve.zero_rates?.[index] ?? null; },
      impliedYield() { check(); return curve.implied_yields?.[index] ?? null; },
      atmIv() { check(); return info.atm_iv; },
      atmTotalVariance() { check(); return info.atm_total_variance; },
      price: base.price,
      prices: base.prices,
      europeanPrice: base.europeanPrice,
      earlyExercisePremium: base.earlyExercisePremium,
      pricer: options => pricer(query, options),
      iv: k => query.ask({ iv: k }),
      ivSmoothed: k => query.ask({ ivSmoothed: k }),
      totalVariance: k => query.ask({ totalVariance: k }),
      ...varianceQueries(query),
      ...smileQueries(query),
      distribution: () => distribution(query),
      evaluate,
    };
  }));
  const surface: Surface = {
    toSnapshot() { check(); return invoke<SurfaceSnapshot>("toSnapshot", id); },
    spec() { check(); return { ...spec }; },
    quoteSelection() { check(); return quote_selection; },
    carry() { check(); return curve; },
    interpolateExpiry(maturity, options) {
      check();
      const args = parseInterpolation(maturity, options);
      check();
      return interpolatedExpiry(id, check, args);
    },
    expiry(index) {
      check();
      return Number.isInteger(index) ? views[index] ?? null : null;
    },
    expiryByLabel(label) {
      check();
      if (typeof label !== "string") return null;
      return views.find(e => e.label() === label) ?? null;
    },
    expiries() { check(); return views; },
  };
  handles.set(surface, () => { check(); return id; });
  return {
    surface,
    free() {
      if (token.freed) return;
      invoke("free", id);
      cleanup.unregister(token);
      token.freed = true;
    },
  };
}
