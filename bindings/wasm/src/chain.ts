import { invalid, record } from "./validation.js";

/** Selects the right to buy (call) or sell (put) at the strike. */
export type OptionKind = "call" | "put";

/**
 * Conventions shared by all contracts in a chain. Inverse settlement requires
 * European spot options. Only linear futures support daily margining.
 */
export interface ContractSpec {
  /** American options allow early exercise. European options exercise only at expiry. */
  exercise: "european" | "american";
  /** Spot expiries share an underlying price. Futures can differ by expiry. */
  underlying: "spot" | "futures";
  /** Linear premiums use quote currency. Inverse premiums use underlying units. */
  settlement: "linear" | "inverse";
  /** Defaults to `"upfront"`. Use `"futures_style"` for daily margining. */
  premium_style?: "upfront" | "futures_style";
}

/**
 * One call or put. Supply at least one finite, positive premium.
 * When both sides are present, the bid must be at or below the ask.
 */
export interface Quote {
  kind: OptionKind;
  /** A positive, finite strike in the same units as the forward. */
  strike: number;
  /** Use `null` or omit for an ask-only quote. */
  bid?: number | null;
  /** Use `null` or omit for a bid-only quote. */
  ask?: number | null;
  /** Overrides the chain's premium increment for this quote. */
  tick?: number | null;
  /** An optional display name. Quote labels may repeat. */
  label?: string | null;
}

/** Groups all quotes that expire at the same time. */
export interface ExpiryQuotes {
  /** Positive time to expiry in years, such as `90 / 365`. */
  maturity: number;
  /** An optional nonblank, unique key for `surface.expiryByLabel()`. */
  label?: string | null;
  /** Nonblank futures identifier. Repeat to share a contract. Omit for independent expiries. */
  delivery?: string | null;
  /** Used directly for inverse options and weighted for futures. Omit for linear spot. */
  public_forward?: number | null;
  /** Supply at least one quote and at most one call and one put per strike. */
  quotes: readonly Quote[];
}

/**
 * One tenor point on an external risk-free zero-rate curve.
 * Rates are annualized and continuously compounded as decimals.
 */
export interface RatePoint {
  /** Positive, finite time to maturity in years. */
  maturity: number;
  /** Finite annualized continuously compounded zero rate as a decimal. */
  zero_rate: number;
}

/**
 * One declared ex-dividend event on a linear American spot chain.
 * Omit `amount` (or pass `null`) for a date-only timing hint, or pass a
 * positive cash amount in strike units as a soft present-value prior.
 */
export interface DeclaredDividend {
  /** Positive, finite time to ex-dividend in years. */
  ex_time: number;
  /** Optional positive, finite cash dividend per share in strike units. */
  amount?: number | null;
}

/** A snapshot of one instrument's option market, ready for `unfold()`. */
export interface OptionChain {
  spec: ContractSpec;
  /** The default premium increment must be finite and positive. */
  tick: number;
  /**
   * Optional positive, finite spot in strike units. It guides carry estimation
   * and can provide a fallback forward for futures and inverse contracts. For a
   * single American spot expiry, it fixes the spot used for immediate exercise.
   */
  spot_ref?: number | null;
  /** Identifies the instrument in error messages. */
  label?: string | null;
  /**
   * Optional external risk-free zero-rate curve (annualized, continuously compounded).
   * Omit, pass `null`, or pass `[]` for reference-free calibration. Only upfront
   * linear contracts accept a non-empty curve.
   */
  rate_curve?: readonly RatePoint[] | null;
  /**
   * Optional declared discrete cash dividends for linear American spot chains.
   * Omit, pass `null`, or pass `[]` to place inferred dividends at window midpoints.
   */
  declared_dividends?: readonly DeclaredDividend[] | null;
  /** Supply 1–256 maturities, separated by more than 1e-12 years, in any order. */
  expiries: readonly ExpiryQuotes[];
}

type QuoteOptions = Pick<Quote, "tick" | "label">;

function quote(kind: OptionKind, strike: number, bid: number | null, ask: number | null,
               options: QuoteOptions): Quote {
  record(options, "quote options");
  for (const key of Object.keys(options)) {
    if (key !== "tick" && key !== "label") invalid(`unknown quote option '${key}'`);
  }
  const row: Quote = { kind, strike, bid, ask };
  if (options.tick != null) row.tick = options.tick;
  if (options.label != null) row.label = options.label;
  return row;
}

/** Create a call quote with an optional tick and label. Pass `null` for a missing side. */
export function call(strike: number, bid: number | null = null, ask: number | null = null,
                     options: QuoteOptions = {}): Quote {
  return quote("call", strike, bid, ask, options);
}

/** Create a put quote with an optional tick and label. Pass `null` for a missing side. */
export function put(strike: number, bid: number | null = null, ask: number | null = null,
                    options: QuoteOptions = {}): Quote {
  return quote("put", strike, bid, ask, options);
}

/** @internal */
export function checkOptionalString(value: unknown, path: string) {
  if (value == null) return;
  if (typeof value !== "string") invalid(`${path} must be a string`);
  // Unicode mode consumes a valid pair as one code point outside this range.
  if (/[\uD800-\uDFFF]/u.test(value)) invalid(`${path} contains an unpaired surrogate`);
}

/** @internal */
export function checkSpec(spec: ContractSpec) {
  record(spec, "spec");
  // Serde can also read enum variants from maps or encoded bytes.
  for (const key of ["exercise", "underlying", "settlement", "premium_style"] as const) {
    if (key === "premium_style" && spec[key] === undefined) continue;
    if (typeof spec[key] !== "string") invalid(`spec.${key} must be a string`);
  }
}

/** @internal */
export function checkShape(chain: OptionChain) {
  record(chain, "chain");
  checkOptionalString(chain.label, "label");
  checkSpec(chain.spec);
  if (chain.rate_curve != null) {
    if (!Array.isArray(chain.rate_curve)) invalid("rate_curve must be an array");
    for (const [i, point] of chain.rate_curve.entries()) {
      const path = `rate_curve[${i}]`;
      record(point, path);
      if (typeof point.maturity !== "number") invalid(`${path}.maturity must be a number`);
      if (typeof point.zero_rate !== "number") invalid(`${path}.zero_rate must be a number`);
    }
  }
  if (chain.declared_dividends != null) {
    if (!Array.isArray(chain.declared_dividends)) invalid("declared_dividends must be an array");
    for (const [i, dividend] of chain.declared_dividends.entries()) {
      const path = `declared_dividends[${i}]`;
      record(dividend, path);
      if (typeof dividend.ex_time !== "number") invalid(`${path}.ex_time must be a number`);
      if (dividend.amount != null && typeof dividend.amount !== "number") {
        invalid(`${path}.amount must be a number`);
      }
    }
  }
  if (!Array.isArray(chain.expiries)) invalid("expiries must be an array");
  for (const [i, expiry] of chain.expiries.entries()) {
    const path = `expiries[${i}]`;
    record(expiry, path);
    checkOptionalString(expiry.label, `${path}.label`);
    checkOptionalString(expiry.delivery, `${path}.delivery`);
    if (!Array.isArray(expiry.quotes)) invalid(`${path}.quotes must be an array`);
    for (const [j, quote] of expiry.quotes.entries()) {
      const row = `${path}.quotes[${j}]`;
      record(quote, row);
      checkOptionalString(quote.label, `${row}.label`);
      if (quote.kind !== "call" && quote.kind !== "put") invalid(`${row}.kind must be 'call' or 'put'`);
      if (typeof quote.strike !== "number") invalid(`${row}.strike must be a number`);
      for (const key of ["bid", "ask", "tick"] as const) {
        if (quote[key] != null && typeof quote[key] !== "number") invalid(`${row}.${key} must be a number`);
      }
    }
  }
}
