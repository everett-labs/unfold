import { invalid, record } from "./validation.js";

export type OptionKind = "call" | "put";
export interface ContractSpec {
  exercise: "european" | "american";
  underlying: "spot" | "futures";
  settlement: "linear" | "inverse";
  premium_style?: "upfront" | "futures_style";
}

export interface Quote {
  kind: OptionKind;
  strike: number;
  bid?: number | null;
  ask?: number | null;
  tick?: number | null;
  label?: string | null;
}

export interface ExpiryQuotes {
  maturity: number;
  label?: string | null;
  public_forward?: number | null;
  quotes: readonly Quote[];
}

export interface OptionChain {
  spec: ContractSpec;
  tick: number;
  spot_ref?: number | null;
  label?: string | null;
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

export function call(strike: number, bid: number | null = null, ask: number | null = null,
                     options: QuoteOptions = {}): Quote {
  return quote("call", strike, bid, ask, options);
}

export function put(strike: number, bid: number | null = null, ask: number | null = null,
                    options: QuoteOptions = {}): Quote {
  return quote("put", strike, bid, ask, options);
}

function checkLabel(value: unknown, path: string) {
  if (value != null && typeof value !== "string") invalid(`${path} must be a string`);
}

/** @internal */
export function checkShape(chain: OptionChain) {
  record(chain, "chain");
  checkLabel(chain.label, "label");
  record(chain.spec, "spec");
  // Serde can also read enum variants from maps or encoded bytes.
  for (const key of ["exercise", "underlying", "settlement", "premium_style"] as const) {
    if (key === "premium_style" && chain.spec[key] === undefined) continue;
    if (typeof chain.spec[key] !== "string") invalid(`spec.${key} must be a string`);
  }
  if (!Array.isArray(chain.expiries)) invalid("expiries must be an array");
  for (const [i, expiry] of chain.expiries.entries()) {
    const path = `expiries[${i}]`;
    record(expiry, path);
    checkLabel(expiry.label, `${path}.label`);
    if (!Array.isArray(expiry.quotes)) invalid(`${path}.quotes must be an array`);
    for (const [j, quote] of expiry.quotes.entries()) {
      const row = `${path}.quotes[${j}]`;
      record(quote, row);
      checkLabel(quote.label, `${row}.label`);
      if (quote.kind !== "call" && quote.kind !== "put") invalid(`${row}.kind must be 'call' or 'put'`);
      if (typeof quote.strike !== "number") invalid(`${row}.strike must be a number`);
      for (const key of ["bid", "ask", "tick"] as const) {
        if (quote[key] != null && typeof quote[key] !== "number") invalid(`${row}.${key} must be a number`);
      }
    }
  }
}
