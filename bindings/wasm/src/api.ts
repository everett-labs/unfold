import { type CarryCurve, type CarrySource, snapshot } from "./carry.js";
import { type ContractSpec, type OptionChain, checkShape } from "./chain.js";
import { type Pricer, type PricerOptions, type Pricing, pricer } from "./pricer.js";
import type { AuditReport, Diagnostics } from "./reports.js";
import { type Query, invoke } from "./runtime.js";
import { type Sample, type SampleField, type StrikeGrid, sampleGrid } from "./sample.js";

export type { CarryCurve, CarrySource, ImpliedDividend } from "./carry.js";
export { call, put, type ContractSpec, type ExpiryQuotes, type OptionChain, type OptionKind, type Quote } from "./chain.js";
export type { Pricer, PricerOptions } from "./pricer.js";
export type { AuditReport, Diagnostics } from "./reports.js";
export { UnfoldError, type ErrorKind } from "./runtime.js";
export type { Sample, SampleField } from "./sample.js";

export interface Fit {
  readonly surface: Surface;
  readonly diagnostics: Diagnostics;
  readonly audit: AuditReport | null;
  /** Idempotent. Invalidates all views, leaving copied data intact. */
  free(): void;
}

export interface Surface {
  /** A copy of the resolved contract conventions, including premium_style. */
  spec(): Required<ContractSpec>;
  quoteSelection(): "all" | "otm_only";
  /** A read-only snapshot that remains usable after free(). */
  carry(): CarryCurve;
  /** Zero-based, in increasing maturity order. */
  expiry(index: number): Expiry | null;
  expiryByLabel(label: string): Expiry | null;
  expiries(): readonly Expiry[];
}

export interface Expiry extends Pricing {
  label(): string | null;
  maturity(): number;
  forward(): number;
  carrySource(): CarrySource;
  discountFactor(): number | null;
  prepaidForward(): number | null;
  zeroRate(): number | null;
  impliedYield(): number | null;
  atmIv(): number | null;
  atmTotalVariance(): number | null;
  /** A strike-price view. Changing coordinates leaves this expiry unchanged. */
  pricer(options?: PricerOptions): Pricer;
  /** Annualized, in decimal units. Null if strict inversion is unavailable. */
  iv(strike: number): number | null;
  /** European-equivalent IV blended into the wing prior at low time value. */
  ivSmoothed(strike: number): number;
  totalVariance(strike: number): number | null;
  distribution(): Distribution;
  /** A single batch in input order. Every result includes a copy of the positive strikes. */
  sample(strikes: StrikeGrid): Sample;
  sample<const F extends readonly SampleField[]>(strikes: StrikeGrid, options: { fields: F }): Sample<F>;
}

export interface Distribution {
  density(value: number): number;
  cdf(value: number): number;
  probAbove(value: number): number;
  /** Probability of (lo, hi]. */
  probBetween(lo: number, hi: number): number;
  quantile(p: number): number | null;
  normalized(): Distribution;
  logReturns(): Distribution;
}

interface ExpiryInfo {
  atm_iv: number | null;
  atm_total_variance: number | null;
}

interface Summary {
  id: number;
  spec: Required<ContractSpec>;
  quote_selection: "all" | "otm_only";
  diagnostics: Diagnostics;
  audit: AuditReport | null;
  carry: CarryCurve;
  expiries: ExpiryInfo[];
}

function distribution(query: Query, coordinate = "price"): Distribution {
  query.check();
  const ask = <T>(op: object): T => query.ask({ distribution: [coordinate, op] });
  return {
    density: x => ask({ density: x }),
    cdf: x => ask({ cdf: x }),
    probAbove: x => ask({ probAbove: x }),
    probBetween: (lo, hi) => ask({ probBetween: [lo, hi] }),
    quantile: p => ask({ quantile: p }),
    normalized: () => distribution(query, "normalized"),
    logReturns: () => distribution(query, "logReturns"),
  };
}

const cleanup = new FinalizationRegistry<number>(id => invoke("free", id));

/** Fit with unfold-core defaults. The surface stays in Wasm until free(). */
export function unfold(chain: OptionChain): Fit {
  checkShape(chain);
  const { id, diagnostics, audit, expiries, spec, quote_selection, carry } = invoke<Summary>({ fit: chain });
  const curve = snapshot(carry);

  // The token is held by all borrowed views, including standalone pricers and distributions.
  const token = { freed: false };
  cleanup.register(token, id, token);
  const check = () => {
    if (token.freed) throw new ReferenceError("Fit has been freed");
  };
  const views = Object.freeze(expiries.map((info, index): Expiry => {
    const query: Query = {
      check,
      ask(operation) {
        check();
        return invoke({ query: operation }, id, index);
      },
    };
    const base = pricer(query);
    function sample(strikes: StrikeGrid): Sample;
    function sample<const F extends readonly SampleField[]>(strikes: StrikeGrid, options: { fields: F }): Sample<F>;
    function sample(strikes: StrikeGrid, options?: { fields: readonly SampleField[] }) {
      return sampleGrid(query, strikes, options);
    }
    return {
      label() { check(); return curve.labels[index]; },
      maturity() { check(); return curve.maturities[index]; },
      forward() { check(); return curve.forwards[index]; },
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
      distribution: () => distribution(query),
      sample,
    };
  }));
  return {
    diagnostics,
    audit,
    surface: {
      spec() { check(); return { ...spec }; },
      quoteSelection() { check(); return quote_selection; },
      carry() { check(); return curve; },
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
    },
    free() {
      if (token.freed) return;
      invoke("free", id);
      cleanup.unregister(token);
      token.freed = true;
    },
  };
}
