import type { OptionKind } from "./chain.js";
import type { Query } from "./runtime.js";
import { batch, invalid, record } from "./validation.js";

export interface PricerOptions {
  /** Minimum of 2. Omit or pass null to inherit the fitted minimum. */
  min_tree_steps?: number | null;
}

/** Premiums use the current view's units, including exercise premiums. */
export interface Pricing {
  price(kind: OptionKind, strike: number): number;
  /** Preserves order and repeats. Errors identify the first invalid contract. */
  prices(contracts: readonly (readonly [OptionKind, number])[]): number[];
  europeanPrice(kind: OptionKind, strike: number): number;
  /** Contract price less its European equivalent, including any intrinsic floor. */
  earlyExercisePremium(kind: OptionKind, strike: number): number;
}

export interface Pricer extends Pricing {
  /** Accept K / F and return normalized premiums. Keeps this view's tree settings. */
  normalized(): Pricer;
  /** Accept ln(K / F) and return normalized premiums. Zero is at the forward. */
  logMoneyness(): Pricer;
}

type Coordinate = "price" | "normalized" | "logMoneyness";

function view(query: Query, min_tree_steps: number | null, coordinate: Coordinate): Pricer {
  query.check();
  const settings = { coordinate, min_tree_steps };
  const ask = <T>(op: object): T => query.ask({ pricing: [settings, op] });
  function scalar(op: string, kind: OptionKind, strike: number): number {
    query.check();
    if (kind !== "call" && kind !== "put") invalid("kind must be 'call' or 'put'");
    if (typeof strike !== "number") invalid("strike must be a number");
    return ask({ [op]: [kind, strike] });
  }
  return {
    price: (kind, k) => scalar("price", kind, k),
    europeanPrice: (kind, k) => scalar("europeanPrice", kind, k),
    earlyExercisePremium: (kind, k) => scalar("earlyExercisePremium", kind, k),
    prices(contracts) {
      query.check();
      if (!Array.isArray(contracts)) invalid("contracts must be an array");
      return batch("contracts", contracts, pair => {
        if (!Array.isArray(pair) || pair.length !== 2) return "must be a [kind, strike] pair";
        if (pair[0] !== "call" && pair[0] !== "put") return "kind must be 'call' or 'put'";
        if (typeof pair[1] !== "number") return "strike must be a number";
      }, rows => ask<number[]>({ prices: rows }));
    },
    normalized: () => view(query, min_tree_steps, "normalized"),
    logMoneyness: () => view(query, min_tree_steps, "logMoneyness"),
  };
}

/** @internal */
export function pricer(query: Query, options?: PricerOptions): Pricer {
  query.check();
  if (options === undefined) return view(query, null, "price");
  record(options, "pricer options");
  if (Object.keys(options).some(key => key !== "min_tree_steps")) {
    invalid("pricer options only accept min_tree_steps");
  }
  const n = options.min_tree_steps ?? null;
  if (n !== null) {
    if (!Number.isInteger(n) || n < 0 || n > 0xffff_ffff) {
      invalid("min_tree_steps must be a nonnegative 32-bit integer");
    }
    // Ask the core to check the minimum and time-grid layout immediately.
    query.ask({ pricing: [{ coordinate: "price", min_tree_steps: n }, "validate"] });
  }
  return view(query, n, "price");
}
