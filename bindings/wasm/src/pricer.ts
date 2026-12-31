import type { OptionKind } from "./chain.js";
import type { Query } from "./runtime.js";
import { batch, invalid, record } from "./validation.js";

/** Settings for one pricing view. These do not change the fitted surface. */
export interface PricerOptions {
  /** Set the American tree minimum to 2 through 4096 steps. Omit or pass `null` to inherit the fit's minimum. */
  min_tree_steps?: number | null;
}

/** Pricing operations shared by an expiry and its pricers. All premiums use the view's units. */
export interface Pricing {
  /** Price one contract using its exercise style and the current strike coordinate. */
  price(kind: OptionKind, strike: number): number;
  /** Price pairs in order, including repeats. Errors identify the first invalid pair by index. */
  prices(contracts: readonly (readonly [OptionKind, number])[]): number[];
  /** Price as if exercise were allowed only at expiry, regardless of tree settings. */
  europeanPrice(kind: OptionKind, strike: number): number;
  /** Subtract the European equivalent from the contract price. European contracts return zero. */
  earlyExercisePremium(kind: OptionKind, strike: number): number;
}

/** A borrowed pricing view. Changing coordinates preserves the tree settings. */
export interface Pricer extends Pricing {
  /**
   * Accept `K / F` and normalize linear premiums by the discounted forward
   * (discount factor one for daily margining). Inverse premiums are already normalized.
   */
  normalized(): Pricer;
  /** Accept `ln(K / F)` and return normalized premiums. Zero is at the forward. */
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
