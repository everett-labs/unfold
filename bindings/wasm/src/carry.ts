/** How the forward was obtained. Only a joint fit reports pair counts and weights. */
export type CarrySource =
  | {
      readonly kind: "joint_fit";
      /** Number of call/put pairs used at this maturity, possibly zero. */
      readonly parity_pairs: number;
      /** A zero weight disables the penalty. A missing futures price gives `null`. */
      readonly public_forward_weight: number | null;
    }
  | {
      readonly kind: "public_forward" | "inverse_parity" | "interpolated"
        | "flat_extrapolation" | "spot_reference";
      readonly parity_pairs: null;
      readonly public_forward_weight: null;
    };

/** One inferred dividend window, which may combine several cash payments. */
export interface ImpliedDividend {
  /** The previous maturity in years from valuation, or zero for the first window. */
  readonly earliest: number;
  /** The maturity ending the window, in years from valuation. */
  readonly latest: number;
  /** Declared ex-dividend time when supplied, or the window midpoint otherwise. */
  readonly estimated_time: number;
  /** Total fitted present value of dividends in the window. */
  readonly present_value: number;
  /** Present value divided by the estimated discount factor at `estimated_time`. */
  readonly estimated_cash: number;
}

/** Smooth inferred dividends or apply each at its declared or estimated time. */
export type DividendPolicy = "smooth" | "discrete_at_estimated_time";

/** Shared by carry and European expiry queries. */
export interface InterpolationOptions {
  /** Select a futures delivery by exact name. Omit for spot. */
  readonly delivery?: string | null;
  /** Applies only to linear spot. Defaults to `"smooth"`. */
  readonly dividends?: DividendPolicy;
}

/** Carry at one maturity in years. Unavailable fields are null. */
export interface CarryPoint {
  readonly maturity: number;
  readonly forward: number;
  readonly discount_factor: number | null;
  readonly prepaid_forward: number | null;
  readonly zero_rate: number | null;
  readonly implied_yield: number | null;
}

/** An immutable snapshot. Expiry columns share the same index in increasing maturity order. */
export interface CarryCurve {
  /** Query a maturity in years. Throws `ReferenceError` after the owner is freed. */
  interpolate(maturity: number, options?: InterpolationOptions): CarryPoint;
  /** Each unlabeled expiry has a `null` entry. */
  readonly labels: readonly (string | null)[];
  /** Futures identifiers in maturity order. Each null futures entry is independent. */
  readonly deliveries: readonly (string | null)[];
  /** Times to expiry in years. */
  readonly maturities: readonly number[];
  /** Fitted linear spot, supplied inverse spot reference, or `null` when unavailable. */
  readonly spot: number | null;
  /** Forward prices in strike units. */
  readonly forwards: readonly number[];
  /** Discount factors for upfront linear contracts, otherwise `null`. */
  readonly discount_factors: readonly number[] | null;
  /** Discounted forwards for upfront linear contracts, otherwise `null`. */
  readonly prepaid_forwards: readonly number[] | null;
  /** Continuously compounded annual rates for upfront linear contracts, otherwise `null`. */
  readonly zero_rates: readonly number[] | null;
  /** Total annual yields including dividends for linear spot, otherwise `null`. */
  readonly implied_yields: readonly number[] | null;
  /** Chronological events omit empty windows. Linear spot can have no events (`[]`). Other contracts return `null`. */
  readonly dividends: readonly ImpliedDividend[] | null;
  /** Each entry explains the corresponding forward price. */
  readonly sources: readonly CarrySource[];
}

/** @internal */
export function snapshot(curve: Omit<CarryCurve, "interpolate">, interpolate: CarryCurve["interpolate"]): CarryCurve {
  // The decoder already owns these ordinary arrays. Share them with expiry
  // getters without permitting edits that would disagree with Rust queries.
  for (const row of curve.sources) Object.freeze(row);
  for (const event of curve.dividends ?? []) Object.freeze(event);
  for (const column of Object.values(curve)) {
    if (Array.isArray(column)) Object.freeze(column);
  }
  Object.defineProperty(curve, "interpolate", { value: interpolate, enumerable: false });
  return Object.freeze(curve) as CarryCurve;
}
