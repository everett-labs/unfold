/** How the core obtained a forward. Only a joint fit has parity evidence. */
export type CarrySource =
  | {
      readonly kind: "joint_fit";
      readonly parity_pairs: number;
      readonly public_forward_weight: number | null;
    }
  | {
      readonly kind: "public_forward" | "inverse_parity" | "interpolated"
        | "flat_extrapolation" | "spot_reference";
      readonly parity_pairs: null;
      readonly public_forward_weight: null;
    };

/** Inferred window in years from valuation. The midpoint is an estimate. */
export interface ImpliedDividend {
  readonly earliest: number;
  readonly latest: number;
  readonly estimated_time: number;
  readonly present_value: number;
  readonly estimated_cash: number;
}

/** Immutable copy. All columns except dividends follow the surface's maturity order. */
export interface CarryCurve {
  readonly labels: readonly (string | null)[];
  readonly maturities: readonly number[];
  readonly spot: number | null;
  readonly forwards: readonly number[];
  readonly discount_factors: readonly number[] | null;
  readonly prepaid_forwards: readonly number[] | null;
  readonly zero_rates: readonly number[] | null;
  readonly implied_yields: readonly number[] | null;
  /** Empty for linear spot with no inferred events. Null when inapplicable. */
  readonly dividends: readonly ImpliedDividend[] | null;
  readonly sources: readonly CarrySource[];
}

/** @internal */
export function snapshot(curve: CarryCurve): CarryCurve {
  // The decoder already owns these ordinary arrays. Share them with expiry
  // getters without permitting edits that would disagree with Rust queries.
  for (const row of curve.sources) Object.freeze(row);
  for (const event of curve.dividends ?? []) Object.freeze(event);
  for (const column of Object.values(curve)) {
    if (Array.isArray(column)) Object.freeze(column);
  }
  return Object.freeze(curve);
}
