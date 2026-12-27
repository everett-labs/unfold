import type { OptionKind } from "./chain.js";

/** Summary severity for calibration confidence diagnostics, separate from `AuditReport`. */
export type ConfidenceLevel = "informational" | "investigate" | "unresolved";

/** Machine-readable reasons contributing to `CalibrationConfidence`. */
export type ConfidenceReason =
  | "weak_forward"
  | "weak_discount"
  | "rate_disagreement"
  | "dividend_disagreement"
  | "quote_conflict"
  | "excessive_strike_influence"
  | "competing_carry_model"
  | "incomplete_check";

/** Raw quote strike flagged for a local structural conflict or sparse concentration. */
export interface SuspectStrike {
  /** Zero-based expiry index in maturity order. */
  expiry_index: number;
  /** Quoted strike price in chain units. */
  strike: number;
  /** Non-negative conflict score in spread/tick units (`0` for sparse concentration). */
  score: number;
}

/** Carry sensitivity measured across counterfactual refits. */
export interface CounterfactualSensitivity {
  /** Maximum forward shift in chain ticks across counterfactual refits. */
  forward_ticks: number;
  /** Spot shift in chain ticks across counterfactual refits. */
  spot_ticks: number;
  /** Maximum discount-factor shift in basis points (`|ΔD| * 10_000`). */
  discount_bp: number;
  /** Maximum discrete dividend present-value shift in chain ticks. */
  dividend_ticks: number;
  /**
   * Whether the active set of inferred dividend windows changed or any dividend PV shifted by
   * more than one tick across refits.
   */
  unstable_dividends: boolean;
}

/** Economic evidence and sensitivity diagnostics, separate from `AuditReport`. */
export interface CalibrationConfidence {
  level: ConfidenceLevel;
  reasons: ConfidenceReason[];
  weak_forwards: number[];
  weak_discounts: number[];
  rate_disagreement: number[];
  max_rate_gap_bp: number | null;
  dividend_disagreement: number[];
  max_dividend_gap_ticks: number | null;
  suspect_strike: SuspectStrike | null;
  sensitivity: CounterfactualSensitivity | null;
}

/** A summary of the fit. Check the audit separately for surface violations. */
export interface Diagnostics {
  /** Number of fitted maturities. */
  n_expiries: number;
  /** Input count before selection, including one-sided quotes. */
  n_quotes: number;
  /** The final spline solve met the requested (`Solved`) or relaxed (`AlmostSolved`) tolerances. */
  solver_status: "Solved" | "AlmostSolved";
  /** Early exercise adjustment passes after the initial fit. Zero for European options. */
  american_iterations: number;
  /**
   * Distances to selected two-sided spreads. Prices inside the spread contribute
   * zero. Percentages range from 0 to 100 and allow 0.0001 ticks of slack.
   */
  quote_fit: {
    /** Number of spreads included in these metrics. */
    n_evaluated_quotes: number;
    /** Percentage of fitted prices inside the spread. */
    inside_spread_pct: number;
    /** Percentage inside or within one tick of the spread. */
    within_one_tick_pct: number;
    /** Mean distance in ticks over all evaluated quotes. */
    mean_outside_ticks: number;
    /** Largest distance in ticks, using each quote's effective tick size. */
    max_outside_ticks: number;
    /** Largest distance in premium units. */
    max_outside_price: number;
  };
  /**
   * Elapsed milliseconds by stage across all fitting passes. The probe covers
   * estimating reference widths, building grids and fitting preliminary curves.
   */
  timing: Record<"total_ms" | "prepare_ms" | "carry_ms" | "probe_ms" | "spline_ms" |
    "early_exercise_ms" | "audit_ms" | "quote_fit_ms", number>;
  /** Economic evidence and sensitivity diagnostics, separate from `AuditReport`. */
  confidence: CalibrationConfidence;
}

/** Normalized calls at fixed K/F, compared within each delivery. */
export interface CalendarAudit {
  /** Both the verdict and maximum are null when no pairs can be compared. */
  passed: boolean | null;
  tolerance: number;
  max_violation: number | null;
  /** Consecutive comparable pairs, which can span other deliveries. */
  checked_pairs: number;
  /** Adjacent maturity transitions between independent deliveries. */
  skipped_pairs: number;
}

/** Independent checks of the fitted surface against numerical tolerances. */
export interface AuditReport {
  /** True when every check that ran passed. */
  passed: boolean;
  /**
   * Checks European-equivalent call curves for finiteness, slope bounds,
   * convexity and continuous price, slope and density at both tail joins.
   */
  shape: {
    passed: boolean; tolerance: number; all_finite: boolean;
    min_slope: number; max_slope: number; max_butterfly_violation: number;
  };
  /** Checks that the terminal price divided by the forward has unit mass and mean one. */
  distribution: {
    passed: boolean; tolerance: number; min_density: number;
    max_mass_error: number; max_mean_error: number;
  };
  /** Null for a single expiry. */
  calendar: CalendarAudit | null;
  /**
   * Compares American calls and puts at shared strikes for consecutive spot
   * expiries or consecutive expiries on the same explicit futures delivery.
   * The report is `null` without a comparable American pair. Its verdict is
   * `null` without a chain or shared listed strikes.
   */
  american_calendar: {
    passed: boolean | null; tolerance: number; max_violation: number | null;
    total_pairs: number; checked_pairs: number; comparisons: number;
    /** Largest drop in premium from the earlier to the later expiry, or `null` if none. */
    worst: {
      expiry_lo_index: number; expiry_hi_index: number;
      expiry_lo: string | null; expiry_hi: string | null;
      strike: number; kind: OptionKind; price_lo: number; price_hi: number; inversion: number;
    } | null;
  } | null;
}
