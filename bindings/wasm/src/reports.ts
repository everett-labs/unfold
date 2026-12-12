import type { OptionKind } from "./chain.js";

export interface Diagnostics {
  n_expiries: number;
  n_quotes: number;
  solver_status: "Solved" | "AlmostSolved";
  american_iterations: number;
  quote_fit: {
    n_evaluated_quotes: number;
    inside_spread_pct: number;
    within_one_tick_pct: number;
    mean_outside_ticks: number;
    max_outside_ticks: number;
    max_outside_price: number;
  };
  timing: Record<"total_ms" | "prepare_ms" | "carry_ms" | "prior_ms" | "spline_ms" |
    "early_exercise_ms" | "audit_ms" | "quote_fit_ms", number>;
}

export interface AuditReport {
  passed: boolean;
  shape: {
    passed: boolean; tolerance: number; all_finite: boolean;
    min_slope: number; max_slope: number; max_butterfly_violation: number;
  };
  distribution: {
    passed: boolean; tolerance: number; min_density: number;
    max_mass_error: number; max_mean_error: number;
  };
  calendar: { passed: boolean; tolerance: number; max_violation: number; checked_pairs: number } | null;
  american_calendar: {
    passed: boolean | null; tolerance: number; max_violation: number | null;
    total_pairs: number; checked_pairs: number; comparisons: number;
    worst: {
      expiry_lo_index: number; expiry_hi_index: number;
      expiry_lo: string | null; expiry_hi: string | null;
      strike: number; kind: OptionKind; price_lo: number; price_hi: number; inversion: number;
    } | null;
  } | null;
}
