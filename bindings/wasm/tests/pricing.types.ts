import { surfaceFromSnapshot } from "@everett-labs/unfold-js";
import type {
  BlackGreeks, CalendarAudit, CarryCurve, CarryPoint, CarrySource, DeltaBasis, DeltaBasisOptions,
  DeltaPoint, DividendPolicy, DualGreeks, ImpliedDividend,
  InterpolatedExpiry, InterpolationOptions, ModelFreeVariance, OwnedSurface, Pricer, PricerOptions,
  Surface, SurfaceGreeks, SurfaceSnapshot, VarianceBreakdown,
} from "@everett-labs/unfold-js";

declare const surface: Surface;
const curve: CarryCurve = surface.carry();
const event: ImpliedDividend | undefined = curve.dividends?.[0];
const e = surface.expiry(0)!;
const delivery: string | null = e.delivery();
const deliveries: readonly (string | null)[] = curve.deliveries;
declare const calendar: CalendarAudit;
const verdict: boolean | null = calendar.passed;
const violation: number | null = calendar.max_violation;
const skipped: number = calendar.skipped_pairs;
const discount: number | null = e.discountFactor();
const prepaid: number | null = e.prepaidForward();
const yieldRate: number | null = e.impliedYield();
const source: CarrySource = e.carrySource();
if (source.kind === "joint_fit") {
  const pairs: number = source.parity_pairs;
  const weight: number | null = source.public_forward_weight;
} else {
  const missing: null = source.public_forward_weight;
}
const variance: number | null = e.atmTotalVariance();
const iv: number = e.ivSmoothed(100);
const options: PricerOptions = { min_tree_steps: 300 };
const p: Pricer = e.pricer(options).normalized().logMoneyness();
const result: number[] = p.prices([["put", 0], ["call", -0.2]] as const);
const premium: number = p.earlyExercisePremium("put", 0);
const european: number = e.europeanPrice("call", 80);

// @ts-expect-error A snapshot cannot mutate an expiry.
curve.forwards[0] = 10;
// @ts-expect-error Dividend records are immutable too.
if (event) event.estimated_cash = 0;
// @ts-expect-error Some contracts have no discrete dividend schedule.
curve.dividends.length;
// @ts-expect-error Tree settings use the Rust field name.
e.pricer({ minTreeSteps: 20 });
// @ts-expect-error A boolean is never a step count.
e.pricer({ min_tree_steps: true });
// @ts-expect-error The coordinate view accepts only call / put.
p.price("Put", 0);
// @ts-expect-error Distribution coordinates and pricing coordinates differ.
p.logReturns();

const dividends: DividendPolicy = "discrete_at_estimated_time";
const interpolation: InterpolationOptions = { dividends, delivery: null };
const point: CarryPoint = curve.interpolate(0.1, interpolation);
const view: InterpolatedExpiry = surface.interpolateExpiry(0.1, interpolation);
const price: number = view.europeanPrice("call", point.forward);
const atmIv: number | null = view.atmIv();
const atmVariance: number | null = view.atmTotalVariance();
const strikeVariance: number | null = view.totalVariance(105);
const median: number | null = view.distribution().quantile(0.5);
// @ts-expect-error Total variance requires a numeric strike.
view.totalVariance("105");
// @ts-expect-error Total variance is unavailable when strict IV is missing.
const guaranteedVariance: number = view.totalVariance(105);
// @ts-expect-error Carry points are immutable.
point.forward = 1;
// @ts-expect-error Interpolation has no contract-style price.
view.price("put", 100);
// @ts-expect-error There is no American tree at a synthetic maturity.
view.pricer();
// @ts-expect-error Early exercise is unavailable.
view.earlyExercisePremium("put", 100);
// @ts-expect-error Interpolation has no quoted strikes.
view.quotedStrikeRange();

for (const expiry of [e, view]) {
  const basis: DeltaBasis = "discounted_forward";
  const opts: DeltaBasisOptions = { basis };
  const smile: DeltaPoint | null = expiry.smileAtDelta("put", -0.25, opts);
  const strike: number | null = expiry.strikeForDelta("call", 0.25);
  const vol: number | null = expiry.ivAtDelta("put", -0.25, { basis: "spot" });
  const black: BlackGreeks | null = expiry.blackGreeks("call", 100, opts);
  const sticky: SurfaceGreeks = expiry.surfaceGreeks("call", 100, { basis: "forward" });
  const dual: DualGreeks = expiry.dualGreeks("put", 100);
  // @ts-expect-error Strict IV may be unavailable.
  const delta: number = black.delta;
  // @ts-expect-error Only canonical basis names are accepted.
  expiry.smileAtDelta("call", 0.25, { basis: "discountedForward" });
  // @ts-expect-error The option key is basis.
  expiry.strikeForDelta("call", 0.25, { deltaBasis: "spot" });
  // @ts-expect-error Omit basis to use forward delta.
  expiry.surfaceGreeks("put", 100, { basis: null });
  // @ts-expect-error Strike derivatives are independent of the delta basis.
  expiry.dualGreeks("call", 100, { basis: "forward" });

  const mf: ModelFreeVariance = expiry.modelFreeVariance();
  const breakdown: VarianceBreakdown | null = mf.breakdown;
  const total: number = expiry.modelFreeVarianceIn();
  const partial: number = expiry.modelFreeVarianceIn({ low: 95, high: 105 });
  // @ts-expect-error A quoted span may be unavailable.
  const quoted: number = mf.quoted_vol;
  // @ts-expect-error Bounds accept only low and high.
  expiry.modelFreeVarianceIn({ lower: 95 });
  // @ts-expect-error Omit the endpoint to leave it unbounded.
  expiry.modelFreeVarianceIn({ high: null });
}

const snapshot: SurfaceSnapshot = surface.toSnapshot();
const restored: OwnedSurface = surfaceFromSnapshot(snapshot);
const borrowed: Surface = restored;
const version: 1 = borrowed.toSnapshot().version;
const carrySource = snapshot.expiries[0].carry_source;
if (carrySource.kind === "joint_fit") {
  const pairs: number = carrySource.parity_pairs;
} else {
  // @ts-expect-error Fieldless snapshot variants omit pair counts.
  carrySource.parity_pairs;
}
restored.free();
// @ts-expect-error Only the owner can release a surface.
borrowed.free();
