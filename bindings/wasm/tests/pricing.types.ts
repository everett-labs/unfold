import type {
  CalendarAudit, CarryCurve, CarrySource, ImpliedDividend, Pricer, PricerOptions, Surface,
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
