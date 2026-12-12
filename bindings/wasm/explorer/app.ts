import { init, unfold, UnfoldError, type Fit, type OptionChain, type Quote } from "@everett-labs/unfold-core";
import { Chart, MAX, MIN, strikes } from "./chart.js";

const el = (id: string) => document.getElementById(id)!;
const field = (id: string) => el(id) as HTMLInputElement;
const button = (id: string) => el(id) as HTMLButtonElement;
const text = (id: string, value: string) => { el(id).textContent = value; };
const fmt = (v: number | null, digits = 2) => v === null ? "—" : v.toFixed(digits);
const pct = (v: number | null) => v === null ? "—" : `${fmt(v * 100)}%`;
const strike = field("strike");
const feedback = el("feedback");
const parity = el("parity") as HTMLDetailsElement;
const quoteFields: HTMLInputElement[] = [];
const labels = {
  forward: "Forward", zeroRate: "Zero rate", atmIv: "ATM IV",
  call: "Call · 102.5", put: "Put · 102.5", iv: "IV · 102.5",
  totalVariance: "Total variance · 102.5", density: "Density at F",
  cdf90: "P(Sₜ ≤ 90)", probAbove: "P(Sₜ > 102.5)", central: "P(0.9F < Sₜ ≤ 1.1F)", median: "Median",
};
interface Reference {
  input: OptionChain;
  values: Record<keyof typeof labels, number>;
  strike: number;
  status: string;
  passed: boolean;
}
let reference: Reference;
let fit: Fit | undefined;
let pinned = 102.5;
let applied: readonly Quote[] = [];
const hint = matchMedia("(pointer: coarse)").matches ? "Tap a chart to pin a strike" : "Hover to inspect · Click to pin";

const prices = new Chart("premiums", preview, pin);
const smile = new Chart("smile", preview, pin);
const density = new Chart("density", preview, pin);

function preview(k?: number) {
  if (document.activeElement !== strike) inspect(k);
}

function inspect(k = pinned) {
  if (!fit) return;
  const e = fit.surface.expiry(0)!;
  const pair = applied.filter(q => q.strike === k);
  text("quote-note", pair.length ? pair.map(q =>
    `${q.kind === "call" ? "Call" : "Put"} ${fmt(q.bid ?? null)} / ${fmt(q.ask ?? null)}`
  ).join(" · ") : hint);
  const [call, put] = e.prices([["call", k], ["put", k]]);
  const iv = e.iv(k);
  const d = e.distribution();
  const above = d.probAbove(k);
  strike.value = fmt(k);
  text("call", fmt(call, 4));
  text("put", fmt(put, 4));
  text("iv", pct(iv));
  text("above", pct(above));
  text("variance", `Total variance ${fmt(e.totalVariance(k), 5)}`);
  text("tail", `P(Sₜ > ${fmt(k)}) = ${pct(above)}`);
  prices.mark(k, call, put);
  smile.mark(k, iv);
  density.mark(k, d.density(k));
  document.querySelectorAll<HTMLButtonElement>("#quotes button").forEach(b => {
    b.classList.toggle("selected", Number(b.textContent) === k);
  });
}

function pin(k: number) {
  pinned = Math.max(MIN, Math.min(MAX, Math.round(k * 100) / 100));
  strike.value = fmt(pinned);
  button("minus").disabled = pinned <= MIN;
  button("plus").disabled = pinned >= MAX;
  inspect();
}

function badge(id: string, label: string, ok: boolean) {
  el(id).hidden = false;
  el(id).dataset.fail = String(!ok);
  text(id, label);
}

function pauseComparison(message: string) {
  el("verdict").hidden = el("report").hidden = true;
  el("unavailable").hidden = false;
  text("difference", message);
}

function compare(f: Fit) {
  const original = reference.input.expiries[0].quotes;
  if (!applied.every((q, i) => q.bid === original[i].bid && q.ask === original[i].ask)) {
    pauseComparison("Custom quotes · Reference unavailable");
    return;
  }
  el("report").hidden = false;
  el("unavailable").hidden = true;
  const e = f.surface.expiry(0)!;
  const k = reference.strike;
  const [call, put] = e.prices([["call", k], ["put", k]]);
  const d = e.distribution();
  const values = {
    forward: e.forward(), zeroRate: e.zeroRate(), atmIv: e.atmIv(), call, put,
    iv: e.iv(k), totalVariance: e.totalVariance(k), density: d.density(e.forward()),
    cdf90: d.cdf(90), probAbove: d.probAbove(k),
    central: d.normalized().probBetween(0.9, 1.1), median: d.quantile(0.5),
  };
  const body = document.querySelector<HTMLTableSectionElement>("#comparison tbody")!;
  body.replaceChildren();
  let max = 0, passed = 0;
  for (const key of Object.keys(labels) as (keyof typeof labels)[]) {
    const rust = reference.values[key], wasm = values[key];
    const delta = wasm === null ? Infinity : Math.abs(rust - wasm);
    const ok = delta <= 1e-7;
    const row = body.insertRow();
    row.dataset.fail = String(!ok);
    for (const cell of [labels[key], fmt(rust, 12), fmt(wasm, 12), delta.toExponential(3)]) {
      row.insertCell().textContent = cell;
    }
    if (ok) passed++;
    max = Math.max(max, delta);
  }
  const same = f.diagnostics.solver_status === reference.status && f.audit?.passed === reference.passed;
  badge("verdict", same ? `${passed} / ${body.rows.length} match` : "Status mismatch", same && passed === body.rows.length);
  text("difference", `K = ${k} · Max |Δ| ${max.toExponential(2)}`);
}

function draw(f: Fit, quotes: readonly Quote[]) {
  const e = f.surface.expiry(0)!;
  const d = e.distribution();
  const s = e.sample(strikes);
  prices.set({ series: [
    { values: s.call, color: "var(--blue)" },
    { values: s.put, color: "var(--mint)" },
  ], quotes });
  smile.set({ series: [{ values: s.iv, color: "var(--blue)" }] });
  density.set({ series: [{ values: s.density, color: "var(--blue)" }] });
  const { solver_status, timing, quote_fit } = f.diagnostics;
  text("engine", `${solver_status} · ${fmt(timing.total_ms, 1)} ms`);
  badge("audit", f.audit?.passed ? "Audit passed" : "Audit failed", !!f.audit?.passed);
  text("diagnostics", `${quote_fit.n_evaluated_quotes} spreads · ${fmt(quote_fit.inside_spread_pct, 1)}% inside`);
  text("carry", `Forward ${fmt(e.forward())} · Zero rate ${pct(e.zeroRate())}`);
  text("atm", `ATM ${pct(e.atmIv())}`);
  text("median", `Median ${fmt(d.quantile(0.5))}`);
  applied = quotes;
  compare(f);
}

function editState() {
  for (const input of quoteFields) {
    input.removeAttribute("aria-invalid");
    input.classList.toggle("changed", Number(input.defaultValue) !== input.valueAsNumber);
  }
  pauseComparison("Unapplied edits");
  feedback.dataset.state = "dirty";
  feedback.textContent = "Unapplied edits. Charts show the last successful fit.";
}

function createFields() {
  const tbody = document.querySelector<HTMLTableSectionElement>("#quotes tbody")!;
  const quotes = reference.input.expiries[0].quotes;
  for (let i = 0; i < quotes.length; i += 2) {
    const row = tbody.insertRow();
    for (const quote of [quotes[i], quotes[i + 1]]) {
      if (quote.kind === "put") {
        const select = document.createElement("button");
        select.type = "button";
        select.textContent = String(quote.strike);
        select.setAttribute("aria-label", `Inspect strike ${quote.strike}`);
        select.onclick = () => pin(quote.strike);
        row.insertCell().append(select);
      }
      for (const side of ["bid", "ask"] as const) {
        const input = document.createElement("input");
        input.type = "number";
        input.step = "0.01";
        input.inputMode = "decimal";
        input.defaultValue = fmt(quote[side]!);
        input.setAttribute("aria-label", `${quote.strike} ${quote.kind} ${side}`);
        input.oninput = editState;
        quoteFields.push(input);
        row.insertCell().append(input);
      }
    }
  }
}

function refit() {
  for (const input of quoteFields) input.removeAttribute("aria-invalid");
  const original = reference.input.expiries[0];
  const value = (el: HTMLInputElement) => el.value === "" && !el.validity.badInput ? null : el.valueAsNumber;
  const quotes = original.quotes.map((quote, i) => ({
    ...quote, bid: value(quoteFields[2 * i]), ask: value(quoteFields[2 * i + 1]),
  }));
  let next: Fit | undefined;
  try {
    next = unfold({ ...reference.input, expiries: [{ ...original, quotes }] });
    draw(next, quotes);
  } catch (err) {
    next?.free();
    if (!(err instanceof UnfoldError)) throw err;
    const index = /quotes\[(\d+)\]/.exec(err.message)?.[1];
    if (index) {
      for (const i of [2 * Number(index), 2 * Number(index) + 1]) quoteFields[i].setAttribute("aria-invalid", "true");
    }
    feedback.dataset.state = "error";
    feedback.textContent = [err.kind, err.message, ...err.causes, "Last successful fit retained."].join(" · ");
    return;
  }
  fit?.free();
  fit = next;
  feedback.dataset.state = "ok";
  feedback.textContent = !el("verdict").hidden ? "Edit a bid or ask, then fit the five pairs." : "Custom quotes applied. Reset restores the original chain.";
  pin(pinned);
}

function reset() {
  quoteFields.forEach(input => {
    input.value = input.defaultValue;
    input.classList.remove("changed");
  });
  pinned = reference.strike;
  refit();
}

function commitStrike() {
  pin(Number.isFinite(strike.valueAsNumber) ? strike.valueAsNumber : pinned);
}
strike.onchange = commitStrike;
strike.onkeydown = event => {
  if (event.key === "Enter") strike.blur();
  if (event.key === "Escape") { strike.value = fmt(pinned); strike.blur(); }
};
button("minus").onclick = () => pin(pinned - 0.5);
button("plus").onclick = () => pin(pinned + 0.5);
button("reset").onclick = reset;
el("chain").onsubmit = event => { event.preventDefault(); refit(); };
el("jump").onclick = () => {
  parity.open = true;
  parity.scrollIntoView({ block: "start" });
  parity.querySelector("summary")!.focus({ preventScroll: true });
};

try {
  const [, data] = await Promise.all([init(), fetch("./reference.json").then(r => r.json())]);
  reference = data;
  createFields();
  reset();
  button("fit").disabled = button("reset").disabled = false;
  el("jump").hidden = false;
} catch (err) {
  el("fatal").hidden = false;
  text("fatal", `Could not start the Explorer. ${err}`);
  text("engine", "Unavailable");
}
