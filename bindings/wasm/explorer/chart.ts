import type { Quote } from "@everett-labs/unfold-core";

export const MIN = 75, MAX = 125;
export const strikes = Float64Array.from({ length: 401 }, (_, i) => MIN + (MAX - MIN) * i / 400);

type Series = { values: ArrayLike<number | null>; color: string };
type Data = { series: Series[]; quotes?: readonly Quote[] };
type Cursor = { k: number; values: (number | null)[] };

const fmt = (x: number) => x.toFixed(2);
const isNumber = (x: number | null | undefined): x is number => x != null && Number.isFinite(x);
function niceStep(size: number) {
  const factor = 10 ** Math.floor(Math.log10(size));
  return factor * [1, 2, 2.5, 5, 10].find(x => x * factor >= size)!;
}

/** A persistent SVG base and a small overlay for the linked strike cursor. */
export class Chart {
  private svg: SVGSVGElement;
  private data?: Data;
  private cursor?: Cursor;
  private overlay?: (cursor: Cursor) => void;
  private left = 0;
  private width = 0;

  constructor(
    private id: "premiums" | "smile" | "density",
    inspect: (k?: number) => void,
    pin: (k: number) => void,
  ) {
    const svg = this.svg = document.querySelector<SVGSVGElement>(`#${id}`)!;
    new ResizeObserver(() => this.draw()).observe(svg);
    const strikeAt = (event: PointerEvent) => {
      const px = event.clientX - svg.getBoundingClientRect().left;
      const fraction = Math.max(0, Math.min(1, (px - this.left) / this.width));
      const k = MIN + (MAX - MIN) * fraction;
      const near = this.data?.quotes?.find(q => Math.abs(q.strike - k) * this.width / (MAX - MIN) < 5);
      return near?.strike ?? Math.round(k * 20) / 20;
    };
    svg.addEventListener("pointermove", event => {
      if (this.width && event.pointerType !== "touch") inspect(strikeAt(event));
    });
    svg.addEventListener("pointerleave", () => inspect());
    svg.addEventListener("pointerdown", event => {
      if (this.width && event.button === 0) pin(strikeAt(event));
    });
  }

  set(data: Data) {
    this.data = data;
    this.draw();
  }

  mark(k: number, ...values: (number | null)[]) {
    this.cursor = { k, values };
    this.overlay?.(this.cursor);
  }

  private draw() {
    if (!this.data) return;
    const { series, quotes = [] } = this.data;
    const { width, height } = this.svg.getBoundingClientRect();
    if (!width || !height) return;
    const iv = this.id === "smile", density = this.id === "density";
    const left = this.left = iv ? 58 : density ? 48 : 34;
    const right = width - 15, bottom = height - 27, top = 10;
    this.width = right - left;
    const range = [
      ...series.flatMap(s => Array.from(s.values)),
      ...quotes.flatMap(q => [q.ask, q.bid]),
    ].filter(isNumber);
    const min = iv && range.length ? Math.min(...range) : 0;
    const max = Math.max(min + 1e-6, ...range);
    const pad = (max - min) * 0.06;
    const step = niceStep((max - min + 2 * pad) / 5);
    const lo = Math.max(0, Math.floor((min - pad) / step) * step);
    const hi = Math.ceil((max + pad) / step) * step;
    const x = (k: number) => left + (k - MIN) / (MAX - MIN) * (right - left);
    const y = (v: number) => bottom - (v - lo) / (hi - lo) * (bottom - top);
    const label = (v: number) => iv ? `${(v * 100).toFixed(1)}%` : density ? v.toFixed(3) : +v.toFixed(2);
    const base: string[] = [];

    for (let i = 0; i <= Math.round((hi - lo) / step); i++) {
      const v = lo + i * step;
      base.push(`<path d="M${left} ${y(v)}H${right}" stroke="var(--grid)"/>
        <text x="${left - 9}" y="${y(v) + 4}" text-anchor="end">${label(v)}</text>`);
    }
    const compact = right - left < 480;
    for (let k = compact ? 80 : MIN; k <= MAX; k += compact ? 10 : 5) {
      base.push(`<path d="M${x(k)} ${top}V${bottom}" stroke="var(--grid)"/>
        <text x="${x(k)}" y="${bottom + 18}" text-anchor="middle">${k}</text>`);
    }
    for (const { values, color } of series) {
      let path = "", start = true;
      for (const [i, k] of strikes.entries()) {
        const v = values[i];
        if (!isNumber(v)) { start = true; continue; }
        path += `${start ? "M" : "L"}${fmt(x(k))},${fmt(y(v))}`;
        start = false;
      }
      if (density) {
        const area = `${path}L${right} ${bottom}H${left}Z`;
        base.push(`<defs>
          <linearGradient id="fill" x1="0" x2="0" y1="0" y2="1">
            <stop stop-color="var(--primary)" stop-opacity=".28"/>
            <stop offset="1" stop-color="var(--primary)" stop-opacity=".035"/>
          </linearGradient>
          <clipPath id="tail-clip"><rect width="${width}" height="${height}" x="${right}"/></clipPath>
        </defs>
        <path d="${area}" fill="url(#fill)"/>
        <path d="${area}" clip-path="url(#tail-clip)" fill="var(--mint)" opacity=".22"/>`);
      }
      base.push(`<path d="${path}" stroke="${color}" stroke-linejoin="round" stroke-width="2.35" fill="none"/>`);
    }

    // The whisker endpoints are the actual bid and ask in premium units.
    for (const q of quotes) {
      const px = x(q.strike);
      const color = q.kind === "call" ? "#aed2ff" : "#91f3ce";
      // A typical 0.10 spread is narrower than one pixel at this zoom.
      // Outline its midpoint and keep both cap positions at their true values.
      if (isNumber(q.bid) && isNumber(q.ask) && y(q.bid) - y(q.ask) < 6) {
        const mid = y((q.bid + q.ask) / 2);
        base.push(`<circle cx="${px}" cy="${mid}" r="4" stroke="${color}" stroke-width="1.5" fill="var(--card)"/>`);
      }
      const caps = [q.bid, q.ask].filter(isNumber).map(v => `M${px - 4} ${y(v)}h8`).join("");
      const stem = isNumber(q.bid) && isNumber(q.ask) ? `M${px} ${y(q.bid)}V${y(q.ask)}` : "";
      base.push(`<path d="${caps}${stem}" stroke="${color}" stroke-width="1.4"/>`);
    }

    this.svg.innerHTML = base.join("") + '<g class="cursor"></g>';
    const overlay = this.svg.querySelector(".cursor")!;
    const clip = this.svg.querySelector("#tail-clip rect");
    const ticks = this.svg.querySelectorAll<SVGTextElement>(":scope > text[text-anchor=middle]");
    this.overlay = ({ k, values }) => {
      const px = x(k);
      clip?.setAttribute("x", String(px));
      const center = Math.max(left + 16, Math.min(width - 29, px));
      const dots = values.map((v, i) => isNumber(v)
        ? `<circle cx="${px}" cy="${y(v)}" r="4.7" fill="${series[i].color}" stroke="#e2f0ff" stroke-width="1.7"/>`
        : "").join("");
      overlay.innerHTML = `<path stroke="#a9bbd1" stroke-dasharray="4 4" d="M${px} ${top}V${bottom}"/>
        ${dots}<rect x="${center - 27}" y="${bottom + 3}" width="54" height="21" rx="4" fill="#294670"/>
        <text x="${center}" y="${bottom + 18}" text-anchor="middle" style="fill:#ecf4ff;font-weight:600">${fmt(k)}</text>`;
      // Hide any axis label covered by the strike tag.
      ticks.forEach(el => {
        el.style.visibility = Math.abs(Number(el.getAttribute("x")) - center) < 40 ? "hidden" : "";
      });
    };
    if (this.cursor) this.overlay(this.cursor);
  }
}
