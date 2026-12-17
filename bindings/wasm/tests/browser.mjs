import assert from "node:assert/strict";
import { once } from "node:events";
import { chromium } from "playwright-core";
import { serve } from "../scripts/serve.mjs";
import { collect, compare, compareSnapshots, nativeReference, snapshotInputs } from "./parity.mjs";
import { checkWorker } from "./worker.mjs";

const native = nativeReference();
const server = serve();
await once(server, "listening");
const origin = `http://127.0.0.1:${server.address().port}`;
let browser;
try {
  browser = await chromium.launch(process.env.CHROME_PATH
    ? { executablePath: process.env.CHROME_PATH }
    : { channel: "chrome" });
  console.log("Chrome", browser.version());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  const requests = [];
  page.on("pageerror", err => errors.push(err.message));
  page.on("request", req => requests.push(req.url()));
  page.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });
  await page.goto(origin);
  const find = selector => page.locator(selector);
  const value = selector => find(selector).textContent();
  const click = selector => find(selector).click();
  await page.waitForFunction(() => !document.querySelector("#fit").disabled || !document.querySelector("#fatal").hidden);
  assert.equal(await value("#fatal"), "");
  assert.equal(await value("#verdict"), "12 / 12 match");
  assert.equal(await value("#audit"), "Audit passed");
  assert.equal(await value("#call"), native.values.call.toFixed(4));
  const restored = await page.evaluate(collect, { snapshots: snapshotInputs(native) });
  compareSnapshots(restored, native, "Rust → Chrome");
  const result = await page.evaluate(collect, native);
  compare(result, native);
  const node = await collect(native);
  assert.deepEqual(result, node, "Node and Chrome should produce identical Wasm results");

  const chart = find("#premiums");
  const indicator = () => page.locator(".cursor text").allTextContents();
  const before = await indicator();
  assert.deepEqual(before, ["102.50", "102.50", "102.50"]);
  await chart.hover({ position: { x: 160, y: 100 } });
  const hovered = await indicator();
  assert.notDeepEqual(hovered, before);
  assert.equal(new Set(hovered).size, 1);
  await chart.click({ position: { x: 160, y: 100 } });
  await page.mouse.move(0, 0);
  assert.deepEqual(await indicator(), hovered);
  await click('[aria-label="Inspect strike 100"]');
  assert.deepEqual(await indicator(), ["100.00", "100.00", "100.00"]);
  assert.equal(await value("#quote-note"), "Call 3.90 / 4.00 · Put 3.90 / 4.00");
  await click("#plus");
  assert.equal(await find("#strike").inputValue(), "100.50");
  assert.deepEqual(await indicator(), ["100.50", "100.50", "100.50"]);
  await click("#minus");
  assert.equal(await find("#strike").inputValue(), "100.00");
  assert.deepEqual(await indicator(), ["100.00", "100.00", "100.00"]);
  await find("#strike").fill("102.5");
  await find("#strike").press("Enter");
  assert.deepEqual(await indicator(), before);

  const bid = page.getByLabel("100 call bid");
  const ask = page.getByLabel("100 call ask");
  await bid.fill("4.30");
  assert.ok(await find("#verdict").isHidden());
  await click("#fit");
  assert.equal(await find("#feedback").getAttribute("data-state"), "error");
  assert.match(await value("#feedback"), /InvalidInput.*quotes\[4\]/);
  assert.equal(await value("#call"), native.values.call.toFixed(4));
  assert.equal(await bid.getAttribute("aria-invalid"), "true");
  assert.notEqual(await page.getByLabel("95 call bid").getAttribute("aria-invalid"), "true");
  await ask.fill("4.40");
  await ask.press("Enter");
  assert.equal(await find("#feedback").getAttribute("data-state"), "ok");
  assert.notEqual(await bid.getAttribute("aria-invalid"), "true");
  assert.equal(await value("#call"), native.checks.edited.call.toFixed(4));
  assert.equal(await value("#iv"), (native.checks.edited.iv * 100).toFixed(2) + "%");
  assert.equal(await value("#above"), (native.checks.edited.probAbove * 100).toFixed(2) + "%");
  assert.ok(await find("#verdict").isHidden());
  await click("#reset");
  assert.equal(await value("#call"), native.values.call.toFixed(4));
  assert.equal(await bid.inputValue(), "3.90");
  await click("#jump");
  assert.equal(await find("#comparison tbody tr").count(), 12);
  assert.ok(await find("#comparison").isVisible());
  await click("summary");
  for (const width of [1200, 1024, 925, 820, 680, 390, 360, 320]) {
    await page.setViewportSize({ width, height: 844 });
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const actual = await page.evaluate(() => document.documentElement.scrollWidth);
    assert.equal(actual, width, `overflow at ${width}px`);
  }
  assert.equal(requests.filter(x => x.endsWith("/unfold.wasm")).length, 1);
  const spot = native.fixtures.findIndex(x => x.file === "syn_american_discrete_div.json");
  await checkWorker(page, native.fixtures[spot].input, node.fixtures[spot]);
  assert.deepEqual(requests.filter(x => !x.startsWith(origin + "/") && !x.startsWith("blob:" + origin + "/")), []);
  assert.deepEqual(errors, []);
  console.log("Explorer and worker checks passed");
} finally {
  await browser?.close();
  server.close();
}
