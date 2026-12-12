import assert from "node:assert/strict";

// The worker starts with a fresh module instance. Fail the first load and serve
// the retry as a generic binary to exercise both host initialization paths.
export async function checkWorker(page, input, expected) {
  let attempts = 0;
  await page.context().route("**/unfold.wasm", async route => {
    if (++attempts === 1) return route.fulfill({ status: 503 });
    const response = await route.fetch();
    await route.fulfill({ response, contentType: "application/octet-stream" });
  });
  const result = await page.evaluate(async input => {
    const entry = new URL("./index.js", location.href);
    const source = `
      import { init, unfold } from ${JSON.stringify(entry.href)};
      self.onmessage = async ({ data }) => {
        try {
          const failed = await init().then(() => false, err => err.message.includes("503"));
          await Promise.all([init(), init()]);
          const fit = unfold(data);
          const e = fit.surface.expiry(0);
          const price = e.pricer({ min_tree_steps: 300 }).normalized().price("put", 1);
          const carry = fit.surface.carry();
          fit.free();
          postMessage({ failed, price, carry });
        } catch (error) {
          postMessage({ error: String(error) });
        }
      };
    `;
    const url = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
    const worker = new Worker(url, { type: "module" });
    try {
      return await new Promise((resolve, reject) => {
        worker.onmessage = event => resolve(event.data);
        worker.onerror = event => reject(Error(event.message));
        worker.postMessage(input);
      });
    } finally {
      worker.terminate();
      URL.revokeObjectURL(url);
    }
  }, input);
  assert.equal(result.error, undefined);
  assert.equal(attempts, 2);
  assert.equal(result.failed, true);
  assert.deepEqual(result.carry, expected.carry);
  assert.equal(result.price, expected.expiries[0].pricing.normalized.prices[1]);
}
