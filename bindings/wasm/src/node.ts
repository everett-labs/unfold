import { readFile } from "node:fs/promises";
import { initialize } from "./runtime.js";
export * from "./api.js";

/**
 * Read `unfold.wasm` beside this module with `node:fs/promises` and initialize it.
 * Await once before calling `unfold()`. Concurrent calls share a promise and
 * you can retry a failed load.
 */
export function init(): Promise<void> {
  return initialize(async () =>
    WebAssembly.compile(await readFile(new URL("./unfold.wasm", import.meta.url)))
  );
}
