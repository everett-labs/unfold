import { readFile } from "node:fs/promises";
import { initialize } from "./runtime.js";
export * from "./api.js";

export function init(): Promise<void> {
  return initialize(async () =>
    WebAssembly.compile(await readFile(new URL("./unfold.wasm", import.meta.url)))
  );
}
