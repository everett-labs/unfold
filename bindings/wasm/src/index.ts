import { initialize } from "./runtime.js";
export * from "./api.js";

/** Load the adjacent Wasm module once. Failed loads can be retried. */
export function init(): Promise<void> {
  return initialize(async () => {
    const response = await fetch(new URL("./unfold.wasm", import.meta.url));
    if (!response.ok) throw new Error(`Could not load unfold.wasm (HTTP ${response.status})`);
    return response.headers.get("content-type") === "application/wasm"
      ? WebAssembly.compileStreaming(response)
      : WebAssembly.compile(await response.arrayBuffer());
  });
}
