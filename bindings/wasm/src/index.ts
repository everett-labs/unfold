import { initialize } from "./runtime.js";
export * from "./api.js";

/**
 * Await once before calling `unfold()`. Node.js reads the adjacent `unfold.wasm`
 * from disk, while browsers fetch it relative to the module URL.
 * Concurrent calls share a promise. You can retry a failed load.
 */
export function init(): Promise<void> {
  return initialize(async () => {
    const response = await fetch(new URL("./unfold.wasm", import.meta.url));
    if (!response.ok) throw new Error(`Could not load unfold.wasm (HTTP ${response.status})`);
    return response.headers.get("content-type") === "application/wasm"
      ? WebAssembly.compileStreaming(response)
      : WebAssembly.compile(await response.arrayBuffer());
  });
}
