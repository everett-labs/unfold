import { UnfoldError } from "./runtime.js";

export function invalid(message: string): never {
  throw new UnfoldError({ kind: "InvalidInput", message, causes: [], expiry_indices: [] });
}

// MessagePack can encode Rust structs as positional arrays. Only accept
// named objects here, so a misplaced quote field cannot become a valid fit.
export function record(value: unknown, path: string) {
  if (Object.prototype.toString.call(value) !== "[object Object]") {
    invalid(`${path} must be an object`);
  }
}

export function batch<T>(
  path: string,
  rows: readonly unknown[],
  issue: (row: unknown) => string | undefined,
  run: (rows: readonly unknown[]) => T,
): T {
  for (const [i, row] of rows.entries()) {
    const reason = issue(row);
    if (!reason) continue;
    // Only on malformed input, let Rust report any earlier numerical error.
    if (i > 0) run(rows.slice(0, i));
    invalid(`${path}[${i}] ${reason}`);
  }
  return run(rows);
}
