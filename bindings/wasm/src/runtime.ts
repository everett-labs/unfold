import { Decoder, Encoder } from "@msgpack/msgpack";

/** Classifies failures so callers can handle them without parsing the message. */
export type ErrorKind = "InsufficientQuotes" | "InvalidInput" | "SolverFailure";

interface Failure {
  kind: ErrorKind;
  message: string;
  causes: string[];
  expiry_indices?: number[];
}

/** A validation, fitting or query error. The inherited `message` describes the failure. */
export class UnfoldError extends Error {
  /** Distinguishes malformed input, insufficient market data and solver failures. */
  readonly kind: ErrorKind;
  /** Nested messages in depth-first order, or an empty array if there are none. */
  readonly causes: readonly string[];
  /** Unique, ascending zero-based input expiry positions. Empty for whole-chain and query errors. */
  readonly expiryIndices: readonly number[];

  constructor({ kind, message, causes, expiry_indices = [] }: Failure) {
    super(message);
    this.name = "UnfoldError";
    this.kind = kind;
    this.causes = causes;
    this.expiryIndices = Object.freeze([...expiry_indices]);
  }
}

/** @internal */
export interface Query {
  check(): void;
  ask<T>(operation: object | string): T;
}

type Exports = WebAssembly.Exports & {
  memory: WebAssembly.Memory;
  _initialize?(): void;
  unfold_reserve(length: number): number;
  unfold_execute(id: number, index: number): number;
  unfold_reply(): number;
};

// WASI Preview 1 reactor. The solver only needs a monotonic clock and Rust's
// HashSet needs random seeds. The guest has no files, network or environment.
function instantiate(module: WebAssembly.Module): Exports {
  const view = () => new DataView(wasm.memory.buffer);
  const wasi = {
    clock_time_get(clock: number, _precision: bigint, out: number) {
      if (clock !== 0 && clock !== 1) return 28; // EINVAL
      const ns = clock === 1
        ? BigInt(Math.floor(performance.now() * 1e6))
        : BigInt(Date.now()) * 1_000_000n;
      view().setBigUint64(out, ns, true);
      return 0;
    },
    random_get(ptr: number, length: number) {
      const bytes = new Uint8Array(wasm.memory.buffer, ptr, length);
      for (let pos = 0; pos < length; pos += 65536) {
        crypto.getRandomValues(bytes.subarray(pos, pos + 65536));
      }
      return 0;
    },
    environ_sizes_get(count: number, size: number) {
      view().setUint32(count, 0, true);
      view().setUint32(size, 0, true);
      return 0;
    },
    environ_get: () => 0,
    fd_close: () => 8, // EBADF
    fd_write(fd: number, iov: number, count: number, out: number) {
      if (fd !== 1 && fd !== 2) return 8;
      const memory = view();
      let written = 0;
      let text = "";
      for (let i = 0; i < count; i++) {
        const addr = memory.getUint32(iov + 8 * i, true);
        const size = memory.getUint32(iov + 8 * i + 4, true);
        text += new TextDecoder().decode(new Uint8Array(memory.buffer, addr, size));
        written += size;
      }
      memory.setUint32(out, written, true);
      (fd === 2 ? console.error : console.log)(text);
      return 0;
    },
    proc_exit(code: number) {
      throw new Error(`Unfold Wasm exited with status ${code}`);
    },
  };
  const wasm = new WebAssembly.Instance(module, { wasi_snapshot_preview1: wasi }).exports as Exports;
  if (!(wasm.memory instanceof WebAssembly.Memory) || typeof wasm.unfold_reserve !== "function" ||
      typeof wasm.unfold_execute !== "function" || typeof wasm.unfold_reply !== "function") {
    throw new Error("Incompatible Unfold Wasm exports");
  }
  // A Rust 1.85 cdylib has no reactor initializer. Call it once when exported.
  wasm._initialize?.();
  return wasm;
}

let wasm: Exports | undefined;
let pending: Promise<void> | undefined;

/** @internal */
export function initialize(load: () => Promise<WebAssembly.Module>): Promise<void> {
  return pending ??= load().then(module => {
    wasm = instantiate(module);
  }).catch(error => {
    pending = undefined;
    throw error;
  });
}

const encoder = new Encoder({ ignoreUndefined: true, forceIntegerToFloat: true });
// Snapshot counts must reach Serde as integers, including inside tagged carry sources.
const snapshotEncoder = new Encoder({ ignoreUndefined: true });
// MessagePack's default decoder strips a leading BOM from long strings.
// Reply keys are fixed ASCII names and all byte values are UTF-8 strings.
const decoder = new Decoder({ rawStrings: true });
const utf8 = new TextDecoder("utf-8", { ignoreBOM: true });

function decodeStrings(value: unknown): unknown {
  if (value instanceof Uint8Array) return utf8.decode(value);
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      if (typeof value[i] === "object") value[i] = decodeStrings(value[i]);
    }
  } else if (value !== null && typeof value === "object") {
    const fields = value as Record<string, unknown>;
    for (const key of Object.keys(fields)) fields[key] = decodeStrings(fields[key]);
  }
  return value;
}

/** @internal */
export function invoke<T>(request: object | string, id = 0, index = 0): T {
  if (!wasm) throw new Error("Call await init() before unfold()");
  let bytes;
  try {
    const codec = typeof request === "object" && Object.hasOwn(request, "fromSnapshot") ? snapshotEncoder : encoder;
    bytes = codec.encodeSharedRef(request);
  } catch (error) {
    throw new UnfoldError({ kind: "InvalidInput", message: String(error), causes: [] });
  }
  // Both reserve and execute can grow memory, detaching earlier JS views.
  const input = wasm.unfold_reserve(bytes.length) >>> 0;
  new Uint8Array(wasm.memory.buffer, input, bytes.length).set(bytes);
  const length = wasm.unfold_execute(id, index);
  const reply = new Uint8Array(wasm.memory.buffer, wasm.unfold_reply() >>> 0, Math.abs(length));
  const data = decodeStrings(decoder.decode(reply));
  if (length < 0) throw new UnfoldError(data as Failure);
  return data as T;
}
