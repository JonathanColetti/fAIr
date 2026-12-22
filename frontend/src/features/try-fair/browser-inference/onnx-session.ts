import type { InferenceSession, Tensor } from "onnxruntime-web";
import { fetchModelBytes } from "@/features/try-fair/browser-inference/model-cache";
import type {
  ModelSessionRunner,
  TensorOutput,
} from "@/features/try-fair/browser-inference/types";

export type BrowserExecutionProvider = "webgpu" | "wasm";

type CachedSession = {
  modelUri: string;
  session: InferenceSession;
  provider: BrowserExecutionProvider;
};

let activeSession: CachedSession | null = null;
let ortConfigured = false;

const float16ToFloat32 = (input: Uint16Array): Float32Array => {
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const h = input[i];
    const sign = (h & 0x8000) << 16;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    let bits: number;
    if (exp === 0) {
      if (frac === 0) {
        bits = sign;
      } else {
        let e = -14;
        let m = frac;
        while ((m & 0x0400) === 0) {
          m <<= 1;
          e--;
        }
        m &= 0x03ff;
        bits = sign | ((e + 127) << 23) | (m << 13);
      }
    } else if (exp === 0x1f) {
      bits = sign | 0x7f800000 | (frac << 13);
    } else {
      bits = sign | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    const view = new DataView(new ArrayBuffer(4));
    view.setUint32(0, bits);
    out[i] = view.getFloat32(0);
  }
  return out;
};

const toFloat32Data = (tensor: Tensor): Float32Array => {
  const raw = tensor.data;
  if (raw instanceof Float32Array) return raw;
  if (tensor.type === "float16" && raw instanceof Uint16Array) {
    return float16ToFloat32(raw);
  }
  if (ArrayBuffer.isView(raw)) {
    const out = new Float32Array(
      raw.byteLength / (raw as Uint8Array).BYTES_PER_ELEMENT,
    );
    const numeric = raw as unknown as ArrayLike<number>;
    for (let i = 0; i < numeric.length; i++) out[i] = Number(numeric[i]);
    return out;
  }
  return Float32Array.from(raw as unknown as ArrayLike<number>);
};

const loadOrtModule = async () => {
  const ort = await import("onnxruntime-web");
  if (!ortConfigured) {
    ortConfigured = true;
    try {
      const wasmAsset =
        await import("onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url");
      const baseHref =
        typeof self !== "undefined" && self.location?.href
          ? self.location.href
          : undefined;
      const wasmHref = baseHref
        ? new URL(wasmAsset.default, baseHref).href
        : wasmAsset.default;
      ort.env.wasm.wasmPaths = { wasm: wasmHref };
    } catch {
      // Fallback to default ONNX Runtime asset resolution in Node/test environments.
    }
    const isolated =
      typeof self !== "undefined" && Boolean(self.crossOriginIsolated);
    const cores =
      typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 1;
    ort.env.wasm.numThreads = isolated ? Math.min(cores, 4) : 1;
  }
  return ort;
};

const hasWebGpuSupport = async (): Promise<boolean> => {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) return false;
  try {
    const gpu = (
      navigator as Navigator & {
        gpu?: { requestAdapter?: () => Promise<unknown> };
      }
    ).gpu;
    const adapter = await gpu?.requestAdapter?.();
    return Boolean(adapter);
  } catch {
    return false;
  }
};

export const releaseActiveBrowserSession = async (): Promise<void> => {
  if (!activeSession) return;
  const session = activeSession.session;
  activeSession = null;
  try {
    await session.release();
  } catch {
    // Ignore release errors when replacing sessions.
  }
};

export type LoadBrowserSessionOptions = {
  modelUri: string;
  signal?: AbortSignal;
  preferredProvider?: BrowserExecutionProvider;
  onDownloadProgress?: (receivedBytes: number, totalBytes: number) => void;
  onStatus?: (label: string) => void;
};

const createSessionWithFallback = async (
  bytes: Uint8Array,
  preferredProvider?: BrowserExecutionProvider,
): Promise<{
  session: InferenceSession;
  provider: BrowserExecutionProvider;
}> => {
  const ort = await loadOrtModule();
  const tryWebGpu =
    preferredProvider === "webgpu" ||
    (preferredProvider === undefined && (await hasWebGpuSupport()));

  if (tryWebGpu) {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ["webgpu", "wasm"],
        graphOptimizationLevel: "all",
      });
      return { session, provider: "webgpu" };
    } catch {
      // Fall back cleanly to WASM when WebGPU rejects an operator or initialization fails.
    }
  }

  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return { session, provider: "wasm" };
};

const fixedBatchSizeOf = (session: InferenceSession): number | null => {
  const meta = (
    session as unknown as {
      inputMetadata?: Array<{ shape?: ReadonlyArray<number | string> }>;
    }
  ).inputMetadata?.[0];
  const dim0 = meta?.shape?.[0];
  return typeof dim0 === "number" && Number.isInteger(dim0) && dim0 > 0
    ? dim0
    : null;
};

/** Wraps `session` and splits batches automatically when the ONNX graph has a fixed batch size. */
export const createSessionRunner = (
  ort: typeof import("onnxruntime-web"),
  session: InferenceSession,
  fallbackToWasm?: () => Promise<InferenceSession>,
): ModelSessionRunner => {
  let currentSession = session;
  let fellBack = false;

  const runOnce = async (
    batchData: Float32Array,
    batchShape: readonly [number, number, number, number],
  ) => {
    const inputName = currentSession.inputNames[0];
    const tensor = new ort.Tensor("float32", batchData, batchShape);
    const result = await currentSession.run({ [inputName]: tensor });
    const outputs: TensorOutput[] = [];
    const byName: Record<string, TensorOutput> = {};
    for (const name of currentSession.outputNames) {
      const outTensor = result[name];
      const converted: TensorOutput = {
        data: toFloat32Data(outTensor),
        dims: outTensor.dims,
      };
      outputs.push(converted);
      byName[name] = converted;
    }
    return { primary: outputs[0], outputs, byName };
  };

  return async (input, shape) => {
    const [batch, channels, height, width] = shape;
    const perItem = channels * height * width;
    const fixed = fixedBatchSizeOf(currentSession);

    const execute = async () => {
      if (batch === 1 || (fixed === null && batch > 1)) {
        try {
          return await runOnce(input, shape);
        } catch (err) {
          // Some exported ONNX graphs have static batch=1 without exposing numeric inputMetadata.
          if (batch === 1) throw err;
        }
      }

      const step = fixed ?? 1;
      const chunkOutputs: Array<Record<string, TensorOutput>> = [];
      for (let start = 0; start < batch; start += step) {
        if (start + step > batch && fixed !== null && fixed > 1) {
          // Pad the final fixed-size batch and slice back after execution.
          const padded = new Float32Array(step * perItem);
          const validCount = batch - start;
          padded.set(input.subarray(start * perItem, batch * perItem), 0);
          const res = await runOnce(padded, [step, channels, height, width]);
          const trimmed: Record<string, TensorOutput> = {};
          for (const name of currentSession.outputNames) {
            const out = res.byName[name];
            const itemsPerSample = out.data.length / step;
            trimmed[name] = {
              data: out.data.slice(0, validCount * itemsPerSample),
              dims: [validCount, ...out.dims.slice(1)],
            };
          }
          chunkOutputs.push(trimmed);
        } else {
          const count = Math.min(step, batch - start);
          const slice = input.subarray(
            start * perItem,
            (start + count) * perItem,
          );
          const res = await runOnce(slice, [count, channels, height, width]);
          chunkOutputs.push(res.byName);
        }
      }

      const byName: Record<string, TensorOutput> = {};
      const outputs: TensorOutput[] = [];
      for (const name of currentSession.outputNames) {
        const parts = chunkOutputs.map((chunk) => chunk[name]);
        const totalLength = parts.reduce(
          (sum, part) => sum + part.data.length,
          0,
        );
        const merged = new Float32Array(totalLength);
        let offset = 0;
        for (const part of parts) {
          merged.set(part.data, offset);
          offset += part.data.length;
        }
        const combined: TensorOutput = {
          data: merged,
          dims: [batch, ...parts[0].dims.slice(1)],
        };
        byName[name] = combined;
        outputs.push(combined);
      }
      return { primary: outputs[0], outputs, byName };
    };

    try {
      return await execute();
    } catch (error) {
      if (!fellBack && fallbackToWasm) {
        fellBack = true;
        currentSession = await fallbackToWasm();
        return execute();
      }
      throw error;
    }
  };
};

export const getOrLoadBrowserSession = async ({
  modelUri,
  signal,
  preferredProvider,
  onDownloadProgress,
  onStatus,
}: LoadBrowserSessionOptions): Promise<{
  runner: ModelSessionRunner;
  provider: BrowserExecutionProvider;
  fromCache: boolean;
}> => {
  const ort = await loadOrtModule();

  if (activeSession && activeSession.modelUri === modelUri) {
    return {
      runner: createSessionRunner(ort, activeSession.session),
      provider: activeSession.provider,
      fromCache: true,
    };
  }

  await releaseActiveBrowserSession();

  const { bytes, fromCache } = await fetchModelBytes({
    modelUri,
    signal,
    onProgress: onDownloadProgress,
  });
  if (signal?.aborted) {
    throw new DOMException("Aborted", "AbortError");
  }

  onStatus?.("Loading the model");
  const { session, provider } = await createSessionWithFallback(
    bytes,
    preferredProvider,
  );
  activeSession = { modelUri, session, provider };

  const fallbackToWasm =
    provider === "webgpu"
      ? async () => {
          await releaseActiveBrowserSession();
          const wasmSession = await ort.InferenceSession.create(bytes, {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all",
          });
          activeSession = {
            modelUri,
            session: wasmSession,
            provider: "wasm",
          };
          return wasmSession;
        }
      : undefined;

  return {
    runner: createSessionRunner(ort, session, fallbackToWasm),
    provider,
    fromCache,
  };
};
