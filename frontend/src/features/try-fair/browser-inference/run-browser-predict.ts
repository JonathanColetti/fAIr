import { CanceledError } from "axios";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import type {
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from "@/features/try-fair/browser-inference/browser-predict.worker";
import { executeBrowserAdapterOnMosaic } from "@/features/try-fair/browser-inference/engine";
import {
  type ImageBlobDecoder,
  loadTileMosaic,
} from "@/features/try-fair/browser-inference/tile-loader";
import type {
  BrowserStageKey,
  BrowserStageUpdate,
  ModelSessionRunner,
  TileMosaic,
} from "@/features/try-fair/browser-inference/types";
import type { BBOX } from "@/types";

let sharedWorker: Worker | null = null;
let nextRunId = 1;

const getOrCreateWorker = (): Worker | null => {
  if (typeof Worker === "undefined") return null;
  if (sharedWorker) return sharedWorker;
  try {
    sharedWorker = new Worker(
      new URL("./browser-predict.worker.ts", import.meta.url),
      { type: "module" },
    );
    return sharedWorker;
  } catch {
    return null;
  }
};

const resetSharedWorker = () => {
  if (!sharedWorker) return;
  try {
    sharedWorker.terminate();
  } catch {
    // Ignore termination errors.
  }
  sharedWorker = null;
};

export type RunBrowserPredictOptions = {
  model: BaseModelStacItem;
  modelUri: string;
  imagery: Record<string, string>;
  bbox: BBOX;
  zoom: number;
  params: Record<string, number | string | boolean>;
  signal: AbortSignal;
  useWorker?: boolean;
  decodeImage?: ImageBlobDecoder;
  runnerOverride?: ModelSessionRunner;
  onStage?: (stage: BrowserStageUpdate) => void;
};

const runInWorker = (
  worker: Worker,
  payload: {
    model: BaseModelStacItem;
    modelUri: string;
    mosaic: TileMosaic;
    secondaryMosaics?: Record<string, TileMosaic>;
    params: Record<string, number | string | boolean>;
  },
  signal: AbortSignal,
  onProgress: (stage: BrowserStageKey, label: string, done: boolean) => void,
): Promise<GeoJSON.FeatureCollection> =>
  new Promise((resolve, reject) => {
    const runId = nextRunId++;

    const cleanup = () => {
      worker.removeEventListener("message", handleMessage);
      worker.removeEventListener("error", handleError);
      signal.removeEventListener("abort", handleAbort);
    };

    const handleAbort = () => {
      cleanup();
      // Terminate immediately so a long WASM forward pass stops consuming CPU right away.
      resetSharedWorker();
      reject(new CanceledError());
    };

    const handleError = (event: ErrorEvent) => {
      cleanup();
      resetSharedWorker();
      reject(
        new Error(
          event.message || "Browser inference worker encountered an error.",
        ),
      );
    };

    const handleMessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      const msg = event.data;
      if (!msg || msg.runId !== runId) return;
      if (msg.type === "progress") {
        onProgress(msg.stage, msg.label, msg.done);
        return;
      }
      if (msg.type === "result") {
        cleanup();
        resolve(msg.predictions);
        return;
      }
      if (msg.type === "error") {
        cleanup();
        if (msg.aborted || signal.aborted) {
          reject(new CanceledError());
        } else {
          reject(new Error(msg.message));
        }
      }
    };

    if (signal.aborted) {
      reject(new CanceledError());
      return;
    }

    worker.addEventListener("message", handleMessage);
    worker.addEventListener("error", handleError);
    signal.addEventListener("abort", handleAbort, { once: true });

    const transferables: Transferable[] = [
      payload.mosaic.rgb.buffer,
      payload.mosaic.covered.buffer,
    ];
    for (const sec of Object.values(payload.secondaryMosaics ?? {})) {
      transferables.push(sec.rgb.buffer, sec.covered.buffer);
    }

    const inbound: WorkerInboundMessage = {
      type: "run",
      runId,
      ...payload,
    };
    worker.postMessage(inbound, transferables);
  });

/** Fetches tiles for the grid, loads the cached ONNX model, and runs inference in a worker. */
export const runBrowserPredict = async ({
  model,
  modelUri,
  imagery,
  bbox,
  zoom,
  params,
  signal,
  useWorker = true,
  decodeImage,
  runnerOverride,
  onStage,
}: RunBrowserPredictOptions): Promise<GeoJSON.FeatureCollection> => {
  const entries = Object.entries(imagery);
  if (entries.length === 0) {
    throw new Error("No imagery source provided for browser prediction.");
  }

  onStage?.({
    key: "tiles",
    label: "Loading imagery tiles",
    done: false,
  });

  const [, primaryUrl] = entries[0];
  let mosaic: TileMosaic;
  try {
    mosaic = await loadTileMosaic({
      tileUrl: primaryUrl,
      bbox,
      zoom,
      signal,
      decodeImage,
      onProgress: (loaded, total) => {
        onStage?.({
          key: "tiles",
          label: `Loading imagery tiles (${loaded}/${total})`,
          done: false,
        });
      },
    });
  } catch (error) {
    if (signal.aborted || (error as Error)?.name === "AbortError") {
      throw new CanceledError();
    }
    throw error;
  }

  const secondaryMosaics: Record<string, TileMosaic> = {};
  for (const [inputName, secondaryUrl] of entries.slice(1)) {
    secondaryMosaics[inputName] = await loadTileMosaic({
      tileUrl: secondaryUrl,
      bbox,
      zoom,
      signal,
      decodeImage,
    });
  }

  onStage?.({
    key: "tiles",
    label: "Loaded imagery tiles",
    done: true,
  });

  const reportAdapterStage = (
    stage: BrowserStageKey,
    label: string,
    done = false,
  ) => {
    onStage?.({ key: stage, label, done });
  };

  const worker = useWorker && !runnerOverride ? getOrCreateWorker() : null;

  if (worker) {
    return runInWorker(
      worker,
      {
        model,
        modelUri,
        mosaic,
        secondaryMosaics:
          Object.keys(secondaryMosaics).length > 0
            ? secondaryMosaics
            : undefined,
        params,
      },
      signal,
      reportAdapterStage,
    );
  }

  try {
    return await executeBrowserAdapterOnMosaic({
      model,
      modelUri,
      mosaic,
      secondaryMosaics:
        Object.keys(secondaryMosaics).length > 0 ? secondaryMosaics : undefined,
      params,
      signal,
      runnerOverride,
      onProgress: reportAdapterStage,
    });
  } catch (error) {
    if (signal.aborted || (error as Error)?.name === "AbortError") {
      throw new CanceledError();
    }
    throw error;
  }
};
