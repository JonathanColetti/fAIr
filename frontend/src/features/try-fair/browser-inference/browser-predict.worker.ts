import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { executeBrowserAdapterOnMosaic } from "@/features/try-fair/browser-inference/engine";
import type {
  BrowserStageKey,
  TileMosaic,
} from "@/features/try-fair/browser-inference/types";

export type WorkerRunMessage = {
  type: "run";
  runId: number;
  model: BaseModelStacItem;
  modelUri: string;
  mosaic: TileMosaic;
  secondaryMosaics?: Record<string, TileMosaic>;
  params: Record<string, number | string | boolean>;
};

export type WorkerAbortMessage = {
  type: "abort";
  runId: number;
};

export type WorkerInboundMessage = WorkerRunMessage | WorkerAbortMessage;

export type WorkerOutboundMessage =
  | {
      type: "progress";
      runId: number;
      stage: BrowserStageKey;
      label: string;
      done: boolean;
    }
  | {
      type: "result";
      runId: number;
      predictions: GeoJSON.FeatureCollection;
    }
  | {
      type: "error";
      runId: number;
      message: string;
      aborted: boolean;
    };

const activeControllers = new Map<number, AbortController>();

self.addEventListener(
  "message",
  async (event: MessageEvent<WorkerInboundMessage>) => {
    const msg = event.data;
    if (!msg) return;

    if (msg.type === "abort") {
      activeControllers.get(msg.runId)?.abort();
      activeControllers.delete(msg.runId);
      return;
    }

    if (msg.type === "run") {
      const controller = new AbortController();
      activeControllers.set(msg.runId, controller);

      try {
        const predictions = await executeBrowserAdapterOnMosaic({
          model: msg.model,
          modelUri: msg.modelUri,
          mosaic: msg.mosaic,
          secondaryMosaics: msg.secondaryMosaics,
          params: msg.params,
          signal: controller.signal,
          onProgress: (stage, label, done = false) => {
            const update: WorkerOutboundMessage = {
              type: "progress",
              runId: msg.runId,
              stage,
              label,
              done,
            };
            self.postMessage(update);
          },
        });
        if (controller.signal.aborted) {
          const abortedMsg: WorkerOutboundMessage = {
            type: "error",
            runId: msg.runId,
            message: "Prediction canceled",
            aborted: true,
          };
          self.postMessage(abortedMsg);
          return;
        }
        const out: WorkerOutboundMessage = {
          type: "result",
          runId: msg.runId,
          predictions,
        };
        self.postMessage(out);
      } catch (err) {
        const isAbort =
          controller.signal.aborted || (err as Error)?.name === "AbortError";
        const out: WorkerOutboundMessage = {
          type: "error",
          runId: msg.runId,
          message: (err as Error)?.message || String(err),
          aborted: isAbort,
        };
        self.postMessage(out);
      } finally {
        activeControllers.delete(msg.runId);
      }
    }
  },
);
