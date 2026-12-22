import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import type { BBOX } from "@/types";

/** 2D affine transform [a, b, c, d, e, f] mapping pixel (col, row) to (a*col + b*row + c, d*col + e*row + f). */
export type AffineTransform = readonly [
  a: number,
  b: number,
  c: number,
  d: number,
  e: number,
  f: number,
];

export type TileMosaic = {
  /** HWC uint8 RGB pixels (width * height * 3). */
  rgb: Uint8Array;
  /** 1 where imagery covers the pixel, 0 for missing or transparent tiles. */
  covered: Uint8Array;
  width: number;
  height: number;
  zoom: number;
  minTileX: number;
  minTileY: number;
  transform: AffineTransform;
  bbox: BBOX;
};

export type TensorOutput = {
  data: Float32Array;
  dims: readonly number[];
};

export type ModelSessionRunner = (
  input: Float32Array,
  shape: readonly [
    batch: number,
    channels: number,
    height: number,
    width: number,
  ],
) => Promise<{
  primary: TensorOutput;
  outputs: TensorOutput[];
  byName: Record<string, TensorOutput>;
}>;

export type BrowserStageKey = "tiles" | "model" | "run" | "postprocess";

export type BrowserStageUpdate = {
  key: BrowserStageKey;
  label: string;
  done: boolean;
  pending?: boolean;
};

export type BrowserModelAdapterPredictArgs = {
  mosaic: TileMosaic;
  secondaryMosaics?: Record<string, TileMosaic>;
  runner: ModelSessionRunner;
  model: BaseModelStacItem;
  params: Record<string, number | string | boolean>;
  signal: AbortSignal;
  onProgress?: (stage: BrowserStageKey, label: string) => void;
};

export type BrowserModelAdapter = {
  id: string;
  title: string;
  matches: (model: BaseModelStacItem) => boolean;
  predict: (
    args: BrowserModelAdapterPredictArgs,
  ) => Promise<GeoJSON.FeatureCollection>;
};
