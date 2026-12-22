import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { chesapeakeRscV2Adapter } from "@/features/try-fair/browser-inference/adapters/chesapeake-rsc-v2";
import { dinov3ConvnextBuildingsAdapter } from "@/features/try-fair/browser-inference/adapters/dinov3-convnext-buildings";
import { genericSegmentationAdapter } from "@/features/try-fair/browser-inference/adapters/generic-segmentation";
import { unetEffb4BuildingsAdapter } from "@/features/try-fair/browser-inference/adapters/unet-effb4-buildings";
import { yoloSwagWasteGridAdapter } from "@/features/try-fair/browser-inference/adapters/yolo-swag-waste-grid";
import type { BrowserModelAdapter } from "@/features/try-fair/browser-inference/types";

/**
 * Specific model contracts are checked first; `genericSegmentationAdapter` acts as
 * the fallback for single-input STAC MLM RGB segmentation models and custom `.onnx` files.
 */
export const BROWSER_MODEL_ADAPTERS: readonly BrowserModelAdapter[] = [
  dinov3ConvnextBuildingsAdapter,
  unetEffb4BuildingsAdapter,
  chesapeakeRscV2Adapter,
  yoloSwagWasteGridAdapter,
  genericSegmentationAdapter,
];

const hasOnnxModelAsset = (
  model: BaseModelStacItem | null | undefined,
): boolean => {
  const href = model?.assets?.model?.href;
  return typeof href === "string" && href.trim().length > 0;
};

export const getBrowserModelAdapter = (
  model: BaseModelStacItem | null | undefined,
): BrowserModelAdapter | null => {
  if (!model || !hasOnnxModelAsset(model)) return null;
  return (
    BROWSER_MODEL_ADAPTERS.find((adapter) => adapter.matches(model)) ?? null
  );
};

export const supportsBrowserInference = (
  model: BaseModelStacItem | null | undefined,
): boolean => getBrowserModelAdapter(model) !== null;
