import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { dinov3ConvnextBuildingsAdapter } from "@/features/try-fair/browser-inference/adapters/dinov3-convnext-buildings";
import type { BrowserModelAdapter } from "@/features/try-fair/browser-inference/types";

export const BROWSER_MODEL_ADAPTERS: readonly BrowserModelAdapter[] = [
  dinov3ConvnextBuildingsAdapter,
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
