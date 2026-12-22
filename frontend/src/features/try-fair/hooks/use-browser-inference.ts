import { parseAsBoolean, useQueryState } from "nuqs";
import type { BaseModelStacItem } from "@/features/try-fair/api/stac";
import { supportsBrowserInference } from "@/features/try-fair/browser-inference";

/** Reads and updates the `?browser=true` flag when the selected model can run in the browser. */
export const useBrowserInference = (model: BaseModelStacItem | null) => {
  const [browserParam, setBrowserParam] = useQueryState(
    "browser",
    parseAsBoolean.withDefault(false),
  );

  const canRunInBrowser = supportsBrowserInference(model);
  const isRunningInBrowser = canRunInBrowser && browserParam;

  const setRunInBrowser = (enabled: boolean) => {
    void setBrowserParam(enabled ? true : null);
  };

  return {
    canRunInBrowser,
    runInBrowser: browserParam,
    isRunningInBrowser,
    setRunInBrowser,
  };
};
