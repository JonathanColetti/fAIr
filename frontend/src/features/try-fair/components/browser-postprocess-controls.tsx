import type { BrowserPostProcessConfig } from "@/features/try-fair/browser-inference/postprocess";
import { cn } from "@/utils";

type BrowserPostProcessControlsProps = {
  config: BrowserPostProcessConfig;
  onChange: (next: BrowserPostProcessConfig) => void;
  supportsPolygon: boolean;
  isLineModel: boolean;
  disabled?: boolean;
};

const SIMPLIFY_OPTIONS = [
  { label: "Off", value: 0 },
  { label: "0.5m", value: 0.5 },
  { label: "1m", value: 1 },
  { label: "2m", value: 2 },
] as const;

const MIN_AREA_OPTIONS = [
  { label: "0", value: 0 },
  { label: "10m²", value: 10 },
  { label: "25m²", value: 25 },
  { label: "50m²", value: 50 },
] as const;

export const BrowserPostProcessControls = ({
  config,
  onChange,
  supportsPolygon,
  isLineModel,
  disabled = false,
}: BrowserPostProcessControlsProps) => {
  return (
    <div
      aria-label="Post-processing"
      className="border-t border-gray-border pt-3 space-y-3"
    >
      <p className="text-dark text-xs font-medium">Post-processing</p>

      <div className="flex items-center justify-between gap-2">
        <span className="text-xs text-dark">Feature centroids</span>
        <button
          type="button"
          role="switch"
          aria-label="Feature centroids"
          aria-checked={config.centroid}
          disabled={disabled}
          onClick={() => onChange({ ...config, centroid: !config.centroid })}
          className={cn(
            "relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors disabled:cursor-not-allowed disabled:opacity-50",
            config.centroid ? "bg-primary" : "bg-[#D2D5DC]",
          )}
        >
          <span
            aria-hidden="true"
            className={cn(
              "inline-block size-3.5 transform rounded-full bg-white shadow transition-transform",
              config.centroid ? "translate-x-[18px]" : "translate-x-0.5",
            )}
          />
        </button>
      </div>

      {supportsPolygon && !isLineModel && (
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs text-dark">Square corners</span>
          <button
            type="button"
            role="switch"
            aria-label="Square corners"
            aria-checked={config.orthogonalize}
            disabled={disabled}
            onClick={() =>
              onChange({ ...config, orthogonalize: !config.orthogonalize })
            }
            className={cn(
              "relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors disabled:cursor-not-allowed disabled:opacity-50",
              config.orthogonalize ? "bg-primary" : "bg-[#D2D5DC]",
            )}
          >
            <span
              aria-hidden="true"
              className={cn(
                "inline-block size-3.5 transform rounded-full bg-white shadow transition-transform",
                config.orthogonalize ? "translate-x-[18px]" : "translate-x-0.5",
              )}
            />
          </button>
        </div>
      )}

      <div>
        <div className="flex items-center justify-between mb-1">
          <span className="text-[11px] text-grey">Simplify outlines</span>
        </div>
        <div
          role="group"
          aria-label="Simplify outlines"
          className="flex items-center gap-1"
        >
          {SIMPLIFY_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              disabled={disabled}
              aria-pressed={config.simplifyToleranceM === opt.value}
              onClick={() =>
                onChange({ ...config, simplifyToleranceM: opt.value })
              }
              className={cn(
                "flex-1 rounded-md py-1 text-[11px] border transition-colors disabled:opacity-50",
                config.simplifyToleranceM === opt.value
                  ? "bg-secondary border-[#D63F4080] text-dark font-medium"
                  : "bg-off-white border-transparent text-dark",
              )}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {supportsPolygon && !isLineModel && (
        <div>
          <div className="flex items-center justify-between mb-1">
            <span className="text-[11px] text-grey">Minimum area</span>
          </div>
          <div
            role="group"
            aria-label="Minimum area"
            className="flex items-center gap-1"
          >
            {MIN_AREA_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                disabled={disabled}
                aria-pressed={config.minAreaSqm === opt.value}
                onClick={() => onChange({ ...config, minAreaSqm: opt.value })}
                className={cn(
                  "flex-1 rounded-md py-1 text-[11px] border transition-colors disabled:opacity-50",
                  config.minAreaSqm === opt.value
                    ? "bg-secondary border-[#D63F4080] text-dark font-medium"
                    : "bg-off-white border-transparent text-dark",
                )}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
