import type { BaseModelStacItem } from "@/features/try-fair/api/stac";

export const expit = (x: number): number => {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
};

/** Checks whether a base or fine-tuned local STAC item uses one of the named fAIr-models contracts. */
export const matchesModelContract = (
  model: BaseModelStacItem,
  markers: readonly string[],
): boolean => {
  const entrypoint = model.assets["source-code"]?.["mlm:entrypoint"];
  const candidates: string[] = [
    model.id,
    model.properties["mlm:name"],
    model.properties["fair:base_model_title"] ?? "",
    typeof entrypoint === "string" ? entrypoint : "",
  ];
  for (const input of model.properties["mlm:input"] ?? []) {
    if (input.pre_processing_function?.expression) {
      candidates.push(input.pre_processing_function.expression);
    }
  }
  for (const output of model.properties["mlm:output"] ?? []) {
    if (output.post_processing_function?.expression) {
      candidates.push(output.post_processing_function.expression);
    }
  }
  const lowered = candidates.map((s) => s.toLowerCase());
  return markers.some((marker) =>
    lowered.some((text) => text.includes(marker)),
  );
};
