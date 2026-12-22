import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import {
  FEEDBACK_RECORDS_QUERY_KEY,
  getFeedbackRecordsQueryOptions,
} from "@/features/feedback/api/factory";
import type { FeedbackConfig } from "@/features/feedback/api/feedback";
import {
  useCreateFeatureFeedback,
  useDeleteFeatureFeedback,
  useUpdateFeatureFeedback,
} from "@/features/feedback/hooks/use-feedback-api";
import {
  FeatureVerdict,
  FeedbackAction,
  type FeatureVerdicts,
} from "@/features/feedback/types";
import {
  collectFeaturesByVerdict,
  matchRecordsToFeatures,
} from "@/features/feedback/utils/feature-feedback";
import type { BBOX } from "@/types";
import { showErrorToast } from "@/utils";

/** The prediction run the marks belong to. */
export type FeatureFeedbackContext = {
  stacId: string;
  bbox: BBOX;
  userId: number;
  config?: FeedbackConfig;
};

const VERDICT_TO_ACTION = {
  [FeatureVerdict.VALID]: FeedbackAction.ACCEPT,
  [FeatureVerdict.INVALID]: FeedbackAction.REJECT,
};

const ACTION_TO_VERDICT = {
  [FeedbackAction.ACCEPT]: FeatureVerdict.VALID,
  [FeedbackAction.REJECT]: FeatureVerdict.INVALID,
};

export type UseFeatureFeedbackOptions = {
  /** Keep marks in React state when signed out (used for browser predictions). */
  localOnly?: boolean;
};

/**
 * 👍/👎 marks on predicted features.
 *
 * When `context` is set, saved feedback is fetched from the backend and matched
 * to predicted features by geometry. When `context` is null and `localOnly` is
 * set, marks live in memory for the current run.
 */
export const useFeatureFeedback = (
  predictions: GeoJSON.FeatureCollection | null,
  context: FeatureFeedbackContext | null,
  options?: UseFeatureFeedbackOptions,
) => {
  const queryClient = useQueryClient();
  const { mutateAsync: createFeedback } = useCreateFeatureFeedback();
  const { mutateAsync: updateFeedback } = useUpdateFeatureFeedback();
  const { mutateAsync: deleteFeedback } = useDeleteFeatureFeedback();

  const isLocalMode = context === null && Boolean(options?.localOnly);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [localVerdicts, setLocalVerdicts] = useState<FeatureVerdicts>({});
  const [saving, setSaving] = useState<{
    id: number;
    verdict: FeatureVerdict | undefined;
  } | null>(null);

  // A new prediction run starts with nothing selected.
  useEffect(() => {
    setSelectedId(null);
    setSaving(null);
    setLocalVerdicts({});
  }, [predictions]);

  // 1. The user's saved feedback for this run.
  const { data: records = [] } = useQuery({
    ...getFeedbackRecordsQueryOptions(
      context?.stacId ?? "",
      context?.bbox ?? [0, 0, 0, 0],
      context?.userId ?? 0,
    ),
    enabled: context !== null,
  });

  // 2. Which predicted feature each saved record belongs to.
  const recordByFeature = useMemo(
    () => matchRecordsToFeatures(predictions, records),
    [predictions, records],
  );

  // 3. The marks to draw: saved ones, plus the one being saved right now.
  const verdicts = useMemo<FeatureVerdicts>(() => {
    if (isLocalMode) return localVerdicts;
    const next: FeatureVerdicts = {};
    recordByFeature.forEach((record, id) => {
      next[id] = ACTION_TO_VERDICT[record.properties.action];
    });
    if (saving?.verdict) next[saving.id] = saving.verdict;
    else if (saving) delete next[saving.id];
    return next;
  }, [isLocalMode, localVerdicts, recordByFeature, saving]);

  /** 👍/👎 on a feature. Choosing the active one again clears it. */
  const toggleVerdict = async (id: number, verdict: FeatureVerdict) => {
    const geometry = predictions?.features[id]?.geometry;
    if (!geometry || saving) return;

    if (isLocalMode) {
      setLocalVerdicts((prev) => {
        const next = { ...prev };
        if (next[id] === verdict) {
          delete next[id];
        } else {
          next[id] = verdict;
        }
        return next;
      });
      return;
    }

    if (!context) return;

    const next = verdicts[id] === verdict ? undefined : verdict;
    const recordId = recordByFeature.get(id)?.properties.id;
    setSaving({ id, verdict: next });

    try {
      if (!next) {
        if (recordId !== undefined) await deleteFeedback({ id: recordId });
      } else if (recordId !== undefined) {
        await updateFeedback({ id: recordId, action: VERDICT_TO_ACTION[next] });
      } else {
        await createFeedback({
          stacId: context.stacId,
          geometry,
          action: VERDICT_TO_ACTION[next],
          config: context.config,
        });
      }
      // Wait for the refreshed list so the mark doesn't flicker back.
      await queryClient.invalidateQueries({
        queryKey: [FEEDBACK_RECORDS_QUERY_KEY],
      });
    } catch (error) {
      showErrorToast(error);
    } finally {
      setSaving(null);
    }
  };

  const validFeatures = useMemo(
    () => collectFeaturesByVerdict(predictions, verdicts, FeatureVerdict.VALID),
    [predictions, verdicts],
  );
  const invalidFeatures = useMemo(
    () =>
      collectFeaturesByVerdict(predictions, verdicts, FeatureVerdict.INVALID),
    [predictions, verdicts],
  );

  return {
    verdicts,
    selectedId,
    select: setSelectedId,
    toggleVerdict,
    isSaving: saving !== null,
    validFeatures,
    invalidFeatures,
  };
};

export type FeatureFeedbackState = ReturnType<typeof useFeatureFeedback>;
