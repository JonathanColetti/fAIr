export const BROWSER_MODEL_CACHE_NAME = "fair-browser-models-v1";

const openModelCache = async (): Promise<Cache | null> => {
  if (typeof caches === "undefined") return null;
  try {
    return await caches.open(BROWSER_MODEL_CACHE_NAME);
  } catch {
    // CacheStorage can throw in restricted or opaque-origin contexts.
    return null;
  }
};

export const isBrowserModelCached = async (
  modelUri: string,
): Promise<boolean> => {
  const cache = await openModelCache();
  if (!cache) return false;
  try {
    const match = await cache.match(modelUri);
    return Boolean(match);
  } catch {
    return false;
  }
};

export const clearBrowserModelCache = async (): Promise<boolean> => {
  if (typeof caches === "undefined") return false;
  try {
    return await caches.delete(BROWSER_MODEL_CACHE_NAME);
  } catch {
    return false;
  }
};

export const getCachedModelBytes = async (
  modelUri: string,
): Promise<Uint8Array | null> => {
  const cache = await openModelCache();
  if (!cache) return null;
  try {
    const response = await cache.match(modelUri);
    if (!response) return null;
    return new Uint8Array(await response.arrayBuffer());
  } catch {
    return null;
  }
};

export const storeCachedModelBytes = async (
  modelUri: string,
  bytes: Uint8Array,
): Promise<boolean> => {
  const cache = await openModelCache();
  if (!cache) return false;
  try {
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    await cache.put(
      modelUri,
      new Response(copy.buffer, {
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(bytes.byteLength),
        },
      }),
    );
    return true;
  } catch (error) {
    if ((error as Error)?.name === "QuotaExceededError") {
      return false;
    }
    return false;
  }
};

export type FetchModelBytesOptions = {
  modelUri: string;
  signal?: AbortSignal;
  onProgress?: (receivedBytes: number, totalBytes: number) => void;
};

/** Reads `.onnx` bytes from CacheStorage if already downloaded, otherwise streams and caches them. */
export const fetchModelBytes = async ({
  modelUri,
  signal,
  onProgress,
}: FetchModelBytesOptions): Promise<{
  bytes: Uint8Array;
  fromCache: boolean;
}> => {
  const cached = await getCachedModelBytes(modelUri);
  if (cached) {
    onProgress?.(cached.byteLength, cached.byteLength);
    return { bytes: cached, fromCache: true };
  }

  const response = await fetch(modelUri, { signal });
  if (!response.ok) {
    throw new Error(
      `Model download failed (HTTP ${response.status}) for ${modelUri}.`,
    );
  }

  const totalBytes = Number(response.headers.get("content-length")) || 0;
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    onProgress?.(bytes.byteLength, totalBytes || bytes.byteLength);
    await storeCachedModelBytes(modelUri, bytes);
    return { bytes, fromCache: false };
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let receivedBytes = 0;
  let lastReportedMs = 0;

  for (;;) {
    if (signal?.aborted) {
      await reader.cancel().catch(() => {});
      throw new DOMException("Aborted", "AbortError");
    }
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      receivedBytes += value.byteLength;
      const now = Date.now();
      if (now - lastReportedMs >= 100 || receivedBytes === totalBytes) {
        lastReportedMs = now;
        onProgress?.(receivedBytes, totalBytes);
      }
    }
  }

  const bytes = new Uint8Array(receivedBytes);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onProgress?.(receivedBytes, totalBytes || receivedBytes);

  await storeCachedModelBytes(modelUri, bytes);
  return { bytes, fromCache: false };
};
