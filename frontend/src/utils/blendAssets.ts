import {
  MAX_BLEND_DURATION_MS,
  parseMixAnalysis,
  type MixAnalysis,
} from "../../../lib/automix/analysis.ts";
import type { Loop, RateSteps, TransitionRecipe } from "../../../lib/automix/automation.ts";
import { apiFetch, buildAuthenticatedApiUrl, resolveApiPath } from "./api/core.ts";

export type MixTrackRef = { albumId: string; trackId: string };

export type MixStems = { codec: "aac" | "flac"; vocalsUrl: string; drumsUrl: string };

export type MixInfo = {
  mediaFileId: number;
  analysis: MixAnalysis | null;
  stems: MixStems | null;
};

/** Length of the cross-fade between the rendered overlap tail and the original incoming deck. */
export const SPLICE_SEC = 0.02;

/** One deck's part in an overlap, in the track's own time. */
export type DeckRun = {
  deck: "outgoing" | "incoming";
  startSec: number;
  endSec: number;
  rateSteps: RateSteps;
  /** An outgoing track repeats it past its end, an incoming one before its start. */
  loop: Loop | null;
};

export const outgoingRun = (recipe: TransitionRecipe): DeckRun => ({
  deck: "outgoing",
  startSec: recipe.outgoingStartSec,
  endSec: recipe.outgoingEndSec,
  rateSteps: recipe.outgoingRateSteps,
  loop: recipe.outgoingLoop,
});

export const incomingRun = (recipe: TransitionRecipe): DeckRun => ({
  deck: "incoming",
  startSec: recipe.incomingStartSec,
  endSec: recipe.incomingEndSec,
  rateSteps: recipe.rateSteps,
  loop: recipe.incomingLoop,
});

/** The seconds of the track that the overlap must have. The voice next to a loop is extra. */
export function playedWindow({ deck, startSec, endSec, loop }: DeckRun): [number, number] {
  if (!loop) return [startSec, endSec];
  return deck === "outgoing"
    ? [Math.min(startSec, loop.startSec), Math.min(endSec, loop.endSec)]
    : [loop.startSec, Math.max(endSec, loop.endSec)];
}

const PENDING_TTL_MS = 10 * 60 * 1000;
const FAILED_TTL_MS = 60 * 1000;
const REQUEST_TIMEOUT_MS = 5000;

type Cached = { info: MixInfo | null; expires: number };

const cache = new Map<string, Cached>();
const inflight = new Map<string, Promise<MixInfo | null>>();

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

function readStems(value: unknown): MixStems | null {
  if (!isRecord(value)) return null;
  const { codec, vocalsUrl, drumsUrl } = value;
  if ((codec !== "aac" && codec !== "flac") || typeof vocalsUrl !== "string") return null;
  if (typeof drumsUrl !== "string") return null;
  return { codec, vocalsUrl, drumsUrl };
}

async function requestMixInfo(ref: MixTrackRef): Promise<Cached> {
  const failed = () => ({ info: null, expires: Date.now() + FAILED_TTL_MS });
  try {
    const response = await apiFetch(
      resolveApiPath(
        `/mix/tracks/${encodeURIComponent(ref.albumId)}/${encodeURIComponent(ref.trackId)}`,
      ),
      { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) },
    );
    const body: unknown = await response.json();
    if (!isRecord(body)) return failed();
    const { status, mediaFileId, analysis, stems } = body;
    if (status === "pending") return { info: null, expires: Date.now() + PENDING_TTL_MS };
    if (status !== "ready" || typeof mediaFileId !== "number") return failed();
    return {
      info: { mediaFileId, analysis: parseMixAnalysis(analysis), stems: readStems(stems) },
      expires: Infinity,
    };
  } catch {
    return failed();
  }
}

const untilAborted = (signal: AbortSignal) =>
  new Promise<null>((resolve) => {
    if (signal.aborted) resolve(null);
    else signal.addEventListener("abort", () => resolve(null), { once: true });
  });

/**
 * Resolves to null while the server has not analyzed the track yet, when the request fails, or
 * when `signal` aborts. The request itself is shared, so one caller's abort never fails another.
 */
export async function fetchMixInfo(ref: MixTrackRef, signal?: AbortSignal) {
  const key = `${ref.albumId}/${ref.trackId}`;
  const hit = cache.get(key);
  if (hit && hit.expires > Date.now()) return hit.info;
  let request = inflight.get(key);
  if (!request) {
    request = requestMixInfo(ref)
      .then((result) => {
        cache.set(key, result);
        return result.info;
      })
      .finally(() => inflight.delete(key));
    inflight.set(key, request);
  }
  return signal ? Promise.race([request, untilAborted(signal)]) : request;
}

/** Whether both tracks have an analysis and fit in memory. Without that a mix has nothing to do. */
export async function canBlend(current: MixTrackRef, next: MixTrackRef, signal: AbortSignal) {
  const fits = (info: MixInfo | null) =>
    Boolean(info?.analysis && info.analysis.durationSec * 1000 <= MAX_BLEND_DURATION_MS);
  const following = fetchMixInfo(next, signal);
  // Decided by the first answer when it is no, so a server that hangs costs one wait and not one per track.
  return fits(await fetchMixInfo(current, signal)) && fits(await following);
}

/** The same stream with a lossless transcode, so stems line up with the decoded original. */
export function losslessSrc(src: string) {
  const url = new URL(src, window.location.href);
  if (url.searchParams.has("format")) return src;
  url.searchParams.set("format", "flac");
  return url.href;
}

/** Stems only line up with an original that was decoded without a lossy transcode. */
export function stemsAllowed(
  info: MixInfo | null,
  src: string,
  transcoded: boolean,
): info is MixInfo & { analysis: MixAnalysis; stems: MixStems } {
  if (!info?.analysis || !info.stems || transcoded) return false;
  const format = new URL(src, window.location.href).searchParams.get("format");
  return info.analysis.source.lossless || format === "flac";
}

/** Decodes a stem and keeps only [fromSec, toSec], so the full decode can be collected. */
export async function decodeStemWindow(
  context: BaseAudioContext,
  url: string,
  fromSec: number,
  toSec: number,
  signal: AbortSignal,
) {
  const response = await fetch(buildAuthenticatedApiUrl(url), { signal, redirect: "error" });
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(`Stem request failed (${response.status})`);
  }
  const data = await response.arrayBuffer();
  signal.throwIfAborted();
  const full = await context.decodeAudioData(data);
  signal.throwIfAborted();
  const rate = full.sampleRate;
  const start = Math.min(full.length, Math.max(0, Math.floor(fromSec * rate)));
  const end = Math.min(full.length, Math.max(start, Math.ceil(toSec * rate)));
  const buffer = new AudioBuffer({
    length: Math.max(1, end - start),
    numberOfChannels: full.numberOfChannels,
    sampleRate: rate,
  });
  for (let channel = 0; channel < full.numberOfChannels; channel++) {
    buffer.copyToChannel(full.getChannelData(channel).subarray(start, end), channel);
  }
  return { buffer, from: start / rate };
}
