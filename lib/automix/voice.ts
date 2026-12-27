// Pocket vendors this folder (scripts/sync-automix.mjs). Import only from lib/automix/.

import type { MixCurves } from "./analysis.ts";

/**
 * Vocal curves are RMS relative to the mix's loudest hop. Separation leaks up to about 0.05 into an
 * instrumental, and sung sections average about 0.2.
 */
const LEAK = 0.05;
const SUNG_SHARE = 0.35;

export type Voice = {
  /** Seconds with singing in [from, to]. */
  seconds: (from: number, to: number) => number;
  /** False for a stray sound shorter than half a second. */
  sings: (from: number, to: number) => boolean;
  /** True when a line is under way at `at`, so a change here cuts it. */
  singsThrough: (at: number) => boolean;
  /** Seconds in [from, to] during which `other`, played from `otherFrom` at `rate`, sings as well. */
  secondsTogether: (
    from: number,
    to: number,
    other: Voice,
    otherFrom: number,
    rate: number,
  ) => number;
};

/** Tells where a track has singing. A track without curves counts as an instrumental. */
export function createVoice(curves: MixCurves | null): Voice {
  const vocals = curves?.vocals ?? [];
  const hop = curves?.hopSec ?? 1;
  const loud = [...vocals].sort((x, y) => x - y)[Math.floor(vocals.length * 0.9)] ?? 0;
  const threshold = Math.max(LEAK, SUNG_SHARE * loud);
  const sungBefore = [0];
  for (const level of vocals)
    sungBefore.push((sungBefore.at(-1) ?? 0) + (level > threshold ? hop : 0));

  const sungUntil = (time: number) => {
    const position = Math.min(vocals.length, Math.max(0, time / hop));
    const index = Math.floor(position);
    const before = sungBefore[index] ?? 0;
    return before + ((sungBefore[index + 1] ?? before) - before) * (position - index);
  };
  const seconds = (from: number, to: number) => Math.max(0, sungUntil(to) - sungUntil(from));
  const voice: Voice = {
    seconds,
    sings: (from, to) => seconds(from, to) >= hop,
    singsThrough: (at) => seconds(at - hop, at) > hop / 2 && seconds(at, at + hop) > hop / 2,
    secondsTogether(from, to, other, otherFrom, rate) {
      let together = 0;
      for (let at = from; at < to; at += hop) {
        const otherAt = otherFrom + rate * (at - from);
        const step = Math.min(hop, to - at);
        together += Math.min(seconds(at, at + step), other.seconds(otherAt, otherAt + rate * step));
      }
      return together;
    },
  };
  return voice;
}
