// Pocket vendors this folder (scripts/sync-automix.mjs). Import only from lib/automix/.

import type { MixCurves } from "./analysis.ts";

/**
 * Vocal curves are RMS relative to the mix's loudest hop. Separation leaks up to about 0.05 into an
 * instrumental, sung sections average about 0.2, and quiet or backing vocals start at about 0.1.
 */
const LEAK = 0.05;
const QUIET_VOICE = 0.1;
const SUNG_SHARE = 0.35;
/** A breath inside a line is shorter than this. */
const BREATH_SEC = 0.75;

/** The integral of a curve from 0 to a time, in level x seconds. */
export function integrate(levels: number[], hop: number): (time: number) => number {
  const before = [0];
  for (const level of levels) before.push((before.at(-1) ?? 0) + level * hop);
  return (time) => {
    const position = Math.min(levels.length, Math.max(0, time / hop));
    const index = Math.floor(position);
    const start = before[index] ?? 0;
    return start + ((before[index + 1] ?? start) - start) * (position - index);
  };
}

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
  const threshold = Math.max(LEAK, Math.min(QUIET_VOICE, SUNG_SHARE * loud));
  const sungUntil = integrate(
    vocals.map((level) => (level > threshold ? 1 : 0)),
    hop,
  );
  const seconds = (from: number, to: number) => Math.max(0, sungUntil(to) - sungUntil(from));
  const voice: Voice = {
    seconds,
    sings: (from, to) => seconds(from, to) >= hop,
    singsThrough: (at) =>
      seconds(at - BREATH_SEC, at) > hop / 2 && seconds(at, at + BREATH_SEC) > hop / 2,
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
