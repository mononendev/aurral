// Pocket vendors this folder (scripts/sync-automix.mjs). Import only from lib/automix/.

import type { MixAnalysis } from "./analysis.ts";
import { createVoice, integrate, type Voice } from "./voice.ts";

export type TrackMix = { analysis: MixAnalysis | null; durationSec: number; hasStems: boolean };

export type Deck = {
  analysis: MixAnalysis;
  durationSec: number;
  voice: Voice;
  /** Mean drum level in [from, to]. */
  drums: (from: number, to: number) => number;
  /** How full the music without the singer is in [from, to], against the whole track. 1 is typical. */
  backing: (from: number, to: number) => number;
  /** True when beat `from` to beat `to` is one tempo in bars of four. */
  steady: (from: number, to: number) => boolean;
};

/** Beat indices are validated by parseMixAnalysis; NaN only guards a hand-built analysis. */
export const beatAt = (analysis: MixAnalysis, index: number) => analysis.beats[index] ?? Number.NaN;

const BEAT_CHANGE = 0.06;
export const BAR = 4;
/** Two kicks further apart than this sound like two. */
export const MAX_BEAT_ERROR_SEC = 0.02;

/**
 * Numbers the even stretches of the beat grid. A track with one odd break is fine everywhere else, so
 * the grid is judged where a mix uses it and not as a whole.
 */
function evenStretches({ beats, downbeats }: MixAnalysis): Int32Array {
  const oddBar = new Uint8Array(beats.length);
  for (const [k, downbeat] of downbeats.entries()) {
    const previous = downbeats[k - 1] ?? downbeat;
    if ((downbeat - previous) % BAR !== 0) oddBar.fill(1, previous + 1, downbeat + 1);
  }
  const stretches = new Int32Array(beats.length);
  let gap = 0;
  for (let k = 1; k < beats.length; k++) {
    const next = (beats[k] ?? 0) - (beats[k - 1] ?? 0);
    const breaks = oddBar[k] === 1 || (gap > 0 && Math.abs(next / gap - 1) > BEAT_CHANGE);
    stretches[k] = (stretches[k - 1] ?? 0) + (breaks ? 1 : 0);
    gap = next;
  }
  return stretches;
}

/** Whether the beats lie on the straight line that a mix takes them for. */
function isStraight(beats: number[], from: number, to: number): boolean {
  const start = beats[from] ?? 0;
  const beatSec = ((beats[to] ?? 0) - start) / (to - from);
  for (let k = from + 1; k < to; k++) {
    const error = (beats[k] ?? 0) - start - (k - from) * beatSec;
    if (Math.abs(error) > MAX_BEAT_ERROR_SEC) return false;
  }
  return true;
}

const median = (values: number[]) =>
  [...values].sort((x, y) => x - y)[Math.floor(values.length / 2)] ?? 0;

export function createDeck({ durationSec }: TrackMix, analysis: MixAnalysis): Deck {
  const { curves } = analysis;
  const hop = curves?.hopSec ?? 1;
  const mean = (levels: number[]) => {
    const until = integrate(levels, hop);
    return (from: number, to: number) => (until(to) - until(from)) / (to - from);
  };
  const withoutVoice = (curves?.energy ?? []).map((level, k) =>
    Math.sqrt(Math.max(0, level ** 2 - (curves?.vocals[k] ?? 0) ** 2)),
  );
  const typical = median(withoutVoice);
  const backing = mean(withoutVoice);
  const stretches = evenStretches(analysis);
  return {
    analysis,
    durationSec,
    voice: createVoice(curves),
    drums: mean(curves?.drums ?? []),
    backing: (from, to) => (typical > 0 ? backing(from, to) / typical : 1),
    steady: (from, to) =>
      from >= 0 &&
      to < stretches.length &&
      stretches[from] === stretches[to] &&
      isStraight(analysis.beats, from, to),
  };
}

export const MIN_LEAD_SEC = 15;
const MIX_OUT_MIN_SHARE = 0.6;
const MIX_IN_MAX_SEC = 60;
const MIX_IN_MAX_SHARE = 0.4;
/** Beats that must follow the mix in the incoming track. */
export const MIX_IN_TAIL_BEATS = 16;

/** The bars at which a mix out of `deck` can start. */
export function barsToLeave({ analysis, durationSec }: Deck, nowSec: number): number[] {
  const earliest = Math.max(nowSec + MIN_LEAD_SEC, MIX_OUT_MIN_SHARE * durationSec);
  return analysis.downbeats.filter((beat) => beatAt(analysis, beat) >= earliest);
}

/** The given beats that are early enough to come in at. */
export function beatsToEnter({ analysis, durationSec }: Deck, beats: number[]): number[] {
  const latest = Math.min(MIX_IN_MAX_SEC, MIX_IN_MAX_SHARE * durationSec);
  return beats.filter((beat) => beatAt(analysis, beat) >= 0 && beatAt(analysis, beat) <= latest);
}
