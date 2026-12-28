// Pocket vendors this folder (scripts/sync-automix.mjs). Import only from lib/automix/.

export type AutomationParam =
  | "outgoing.gain"
  | "incoming.gain"
  | "outgoing.low"
  | "incoming.low"
  | "outgoing.vocals"
  | "incoming.vocals"
  | "outgoing.drums"
  | "incoming.drums"
  | "outgoing.rest"
  | "incoming.rest";

/** [wallSecFromStart, linear gain 0..1], ascending in time. */
export type Points = Array<[number, number]>;

/** Piecewise-constant playback rate: [wallSec, rate]; the first entry starts at 0. */
export type RateSteps = Array<[number, number]>;

/**
 * Bars of a track that repeat, in its own time. An outgoing track goes into the loop at `joinSec` and stays
 * there. An incoming one goes round until `joinSec` and plays on from there.
 */
export type Loop = { startSec: number; endSec: number; joinSec: number };

/** How far the voice is heard outside a loop: the last words, or the ones before the first beat. */
export const MAX_WORDS_SEC = 8;

export type TransitionRecipe = {
  kind: "blend" | "crossfade" | "gapless";
  /**
   * Outgoing source time at overlap start / end. With `outgoingLoop`, times past its join are inside a
   * repeat, so the end can lie past the track.
   */
  outgoingStartSec: number;
  outgoingEndSec: number;
  /**
   * Incoming source time at overlap start / at overlap end (= where playback resumes). With `incomingLoop`,
   * times before its join are inside a repeat, so the start can be negative.
   */
  incomingStartSec: number;
  incomingEndSec: number;
  durationSec: number;
  /** Wall time at which the current track flips to the incoming one. */
  switchAtSec: number;
  outgoingRateSteps: RateSteps;
  /** The incoming track's rate. */
  rateSteps: RateSteps;
  outgoingLoop: Loop | null;
  incomingLoop: Loop | null;
  usesStems: boolean;
  /** Missing param = constant 1. */
  automation: Partial<Record<AutomationParam, Points>>;
};

export function valueAt(points: Points | undefined, t: number): number {
  const first = points?.[0];
  const last = points?.at(-1);
  if (!points || !first || !last) return 1;
  if (t <= first[0]) return first[1];
  if (t >= last[0]) return last[1];
  let [t0, v0] = first;
  for (const [t1, v1] of points) {
    if (t1 > t) return t1 === t0 ? v1 : v0 + ((v1 - v0) * (t - t0)) / (t1 - t0);
    [t0, v0] = [t1, v1];
  }
  return last[1];
}

const RAMP_POINTS = 9;

/** Equal-power ramp: fading down follows cos, fading up follows sin. */
export function equalPowerRamp(t0: number, t1: number, from: number, to: number): Points {
  const points: Points = [];
  for (let k = 0; k < RAMP_POINTS; k++) {
    const u = k / (RAMP_POINTS - 1);
    const angle = (u * Math.PI) / 2;
    const weight = to >= from ? Math.sin(angle) : 1 - Math.cos(angle);
    points.push([t0 + (t1 - t0) * u, from + (to - from) * weight]);
  }
  return points;
}

/** Where a track that starts at `startSec` is after `wall` seconds. */
export function sourceTime(startSec: number, steps: RateSteps, wall: number): number {
  let source = startSec;
  for (const [k, [from, rate]] of steps.entries()) {
    if (wall <= from) break;
    source += rate * (Math.min(wall, steps[k + 1]?.[0] ?? Infinity) - from);
  }
  return source;
}

/** The inverse of `sourceTime`. */
export function wallTime(startSec: number, steps: RateSteps, sourceSec: number): number {
  let source = startSec;
  for (const [k, [from, rate]] of steps.entries()) {
    const end = source + rate * ((steps[k + 1]?.[0] ?? Infinity) - from);
    if (sourceSec <= end) return from + (sourceSec - source) / rate;
    source = end;
  }
  return 0;
}

/**
 * The same curve against a track's own time, for a track that is at `startSec` when the overlap starts. A
 * point is added where the rate changes, because the curve bends there.
 */
export function inSourceTime(points: Points, startSec: number, steps: RateSteps): Points {
  const times = [...new Set([...points, ...steps].map(([wall]) => wall))].sort((x, y) => x - y);
  return times.map((wall) => [
    // Before the overlap the first rate holds.
    wall < 0 ? startSec + wall * (steps[0]?.[1] ?? 1) : sourceTime(startSec, steps, wall),
    valueAt(points, wall),
  ]);
}

export const incomingSourceTime = (recipe: TransitionRecipe, wall: number) =>
  sourceTime(recipe.incomingStartSec, recipe.rateSteps, wall);

export const wallTimeForSource = (recipe: TransitionRecipe, sourceSec: number) =>
  wallTime(recipe.incomingStartSec, recipe.rateSteps, sourceSec);

/** Piecewise-linear a − b over the union of both breakpoint sets. */
export function difference(a: Points, b: Points): Points {
  const times = [...new Set([...a.map(([t]) => t), ...b.map(([t]) => t)])].sort((x, y) => x - y);
  return times.map((t) => [t, valueAt(a, t) - valueAt(b, t)]);
}
