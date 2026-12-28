// Pocket vendors this folder (scripts/sync-automix.mjs). Import only from lib/automix/.

import {
  equalPowerRamp,
  MAX_WORDS_SEC,
  sourceTime,
  wallTime,
  type Loop,
  type Points,
  type RateSteps,
  type TransitionRecipe,
} from "./automation.ts";
import { barsToLeave, beatAt, beatsToEnter, MIX_IN_TAIL_BEATS, type Deck } from "./deck.ts";

/**
 * How two songs change over when their voices can be taken out. In outgoing beats, with q = `quarter`:
 *
 *   0 .. q     the old song says its last words, and its backing goes on. The new backing fades in.
 *   q .. 2q    only backing is heard, while both move to the new song's tempo.
 *   2q         the new song starts at its own speed, with its voice and its bass.
 *   2q .. 3q   the old backing fades out.
 *
 * A song that has no such backing where it is needed loops the bars next to the change. Its voice never
 * loops: the last words, or the ones before the first beat, are heard over the repeating bars.
 */
type Exit = { at: number; voiceEndSec: number; loop: Loop | null; beatSec: number; cost: number };
type Entry = {
  atSec: number;
  voiceFromSec: number;
  loop: Loop | null;
  beatSec: number;
  cost: number;
};
type Plan = { exit: Exit; entry: Entry; quarter: number; beatRatio: number };

const QUARTERS = [16, 8, 4];
/** Loops of more than four bars are no longer next to the change. */
const MAX_LOOP_BEATS = 16;
const WORD_STEP_SEC = 0.25;
/** Only backing is stretched, so more is allowed than for a mix with voices in it. */
const MAX_TEMPO = Math.log(1.2);
/** Incoming beats for each outgoing one, so that 87 goes with 174 BPM. */
const BEAT_RATIOS = [1, 2, 0.5];
const GLIDE_STEPS = 16;
const VOICE_FADE_SEC = 0.25;
const VOICE_IN_SEC = 0.1;

/** What a listener minds, in points. */
const COST = {
  cutLine: 6,
  lostEndingSec: 0.2,
  /** Endings repeat what was heard before. Openings do not. */
  lostOpeningSec: 0.4,
  /** The loop may not follow the chords that belong to these words. */
  wordsOverLoopSec: 0.5,
  lostSec: 0.02,
  thinBacking: 3,
  noDrums: 1,
  loop: 0.5,
  shorter: 0.5,
  offPhrase: 0.5,
  tempo: 8,
  beatRatio: 0.5,
};
const MAX_COST = 7;
const FULL_DRUMS = 0.25;
const FULL_BACKING = 0.7;

const backingCost = (deck: Deck, from: number, to: number) =>
  COST.thinBacking * Math.max(0, 1 - deck.backing(from, to) / FULL_BACKING) +
  COST.noDrums * Math.max(0, 1 - deck.drums(from, to) / FULL_DRUMS);

/** The moment nearest to `from`, on the way to `to`, that is not inside a line. */
function edgeOfLine({ voice }: Deck, from: number, to: number): number | null {
  const step = Math.sign(to - from) * WORD_STEP_SEC;
  for (let k = 0; k * WORD_STEP_SEC < Math.abs(to - from); k++) {
    if (!voice.singsThrough(from + k * step)) return from + k * step;
  }
  return voice.singsThrough(to) ? null : to;
}

/** The bars before the last words, or before the grid breaks, as a loop. */
function loopBefore(a: Deck, at: number, voiceEndSec: number, beats: number): Exit | null {
  const { analysis, durationSec, voice } = a;
  if (beats > MAX_LOOP_BEATS) return null;
  // The jump back has to lie inside the overlap, which starts at `at`, because only the overlap can fade it.
  let end = at + 1;
  while (beatAt(analysis, end) < voiceEndSec && a.steady(at, end + 1)) end++;
  const loop = { startSec: beatAt(analysis, end - beats), endSec: beatAt(analysis, end) };
  if (!a.steady(end - beats, end) || loop.endSec > durationSec) return null;
  return {
    at,
    voiceEndSec,
    loop,
    beatSec: (loop.endSec - loop.startSec) / beats,
    cost:
      COST.loop +
      COST.wordsOverLoopSec * voice.seconds(loop.endSec, voiceEndSec) +
      backingCost(a, loop.startSec, loop.endSec) +
      COST.lostSec * (durationSec - loop.endSec),
  };
}

/** The track as it goes on after the last words. */
function playOn(a: Deck, at: number, voiceEndSec: number, beats: number): Exit | null {
  const startSec = beatAt(a.analysis, at);
  const endSec = beatAt(a.analysis, at + beats);
  if (!a.steady(at, at + beats) || endSec > a.durationSec) return null;
  return {
    at,
    voiceEndSec,
    loop: null,
    beatSec: (endSec - startSec) / beats,
    cost: backingCost(a, startSec, endSec) + COST.lostSec * (a.durationSec - endSec),
  };
}

function exitsOf(a: Deck, quarter: number, nowSec: number): Exit[] {
  const { analysis, durationSec, voice } = a;
  const phrases = new Set(analysis.phrases);
  const exits: Exit[] = [];
  for (const at of barsToLeave(a, nowSec)) {
    const startSec = beatAt(analysis, at);
    const beatSec = startSec - (analysis.beats[at - 1] ?? startSec);
    const words = Math.min(MAX_WORDS_SEC, quarter * beatSec);
    const lineEnd = edgeOfLine(a, startSec, startSec + words);
    const voiceEndSec = lineEnd ?? startSec;
    const cost =
      (lineEnd === null ? COST.cutLine : 0) +
      COST.lostEndingSec * voice.seconds(voiceEndSec, durationSec) +
      (phrases.has(at) ? 0 : COST.offPhrase);
    for (const exit of [
      playOn(a, at, voiceEndSec, 3 * quarter),
      loopBefore(a, at, voiceEndSec, 2 * quarter),
    ]) {
      if (exit) exits.push({ ...exit, cost: exit.cost + cost });
    }
  }
  return exits;
}

function entriesOf(b: Deck, quarter: number, beatRatio: number): Entry[] {
  const { analysis, durationSec, voice } = b;
  const { beats } = analysis;
  const lead = 2 * quarter * beatRatio;
  const tail = quarter * beatRatio;
  const entries: Entry[] = [];
  for (const at of beatsToEnter(b, analysis.downbeats)) {
    if (at + tail + MIX_IN_TAIL_BEATS >= beats.length) continue;
    const atSec = beatAt(analysis, at);
    const beatSec = beatAt(analysis, at + 1) - atSec;
    const words = Math.min(MAX_WORDS_SEC, tail * beatSec);
    const lineStart = edgeOfLine(b, atSec, Math.max(0, atSec - words));
    const voiceFromSec = lineStart ?? atSec;
    const cost =
      (lineStart === null ? COST.cutLine : 0) +
      COST.lostOpeningSec * voice.seconds(0, voiceFromSec);

    const fromSec = beatAt(analysis, at - lead);
    if (b.steady(at - lead, at + tail) && fromSec >= 0) {
      entries.push({
        atSec,
        voiceFromSec,
        loop: null,
        beatSec: (beatAt(analysis, at + tail) - fromSec) / (lead + tail),
        cost: cost + backingCost(b, fromSec, atSec) + COST.lostSec * fromSec,
      });
    }

    const loop = { startSec: atSec, endSec: beatAt(analysis, at + lead) };
    if (lead <= MAX_LOOP_BEATS && b.steady(at, at + lead) && loop.endSec <= durationSec) {
      entries.push({
        atSec,
        voiceFromSec,
        loop,
        beatSec: (loop.endSec - loop.startSec) / lead,
        cost:
          cost +
          COST.loop +
          COST.wordsOverLoopSec * voice.seconds(voiceFromSec, atSec) +
          backingCost(b, atSec, loop.endSec) +
          COST.lostSec * atSec,
      });
    }
  }
  return entries;
}

/** What it costs to bring the two tempos together. */
function tempoCost(exit: Exit, entry: Entry, beatRatio: number): number {
  const tempo = Math.abs(Math.log(exit.beatSec / (beatRatio * entry.beatSec)));
  return tempo <= MAX_TEMPO ? COST.tempo * tempo : Infinity;
}

function bestPlan(a: Deck, b: Deck, nowSec: number): Plan | null {
  let best: Plan | null = null;
  let bestCost = MAX_COST;
  const consider = (
    entry: Entry,
    exits: Exit[],
    quarter: number,
    beatRatio: number,
    base: number,
  ) => {
    for (const exit of exits) {
      if (base + exit.cost >= bestCost) continue;
      const cost = base + exit.cost + tempoCost(exit, entry, beatRatio);
      if (cost < bestCost) [best, bestCost] = [{ exit, entry, quarter, beatRatio }, cost];
    }
  };
  for (const [k, quarter] of QUARTERS.entries()) {
    const exits = exitsOf(a, quarter, nowSec);
    for (const beatRatio of BEAT_RATIOS) {
      const base = COST.shorter * k + (beatRatio === 1 ? 0 : COST.beatRatio);
      for (const entry of entriesOf(b, quarter, beatRatio)) {
        consider(entry, exits, quarter, beatRatio, base + entry.cost);
      }
    }
  }
  return best;
}

/** Holds `from`, then moves to `to` over [start, end]. */
const move = (start: number, end: number, from: number, to: number): Points => [
  [0, from],
  ...equalPowerRamp(start, end, from, to),
];

function buildRecipe(a: Deck, b: Deck, plan: Plan, clash: boolean): TransitionRecipe {
  const { exit, entry, quarter, beatRatio } = plan;
  /** The outgoing track's rate at the incoming track's tempo. */
  const full = exit.beatSec / (beatRatio * entry.beatSec);
  const outgoingRateSteps: RateSteps = [[0, 1]];
  const rateSteps: RateSteps = [[0, 1 / full]];
  const glideFrom = quarter * exit.beatSec;
  let handoverAt = glideFrom;
  for (let k = 0; k < GLIDE_STEPS; k++) {
    const rate = full ** ((k + 0.5) / GLIDE_STEPS);
    outgoingRateSteps.push([handoverAt, rate]);
    rateSteps.push([handoverAt, rate / full]);
    handoverAt += glideFrom / GLIDE_STEPS / rate;
  }
  outgoingRateSteps.push([handoverAt, full]);
  rateSteps.push([handoverAt, 1]);

  const outgoingStartSec = beatAt(a.analysis, exit.at);
  const tail = quarter * beatRatio * entry.beatSec;
  const durationSec = handoverAt + tail;
  const incomingStartSec = entry.atSec - 2 * tail;
  const swapFrom = handoverAt - beatRatio * entry.beatSec;
  const recipe: TransitionRecipe = {
    kind: "blend",
    outgoingStartSec,
    outgoingEndSec: sourceTime(outgoingStartSec, outgoingRateSteps, durationSec),
    incomingStartSec,
    incomingEndSec: entry.atSec + tail,
    durationSec,
    switchAtSec: handoverAt,
    outgoingRateSteps,
    rateSteps,
    outgoingLoop: exit.loop,
    incomingLoop: entry.loop,
    usesStems: true,
    automation: {
      "incoming.gain": move(0, glideFrom, 0, 1),
      "outgoing.gain": move(handoverAt, durationSec, 1, 0),
      "outgoing.low": move(swapFrom, handoverAt, 1, 0),
      "incoming.low": move(swapFrom, handoverAt, 0, 1),
    },
  };
  const { automation } = recipe;
  if (a.voice.sings(exit.voiceEndSec, recipe.outgoingEndSec)) {
    const from = exit.voiceEndSec - outgoingStartSec;
    automation["outgoing.vocals"] = move(from, from + VOICE_FADE_SEC, 1, 0);
  }
  if (b.voice.sings(incomingStartSec, entry.voiceFromSec)) {
    const until = wallTime(incomingStartSec, rateSteps, entry.voiceFromSec);
    automation["incoming.vocals"] = move(until - VOICE_IN_SEC, until, 0, 1);
  }
  if (clash) {
    automation["outgoing.rest"] = move(swapFrom, handoverAt, 1, 0);
    automation["incoming.rest"] = move(swapFrom, handoverAt, 0, 1);
  }
  return recipe;
}

/** The best place to hand over with the voices taken out, or null when each one sounds worse than none. */
export function planHandover(
  a: Deck,
  b: Deck,
  nowSec: number,
  clash: boolean,
): TransitionRecipe | null {
  const plan = bestPlan(a, b, nowSec);
  return plan && buildRecipe(a, b, plan, clash);
}
