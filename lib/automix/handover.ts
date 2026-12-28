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
import {
  BAR,
  barsToLeave,
  beatAt,
  beatsToEnter,
  MIX_IN_TAIL_BEATS,
  type Deck,
  MAX_BEAT_ERROR_SEC,
} from "./deck.ts";

/**
 * How two songs change over when their voices can be taken out. In outgoing beats, with q = `quarter`:
 *
 *   0 .. q     the old song says its last words, and its backing goes on. The new backing fades in.
 *   q .. 2q    only backing is heard, while both move to the new song's tempo.
 *   2q         the new song starts at its own speed, with its voice and its bass.
 *   2q .. 3q   the old backing fades out.
 *
 * A song that has no such backing where it is needed loops a few bars: the old one its best recent bars, the
 * new one its first. The voice never loops, so the last words, or the ones before the first beat, are heard
 * over the repeating bars.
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
const MAX_LOOP_BEATS = 16;
const WORD_STEP_SEC = 0.25;
/** Only backing is stretched, so more is allowed than for a mix with voices in it. */
const MAX_TEMPO = Math.log(1.2);
/** Incoming beats for each outgoing one, so that 87 goes with 174 BPM. */
const BEAT_RATIOS = [1, 2, 0.5];
const MAX_LOOP_AGE_SEC = 45;
const GLIDE_STEPS = 16;
const VOICE_FADE_SEC = 0.25;
const VOICE_IN_SEC = 0.1;

/** What a listener minds, in points. */
const COST = {
  cutLine: 8,
  lostEndingSec: 0.2,
  /** Endings repeat what was heard before. Openings do not. */
  lostOpeningSec: 0.4,
  /** The loop may not follow the chords that belong to these words. */
  wordsOverLoopSec: 0.5,
  lostEndSec: 0.02,
  lostStartSec: 0.04,
  thinBacking: 3,
  noDrums: 1,
  /** A loop that is loud and quiet by turns sounds like a song that stops and starts. */
  unevenLoop: 4,
  loop: 0.5,
  oldLoopSec: 0.02,
  shorter: 0.5,
  offPhrase: 0.5,
  tempo: 8,
  beatRatio: 0.5,
};
const MAX_COST = 8;
const FULL_DRUMS = 0.25;
const FULL_BACKING = 0.7;
const LEAK = 0.05;

/** A bar with less than this share of its usual backing leaves a hole. */
const SILENT_BACKING = 0.2;
const EVEN_ENOUGH = 0.6;
/** A song that got more than 6 dB quieter must not come back at full level as a loop. */
const MIN_LEVEL_BEFORE = 0.5;
const BEFORE_JOIN_SEC = 1;

const levelPerBar = (level: Deck["backing"], from: number, to: number, bars: number) =>
  Array.from({ length: bars }, (_, k) => {
    const bar = (to - from) / bars;
    return level(from + k * bar, from + (k + 1) * bar);
  });

/** What it costs to leave the backing alone in [from, to], judged by its weakest bar. */
function backingCost(deck: Deck, from: number, to: number, bars: number): number {
  const backing = Math.min(...levelPerBar(deck.backing, from, to, bars));
  const drums = Math.min(...levelPerBar(deck.drums, from, to, bars));
  if (backing < SILENT_BACKING) return Infinity;
  return (
    COST.thinBacking * Math.max(0, 1 - backing / FULL_BACKING) +
    COST.noDrums * Math.max(0, 1 - drums / FULL_DRUMS)
  );
}

function loopCost(deck: Deck, startSec: number, endSec: number, bars: number): number {
  const unevenness = [deck.backing, deck.drums].map((level) => {
    const levels = levelPerBar(level, startSec, endSec, bars);
    const loudest = Math.max(...levels);
    return loudest > LEAK ? Math.max(0, EVEN_ENOUGH - Math.min(...levels) / loudest) : 0;
  });
  return (
    COST.loop +
    COST.unevenLoop * Math.max(...unevenness) +
    backingCost(deck, startSec, endSec, bars)
  );
}

/** The moment nearest to `from`, on the way to `to`, that is not inside a line. */
function edgeOfLine({ voice }: Deck, from: number, to: number): number | null {
  const step = Math.sign(to - from) * WORD_STEP_SEC;
  for (let k = 0; k * WORD_STEP_SEC < Math.abs(to - from); k++) {
    if (!voice.singsThrough(from + k * step)) return from + k * step;
  }
  return voice.singsThrough(to) ? null : to;
}

type Bars = { startSec: number; endSec: number; beatSec: number; cost: number };

/** The bars from one of `starts` on that can go round and round. */
function loopsOf(deck: Deck, starts: number[], beats: number): Bars[] {
  if (beats > MAX_LOOP_BEATS) return [];
  const loops: Bars[] = [];
  for (const at of starts) {
    if (!deck.steady(at, at + beats)) continue;
    const startSec = beatAt(deck.analysis, at);
    const endSec = beatAt(deck.analysis, at + beats);
    const cost = loopCost(deck, startSec, endSec, beats / BAR);
    if (endSec <= deck.durationSec && cost < MAX_COST) {
      loops.push({ startSec, endSec, beatSec: (endSec - startSec) / beats, cost });
    }
  }
  return loops;
}

/** The track up to beat `join`, and then a loop of bars that were heard before. */
function loopFrom(
  a: Deck,
  at: number,
  join: number,
  voiceEndSec: number,
  loops: Bars[],
): Exit | null {
  const { analysis, durationSec, voice } = a;
  const startSec = beatAt(analysis, at);
  const joinSec = beatAt(analysis, join);
  if (!a.steady(at, join) || joinSec > durationSec) return null;
  const levelBefore = a.backing(joinSec - BEFORE_JOIN_SEC, joinSec);
  const costAt = ({ endSec, cost }: Bars) => cost + COST.oldLoopSec * (joinSec - endSec);
  const [best] = loops
    .filter(
      (bars) =>
        bars.endSec <= joinSec + MAX_BEAT_ERROR_SEC &&
        bars.startSec >= joinSec - MAX_LOOP_AGE_SEC &&
        Math.abs(joinSec - startSec - (join - at) * bars.beatSec) <= MAX_BEAT_ERROR_SEC &&
        levelBefore >= MIN_LEVEL_BEFORE * a.backing(bars.startSec, bars.endSec),
    )
    .sort((x, y) => costAt(x) - costAt(y));
  if (!best) return null;
  return {
    at,
    voiceEndSec,
    loop: { startSec: best.startSec, endSec: best.endSec, joinSec },
    beatSec: best.beatSec,
    cost:
      costAt(best) +
      backingCost(a, startSec, joinSec, (join - at) / BAR) +
      COST.wordsOverLoopSec * voice.seconds(joinSec, voiceEndSec) +
      COST.lostEndSec * (durationSec - joinSec),
  };
}

/** The best bar line for the loop to start at, under the last words or right after them. */
function loopAfter(
  a: Deck,
  at: number,
  voiceEndSec: number,
  quarter: number,
  loops: Bars[],
): Exit | null {
  let best: Exit | null = null;
  for (let join = at + BAR; join <= at + quarter; join += BAR) {
    const exit = loopFrom(a, at, join, voiceEndSec, loops);
    if (exit && (!best || exit.cost < best.cost)) best = exit;
    if (beatAt(a.analysis, join) >= voiceEndSec) break;
  }
  return best;
}

/** The track as it goes on after the last words. */
function playOn(a: Deck, at: number, voiceEndSec: number, quarter: number): Exit | null {
  const beats = 3 * quarter;
  const startSec = beatAt(a.analysis, at);
  const endSec = beatAt(a.analysis, at + beats);
  if (!a.steady(at, at + beats) || endSec > a.durationSec) return null;
  return {
    at,
    voiceEndSec,
    loop: null,
    beatSec: (endSec - startSec) / beats,
    cost:
      backingCost(a, startSec, beatAt(a.analysis, at + 2 * quarter), (2 * quarter) / BAR) +
      COST.lostEndSec * (a.durationSec - endSec),
  };
}

function exitsOf(a: Deck, quarter: number, nowSec: number): Exit[] {
  const { analysis, durationSec, voice } = a;
  const phrases = new Set(analysis.phrases);
  const bars = barsToLeave(a, nowSec);
  const loopsFrom = beatAt(analysis, bars[0] ?? 0) - MAX_LOOP_AGE_SEC;
  const recent = analysis.downbeats.filter((beat) => beatAt(analysis, beat) >= loopsFrom);
  const loops = loopsOf(a, recent, 2 * quarter);
  const exits: Exit[] = [];
  for (const at of bars) {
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
      playOn(a, at, voiceEndSec, quarter),
      loopAfter(a, at, voiceEndSec, quarter, loops),
    ]) {
      if (exit) exits.push({ ...exit, cost: exit.cost + cost });
    }
  }
  return exits;
}

function entriesOf(b: Deck, quarter: number, beatRatio: number): Entry[] {
  const { analysis, voice } = b;
  const { beats } = analysis;
  const phrases = new Set([analysis.downbeats[0], ...analysis.phrases]);
  const lead = 2 * quarter * beatRatio;
  const tail = quarter * beatRatio;
  const bars = beatsToEnter(b, analysis.downbeats);
  const loops = loopsOf(b, bars, lead);
  const entries: Entry[] = [];
  for (const at of bars) {
    if (at + tail + MIX_IN_TAIL_BEATS >= beats.length) continue;
    const atSec = beatAt(analysis, at);
    const beatSec = beatAt(analysis, at + 1) - atSec;
    const words = Math.min(MAX_WORDS_SEC, tail * beatSec);
    const lineStart = edgeOfLine(b, atSec, Math.max(0, atSec - words));
    const voiceFromSec = lineStart ?? atSec;
    const cost =
      (lineStart === null ? COST.cutLine : 0) +
      COST.lostOpeningSec * voice.seconds(0, voiceFromSec) +
      (phrases.has(at) ? 0 : COST.offPhrase);

    const evenBeatSec = (beatAt(analysis, at + tail) - beatAt(analysis, at - lead)) / (lead + tail);
    const fromSec = atSec - lead * evenBeatSec;
    if (b.steady(at - lead, at + tail) && fromSec >= 0) {
      entries.push({
        atSec,
        voiceFromSec,
        loop: null,
        beatSec: evenBeatSec,
        cost: cost + backingCost(b, fromSec, atSec, lead / BAR) + COST.lostStartSec * fromSec,
      });
    }

    const loop = loops.find(({ startSec }) => startSec === atSec);
    if (loop) {
      entries.push({
        atSec,
        voiceFromSec,
        loop: { startSec: atSec, endSec: loop.endSec, joinSec: atSec },
        beatSec: loop.beatSec,
        cost:
          cost +
          loop.cost +
          COST.wordsOverLoopSec * voice.seconds(voiceFromSec, atSec) +
          COST.lostStartSec * atSec,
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

/** A fade of `length` seconds on the side of `edge` where nobody sings. */
function voiceFade({ voice }: Deck, edge: number, length: number): [number, number] {
  return voice.seconds(edge, edge + length) > voice.seconds(edge - length, edge)
    ? [edge - length, edge]
    : [edge, edge + length];
}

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
  const [voiceInFrom, voiceInUntil] = voiceFade(b, entry.voiceFromSec, VOICE_IN_SEC);
  const voiceInAt = wallTime(incomingStartSec, rateSteps, voiceInFrom);
  const voiceInWhole = wallTime(incomingStartSec, rateSteps, voiceInUntil);
  const [voiceOutFrom, voiceOutUntil] = voiceFade(a, exit.voiceEndSec, VOICE_FADE_SEC);
  const voiceOutAt = Math.max(0, voiceOutFrom - outgoingStartSec);
  const voiceGone = Math.max(0, voiceOutUntil - outgoingStartSec);
  // In clashing keys the new singer needs the new chords, also for words before the first beat.
  const swapUntil = clash ? Math.min(handoverAt, voiceInAt) : handoverAt;
  const swapFrom = swapUntil - beatRatio * entry.beatSec;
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
      "outgoing.low": move(swapFrom, swapUntil, 1, 0),
      "incoming.low": move(swapFrom, swapUntil, 0, 1),
      // Also without singing that the analysis can hear: it misses a voice that is very quiet.
      "outgoing.vocals": move(voiceOutAt, voiceGone, 1, 0),
      "incoming.vocals": move(voiceInAt, voiceInWhole, 0, 1),
    },
  };
  if (clash) {
    recipe.automation["outgoing.rest"] = move(swapFrom, swapUntil, 1, 0);
    recipe.automation["incoming.rest"] = move(swapFrom, swapUntil, 0, 1);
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
