// Pocket vendors this folder (scripts/sync-automix.mjs). Import only from lib/automix/.

import type { MixAnalysis } from "./analysis.ts";
import {
  equalPowerRamp,
  incomingSourceTime,
  type Points,
  type TransitionRecipe,
} from "./automation.ts";
import { compatible } from "./camelot.ts";
import { createVoice, integrate, type Voice } from "./voice.ts";

export type { AutomationParam, Points, TransitionRecipe } from "./automation.ts";

export type TrackMix = { analysis: MixAnalysis | null; durationSec: number; hasStems: boolean };

const LEAD = 15;
const BLEND_BEATS = [64, 32, 16, 8];
const CLASH_BEATS = [16, 8];
const MAX_TEMPO = 0.08;
const MIN_GRID = 0.6;
const MIN_KEY = 0.3;
const CROSSFADES = [8, 4];
const LOW_SWAP = [0.45, 0.55] as const;
const RATE_STEPS = 16;
const MIX_OUT_MIN_SHARE = 0.6;
const MIX_IN_MAX_SEC = 60;
const MIX_IN_MAX_SHARE = 0.4;
const MIX_IN_TAIL_BEATS = 16;

/** The outgoing track is at full gain until OUT_FADE[0], the incoming one from IN_FADE[1]. Shares of the overlap. */
const OUT_FADE = [0.5, 0.75] as const;
const IN_FADE = [0, 0.25] as const;
/** Softens the edge when the incoming track starts at full gain. */
const ENTRY_SEC = 0.005;

/**
 * When each voice is heard, in shares of the overlap: the old one is whole until `outWhole` and gone at
 * `outGone`, the new one comes at `inFrom` and is whole from `inWhole`.
 */
type Voices = { outWhole: number; outGone: number; inFrom: number; inWhole: number };

const handover = (share: number): Voices => ({
  outWhole: share,
  outGone: share,
  inFrom: share,
  inWhole: share,
});
/** With stems, one singer hands over to the next while both tracks are at full gain. */
const HANDOVERS = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5].map(handover);
const HANDOVER_HALF_SEC = 0.25;
/** Without stems, a voice is as loud as its track. */
const PLAIN: Voices = {
  outWhole: OUT_FADE[0],
  outGone: OUT_FADE[1],
  inFrom: IN_FADE[0],
  inWhole: IN_FADE[1],
};
/** The incoming track starts at full gain on its own first bar, over an outro. */
const ENTRY = { stems: handover(0), plain: { ...PLAIN, inWhole: 0 } };

/**
 * What a listener minds, in points. A blend that costs more than MAX_COST sounds worse than a plain
 * change of track.
 */
const COST = {
  cutLine: 6,
  joinLine: 6,
  bothSingSec: 3,
  fadedSec: 2,
  lostSingingSec: 0.3,
  lostSec: 0.02,
  noDrums: 2,
  shorter: 0.75,
  offPhrase: 0.75,
};
const MAX_COST = 7;

/** Beat indices are validated by parseMixAnalysis; NaN only guards a hand-built analysis. */
const beatAt = (analysis: MixAnalysis, index: number) => analysis.beats[index] ?? Number.NaN;

const gapless = (outgoing: { durationSec: number }): TransitionRecipe => ({
  kind: "gapless",
  outgoingStartSec: outgoing.durationSec,
  outgoingEndSec: outgoing.durationSec,
  incomingStartSec: 0,
  incomingEndSec: 0,
  durationSec: 0,
  switchAtSec: 0,
  rateSteps: [[0, 1]],
  usesStems: false,
  automation: {},
});

/** The tracks can't be beat-matched, so they only touch where neither singer is cut or covered. */
function crossfade(outgoing: Deck, incoming: Deck, nowSec: number): TransitionRecipe {
  const end = outgoing.durationSec;
  const durationSec = CROSSFADES.find(
    (length) =>
      !outgoing.voice.sings(end - length / 2, end) &&
      !incoming.voice.sings(0, length / 2) &&
      !(outgoing.voice.sings(end - length, end) && incoming.voice.sings(0, length)),
  );
  if (durationSec === undefined || end - durationSec < nowSec + LEAD) return gapless(outgoing);
  const out = equalPowerRamp(0, durationSec, 1, 0);
  const inn = equalPowerRamp(0, durationSec, 0, 1);
  return {
    kind: "crossfade",
    outgoingStartSec: end - durationSec,
    outgoingEndSec: end,
    incomingStartSec: 0,
    incomingEndSec: durationSec,
    durationSec,
    switchAtSec: durationSec / 2,
    rateSteps: [[0, 1]],
    usesStems: false,
    automation: {
      "outgoing.gain": out,
      "incoming.gain": inn,
      "outgoing.low": out,
      "incoming.low": inn,
    },
  };
}

function keysClash(a: MixAnalysis, b: MixAnalysis): boolean {
  return (
    a.key !== null &&
    b.key !== null &&
    a.key.confidence >= MIN_KEY &&
    b.key.confidence >= MIN_KEY &&
    !compatible(a.key.camelot, b.key.camelot)
  );
}

type Deck = {
  analysis: MixAnalysis;
  durationSec: number;
  voice: Voice;
  drumsUntil: (time: number) => number;
};

type Plan = { o: number; i: number; n: number; voices: Voices };

/** Where an overlap of `n` beats lies in both tracks. The incoming track plays at `rate`. */
type Span = { from: number; length: number; inFrom: number; rate: number };

function spanOf(a: Deck, b: Deck, o: number, i: number, n: number): Span {
  const from = beatAt(a.analysis, o);
  const length = beatAt(a.analysis, o + n) - from;
  const inFrom = beatAt(b.analysis, i);
  return { from, length, inFrom, rate: (beatAt(b.analysis, i + n) - inFrom) / length };
}

/** What the place costs, whoever sings there. Infinity when the tempos are too far apart. */
function placeCost(a: Deck, b: Deck, { from, length, inFrom, rate }: Span): number {
  if (!(Math.abs(rate - 1) <= MAX_TEMPO)) return Infinity;
  const inLength = rate * length;
  const drums = Math.min(
    (a.drumsUntil(from + length) - a.drumsUntil(from)) / length,
    (b.drumsUntil(inFrom + inLength) - b.drumsUntil(inFrom)) / inLength,
  );
  const lostSec = a.durationSec - from - length + inFrom;
  return COST.noDrums * (1 - drums) + COST.lostSec * lostSec;
}

/** What goes wrong for the two singers. */
function voiceCost(a: Deck, b: Deck, { from, length, inFrom, rate }: Span, voices: Voices): number {
  const outAt = (share: number) => from + share * length;
  const inAt = (share: number) => inFrom + rate * share * length;
  const lastOut = outAt(voices.outWhole);
  const firstIn = inAt(voices.inWhole);
  let cost =
    COST.lostSingingSec * (a.voice.seconds(lastOut, a.durationSec) + b.voice.seconds(0, firstIn)) +
    COST.fadedSec *
      (a.voice.seconds(lastOut, outAt(voices.outGone)) +
        b.voice.seconds(inAt(voices.inFrom), firstIn)) +
    COST.bothSingSec *
      a.voice.secondsTogether(
        outAt(voices.inFrom),
        outAt(voices.outGone),
        b.voice,
        inAt(voices.inFrom),
        rate,
      );
  if (a.voice.singsThrough(lastOut)) cost += COST.cutLine;
  if (b.voice.singsThrough(firstIn)) cost += COST.joinLine;
  return cost;
}

function mixInBeats(b: Deck): number[] {
  const { beats, phrases, downbeats } = b.analysis;
  const latest = Math.min(MIX_IN_MAX_SEC, MIX_IN_MAX_SHARE * b.durationSec);
  return [...new Set([downbeats[0] ?? 0, ...phrases])].filter(
    (beat) => (beats[beat] ?? -1) >= 0 && (beats[beat] ?? Infinity) <= latest,
  );
}

function bestPlan(
  a: Deck,
  b: Deck,
  nowSec: number,
  lengths: number[],
  usesStems: boolean,
  clash: boolean,
): Plan | null {
  const earliest = Math.max(nowSec + LEAD, MIX_OUT_MIN_SHARE * a.durationSec);
  const outs = a.analysis.downbeats.filter((beat) => beatAt(a.analysis, beat) >= earliest);
  const first = b.analysis.downbeats[0] ?? 0;
  const ins = mixInBeats(b);
  const voices = usesStems ? HANDOVERS : [PLAIN];
  // Two whole tracks at full gain only go together when their keys do.
  const entry = usesStems || !clash ? [usesStems ? ENTRY.stems : ENTRY.plain] : [];
  const phrases = new Set(a.analysis.phrases);
  let best: Plan | null = null;
  let bestCost = MAX_COST;
  const consider = (o: number, i: number, n: number) => {
    const span = spanOf(a, b, o, i, n);
    const base =
      placeCost(a, b, span) +
      COST.shorter * BLEND_BEATS.indexOf(n) +
      (phrases.has(o) ? 0 : COST.offPhrase);
    if (base >= bestCost) return;
    for (const heard of i === first ? [...voices, ...entry] : voices) {
      const cost = base + voiceCost(a, b, span, heard);
      if (cost < bestCost) [best, bestCost] = [{ o, i, n, voices: heard }, cost];
    }
  };
  for (const n of lengths) {
    const ends = ins.filter((i) => i + n + MIX_IN_TAIL_BEATS < b.analysis.beats.length);
    for (const o of outs) {
      if (beatAt(a.analysis, o + n) <= a.durationSec) for (const i of ends) consider(o, i, n);
    }
  }
  return best;
}

function beatmatchable(a: MixAnalysis, b: MixAnalysis): boolean {
  return (
    a.bpm !== null && b.bpm !== null && a.gridConfidence >= MIN_GRID && b.gridConfidence >= MIN_GRID
  );
}

/** One singer stops before the other starts. In clashing keys everything but the drums does the same. */
function addStemAutomation(
  recipe: TransitionRecipe,
  a: Deck,
  b: Deck,
  handoverShare: number,
  clash: boolean,
): void {
  const D = recipe.durationSec;
  const { automation } = recipe;
  const at = handoverShare * D;
  const half = at > 0 ? HANDOVER_HALF_SEC : ENTRY_SEC;
  const swap = (from: number, to: number): Points => [
    [0, from],
    ...equalPowerRamp(Math.max(0, at - half), at + half, from, to),
    [D, to],
  ];
  if (a.voice.sings(recipe.outgoingStartSec + at, recipe.outgoingEndSec)) {
    automation["outgoing.vocals"] = swap(1, 0);
  }
  if (b.voice.sings(recipe.incomingStartSec, incomingSourceTime(recipe, at))) {
    automation["incoming.vocals"] = swap(0, 1);
  }
  if (clash) {
    // The bass line is in both, and the two equal-power ramps multiply to a sum of 1.
    automation["outgoing.rest"] = swap(1, 0);
    automation["outgoing.low"] = swap(1, 0);
    if (at > 0) automation["incoming.rest"] = swap(0, 1);
    automation["incoming.low"] = at > 0 ? swap(0, 1) : recipe.automation["incoming.gain"];
  }
}

function buildBlend(
  outgoing: Deck,
  incoming: Deck,
  plan: Plan,
  usesStems: boolean,
  clash: boolean,
): TransitionRecipe {
  const { o, i, n } = plan;
  const { inWhole } = plan.voices;
  const a = outgoing.analysis;
  const b = incoming.analysis;
  const outgoingStartSec = beatAt(a, o);
  const outgoingEndSec = beatAt(a, o + n);
  const D = outgoingEndSec - outgoingStartSec;
  const r = (beatAt(b, i + n) - beatAt(b, i)) / D;

  const rateSteps: Array<[number, number]> = [[0, r]];
  for (let k = 0; k < RATE_STEPS; k++) {
    rateSteps.push([
      0.75 * D + (0.25 * D * k) / RATE_STEPS,
      r + ((1 - r) * (k + 0.5)) / RATE_STEPS,
    ]);
  }
  const [swapFrom, swapTo] = LOW_SWAP;
  const recipe: TransitionRecipe = {
    kind: "blend",
    outgoingStartSec,
    outgoingEndSec,
    incomingStartSec: beatAt(b, i),
    incomingEndSec: 0,
    durationSec: D,
    switchAtSec: 0.5 * D,
    rateSteps,
    usesStems,
    automation: {
      "incoming.gain":
        inWhole === 0
          ? [
              [0, 0],
              [ENTRY_SEC, 1],
              [D, 1],
            ]
          : [...equalPowerRamp(IN_FADE[0] * D, IN_FADE[1] * D, 0, 1), [D, 1]],
      "outgoing.gain": [[0, 1], ...equalPowerRamp(OUT_FADE[0] * D, OUT_FADE[1] * D, 1, 0), [D, 0]],
      "outgoing.low": [[0, 1], ...equalPowerRamp(swapFrom * D, swapTo * D, 1, 0), [D, 0]],
      "incoming.low": [[0, 0], ...equalPowerRamp(swapFrom * D, swapTo * D, 0, 1), [D, 1]],
    },
  };
  recipe.incomingEndSec = incomingSourceTime(recipe, D);
  if (usesStems) addStemAutomation(recipe, outgoing, incoming, inWhole, clash);
  return recipe;
}

export function planTransition({
  outgoing,
  incoming,
  nowSec,
}: {
  outgoing: TrackMix;
  incoming: TrackMix;
  nowSec: number;
}): TransitionRecipe {
  if (!outgoing.analysis || !incoming.analysis) return gapless(outgoing);
  const deck = ({ durationSec }: TrackMix, analysis: MixAnalysis): Deck => ({
    analysis,
    durationSec,
    voice: createVoice(analysis.curves),
    drumsUntil: integrate(analysis.curves?.drums ?? [], analysis.curves?.hopSec ?? 1),
  });
  const a = deck(outgoing, outgoing.analysis);
  const b = deck(incoming, incoming.analysis);
  if (!beatmatchable(a.analysis, b.analysis)) return crossfade(a, b, nowSec);

  const usesStems = outgoing.hasStems && incoming.hasStems;
  const clash = keysClash(a.analysis, b.analysis);
  const lengths = clash && !usesStems ? CLASH_BEATS : BLEND_BEATS;
  const plan = bestPlan(a, b, nowSec, lengths, usesStems, clash);
  return plan ? buildBlend(a, b, plan, usesStems, clash) : crossfade(a, b, nowSec);
}
