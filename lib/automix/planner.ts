// Pocket vendors this folder (scripts/sync-automix.mjs). Import only from lib/automix/.

import type { MixAnalysis } from "./analysis.ts";
import {
  equalPowerRamp,
  incomingSourceTime,
  type Points,
  type TransitionRecipe,
} from "./automation.ts";
import { compatible } from "./camelot.ts";
import { createVoice, type Voice } from "./voice.ts";

export type { AutomationParam, Points, TransitionRecipe } from "./automation.ts";

export type TrackMix = { analysis: MixAnalysis | null; durationSec: number; hasStems: boolean };

const LEAD = 15;
const BLEND_BEATS = [64, 32, 16, 8];
const CLASH_BEATS = [16, 8];
const MAX_TEMPO = 0.08;
const MIN_GRID = 0.6;
const MIN_KEY = 0.3;
const CROSSFADES = [8, 4];
const LOW_SWAP = 0.5;
const LOW_SWAP_HALF = 0.05;
const RATE_STEPS = 16;
const MIX_OUT_MIN_SHARE = 0.6;
const MIX_IN_MAX_SEC = 60;
const MIX_IN_MAX_SHARE = 0.4;
const MIX_IN_TAIL_BEATS = 16;

/**
 * Shares of the overlap at which one singer hands over to the next. The outgoing track is at full gain
 * until 0.5, and the incoming one reaches it at 0.25. At 0 the incoming track starts at full gain on
 * its own first bar, over an outro.
 */
const HANDOVERS = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5];
const HANDOVER_HALF_SEC = 0.25;
/** Without stems a voice is as loud as its track, so these are the shares at which it goes and comes. */
const PLAIN_OUT = 0.65;
const PLAIN_IN = 0.1;

/**
 * What a listener minds, in points. A blend that costs more than MAX_COST sounds worse than a plain
 * change of track.
 */
const COST = {
  cutLine: 6,
  joinLine: 6,
  bothSingSec: 3,
  lostSingingSec: 0.2,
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

function meanDrums({ curves }: MixAnalysis, fromSec: number, toSec: number): number {
  if (!curves) return 0;
  const hops = curves.drums.slice(
    Math.floor(fromSec / curves.hopSec),
    Math.ceil(toSec / curves.hopSec),
  );
  return hops.reduce((sum, level) => sum + level, 0) / Math.max(1, hops.length);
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

type Deck = { analysis: MixAnalysis; durationSec: number; voice: Voice };

/** `voiceOut` and `voiceIn` are the shares of the overlap at which the old voice goes and the new one comes. */
type Plan = { o: number; i: number; n: number; voiceOut: number; voiceIn: number };

/** Counts what goes wrong when `plan` is played. Infinity when the tempos are too far apart there. */
function costOf(a: Deck, b: Deck, plan: Plan): number {
  const { o, i, n, voiceOut, voiceIn } = plan;
  const from = beatAt(a.analysis, o);
  const D = beatAt(a.analysis, o + n) - from;
  const inFrom = beatAt(b.analysis, i);
  const rate = (beatAt(b.analysis, i + n) - inFrom) / D;
  if (!(Math.abs(rate - 1) <= MAX_TEMPO)) return Infinity;
  const lastOut = from + voiceOut * D;
  const firstIn = inFrom + rate * voiceIn * D;
  let cost =
    COST.lostSingingSec * (a.voice.seconds(lastOut, a.durationSec) + b.voice.seconds(0, firstIn)) +
    COST.bothSingSec * a.voice.secondsTogether(from + voiceIn * D, lastOut, b.voice, firstIn, rate);
  if (a.voice.singsThrough(lastOut)) cost += COST.cutLine;
  if (b.voice.singsThrough(firstIn)) cost += COST.joinLine;
  const drums = Math.min(
    meanDrums(a.analysis, from, from + D),
    meanDrums(b.analysis, inFrom, inFrom + rate * D),
  );
  return cost + COST.noDrums * (1 - drums) + COST.shorter * BLEND_BEATS.indexOf(n);
}

function mixInBeats(b: Deck): number[] {
  const { beats, phrases, downbeats } = b.analysis;
  const latest = Math.min(MIX_IN_MAX_SEC, MIX_IN_MAX_SHARE * b.durationSec);
  return [...new Set([downbeats[0] ?? 0, ...phrases])].filter(
    (beat) => (beats[beat] ?? Infinity) <= latest,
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
  const voices = usesStems
    ? HANDOVERS.map((share) => ({ voiceOut: share, voiceIn: share }))
    : [{ voiceOut: PLAIN_OUT, voiceIn: PLAIN_IN }];
  const voicesAtFirstBar = [...voices];
  // Two whole tracks at full gain only go together when their keys do.
  if (usesStems || !clash)
    voicesAtFirstBar.push({ voiceOut: usesStems ? 0 : PLAIN_OUT, voiceIn: 0 });
  const phrases = new Set(a.analysis.phrases);
  const plans = lengths.flatMap((n) =>
    outs
      .filter((o) => o + n < a.analysis.beats.length)
      .flatMap((o) =>
        ins
          .filter((i) => i + n + MIX_IN_TAIL_BEATS < b.analysis.beats.length)
          .flatMap((i) =>
            (i === first ? voicesAtFirstBar : voices).map((voice) => ({ o, i, n, ...voice })),
          ),
      ),
  );
  let best: Plan | null = null;
  let bestCost = MAX_COST;
  for (const plan of plans) {
    const cost = costOf(a, b, plan) + (phrases.has(plan.o) ? 0 : COST.offPhrase);
    if (cost < bestCost) [best, bestCost] = [plan, cost];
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
  handover: number,
  clash: boolean,
): void {
  const D = recipe.durationSec;
  const { automation } = recipe;
  const at = handover * D;
  const swap = (from: number, to: number): Points => [
    [0, from],
    [Math.max(0, at - HANDOVER_HALF_SEC), from],
    [at + HANDOVER_HALF_SEC, to],
    [D, to],
  ];
  if (a.voice.sings(recipe.outgoingStartSec + at, recipe.outgoingEndSec)) {
    automation["outgoing.vocals"] = swap(1, 0);
  }
  if (b.voice.sings(recipe.incomingStartSec, incomingSourceTime(recipe, at))) {
    automation["incoming.vocals"] = swap(0, 1);
  }
  if (clash) {
    automation["outgoing.rest"] = swap(1, 0);
    if (at > 0) automation["incoming.rest"] = swap(0, 1);
  }
}

function buildBlend(
  outgoing: Deck,
  incoming: Deck,
  plan: Plan,
  usesStems: boolean,
  clash: boolean,
): TransitionRecipe {
  const { o, i, n, voiceIn } = plan;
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
  // In clashing keys the bass line has to change together with the rest of the harmony.
  const lowSwap = Math.max(LOW_SWAP_HALF, usesStems && clash ? voiceIn : LOW_SWAP);
  const swapFrom = lowSwap - LOW_SWAP_HALF;
  const swapTo = lowSwap + LOW_SWAP_HALF;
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
        voiceIn === 0
          ? [
              [0, 1],
              [D, 1],
            ]
          : [...equalPowerRamp(0, 0.25 * D, 0, 1), [D, 1]],
      "outgoing.gain": [[0, 1], [0.5 * D, 1], ...equalPowerRamp(0.5 * D, 0.75 * D, 1, 0), [D, 0]],
      "outgoing.low": [[0, 1], ...equalPowerRamp(swapFrom * D, swapTo * D, 1, 0), [D, 0]],
      "incoming.low": [[0, 0], ...equalPowerRamp(swapFrom * D, swapTo * D, 0, 1), [D, 1]],
    },
  };
  recipe.incomingEndSec = incomingSourceTime(recipe, D);
  if (usesStems) addStemAutomation(recipe, outgoing, incoming, voiceIn, clash);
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
