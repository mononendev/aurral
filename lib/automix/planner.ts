// Pocket vendors this folder (scripts/sync-automix.mjs). Import only from lib/automix/.

import type { MixAnalysis } from "./analysis.ts";
import {
  equalPowerRamp,
  incomingSourceTime,
  type RateSteps,
  type TransitionRecipe,
} from "./automation.ts";
import { compatible } from "./camelot.ts";
import {
  barsToLeave,
  beatAt,
  beatsToEnter,
  createDeck,
  MIN_LEAD_SEC,
  MIX_IN_TAIL_BEATS,
  type Deck,
  type TrackMix,
} from "./deck.ts";
import { planHandover } from "./handover.ts";

export type { AutomationParam, Points, TransitionRecipe } from "./automation.ts";
export type { TrackMix } from "./deck.ts";

const BLEND_BEATS = [64, 32, 16, 8];
const CLASH_BEATS = [16, 8];
const MAX_TEMPO = 0.08;
const MIN_KEY = 0.3;
const CROSSFADES = [8, 4];
const LOW_SWAP = [0.45, 0.55] as const;
const RATE_STEPS = 16;

/** The outgoing track is at full gain until OUT_FADE[0], the incoming one from IN_FADE[1]. Shares of the overlap. */
const OUT_FADE = [0.5, 0.75] as const;
const IN_FADE = [0, 0.25] as const;
/** Softens the edge when the incoming track starts at full gain. */
const ENTRY_SEC = 0.005;

/** The incoming track is whole from this share of the overlap on. */
const INCOMING_WHOLE = IN_FADE[1];
/** The incoming track starts at full gain on its own first bar, over an outro. */
const WHOLE_AT_ONCE = 0;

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

/** Both tracks play as they are. */
const straight = (): Pick<
  TransitionRecipe,
  "outgoingRateSteps" | "rateSteps" | "outgoingLoop" | "incomingLoop"
> => ({
  outgoingRateSteps: [[0, 1]],
  rateSteps: [[0, 1]],
  outgoingLoop: null,
  incomingLoop: null,
});

const gapless = (outgoing: { durationSec: number }): TransitionRecipe => ({
  kind: "gapless",
  outgoingStartSec: outgoing.durationSec,
  outgoingEndSec: outgoing.durationSec,
  incomingStartSec: 0,
  incomingEndSec: 0,
  durationSec: 0,
  switchAtSec: 0,
  ...straight(),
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
  if (durationSec === undefined || end - durationSec < nowSec + MIN_LEAD_SEC) {
    return gapless(outgoing);
  }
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
    ...straight(),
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

/** `wholeFrom` is the share of the overlap from which the incoming track is at full gain. */
type Plan = { o: number; i: number; n: number; wholeFrom: number };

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
  const drums = Math.min(a.drums(from, from + length), b.drums(inFrom, inFrom + rate * length));
  const lostSec = a.durationSec - from - length + inFrom;
  return COST.noDrums * (1 - drums) + COST.lostSec * lostSec;
}

/** What goes wrong for the two singers, whose voices are as loud as their tracks. */
function voiceCost(a: Deck, b: Deck, span: Span, wholeFrom: number): number {
  const { from, length, inFrom, rate } = span;
  const outAt = (share: number) => from + share * length;
  const inAt = (share: number) => inFrom + rate * share * length;
  const lastOut = outAt(OUT_FADE[0]);
  const goneOut = outAt(OUT_FADE[1]);
  const firstIn = inAt(wholeFrom);
  let cost =
    COST.lostSingingSec * (a.voice.seconds(lastOut, a.durationSec) + b.voice.seconds(0, firstIn)) +
    COST.fadedSec * (a.voice.seconds(lastOut, goneOut) + b.voice.seconds(inFrom, firstIn)) +
    COST.bothSingSec * a.voice.secondsTogether(from, goneOut, b.voice, inFrom, rate);
  if (a.voice.singsThrough(lastOut)) cost += COST.cutLine;
  if (b.voice.singsThrough(firstIn)) cost += COST.joinLine;
  return cost;
}

function bestPlan(a: Deck, b: Deck, nowSec: number, clash: boolean): Plan | null {
  const outs = barsToLeave(a, nowSec);
  const first = b.analysis.downbeats[0] ?? 0;
  const ins = beatsToEnter(b, [...new Set([first, ...b.analysis.phrases])]);
  // Two whole tracks at full gain only go together when their keys do.
  const atFirst = clash ? [INCOMING_WHOLE] : [INCOMING_WHOLE, WHOLE_AT_ONCE];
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
    for (const wholeFrom of i === first ? atFirst : [INCOMING_WHOLE]) {
      const cost = base + voiceCost(a, b, span, wholeFrom);
      if (cost < bestCost) [best, bestCost] = [{ o, i, n, wholeFrom }, cost];
    }
  };
  for (const n of clash ? CLASH_BEATS : BLEND_BEATS) {
    const enters = ins.filter(
      (i) => i + n + MIX_IN_TAIL_BEATS < b.analysis.beats.length && b.steady(i, i + n),
    );
    for (const o of outs) {
      if (!a.steady(o, o + n) || beatAt(a.analysis, o + n) > a.durationSec) continue;
      for (const i of enters) consider(o, i, n);
    }
  }
  return best;
}

function buildBlend(outgoing: Deck, incoming: Deck, plan: Plan): TransitionRecipe {
  const { o, i, n, wholeFrom } = plan;
  const a = outgoing.analysis;
  const b = incoming.analysis;
  const outgoingStartSec = beatAt(a, o);
  const outgoingEndSec = beatAt(a, o + n);
  const D = outgoingEndSec - outgoingStartSec;
  const r = (beatAt(b, i + n) - beatAt(b, i)) / D;

  const rateSteps: RateSteps = [[0, r]];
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
    ...straight(),
    rateSteps,
    usesStems: false,
    automation: {
      "incoming.gain":
        wholeFrom === WHOLE_AT_ONCE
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
  const a = createDeck(outgoing, outgoing.analysis);
  const b = createDeck(incoming, incoming.analysis);
  const clash = keysClash(a.analysis, b.analysis);
  if (outgoing.hasStems && incoming.hasStems) {
    return planHandover(a, b, nowSec, clash) ?? crossfade(a, b, nowSec);
  }
  const plan = bestPlan(a, b, nowSec, clash);
  return plan ? buildBlend(a, b, plan) : crossfade(a, b, nowSec);
}
