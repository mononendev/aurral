import { test } from "vite-plus/test";
import assert from "node:assert/strict";

import type { MixAnalysis, MixCurves } from "../../lib/automix/analysis.ts";
import {
  difference,
  equalPowerRamp,
  incomingSourceTime,
  inSourceTime,
  sourceTime,
  valueAt,
  wallTimeForSource,
  type TransitionRecipe,
} from "../../lib/automix/automation.ts";
import { compatible } from "../../lib/automix/camelot.ts";
import { planTransition, type TrackMix } from "../../lib/automix/planner.ts";

const BEAT_COUNT = 400;

function analysis(bpm: number, overrides: Partial<MixAnalysis> = {}): MixAnalysis {
  const period = 60 / bpm;
  const beats = Array.from({ length: BEAT_COUNT }, (_, k) => k * period);
  const duration = (BEAT_COUNT - 1) * period;
  return {
    version: 1,
    analyzerVersion: "1.0.0-aac",
    source: { path: "/x.flac", size: 1, mtimeMs: 1, lossless: true, codec: "flac" },
    sampleRate: 44100,
    frames: Math.round(duration * 44100),
    durationSec: duration,
    bpm,
    gridConfidence: 1,
    beats,
    downbeats: beats.map((_, k) => k).filter((k) => k % 4 === 0),
    key: { camelot: "8A", confidence: 0.9 },
    phrases: beats.map((_, k) => k).filter((k) => k % 32 === 0),
    curves: null,
    ...overrides,
  };
}

function track(a: MixAnalysis | null, hasStems = false): TrackMix {
  return { analysis: a, durationSec: a ? a.durationSec : 200, hasStems };
}

const rateIntegral = (recipe: TransitionRecipe) => {
  const steps = recipe.rateSteps;
  let total = 0;
  for (const [k, [from, rate]] of steps.entries()) {
    total += rate * ((steps[k + 1]?.[0] ?? recipe.durationSec) - from);
  }
  return total;
};

test("120 vs 124 BPM blends with stretch ramping back to rate 1", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120)),
    incoming: track(analysis(124)),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "blend");
  assert.equal(recipe.outgoingStartSec, 160);
  assert.equal(recipe.durationSec, 32);
  assert.ok(Math.abs((recipe.rateSteps[0]?.[1] ?? 0) - 120 / 124) < 0.001);
  assert.equal(recipe.rateSteps.length, 17);
  assert.ok(
    Math.abs(recipe.incomingEndSec - (recipe.incomingStartSec + rateIntegral(recipe))) < 1e-9,
  );
  assert.equal(recipe.switchAtSec, 16);
  assert.equal(recipe.usesStems, false);
});

test("30% tempo gap falls back to crossfade", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120)),
    incoming: track(analysis(156)),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "crossfade");
  assert.equal(recipe.durationSec, 8);
  assert.equal(recipe.outgoingStartSec, 191.5);
  assert.deepEqual(recipe.automation["outgoing.low"], recipe.automation["outgoing.gain"]);
  assert.deepEqual(recipe.automation["incoming.low"], recipe.automation["incoming.gain"]);
});

test("missing analysis plays gapless at the end of the outgoing track", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120)),
    incoming: track(null),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "gapless");
  assert.equal(recipe.outgoingStartSec, 199.5);
  assert.equal(recipe.outgoingEndSec, 199.5);
  assert.equal(recipe.incomingEndSec, 0);
});

test("a late start shortens the overlap and in the end leaves none", () => {
  const plan = (nowSec: number) =>
    planTransition({
      outgoing: track(analysis(120)),
      incoming: track(analysis(124)),
      nowSec,
    });
  assert.equal(plan(80).durationSec, 32);
  assert.equal(plan(160).durationSec, 16);
  assert.equal(plan(160).outgoingStartSec, 176);
  assert.equal(plan(190).kind, "gapless");
});

test("key clash without stems shortens the overlap to 16 beats", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120)),
    incoming: track(analysis(120, { key: { camelot: "3B", confidence: 0.9 } })),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "blend");
  assert.equal(recipe.durationSec, 16 * 0.5);
});

test("key clash with stems lets only one harmony sound at a time", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120), true),
    incoming: track(analysis(120, { key: { camelot: "3B", confidence: 0.9 } }), true),
    nowSec: 0,
  });
  assert.equal(recipe.usesStems, true);
  const { switchAtSec, durationSec } = recipe;
  for (let t = 0; t <= durationSec; t += 1 / 64) {
    const out = valueAt(recipe.automation["outgoing.rest"], t);
    const inn = valueAt(recipe.automation["incoming.rest"], t);
    const swaps = t > switchAtSec - 0.51 && t < switchAtSec;
    assert.ok(swaps || out < 0.01 || inn < 0.01, `harmony at ${t}`);
    const bass =
      out * valueAt(recipe.automation["outgoing.low"], t) +
      inn * valueAt(recipe.automation["incoming.low"], t);
    assert.ok(Math.abs(bass - 1) < 0.01, `bass at ${t}`);
  }
});

/** Curves for a 120 BPM test track that sings in the given parts. */
function singing(...parts: [number, number][]): MixCurves {
  const hops = Array.from({ length: 400 }, (_, k) => k / 2);
  return {
    hopSec: 0.5,
    energy: hops.map(() => 0.6),
    vocals: hops.map((t) => (parts.some(([from, to]) => t >= from && t < to) ? 0.2 : 0.02)),
    drums: hops.map(() => 0.3),
  };
}

/** The parts of both songs that are heard, from what the recipe does to each voice. */
function heard(recipe: TransitionRecipe) {
  const level = (deck: "outgoing" | "incoming", t: number) =>
    valueAt(recipe.automation[`${deck}.gain`], t) * valueAt(recipe.automation[`${deck}.vocals`], t);
  const times = Array.from({ length: recipe.durationSec * 8 }, (_, k) => k / 8);
  const lastOut = times.findLast((t) => level("outgoing", t) > 0.99) ?? 0;
  const firstIn = times.find((t) => level("incoming", t) > 0.99) ?? recipe.durationSec;
  return {
    outUntil: sourceTime(recipe.outgoingStartSec, recipe.outgoingRateSteps, lastOut),
    inFrom: incomingSourceTime(recipe, firstIn),
    together: (out: MixCurves, inn: MixCurves) =>
      times.filter(
        (t) =>
          level("outgoing", t) > 0.3 &&
          level("incoming", t) > 0.3 &&
          (out.vocals[
            Math.floor(sourceTime(recipe.outgoingStartSec, recipe.outgoingRateSteps, t) * 2)
          ] ?? 0) > 0.1 &&
          (inn.vocals[Math.floor(incomingSourceTime(recipe, t) * 2)] ?? 0) > 0.1,
      ).length / 8,
  };
}

test("no line is cut, skipped, or sung over", () => {
  const out = singing([10, 60], [70, 130], [140, 178]);
  const inn = singing([12, 50], [60, 120]);
  for (const hasStems of [true, false]) {
    const recipe = planTransition({
      outgoing: track(analysis(120, { curves: out }), hasStems),
      incoming: track(analysis(120, { curves: inn }), hasStems),
      nowSec: 0,
    });
    const { outUntil, inFrom, together } = heard(recipe);
    assert.equal(recipe.kind, "blend");
    assert.ok(outUntil >= 177.5, `outgoing voice until ${outUntil}`);
    assert.ok(inFrom <= 12.5, `incoming voice from ${inFrom}`);
    assert.equal(together(out, inn), 0);
  }
});

test("a breath is not the end of a line, and a quiet singer counts as one", () => {
  const verse = singing([10, 199]);
  verse.vocals = verse.vocals.map((level, hop) => (hop % 7 === 0 ? 0 : level));
  const quiet = singing([10, 199]);
  quiet.vocals = quiet.vocals.map((level, hop) => (hop < 40 ? 0.6 : level * 0.6));
  for (const curves of [verse, quiet]) {
    const plan = (hasStems: boolean) =>
      planTransition({
        outgoing: track(analysis(120, { curves }), hasStems),
        incoming: track(analysis(120, { curves: singing([0, 199]) }), hasStems),
        nowSec: 0,
      });
    assert.equal(plan(false).kind, "gapless");
    assert.ok(heard(plan(true)).outUntil >= 198.5);
  }
});

test("two songs that sing all the way through mix over loops of their backing", () => {
  const curves = singing([0, 198]);
  const recipe = planTransition({
    outgoing: track(analysis(120, { curves }), true),
    incoming: track(analysis(126, { curves }), true),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "blend");
  const { outgoingLoop, incomingLoop, switchAtSec, durationSec } = recipe;
  assert.ok(outgoingLoop && incomingLoop);
  const { outUntil, inFrom, together } = heard(recipe);
  assert.ok(outUntil >= 197.5, `outgoing voice until ${outUntil}`);
  assert.ok(inFrom <= 0.1, `incoming voice from ${inFrom}`);
  assert.equal(together(curves, curves), 0);
  // Both loops are whole bars, and the incoming one ends where the song starts.
  assert.ok(Math.abs(((outgoingLoop.endSec - outgoingLoop.startSec) / 2) % 1) < 1e-9);
  assert.equal(incomingLoop.startSec, 0);
  assert.ok(Math.abs(incomingSourceTime(recipe, switchAtSec)) < 1e-9);
  assert.ok(Math.abs(incomingSourceTime(recipe, durationSec) - recipe.incomingEndSec) < 1e-9);
});

test("beats stay together while the tempo glides, also from single to double time", () => {
  for (const [from, to, ratio] of [
    [120, 126, 1],
    [120, 140, 1],
    [140, 120, 1],
    [87, 170, 2],
    [170, 87, 0.5],
  ] as const) {
    const recipe = planTransition({
      outgoing: track(analysis(from), true),
      incoming: track(analysis(to), true),
      nowSec: 0,
    });
    assert.equal(recipe.kind, "blend", `${from} to ${to}`);
    for (let t = 0; t <= recipe.durationSec; t += 0.25) {
      const out = sourceTime(recipe.outgoingStartSec, recipe.outgoingRateSteps, t);
      const beatsOut = ((out - recipe.outgoingStartSec) * from) / 60;
      const beatsIn = ((incomingSourceTime(recipe, t) - recipe.incomingStartSec) * to) / 60;
      assert.ok(Math.abs(beatsIn - ratio * beatsOut) < 1e-6, `${from} to ${to} at ${t}`);
    }
    // The last words and the new song play at their own speed.
    assert.equal(recipe.outgoingRateSteps[0]?.[1], 1);
    assert.equal(recipe.rateSteps.at(-1)?.[1], 1);
    assert.equal(recipe.rateSteps.at(-1)?.[0], recipe.switchAtSec);
  }
});

test("words before the first beat are heard over the loop", () => {
  const inn = analysis(120, { curves: singing([1, 150]) });
  // The grid starts at 2 s, one bar after the singer.
  const beats = inn.beats.map((beat) => beat + 2).filter((beat) => beat < inn.durationSec);
  const recipe = planTransition({
    outgoing: track(analysis(120, { curves: singing([10, 190]) }), true),
    incoming: track(
      { ...inn, beats, downbeats: beats.map((_, k) => k).filter((k) => k % 4 === 0) },
      true,
    ),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "blend");
  assert.equal(recipe.incomingLoop?.startSec, 2);
  assert.ok(heard(recipe).inFrom <= 1.1);
});

test("a song that is over does not come back as a loop", () => {
  // The music ends at 190 s with the last line, and a phrase would start in the silence at 192 s.
  const curves = singing([10, 190]);
  const ends = (levels: number[]) => levels.map((level, hop) => (hop >= 380 ? 0.02 : level));
  const recipe = planTransition({
    outgoing: track(
      analysis(120, {
        curves: { ...curves, energy: ends(curves.energy), drums: ends(curves.drums) },
      }),
      true,
    ),
    incoming: track(analysis(120), true),
    nowSec: 0,
  });
  const loop = recipe.outgoingLoop;
  assert.ok(loop && loop.endSec <= 190, JSON.stringify(loop));
  assert.ok(loop.joinSec <= 190, `joins at ${loop.joinSec}`);
});

test("a loop does not slam back in after the backing dropped away under the last words", () => {
  // The backing drops at 188 s and the singer finishes alone at 190 s.
  const curves = singing([10, 190]);
  const energy = curves.energy.map((level, hop) => {
    if (hop < 376) return level;
    return hop < 380 ? 0.21 : 0.05;
  });
  const recipe = planTransition({
    outgoing: track(analysis(120, { curves: { ...curves, energy } }), true),
    incoming: track(analysis(120), true),
    nowSec: 0,
  });
  const loop = recipe.outgoingLoop;
  assert.ok(!loop || loop.joinSec <= 188, `joins at ${loop?.joinSec}`);
});

test("half a quiet bar before the loop is enough to refuse it", () => {
  // The backing drops at 191 s, one second before the bar line at which the last line ends.
  const curves = singing([10, 192]);
  const energy = curves.energy.map((level, hop) => {
    if (hop < 382) return level;
    return hop < 384 ? 0.206 : 0.05;
  });
  const recipe = planTransition({
    outgoing: track(analysis(120, { curves: { ...curves, energy } }), true),
    incoming: track(analysis(120), true),
    nowSec: 0,
  });
  const loop = recipe.outgoingLoop;
  assert.ok(loop && loop.joinSec <= 191, `joins at ${loop?.joinSec}`);
});

test("words before the first beat bring their own chords when the keys clash", () => {
  const inn = analysis(120, {
    curves: singing([1, 150]),
    key: { camelot: "3B", confidence: 0.9 },
  });
  const beats = inn.beats.map((beat) => beat + 2).filter((beat) => beat < inn.durationSec);
  const recipe = planTransition({
    outgoing: track(analysis(120), true),
    incoming: track(
      { ...inn, beats, downbeats: beats.map((_, k) => k).filter((k) => k % 4 === 0) },
      true,
    ),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "blend");
  for (let t = 0; t < recipe.durationSec; t += 1 / 32) {
    if (valueAt(recipe.automation["incoming.vocals"], t) < 0.01) continue;
    assert.ok(valueAt(recipe.automation["outgoing.rest"], t) < 0.01, `old chords at ${t}`);
  }
});

test("a break in the beat only matters where the mix is", () => {
  const steady = analysis(120);
  const shift = (from: number, by: number) => (beat: number, k: number) =>
    k >= from ? beat + by : beat;
  const withBreakAt = (k: number) => ({ ...steady, beats: steady.beats.map(shift(k, 0.2)) });
  const plan = (outgoing: MixAnalysis, hasStems: boolean) =>
    planTransition({
      outgoing: track(outgoing, hasStems),
      incoming: track(analysis(120), hasStems),
      nowSec: 0,
    });
  for (const hasStems of [true, false]) {
    assert.equal(plan({ ...withBreakAt(100), gridConfidence: 0.2 }, hasStems).kind, "blend");
    const late = plan(withBreakAt(350), hasStems);
    const broken = steady.beats[350] ?? 0;
    const heardFrom = late.outgoingLoop?.startSec ?? late.outgoingStartSec;
    const heardUntil = late.outgoingLoop?.endSec ?? late.outgoingEndSec;
    assert.ok(heardUntil < broken || heardFrom >= broken, `${heardFrom} to ${heardUntil}`);
  }
});

test("a song that sings from its first bar starts at full gain over the outro", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120, { curves: singing([10, 170]) })),
    incoming: track(analysis(120, { curves: singing([0, 150]) })),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "blend");
  assert.equal(recipe.incomingStartSec, 0);
  assert.equal(valueAt(recipe.automation["incoming.gain"], 0.01), 1);
  assert.ok(recipe.outgoingStartSec >= 170);
});

test("songs without a gap play one after the other without stems, or at far tempos", () => {
  const curves = singing([0, 200]);
  for (const [bpm, hasStems] of [
    [120, false],
    [156, false],
    [156, true],
  ] as const) {
    const recipe = planTransition({
      outgoing: track(analysis(120, { curves }), hasStems),
      incoming: track(analysis(bpm, { curves }), hasStems),
      nowSec: 0,
    });
    assert.equal(recipe.kind, "gapless");
  }
});

test("a crossfade gets shorter to stay clear of the last line", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120, { curves: singing([10, 197]) })),
    incoming: track(analysis(156)),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "crossfade");
  assert.equal(recipe.durationSec, 4);
});

test("wallTimeForSource inverts incomingSourceTime", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120)),
    incoming: track(analysis(126)),
    nowSec: 0,
  });
  assert.equal(recipe.kind, "blend");
  for (const t of [0, 5, 23.9, 24, 27.3, 31.99, 32]) {
    assert.ok(
      Math.abs(wallTimeForSource(recipe, incomingSourceTime(recipe, t)) - t) < 1e-9,
      `t=${t}`,
    );
  }
});

test("a curve in source time has the same values as in wall time", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120), true),
    incoming: track(analysis(140), true),
    nowSec: 0,
  });
  const points = recipe.automation["incoming.low"];
  assert.ok(points);
  const curve = inSourceTime(points, recipe.incomingStartSec, recipe.rateSteps);
  for (let t = 0; t <= recipe.durationSec; t += 1 / 64) {
    const there = valueAt(curve, incomingSourceTime(recipe, t));
    assert.ok(Math.abs(there - valueAt(points, t)) < 1e-9, `t=${t}`);
  }
});

test("difference is exact at breakpoints", () => {
  const a: [number, number][] = [
    [0, 1],
    [4, 0],
  ];
  const b: [number, number][] = [
    [0, 0],
    [2, 1],
    [4, 1],
  ];
  const diff = difference(a, b);
  assert.deepEqual(
    diff.map(([t]) => t),
    [0, 2, 4],
  );
  assert.deepEqual(
    diff.map(([, v]) => v),
    [1, -0.5, -1],
  );
  assert.equal(valueAt(a, 1), 0.75);
  assert.equal(valueAt(a, 9), 0);
  assert.equal(valueAt(undefined, 3), 1);
});

test("equalPowerRamp is equal-power at the midpoint", () => {
  const down = equalPowerRamp(0, 8, 1, 0);
  const up = equalPowerRamp(0, 8, 0, 1);
  assert.equal(down.length, 9);
  assert.equal(down[0]?.[1], 1);
  assert.ok(Math.abs(down[8]?.[1] ?? 1) < 1e-12);
  assert.ok(Math.abs((down[4]?.[1] ?? 0) ** 2 + (up[4]?.[1] ?? 0) ** 2 - 1) < 1e-12);
});

test("camelot compatibility", () => {
  assert.ok(compatible("8A", "8A"));
  assert.ok(compatible("12A", "1A"));
  assert.ok(compatible("1B", "12B"));
  assert.ok(compatible("8A", "8B"));
  assert.ok(compatible("8A", "9A"));
  assert.ok(!compatible("8A", "10A"));
  assert.ok(!compatible("8A", "9B"));
});
