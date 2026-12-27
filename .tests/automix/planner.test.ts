import { test } from "vite-plus/test";
import assert from "node:assert/strict";

import type { MixAnalysis, MixCurves } from "../../lib/automix/analysis.ts";
import {
  difference,
  equalPowerRamp,
  incomingSourceTime,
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

test("key clash with stems keeps a long overlap in which only one harmony sounds", () => {
  const recipe = planTransition({
    outgoing: track(analysis(120), true),
    incoming: track(analysis(120, { key: { camelot: "3B", confidence: 0.9 } }), true),
    nowSec: 0,
  });
  assert.equal(recipe.usesStems, true);
  assert.equal(recipe.durationSec, 64 * 0.5);
  const handoverSec = 0.25 * recipe.durationSec;
  for (let t = 0; t <= 32; t += 1 / 64) {
    const out = valueAt(recipe.automation["outgoing.rest"], t);
    const inn = valueAt(recipe.automation["incoming.rest"], t);
    assert.ok(out < 0.01 || inn < 0.01 || Math.abs(t - handoverSec) <= 0.25, `harmony at ${t}`);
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
    outUntil: recipe.outgoingStartSec + lastOut,
    inFrom: incomingSourceTime(recipe, firstIn),
    together: (out: MixCurves, inn: MixCurves) =>
      times.filter(
        (t) =>
          level("outgoing", t) > 0.3 &&
          level("incoming", t) > 0.3 &&
          (out.vocals[Math.floor((recipe.outgoingStartSec + t) * 2)] ?? 0) > 0.1 &&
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
    for (const hasStems of [true, false]) {
      const recipe = planTransition({
        outgoing: track(analysis(120, { curves }), hasStems),
        incoming: track(analysis(120, { curves: singing([0, 199]) }), hasStems),
        nowSec: 0,
      });
      assert.equal(recipe.kind, "gapless");
    }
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

test("two songs without a gap in the singing play one after the other", () => {
  const curves = singing([0, 200]);
  for (const bpm of [120, 156]) {
    for (const hasStems of [true, false]) {
      const recipe = planTransition({
        outgoing: track(analysis(120, { curves }), hasStems),
        incoming: track(analysis(bpm, { curves }), hasStems),
        nowSec: 0,
      });
      assert.equal(recipe.kind, "gapless");
    }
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
