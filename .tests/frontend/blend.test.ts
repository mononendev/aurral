import assert from "node:assert/strict";
import { test } from "vite-plus/test";
import {
  mixOptions,
  normalizeQueueTrack,
  type QueueEntry,
} from "../../frontend/src/utils/audioQueue.ts";
import {
  addBands,
  limitPeaks,
  loopDeck,
  mixLayers,
  restoreOriginal,
  unrollLoop,
} from "../../frontend/src/utils/blendRender.ts";

const entry = (id: number, patch: Partial<QueueEntry> = {}): QueueEntry => ({
  ...normalizeQueueTrack({
    id: `t${id}`,
    src: `https://music.test/api/library/stream/${id}/${id * 10}`,
    libraryAlbumId: id,
    libraryTrackId: id * 10,
  }),
  entryId: `e${id}`,
  ...patch,
});

const state = { repeatMode: "off" } as const;

test("Blend transition needs Blend on, a full library track pair and a natural advance", () => {
  const a = entry(1);
  const b = entry(2);
  assert.deepEqual(mixOptions(state, a, b, false, true, 4), {
    startAt: 4,
    transition: {
      src: b.src,
      current: { albumId: "1", trackId: "10" },
      next: { albumId: "2", trackId: "20" },
    },
  });
  const off = { startAt: 0, transition: null };
  assert.deepEqual(mixOptions(state, a, b, false, false, 0), off);
  assert.deepEqual(mixOptions(state, a, b, true, true, 0), off);
  assert.deepEqual(mixOptions(state, a, null, false, true, 0), off);
  assert.deepEqual(mixOptions(state, a, entry(2, { src: "" }), false, true, 0), off);
  assert.deepEqual(mixOptions(state, a, entry(2, { libraryTrackId: null }), false, true, 0), off);
  assert.deepEqual(mixOptions(state, entry(1, { libraryAlbumId: null }), b, false, true, 0), off);
  for (const repeatMode of ["one", "smart"] as const) {
    assert.deepEqual(mixOptions({ ...state, repeatMode }, a, b, false, true, 0), off);
  }
  assert.deepEqual(mixOptions(state, entry(1, { isPreview: true }), b, false, true, 0), off);
  assert.deepEqual(mixOptions(state, a, entry(2, { isPreview: true }), false, true, 0), off);
  const set = { durationMs: 10 * 60_000 + 1 };
  assert.deepEqual(mixOptions(state, entry(1, set), b, false, true, 0), off);
  assert.deepEqual(mixOptions(state, a, entry(2, set), false, true, 0), off);
  assert.ok(mixOptions({ ...state, repeatMode: "all" }, a, b, false, true, 0).transition);
});

test("layer mix follows orig*rest + vocals*(vocals−rest) + drums*(drums−rest) and zero-pads", () => {
  const rate = 10;
  const ones = (n: number, v: number) => new Float32Array(n).fill(v);
  const deck = {
    orig: [ones(40, 1), ones(40, 1)],
    vocals: [ones(20, 0.5), ones(20, 0.5)],
    drums: [ones(20, 0.25), ones(20, 0.25)],
    stemsFromFrame: 10,
  };
  const gains = { rest: () => 0.5, vocals: () => 1, drums: () => 0 };
  const [left] = mixLayers(deck, rate, 8, 6, gains);
  // frames 8,9 have no stem: 0.5. frames 10..13 add 0.5*(1-0.5) and 0.25*(0-0.5).
  const inside = 0.5 + 0.5 * 0.5 + 0.25 * -0.5;
  assert.deepEqual(
    Array.from(left ?? [], (v) => Math.round(v * 1e6) / 1e6),
    [0.5, 0.5, inside, inside, inside, inside],
  );
  const [padded] = mixLayers(deck, rate, -2, 4, { ...gains, rest: () => 1 });
  assert.deepEqual(Array.from(padded ?? []), [0, 0, 1, 1]);
});

test("band split passes lows and highs through their own gain and sums the decks", () => {
  const rate = 48000;
  const frames = rate;
  const dc = [new Float32Array(frames).fill(1), new Float32Array(frames).fill(1)];
  const nyquist = [
    Float32Array.from({ length: frames }, (_, i) => (i % 2 ? -1 : 1)),
    Float32Array.from({ length: frames }, (_, i) => (i % 2 ? -1 : 1)),
  ];
  const out = [new Float32Array(frames), new Float32Array(frames)];
  addBands(
    out,
    dc,
    rate,
    () => 0,
    () => 1,
    0.5,
  );
  addBands(
    out,
    nyquist,
    rate,
    () => 1,
    () => 0,
    0.5,
  );
  const left = out[0];
  assert.ok(left);
  // After settling, DC is all low band (gain 1 * level .5) and the alternating tone is all high band.
  const settled = left.slice(frames - 4);
  assert.ok(Math.abs((settled[0] ?? 0) - 0.5 - 0.5 * (nyquist[0]?.[frames - 4] ?? 0)) < 0.01);
  assert.ok(Math.abs((settled[1] ?? 0) - 0.5 - 0.5 * (nyquist[0]?.[frames - 3] ?? 0)) < 0.01);
  const muted = [new Float32Array(frames), new Float32Array(frames)];
  addBands(
    muted,
    dc,
    rate,
    () => 1,
    () => 0,
    1,
  );
  assert.ok(Math.abs(muted[0]?.[frames - 1] ?? 1) < 0.01);
});

test("limitPeaks keeps a summed overlap under full scale without touching quiet audio", () => {
  const sampleRate = 48000;
  const frames = sampleRate;
  const tone = (amplitude: number) =>
    Float32Array.from(
      { length: frames },
      (_, i) => amplitude * Math.sin((2 * Math.PI * 440 * i) / sampleRate),
    );
  const loud = [tone(1), tone(1)];
  for (const channel of loud)
    for (let i = 20000; i < 24000; i++) channel[i] = (channel[i] ?? 0) * 2.1;
  limitPeaks(loud, sampleRate);
  const peak = Math.max(...loud.flatMap((channel) => Array.from(channel, Math.abs)));
  assert.ok(peak <= 0.981, `peak ${peak}`);
  assert.ok(Math.abs(loud[0]?.[100] ?? 0) > 0);

  const quiet = [tone(0.5), tone(0.5)];
  const before = quiet.map((channel) => channel.slice());
  limitPeaks(quiet, sampleRate);
  assert.deepEqual(quiet, before);
});

test("a loop repeats after the end or before the start, and the joins fade", () => {
  const ramp = Float32Array.from({ length: 40 }, (_, k) => k);
  const loop = { start: 10, end: 20, join: 20 };
  assert.deepEqual(
    [...unrollLoop(ramp, 0, 16, 20, { ...loop, repeats: "after" }, 1)],
    [16, 17, 18, 19, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 10, 11, 12, 13, 14, 15],
  );
  assert.deepEqual(
    [...unrollLoop(ramp, 0, -3, 20, { ...loop, join: 10, repeats: "before" }, 1)],
    [17, 18, 19, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 10, 11, 12, 13, 14, 15, 16],
  );
  // An older loop: the track goes on to 16, then repeats 2 to 6.
  assert.deepEqual(
    [...unrollLoop(ramp, 0, 13, 10, { start: 2, end: 6, join: 16, repeats: "after" }, 1)],
    [13, 14, 15, 2, 3, 4, 5, 2, 3, 4],
  );
  const joined = unrollLoop(ramp, 0, 10, 20, { ...loop, repeats: "after" }, 4);
  assert.deepEqual([...joined.slice(6, 11)], [16, 14.5, 13, 11.5, 10]);
});

test("a loop repeats the backing but not the voice", () => {
  const rate = 1;
  const channels = (value: (k: number) => number) =>
    [0, 1].map(() => Float32Array.from({ length: 30 }, (_, k) => value(k)));
  const voice = (k: number) => (k >= 8 && k < 14 ? 100 : 0);
  const deck = loopDeck(
    { orig: channels((k) => k + voice(k)), vocals: channels(voice), stemsFromFrame: 0 },
    0,
    20,
    { start: 6, end: 10, join: 10, repeats: "after" },
    0,
  );
  const [left] = mixLayers(deck, rate, 0, 20, { rest: () => 1, vocals: () => 1, drums: () => 1 });
  const backing = (k: number) => (k < 10 ? k : 6 + ((k - 6) % 4));
  assert.deepEqual(
    [...(left ?? [])],
    Array.from({ length: 20 }, (_, k) => backing(k) + voice(k)),
  );
});

test("the original sound comes back where the speed is normal", () => {
  const out = [new Float32Array(10), new Float32Array(10)];
  const original = [0, 1].map(() => new Float32Array(20).fill(1));
  restoreOriginal(out, original, 3, 0, 6, 2);
  assert.deepEqual([...(out[0] ?? [])], [1, 1, 1, 1, 1, 0.5, 0, 0, 0, 0]);
});
