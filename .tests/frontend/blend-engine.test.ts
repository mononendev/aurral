import assert from "node:assert/strict";
import { afterEach, beforeEach, test, vi } from "vite-plus/test";
import { createAudioEngine } from "../../frontend/src/utils/audioEngine.ts";

vi.mock("../../frontend/src/utils/blendRender.ts", () => ({
  renderTransition: async () => ({ duration: 6 }),
}));

const ORIGIN = "https://aurral.test";
const track = (id: number) => `${ORIGIN}/api/library/stream/${id}/${id}`;
const transition = (id: number) => ({
  src: track(id + 1),
  current: { albumId: `${id}`, trackId: `${id}` },
  next: { albumId: `${id + 1}`, trackId: `${id + 1}` },
});

/** Tracks from 90 on are not analyzed yet. */
const mixInfo = (url: string) => {
  const mediaFileId = Number(url.split("/").at(-1));
  if (mediaFileId >= 90) return { status: "pending", mediaFileId };
  const analysis = {
    version: 1,
    analyzerVersion: "1.1.0-aac",
    source: { path: "/a.flac", size: 1, mtimeMs: 1, lossless: true, codec: "flac" },
    sampleRate: 48000,
    frames: 180 * 48000,
    durationSec: 180,
    bpm: null,
    gridConfidence: 0,
    beats: [],
    downbeats: [],
    key: null,
    phrases: [],
    curves: null,
  };
  return { status: "ready", mediaFileId, analysis, stems: null };
};

class FakeAudio extends EventTarget {
  src = "";
  preload = "";
  currentTime = 0;
  duration = 180;
  paused = true;
  ended = false;
  volume = 1;
  muted = false;
  readyState = 1;
  isConnected = true;
  playbackRate = 1;
  crossOrigin: string | null = null;
  buffered = { length: 0, start: () => 0, end: () => 0 };
  setAttribute() {}
  removeAttribute() {
    this.src = "";
  }
  load() {
    this.paused = true;
  }
  async play() {
    this.paused = false;
    this.dispatchEvent(new Event("loadedmetadata"));
    this.dispatchEvent(new Event("playing"));
  }
  pause() {
    this.paused = true;
  }
}

/** Starts only during a tap until a tap has started it once, like Safari on iOS. */
class TapContext {
  static created: TapContext[] = [];
  static tapping = false;
  static broken = false;
  state = "suspended";
  currentTime = 0;
  /** Offsets at which sources were started. */
  started: number[] = [];
  sampleRate = 48000;
  destination = {};
  onstatechange: (() => void) | null = null;
  private allowed = false;

  constructor() {
    TapContext.created.push(this);
  }
  setState(state: string) {
    if (this.state === state) return;
    this.state = state;
    this.onstatechange?.();
  }
  resume() {
    this.allowed ||= TapContext.tapping;
    if (!this.allowed || TapContext.broken) return new Promise<void>(() => {});
    this.setState("running");
    return Promise.resolve();
  }
  async suspend() {
    this.setState("suspended");
  }
  async close() {
    this.setState("closed");
  }
  createGain() {
    const gain = { value: 1, setValueAtTime() {}, linearRampToValueAtTime() {} };
    return { gain, connect: (next: unknown) => next, disconnect() {} };
  }
  createBufferSource() {
    return {
      connect: (next: unknown) => next,
      start: (_at: number, offset: number) => this.started.push(offset),
      stop() {},
      disconnect() {},
    };
  }
  async decodeAudioData() {
    return { duration: 180, sampleRate: 48000 };
  }
}

const page = { hidden: false, body: { append() {} } };

beforeEach(() => {
  vi.useFakeTimers();
  TapContext.created = [];
  TapContext.tapping = false;
  TapContext.broken = false;
  page.hidden = false;
  vi.stubGlobal("window", {
    location: { href: `${ORIGIN}/`, origin: ORIGIN },
    setInterval,
    clearInterval,
  });
  vi.stubGlobal("document", page);
  vi.stubGlobal("AudioContext", TapContext);
  vi.stubGlobal("fetch", (input: unknown) =>
    Promise.resolve(
      String(input).includes("/mix/tracks/")
        ? Response.json(mixInfo(String(input)))
        : new Response(new Uint8Array(8), { headers: { "content-type": "audio/mpeg" } }),
    ),
  );
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function setup() {
  const node = new FakeAudio();
  const engine = createAudioEngine(() => node as unknown as HTMLAudioElement);
  engine.setLeveling(false);
  engine.setBlend(true);
  const tap = async (action: () => void) => {
    TapContext.tapping = true;
    action();
    TapContext.tapping = false;
    await vi.advanceTimersByTimeAsync(0);
  };
  return { node, engine, tap };
}

test("a mix can start on the lock screen after a track that did not mix", async () => {
  const { node, engine, tap } = setup();
  await tap(() => engine.load({ src: track(1) }));
  assert.equal(node.paused, false);
  assert.equal(TapContext.created.length, 1);
  assert.equal(TapContext.created[0]?.state, "suspended");

  page.hidden = true;
  engine.load({ src: track(2), transition: transition(2) });
  await vi.advanceTimersByTimeAsync(0);
  assert.equal(TapContext.created.length, 1);
  assert.equal(TapContext.created[0]?.state, "running");
  assert.equal(node.src, "");
  assert.equal(engine.getSnapshot().isPlaying, true);
});

test("the tap that turns Blend on is enough for a mix on the lock screen", async () => {
  const { node, engine, tap } = setup();
  engine.setBlend(false);
  await tap(() => engine.load({ src: track(1) }));
  assert.equal(TapContext.created.length, 0);
  await tap(() => engine.unlockBlend());
  page.hidden = true;
  engine.load({ src: track(2), transition: transition(2) });
  await vi.advanceTimersByTimeAsync(0);
  assert.equal(node.src, "");
  assert.equal(engine.getSnapshot().isPlaying, true);
});

test("a track streams at once when it or the next one has no analysis", async () => {
  const { node, engine, tap } = setup();
  for (const id of [89, 90]) {
    await tap(() => engine.load({ src: track(id), transition: transition(id) }));
    assert.equal(node.src, track(id));
    assert.equal(engine.getSnapshot().isPlaying, true);
  }
});

test("a track streams when the phone refuses to start the mix", async () => {
  const { node, engine, tap } = setup();
  engine.load({ src: track(1), transition: transition(1) });
  await vi.advanceTimersByTimeAsync(3000);
  assert.equal(node.src, track(1));
  assert.equal(engine.getSnapshot().isPlaying, true);

  // One refusal is enough: the next tracks start without that wait, until a tap allows the mix again.
  engine.load({ src: track(2), transition: transition(2) });
  assert.equal(node.src, track(2));
  await tap(() => engine.load({ src: track(3) }));
  engine.load({ src: track(4), transition: transition(4) });
  await vi.advanceTimersByTimeAsync(0);
  assert.equal(node.src, "");
});

test("an interrupted mix carries on as a stream at the same position", async () => {
  const { node, engine, tap } = setup();
  await tap(() => engine.load({ src: track(1), transition: transition(1) }));
  const [context] = TapContext.created;
  assert.ok(context);
  context.currentTime = 42;
  page.hidden = true;
  context.setState("interrupted");
  await vi.advanceTimersByTimeAsync(0);
  assert.equal(node.src, track(1));
  assert.equal(node.currentTime, 42);
  assert.equal(engine.getSnapshot().isPlaying, true);

  // The next track must not wait for a context that a locked phone took away.
  engine.load({ src: track(2), transition: transition(2) });
  assert.equal(node.src, track(2));

  page.hidden = false;
  engine.load({ src: track(3), transition: transition(3) });
  await vi.advanceTimersByTimeAsync(0);
  assert.equal(node.src, "");
  assert.equal(engine.getSnapshot().isPlaying, true);
});

test("reports the overlap of two tracks across the handoff and drops it on a seek", async () => {
  const { engine, tap } = setup();
  const listen = async (from: number, to: number) => {
    const mixing: number[] = [];
    for (let second = from; second <= to; second += 1) {
      context.currentTime = second;
      await vi.advanceTimersByTimeAsync(100);
      if (engine.isMixing()) mixing.push(second);
    }
    return mixing;
  };
  let handoffs = 0;
  const onEnd = () => {
    handoffs += 1;
    engine.load({ src: track(2), transition: transition(2), onEnd: () => {} });
  };
  await tap(() => engine.load({ src: track(1), transition: transition(1), onEnd }));
  const context = TapContext.created[0]!;
  await vi.dynamicImportSettled();
  await vi.advanceTimersByTimeAsync(0);

  const mixing = await listen(100, 200);
  assert.equal(handoffs, 1);
  assert.ok(mixing.length > 1);
  assert.equal(mixing.at(-1)! - mixing[0]!, mixing.length - 1);
  assert.equal(engine.isMixing(), false);

  await vi.advanceTimersByTimeAsync(0);
  for (let second = 201; !engine.isMixing() && second < 400; second += 1) {
    context.currentTime = second;
  }
  assert.equal(engine.isMixing(), true);
  engine.seek(10);
  assert.equal(engine.isMixing(), false);
});

test("a seek to the very end still leaves something to end", async () => {
  // Safari never reports the end of a source that starts at the end of its buffer.
  const { engine, tap } = setup();
  await tap(() => engine.load({ src: track(1), transition: transition(1) }));
  engine.seek(180);
  const offset = TapContext.created[0]?.started.at(-1) ?? 0;
  assert.ok(offset > 179 && offset < 180, `started at ${offset}`);
});

test("pausing and playing a mix keeps the mix", async () => {
  const { node, engine, tap } = setup();
  await tap(() => engine.load({ src: track(1), transition: transition(1) }));
  engine.pause();
  await vi.advanceTimersByTimeAsync(0);
  assert.equal(TapContext.created[0]?.state, "suspended");
  assert.equal(node.src, "");
  engine.play();
  await vi.advanceTimersByTimeAsync(0);
  assert.equal(TapContext.created[0]?.state, "running");
  assert.equal(node.src, "");
  assert.equal(engine.getSnapshot().isPlaying, true);
});

test("a mix that cannot start again after a pause streams instead", async () => {
  const { node, engine, tap } = setup();
  await tap(() => engine.load({ src: track(1), transition: transition(1) }));
  engine.pause();
  await vi.advanceTimersByTimeAsync(0);
  TapContext.broken = true;
  engine.play();
  await vi.advanceTimersByTimeAsync(3000);
  assert.equal(node.src, track(1));
  assert.equal(engine.getSnapshot().isPlaying, true);
});
