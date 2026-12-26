import assert from "node:assert/strict";
import { afterEach, beforeEach, test, vi } from "vite-plus/test";
import { createAudioEngine } from "../../frontend/src/utils/audioEngine.ts";

const ORIGIN = "https://aurral.test";
const track = (id: number) => `${ORIGIN}/api/library/stream/${id}/${id}`;
const transition = (id: number) => ({
  src: track(id + 1),
  current: { albumId: `${id}`, trackId: `${id}` },
  next: { albumId: `${id + 1}`, trackId: `${id + 1}` },
});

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
    const node = { gain: { value: 1 }, connect: (next: unknown) => next, disconnect() {} };
    return node;
  }
  createBufferSource() {
    return { connect: (next: unknown) => next, start() {}, stop() {}, disconnect() {} };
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
        ? Response.json({ status: "pending", mediaFileId: 1 })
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

test("a track streams when the phone refuses to start the mix", async () => {
  const { node, engine } = setup();
  engine.load({ src: track(1), transition: transition(1) });
  await vi.advanceTimersByTimeAsync(3000);
  assert.equal(node.src, track(1));
  assert.equal(engine.getSnapshot().isPlaying, true);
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
