import { planTransition, type TrackMix } from "../../../lib/automix/planner.ts";
import { MAX_WORDS_SEC, type TransitionRecipe } from "../../../lib/automix/automation.ts";
import {
  canBlend,
  decodeStemWindow,
  fetchMixInfo,
  incomingRun,
  losslessSrc,
  outgoingRun,
  playedWindow,
  SPLICE_SEC,
  stemsAllowed,
  type MixInfo,
  type MixTrackRef,
} from "./blendAssets.ts";
import type { DeckAudio } from "./blendRender.ts";
import { decodeTrack } from "./smartRepeat/prepare.ts";

export type { MixTrackRef } from "./blendAssets.ts";

export type Transition = { src: string; current: MixTrackRef; next: MixTrackRef };

/** The mix info is awaited before playback starts, so a slow server must not stall it. */
const START_INFO_WAIT_MS = 1500;
/** The renderer pulls in the stretch WASM, so it loads when the first overlap is rendered. */
const loadRenderer = () => import("./blendRender.ts");

if (import.meta.env.DEV && typeof window !== "undefined") void loadRenderer();

/** iOS leaves `resume()` pending when it refuses to start audio, so a start has to be bounded. */
const START_CONTEXT_WAIT_MS = 3000;

/** The browser did not let the mix make sound, so nothing but a tap will change that. */
export class AudioRefused extends Error {}

async function startContext(context: AudioContext) {
  await Promise.race([
    context.resume(),
    new Promise((done) => setTimeout(done, START_CONTEXT_WAIT_MS)),
  ]);
  if (context.state !== "running") throw new AudioRefused("The audio output did not start");
}

/** Leveling gain that may arrive after decoding; `node` is whichever gain node plays the deck. */
type Leveler = { gain: number; node?: GainNode; ready: Promise<void> };

/** The renderer reads a little of a stem around the played window: a warm-up, and words next to a loop. */
const STEM_MARGIN_SEC = MAX_WORDS_SEC + 2;

/** A render waits this long for loudness before it uses unity gain. */
const LEVEL_WAIT_MS = 1500;

type Decoded = {
  src: string;
  decodedSrc: string;
  level: Leveler;
  buffer: AudioBuffer;
  transcoded: boolean;
  info: MixInfo | null;
};

type Deck = Decoded & {
  origin: number;
  source: AudioBufferSourceNode;
};

/** WebKit never ends a source that starts at the end of its buffer, so the queue would stop there. */
const playableOffset = (buffer: AudioBuffer, offset: number) =>
  Math.min(offset, Math.max(0, buffer.duration - 0.01));

const startSignal = (signal: AbortSignal) =>
  AbortSignal.any([signal, AbortSignal.timeout(START_INFO_WAIT_MS)]);

export type BlendPlayback = ReturnType<typeof createBlendPlayback>;

export function createBlendPlayback(
  context: AudioContext,
  onTime: (time: number) => void,
  onEnd: () => void,
  onInterrupted: () => void,
  canTranscode = false,
) {
  const master = context.createGain();
  master.connect(context.destination);
  const sources = new Set<AudioBufferSourceNode>();
  let current: Deck | undefined;
  let incoming: Deck | undefined;
  let midpoint = Infinity;
  /** The next overlap can be scheduled while the last one still sounds. */
  let overlaps: { from: number; to: number }[] = [];
  let task = new AbortController();
  let planned: Transition | undefined;
  let following: Decoded | undefined;
  let handedOff: Deck | undefined;
  let pendingSeek: number | undefined;
  let paused = false;
  let wantsPlay = true;
  let epoch = 0;
  /** A pause can arrive while the context is still starting. */
  const isWanted = () => wantsPlay;
  /** Stays at the end of a track that keeps sounding there, because a mix repeats its last bars. */
  const position = () =>
    current
      ? Math.min(current.buffer.duration, Math.max(0, context.currentTime - current.origin))
      : 0;

  function schedule(buffer: AudioBuffer, at: number, offset: number, level?: Leveler, fadeIn = 0) {
    const source = context.createBufferSource();
    const gain = context.createGain();
    gain.gain.value = level?.gain ?? 1;
    if (level) level.node = gain;
    source.buffer = buffer;
    if (fadeIn > 0) {
      const fade = context.createGain();
      fade.gain.setValueAtTime(0, at);
      fade.gain.linearRampToValueAtTime(1, at + fadeIn);
      source.connect(fade).connect(gain);
    } else source.connect(gain);
    gain.connect(master);
    sources.add(source);
    source.onended = () => {
      sources.delete(source);
      if (current?.source === source && !incoming && !task.signal.aborted) onEnd();
    };
    source.start(at, offset);
    return source;
  }

  function stop() {
    epoch += 1;
    for (const source of sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    sources.clear();
    incoming = undefined;
    midpoint = Infinity;
    overlaps = [];
  }

  async function windowStems(
    deck: Decoded,
    info: MixInfo,
    [playedFrom, playedTo]: [number, number],
    signal: AbortSignal,
  ): Promise<DeckAudio> {
    const { stems } = info;
    if (!stems) throw new Error("Track has no stems");
    const fromSec = playedFrom - STEM_MARGIN_SEC;
    const toSec = playedTo + STEM_MARGIN_SEC;
    // One at a time: a decoded stem is as large as the track, and phones kill a page that holds many.
    const vocals = await decodeStemWindow(context, stems.vocalsUrl, fromSec, toSec, signal);
    const drums = await decodeStemWindow(context, stems.drumsUrl, fromSec, toSec, signal);
    return {
      buffer: deck.buffer,
      vocals: vocals.buffer,
      drums: drums.buffer,
      stemsFrom: vocals.from,
    };
  }

  async function renderRecipe(
    out: Deck,
    inn: Decoded,
    outInfo: MixInfo | null,
    innInfo: MixInfo | null,
    recipe: TransitionRecipe,
    signal: AbortSignal,
  ) {
    const { renderTransition } = await loadRenderer();
    let a: DeckAudio = { buffer: out.buffer };
    let b: DeckAudio = { buffer: inn.buffer };
    if (recipe.usesStems && outInfo && innInfo) {
      a = await windowStems(out, outInfo, playedWindow(outgoingRun(recipe)), signal);
      b = await windowStems(inn, innInfo, playedWindow(incomingRun(recipe)), signal);
    }
    await Promise.all(
      [out, inn].map((deck) =>
        Promise.race([deck.level.ready, new Promise((done) => setTimeout(done, LEVEL_WAIT_MS))]),
      ),
    );
    return renderTransition(context, a, b, recipe, out.level.gain, inn.level.gain, signal);
  }

  async function renderBest(
    out: Deck,
    inn: Decoded,
    outInfo: MixInfo | null,
    innInfo: MixInfo | null,
    signal: AbortSignal,
  ) {
    const stemmed =
      stemsAllowed(outInfo, out.decodedSrc, out.transcoded) &&
      stemsAllowed(innInfo, inn.decodedSrc, inn.transcoded);
    const mixOf = (deck: Decoded, info: MixInfo | null, hasStems: boolean): TrackMix => ({
      analysis: info?.analysis ?? null,
      durationSec: deck.buffer.duration,
      hasStems,
    });
    for (const hasStems of stemmed ? [true, false] : [false]) {
      const recipe = planTransition({
        outgoing: mixOf(out, outInfo, hasStems),
        incoming: mixOf(inn, innInfo, hasStems),
        nowSec: position(),
      });
      if (recipe.kind === "gapless") return null;
      const mix = await renderRecipe(out, inn, outInfo, innInfo, recipe, signal).catch(() => null);
      if (signal.aborted) return null;
      if (mix) return { recipe, mix };
    }
    return null;
  }

  async function prepareOverlap(signal: AbortSignal) {
    const out = current;
    const inn = following;
    const plan = planned;
    if (!out || !inn || !plan) return;
    const stamp = epoch;
    const stale = () => signal.aborted || stamp !== epoch || current !== out;
    const [outInfo, innInfo] = await Promise.all([
      out.info ?? fetchMixInfo(plan.current, signal),
      inn.info ?? fetchMixInfo(plan.next, signal),
    ]);
    if (stale()) return;
    const best = await renderBest(out, inn, outInfo, innInfo, signal);
    if (!best || stale()) return;
    const { recipe, mix } = best;
    if (position() >= recipe.outgoingStartSec - 0.25) return;
    const at = out.origin + recipe.outgoingStartSec;
    const length = recipe.durationSec;
    out.source.stop(at);
    schedule(mix, at, 0);
    incoming = {
      ...inn,
      origin: at + length - recipe.incomingEndSec,
      source: schedule(inn.buffer, at + length, recipe.incomingEndSec, inn.level, SPLICE_SEC),
    };
    midpoint = at + recipe.switchAtSec;
    overlaps = overlaps.filter(({ to }) => to > context.currentTime);
    overlaps.push({ from: at, to: at + length });
  }

  function takeSeek(fallback: number) {
    const target = pendingSeek ?? fallback;
    pendingSeek = undefined;
    return target;
  }

  context.onstatechange = () => {
    if (current && !paused && context.state !== "running") onInterrupted();
  };

  const timer = window.setInterval(() => {
    if (!current || paused) return;
    if (incoming && context.currentTime >= midpoint) {
      current = incoming;
      handedOff = incoming;
      incoming = undefined;
      midpoint = Infinity;
      onEnd();
    } else onTime(position());
  }, 100);

  async function decode(
    src: string,
    ref: MixTrackRef | undefined,
    signal: AbortSignal,
    level: Promise<number>,
  ): Promise<Decoded> {
    const levelState: Leveler = { gain: 1, ready: Promise.resolve() };
    levelState.ready = level.then(
      (gain) => {
        levelState.gain = gain;
        if (levelState.node) levelState.node.gain.value = gain;
      },
      () => {},
    );
    const info = ref ? await fetchMixInfo(ref, signal) : null;
    signal.throwIfAborted();
    const lossy = info?.stems && info.analysis && !info.analysis.source.lossless;
    let decodedSrc = lossy ? losslessSrc(src) : src;
    let result: Awaited<ReturnType<typeof decodeTrack>>;
    try {
      result = await decodeTrack(context, decodedSrc, signal, canTranscode);
    } catch (error) {
      if (signal.aborted || decodedSrc === src) throw error;
      decodedSrc = src;
      result = await decodeTrack(context, src, signal, canTranscode);
    }
    signal.throwIfAborted();
    if (!result) throw new Error("Could not decode track");
    return { src, decodedSrc, level: levelState, info, ...result };
  }

  return {
    position,
    get duration() {
      return current?.buffer.duration ?? 0;
    },
    /** True when `src` is the deck a blend just handed over to, so it keeps playing as is. */
    canKeep(src: string) {
      return current !== undefined && current === handedOff && current.src === src;
    },
    get next() {
      return planned?.src;
    },
    /** True while two tracks sound together. */
    get mixing() {
      const now = context.currentTime;
      return overlaps.some(({ from, to }) => now >= from && now < to);
    },
    setVolume(level: number) {
      master.gain.value = level;
    },
    async load(
      src: string,
      offset: number,
      transition: Transition | null,
      level: Promise<number>,
      nextLevel: Promise<number>,
      handoff: boolean,
    ) {
      task.abort();
      task = new AbortController();
      const { signal } = task;
      planned = transition ?? undefined;
      const reusable = following?.src === src ? following : undefined;
      following = undefined;
      const keep = handoff && current !== undefined && current === handedOff;
      handedOff = undefined;
      pendingSeek = undefined;
      paused = false;
      wantsPlay = true;
      if (!keep) {
        stop();
        current = undefined;
        const decoded = async () => {
          if (
            transition &&
            !(await canBlend(transition.current, transition.next, startSignal(signal)))
          )
            throw new Error("Nothing to blend");
          return reusable ?? decode(src, transition?.current, signal, level);
        };
        const [track] = await Promise.all([decoded(), startContext(context)]);
        signal.throwIfAborted();
        const start = playableOffset(track.buffer, takeSeek(offset));
        const at = context.currentTime;
        current = {
          ...track,
          origin: at - start,
          source: schedule(track.buffer, at, start, track.level),
        };
      }
      if (!transition) return;
      void canBlend(transition.current, transition.next, signal)
        .then((ready) => {
          if (!ready) throw new Error("Nothing to blend");
          return decode(transition.src, transition.next, signal, nextLevel);
        })
        .then((track) => {
          if (signal.aborted) return;
          following = track;
          return prepareOverlap(signal);
        })
        .catch(() => {});
    },
    pause() {
      wantsPlay = false;
      paused = true;
      void context.suspend();
    },
    async play() {
      wantsPlay = true;
      await startContext(context);
      if (isWanted()) paused = false;
      else void context.suspend();
    },
    seek(offset: number) {
      if (!current) {
        pendingSeek = offset;
        return;
      }
      stop();
      const at = context.currentTime;
      const start = playableOffset(current.buffer, offset);
      current.origin = at - start;
      current.source = schedule(current.buffer, at, start, current.level);
      void prepareOverlap(task.signal).catch(() => {});
    },
    close() {
      task.abort();
      stop();
      window.clearInterval(timer);
      master.disconnect();
      context.onstatechange = null;
      void context.suspend().catch(() => {});
    },
  };
}
