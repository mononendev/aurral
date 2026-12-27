import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { useAudioQueue } from "../contexts/audioQueueContext";
import { PLAYER_SHORTCUTS } from "../hooks/usePlayerShortcuts.ts";
import { formatPlaybackTime } from "../utils/playbackTime";

const TICK_MS = 250;
const SEEK_KEY_OFFSETS: Partial<Record<string, number>> = {
  ArrowLeft: -5,
  ArrowDown: -5,
  ArrowRight: 5,
  ArrowUp: 5,
  PageDown: -30,
  PageUp: 30,
};

const IDLE_PROGRESS = { position: 0, buffered: 0, mixing: false };

function usePlaybackProgress() {
  const {
    isActive,
    isPlaying,
    isLoading,
    currentTrack,
    getPosition,
    getBufferedEnd,
    isMixing,
    subscribeSeek,
  } = useAudioQueue();
  const trackKey = currentTrack?.entryId ?? currentTrack?.id ?? null;
  const [progress, setProgress] = useState(IDLE_PROGRESS);
  const [prevActive, setPrevActive] = useState(isActive);
  if (prevActive !== isActive) {
    setPrevActive(isActive);
    if (!isActive) setProgress(IDLE_PROGRESS);
  }

  useEffect(() => {
    if (!isActive) return undefined;
    const tick = () => {
      const position = getPosition();
      const buffered = getBufferedEnd();
      const mixing = isMixing();
      setProgress((previous) =>
        previous.position === position &&
        previous.buffered === buffered &&
        previous.mixing === mixing
          ? previous
          : { position, buffered, mixing },
      );
    };
    const frameId = window.requestAnimationFrame(tick);
    const unsubscribeSeek = subscribeSeek(tick);
    if (!isPlaying && !isLoading) {
      return () => {
        window.cancelAnimationFrame(frameId);
        unsubscribeSeek();
      };
    }
    const interval = window.setInterval(tick, TICK_MS);
    return () => {
      window.cancelAnimationFrame(frameId);
      unsubscribeSeek();
      window.clearInterval(interval);
    };
  }, [
    getBufferedEnd,
    getPosition,
    isActive,
    isLoading,
    isMixing,
    isPlaying,
    subscribeSeek,
    trackKey,
  ]);

  const setPosition = (position: number) => setProgress((previous) => ({ ...previous, position }));
  return [progress, setPosition] as const;
}

function fraction(value: number, duration: number) {
  return duration > 0 ? Math.min(Math.max(value / duration, 0), 1) : 0;
}

type TrackKey = string | number | null;

interface ScrubState {
  trackKey: TrackKey;
  position: number | null;
  stop: () => void;
}

function resolveSeekKeyTarget(key: string, displayPosition: number, duration: number) {
  if (key === "Home") return 0;
  if (key === "End") return duration;
  const offset = SEEK_KEY_OFFSETS[key];
  return offset == null ? null : displayPosition + offset;
}

/** The gradient that rolls along the playback line while Blend mixes two tracks. */
function MixGlow({ mixing, isPlaying }: { mixing: boolean; isPlaying: boolean }) {
  return (
    <span
      className={`player-mix${mixing ? " is-mixing" : ""}${isPlaying ? " is-playing" : ""}`}
      aria-hidden="true"
    >
      <span className="player-mix__roll" />
    </span>
  );
}

function PlayerSeekBar({
  displayPosition,
  duration,
  progress,
  buffered,
  mixing,
  isPlaying,
  scrubbing,
  hoverRatio,
  input,
}: {
  displayPosition: number;
  duration: number;
  progress: number;
  buffered: number;
  mixing: boolean;
  isPlaying: boolean;
  scrubbing: boolean;
  hoverRatio: number | null;
  input: ReactNode;
}) {
  const previewRatio = scrubbing ? progress : hoverRatio;
  const className =
    "global-player__progress-wrap" +
    (isPlaying && !scrubbing ? " is-playing" : "") +
    (scrubbing ? " is-scrubbing" : "");

  return (
    <div
      className={className}
      style={{
        "--progress": progress,
        "--buffered": Math.max(fraction(buffered, duration), progress),
      }}
    >
      <span className="global-player__progress-time global-player__progress-time--current">
        {formatPlaybackTime(displayPosition)}
      </span>
      <span className="global-player__progress-rail" aria-hidden="true">
        <span className="global-player__progress-track">
          <span className="global-player__progress-buffered" />
          <span className="global-player__progress-fill" />
          <MixGlow mixing={mixing} isPlaying={isPlaying} />
        </span>
        {mixing ? <span className="player-mix__label player-mix__label--rail">Mixing</span> : null}
        <span className="global-player__progress-thumb" />
        {previewRatio != null && duration > 0 ? (
          <span
            className="global-player__progress-preview"
            style={{ left: `${previewRatio * 100}%` }}
          >
            {formatPlaybackTime(previewRatio * duration)}
          </span>
        ) : null}
      </span>
      {input}
      <span className="global-player__progress-time global-player__progress-time--duration">
        {formatPlaybackTime(duration)}
      </span>
    </div>
  );
}

interface PlayerSeekProps {
  variant: "sheet" | "bar";
}

export function PlayerSeek({ variant }: PlayerSeekProps) {
  const { duration, seek, isPlaying, currentTrack } = useAudioQueue();
  const [{ position, buffered, mixing }, setPosition] = usePlaybackProgress();
  const trackKey: TrackKey = currentTrack?.entryId ?? currentTrack?.id ?? null;
  const trackKeyRef = useRef(trackKey);
  const [scrub, setScrub] = useState<{ trackKey: TrackKey; position: number } | null>(null);
  const [hoverRatio, setHoverRatio] = useState<number | null>(null);
  const scrubRef = useRef<ScrubState | null>(null);
  const scrubPosition = scrub?.trackKey === trackKey ? scrub.position : null;

  useEffect(() => {
    trackKeyRef.current = trackKey;
  }, [trackKey]);

  useEffect(() => () => scrubRef.current?.stop(), []);

  const displayPosition = scrubPosition ?? position;
  const progress = fraction(displayPosition, duration);
  const clampPosition = (value: string | number) =>
    Math.min(Math.max(Number(value) || 0, 0), duration);

  const seekTo = (value: string | number) => {
    const nextPosition = clampPosition(value);
    seek(nextPosition);
    setPosition(nextPosition);
  };

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (!duration) return;
    if (scrubRef.current) {
      if (scrubRef.current.trackKey !== trackKey) return;
      scrubRef.current.position = clampPosition(event.currentTarget.value);
      setScrub({ trackKey, position: scrubRef.current.position });
      return;
    }
    seekTo(event.currentTarget.value);
  };

  const handlePointerDown = (event: ReactPointerEvent<HTMLInputElement>) => {
    if (!duration || scrubRef.current) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;
    const viewport = event.currentTarget.ownerDocument.defaultView ?? window;
    const finish = () => {
      const scrub = scrubRef.current;
      scrub?.stop();
      setScrub(null);
      if (scrub?.position != null && scrub.trackKey === trackKeyRef.current) seekTo(scrub.position);
    };
    const stop = () => {
      viewport.removeEventListener("pointerup", finish);
      viewport.removeEventListener("pointercancel", finish);
      scrubRef.current = null;
    };
    scrubRef.current = { position: null, stop, trackKey };
    viewport.addEventListener("pointerup", finish);
    viewport.addEventListener("pointercancel", finish);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLInputElement>) => {
    if (!duration || event.pointerType === "touch") return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (!rect.width) return;
    setHoverRatio(Math.min(Math.max((event.clientX - rect.left) / rect.width, 0), 1));
  };

  const handleKeyDown = (event: ReactKeyboardEvent<HTMLInputElement>) => {
    if (!duration) return;
    const target = resolveSeekKeyTarget(event.key, displayPosition, duration);
    if (target == null) return;
    event.preventDefault();
    seekTo(target);
  };

  const input = (className: string) => (
    <input
      type="range"
      min={0}
      max={duration || 0}
      step="any"
      value={Math.min(displayPosition, duration || 0)}
      onChange={handleChange}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerLeave={() => setHoverRatio(null)}
      onKeyDown={handleKeyDown}
      aria-label="Playback position"
      aria-keyshortcuts={PLAYER_SHORTCUTS.seek.keys}
      aria-valuetext={`${formatPlaybackTime(displayPosition)} of ${formatPlaybackTime(duration)}`}
      disabled={!duration}
      className={className}
    />
  );

  if (variant === "sheet") {
    return (
      <div className="now-playing__progress" style={{ "--progress": progress }}>
        <div className="now-playing__rail">
          <span className="now-playing__track" aria-hidden="true">
            <span className="now-playing__fill" />
            <MixGlow mixing={mixing} isPlaying={isPlaying} />
          </span>
          {input("now-playing__seek")}
        </div>
        <div className="now-playing__times">
          <span>{formatPlaybackTime(displayPosition)}</span>
          {mixing ? <span className="player-mix__label">Mixing</span> : null}
          <span>{formatPlaybackTime(duration)}</span>
        </div>
      </div>
    );
  }

  return (
    <PlayerSeekBar
      displayPosition={displayPosition}
      duration={duration}
      progress={progress}
      buffered={buffered}
      mixing={mixing}
      isPlaying={isPlaying}
      scrubbing={scrubPosition != null}
      hoverRatio={hoverRatio}
      input={input("global-player__progress")}
    />
  );
}

export function PlayerMiniProgress() {
  const { duration, isPlaying } = useAudioQueue();
  const [{ position, mixing }] = usePlaybackProgress();
  return (
    <span
      className={`global-player__mini-progress${isPlaying ? " is-playing" : ""}`}
      aria-hidden="true"
      style={{ "--progress": fraction(position, duration) }}
    >
      <span className="global-player__mini-progress-fill" />
      <MixGlow mixing={mixing} isPlaying={isPlaying} />
    </span>
  );
}
