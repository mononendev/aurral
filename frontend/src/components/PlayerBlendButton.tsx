import { useAudioQueue } from "../contexts/audioQueueContext.ts";
import { Blend } from "./icons.tsx";
import TooltipButton from "./TooltipButton.tsx";

export default function PlayerBlendButton({ className }: { className: string }) {
  const { blendAvailable, blendEnabled, setBlendEnabled } = useAudioQueue();
  if (!blendAvailable) return null;
  return (
    <TooltipButton
      tooltipPlacement="top"
      label={blendEnabled ? "Disable Blend transitions" : "Enable Blend transitions"}
      onClick={() => setBlendEnabled(!blendEnabled)}
      aria-pressed={blendEnabled}
      className={`${className} player-blend${blendEnabled ? " is-active" : ""}`}
    >
      <Blend aria-hidden="true" />
    </TooltipButton>
  );
}
