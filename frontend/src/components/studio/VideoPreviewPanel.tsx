import { Download, Film, Lock, Pause, Play, ShieldCheck, Volume2, VolumeX } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn, formatTimecode } from "@/lib/utils";
import type { ChunkInfo, JobInfo, SegmentInfo } from "@/types/studio";

interface VideoPreviewPanelProps {
  job: JobInfo;
  chunks?: ChunkInfo[];
  activeChunk: ChunkInfo | null;
  activeSegment: SegmentInfo | null;
  engineUrl: string;
  isLiveJob: boolean;
  playheadSec: number;
  isPlaying: boolean;
  muteMuxedAudio: boolean;
  previewCacheBust: number;
  onSelectChunk?: (chunkIdx: number) => void;
  onPlayheadChange: (sec: number) => void;
  onPlayingChange: (playing: boolean) => void;
}

export function VideoPreviewPanel({
  job,
  chunks = [],
  activeChunk,
  activeSegment,
  engineUrl,
  isLiveJob,
  playheadSec,
  isPlaying,
  muteMuxedAudio,
  previewCacheBust,
  onSelectChunk,
  onPlayheadChange,
  onPlayingChange,
}: VideoPreviewPanelProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const origAudioRef = useRef<HTMLAudioElement | null>(null);
  const [abMode, setAbMode] = useState<"dubbed" | "original">("dubbed");

  const previewSrc =
    isLiveJob && activeChunk
      ? `${engineUrl}/jobs/${job.id}/chunks/${activeChunk.chunk_index}/preview?v=${previewCacheBust}`
      : null;

  const canAbCompare =
    isLiveJob && Boolean(activeChunk?.audio_path) && Boolean(activeChunk?.dubbed_audio_path);
  const useOriginalTrack = canAbCompare && abMode === "original";
  const origAudioSrc =
    useOriginalTrack && activeChunk
      ? `${engineUrl}/jobs/${job.id}/chunks/${activeChunk.chunk_index}/stems/audio?v=${previewCacheBust}`
      : null;

  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    el.muted = muteMuxedAudio || useOriginalTrack;
  }, [muteMuxedAudio, useOriginalTrack, previewSrc]);

  useEffect(() => {
    const el = videoRef.current;
    if (!el || !activeChunk) return;
    const localTime = Math.max(0, playheadSec - activeChunk.start_sec);
    if (Math.abs(el.currentTime - localTime) > 0.35) {
      el.currentTime = localTime;
    }
    const origEl = origAudioRef.current;
    if (origEl && Math.abs(origEl.currentTime - localTime) > 0.35) {
      origEl.currentTime = localTime;
    }
  }, [playheadSec, activeChunk]);

  useEffect(() => {
    const el = videoRef.current;
    const origEl = origAudioRef.current;
    if (el) {
      if (isPlaying && el.paused) {
        void el.play().catch(() => undefined);
      } else if (!isPlaying && !el.paused) {
        el.pause();
      }
    }
    if (origEl) {
      origEl.muted = muteMuxedAudio || !useOriginalTrack;
      if (useOriginalTrack && !muteMuxedAudio && isPlaying && origEl.paused) {
        void origEl.play().catch(() => undefined);
      } else if ((!useOriginalTrack || muteMuxedAudio || !isPlaying) && !origEl.paused) {
        origEl.pause();
      }
    }
  }, [isPlaying, useOriginalTrack, muteMuxedAudio]);

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) {
      onPlayingChange(!isPlaying);
      return;
    }
    if (el.paused) {
      void el.play();
      onPlayingChange(true);
    } else {
      el.pause();
      onPlayingChange(false);
    }
  };

  return (
    <Card className="flex h-full flex-col overflow-hidden">
      <CardHeader className="flex-wrap gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Film className="h-3.5 w-3.5 shrink-0 text-[#06B6D4]" />
          <CardTitle>Cinema Monitor</CardTitle>
          <span className="font-mono text-[10px] text-[#94A3B8] tabular-nums">
            {job.width || 1920}x{job.height || 1080} · {job.fps || 24} fps
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {muteMuxedAudio && (
            <Badge variant="amber">
              <VolumeX className="h-3 w-3" />
              Stem Solo/Mute
            </Badge>
          )}
          {activeChunk?.rendered_video_path && (
            <Badge variant="default">Dubbed Ready</Badge>
          )}
          <Badge variant="emerald">
            <ShieldCheck className="h-3 w-3" />
            -c:v copy 4K
          </Badge>
          {isLiveJob && job.status === "completed" && (
            <a
              href={`${engineUrl}/jobs/${job.id}/output`}
              download="final_master_dubbed.mp4"
              target="_blank"
              rel="noreferrer"
              className="inline-flex h-6 items-center gap-1 rounded-[4px] border border-[#06B6D4]/60 bg-[#06B6D4]/20 px-2 text-[10px] font-semibold uppercase tracking-[0.04em] text-[#4CD7F6] hover:bg-[#06B6D4]/30 transition-colors"
            >
              <Download className="h-3 w-3" />
              Export Master
            </a>
          )}
        </div>
      </CardHeader>

      {/* Scene-Aware Chunk Selector Strip */}
      {chunks.length > 0 && (
        <div className="flex items-center justify-between gap-2 border-b border-[#242933] bg-[#0B0D10]/80 px-2.5 py-1.5">
          <div className="flex items-center gap-1.5 overflow-x-auto">
            {chunks.map((chunk) => {
              const active = chunk.chunk_index === activeChunk?.chunk_index;
              return (
                <button
                  key={chunk.chunk_index}
                  type="button"
                  onClick={() => onSelectChunk?.(chunk.chunk_index)}
                  className={cn(
                    "whitespace-nowrap rounded-[3px] border px-2 py-0.5 font-mono text-[10px] transition-all cursor-pointer tabular-nums",
                    active
                      ? "border-[#06B6D4] bg-[#06B6D4]/20 text-[#4CD7F6] glow-cyan"
                      : "border-[#242933] bg-[#13171E] text-[#94A3B8] hover:border-[#3D494C] hover:text-[#E1E2EB]"
                  )}
                >
                  Chunk {String(chunk.chunk_index + 1).padStart(2, "0")} · {formatTimecode(chunk.start_sec)}
                </button>
              );
            })}
          </div>
          <span className="hidden sm:inline font-mono text-[10px] text-[#64748B] tabular-nums">
            #{String((activeChunk?.chunk_index ?? 0) + 1).padStart(2, "0")} ACTIVE
          </span>
        </div>
      )}

      <CardContent className="flex flex-1 flex-col gap-2.5 p-2.5">
        {origAudioSrc && (
          <audio ref={origAudioRef} src={origAudioSrc} preload="metadata" />
        )}

        <div className="relative aspect-video w-full overflow-hidden rounded-[4px] border border-[#242933] bg-[#0B0D10] flex items-center justify-center">
          {previewSrc ? (
            <video
              ref={videoRef}
              key={previewSrc}
              src={previewSrc}
              muted={muteMuxedAudio || useOriginalTrack}
              className="h-full w-full object-contain"
              onTimeUpdate={(e) => {
                if (activeChunk) {
                  onPlayheadChange(activeChunk.start_sec + e.currentTarget.currentTime);
                }
              }}
              onPlay={() => onPlayingChange(true)}
              onPause={() => onPlayingChange(false)}
              onEnded={() => onPlayingChange(false)}
              controls={false}
            />
          ) : (
            <div className="flex flex-col items-center gap-2 px-6 text-center">
              <div className="rounded-[6px] border border-[#06B6D4]/40 bg-[#06B6D4]/10 p-3 text-[#4CD7F6] glow-cyan">
                <Film className="h-6 w-6" />
              </div>
              <p className="text-xs font-medium text-[#E1E2EB]">
                {activeChunk
                  ? `Chunk #${activeChunk.chunk_index + 1} Ready (${formatTimecode(activeChunk.start_sec)} – ${formatTimecode(activeChunk.end_sec)})`
                  : "Open a local video to stream Chunk #1 preview"}
              </p>
              <p className="max-w-md text-[11px] text-[#64748B]">
                Zero-upload native filesystem path handling via Tauri v2 + HTTP byte-range chunk streaming.
              </p>
            </div>
          )}

          {/* Top-Left Timecode HUD */}
          <div className="pointer-events-none absolute top-2.5 left-2.5 rounded-[3px] border border-[#242933] bg-[#0B0D10]/90 px-2 py-0.5 backdrop-blur-sm">
            <span className="font-mono text-xs font-semibold text-[#4CD7F6] tabular-nums">
              {formatTimecode(playheadSec)}
            </span>
            <span className="ml-1.5 font-mono text-[11px] text-[#94A3B8] tabular-nums">
              / {formatTimecode(job.duration_sec)}
            </span>
          </div>

          {/* Top-Right A/B Original vs Dubbed Switcher */}
          <div className="absolute top-2.5 right-2.5 flex items-center rounded-full border border-[#242933] bg-[#0B0D10]/90 p-0.5 backdrop-blur-sm">
            <button
              type="button"
              onClick={() => setAbMode("original")}
              title={canAbCompare ? "Audition Original Audio" : "Available after dubbed mix renders"}
              className={cn(
                "rounded-full px-2 py-0.5 text-[10px] font-medium uppercase tracking-[0.04em] transition-colors cursor-pointer",
                abMode === "original"
                  ? "bg-[#181C24] text-[#FFB95F] border border-[#F59E0B]/50"
                  : "text-[#94A3B8] hover:text-[#E1E2EB]"
              )}
            >
              Original
            </button>
            <button
              type="button"
              onClick={() => setAbMode("dubbed")}
              className={cn(
                "rounded-full px-2 py-0.5 text-[10px] font-medium uppercase tracking-[0.04em] transition-colors cursor-pointer",
                abMode === "dubbed"
                  ? "bg-[#06B6D4] text-[#0B0D10] font-semibold"
                  : "text-[#94A3B8] hover:text-[#E1E2EB]"
              )}
            >
              Dubbed
            </button>
          </div>

          {/* Bottom Acoustic Gate HUD */}
          {activeSegment && (
            <div className="pointer-events-none absolute bottom-2.5 left-2.5 right-2.5 flex items-center justify-between gap-2">
              {activeSegment.skip_dub ? (
                <Badge
                  variant={activeSegment.segment_type === "sfx" ? "violet" : "amber"}
                  className="backdrop-blur-md"
                >
                  <Lock className="h-3 w-3" />
                  LOCKED ({activeSegment.segment_type.toUpperCase()}) — Original Audio Preserved
                </Badge>
              ) : (
                <Badge variant="emerald" className="backdrop-blur-md">
                  <Volume2 className="h-3 w-3" />
                  {activeSegment.speaker_label} · Replaceable Dialogue
                </Badge>
              )}
            </div>
          )}
        </div>

        {/* Fairlight Compact Transport Footer */}
        <div className="flex items-center justify-between gap-3 rounded-[4px] border border-[#242933] bg-[#181C24] px-2.5 py-1.5">
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant={isPlaying ? "secondary" : "default"}
              onClick={togglePlay}
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {isPlaying ? "Pause" : "Play"}
            </Button>
            <span className="font-mono text-[11px] font-medium text-[#4CD7F6] tabular-nums">
              {formatTimecode(playheadSec)}
            </span>
          </div>

          <input
            type="range"
            min={0}
            max={Math.max(1, job.duration_sec)}
            step={0.1}
            value={playheadSec}
            onChange={(e) => onPlayheadChange(parseFloat(e.target.value))}
            aria-label="Timeline playhead scrubber"
            className="h-1 flex-1 accent-[#06B6D4] cursor-pointer"
          />

          <span className="font-mono text-[10px] uppercase tracking-[0.05em] text-[#94A3B8] tabular-nums">
            Chunk #{(activeChunk?.chunk_index ?? 0) + 1}
          </span>
        </div>
      </CardContent>
    </Card>
  );
}
