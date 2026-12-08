import { Download, Film, Lock, Pause, Play, ShieldCheck, UploadCloud, Volume2, VolumeX } from "lucide-react";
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
  localPreviewUrl?: string | null;
  finalMasterReady?: boolean;
  viewMode: "master" | "chunk";
  playheadSec: number;
  isPlaying: boolean;
  muteMuxedAudio: boolean;
  previewCacheBust: number;
  onSelectMasterView?: () => void;
  onSelectChunk?: (chunkIdx: number) => void;
  onPlayheadChange: (sec: number) => void;
  onPlayingChange: (playing: boolean) => void;
  onRequestBrowse?: () => void;
}

export function VideoPreviewPanel({
  job,
  chunks = [],
  activeChunk,
  activeSegment,
  engineUrl,
  isLiveJob,
  localPreviewUrl = null,
  finalMasterReady = false,
  viewMode,
  playheadSec,
  isPlaying,
  muteMuxedAudio,
  previewCacheBust,
  onSelectMasterView,
  onSelectChunk,
  onPlayheadChange,
  onPlayingChange,
  onRequestBrowse,
}: VideoPreviewPanelProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const pendingSwapRef = useRef<{ sec: number; shouldPlay: boolean } | null>(null);
  const [abMode, setAbMode] = useState<"dubbed" | "original">("dubbed");

  const isMasterReady = Boolean(
    isLiveJob && (finalMasterReady || job.final_master_ready || job.status === "completed")
  );
  const showingMaster = isMasterReady && viewMode === "master";

  let previewSrc: string | null = null;
  if (isLiveJob && job.id) {
    if (showingMaster) {
      previewSrc =
        abMode === "original"
          ? `${engineUrl}/jobs/${job.id}/source`
          : `${engineUrl}/jobs/${job.id}/output?t=${previewCacheBust}`;
    } else if (activeChunk) {
      previewSrc =
        abMode === "original"
          ? `${engineUrl}/jobs/${job.id}/chunks/${activeChunk.chunk_index}/preview?variant=original&t=${previewCacheBust}`
          : `${engineUrl}/jobs/${job.id}/chunks/${activeChunk.chunk_index}/preview?t=${previewCacheBust}`;
    } else {
      previewSrc = `${engineUrl}/jobs/${job.id}/source`;
    }
  } else if (localPreviewUrl) {
    previewSrc = localPreviewUrl;
  }

  const timeBaseSec = showingMaster || !activeChunk ? 0 : activeChunk.start_sec;
  const effectiveDurSec =
    job.duration_sec > 0
      ? job.duration_sec
      : activeChunk?.duration_sec ?? 0;

  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    el.muted = muteMuxedAudio;
  }, [muteMuxedAudio, previewSrc]);

  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    const localTime = Math.max(0, playheadSec - timeBaseSec);
    if (Math.abs(el.currentTime - localTime) > 0.45) {
      el.currentTime = localTime;
    }
  }, [playheadSec, timeBaseSec]);

  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    if (isPlaying && el.paused) {
      void el.play().catch(() => undefined);
    } else if (!isPlaying && !el.paused) {
      el.pause();
    }
  }, [isPlaying]);

  const handleToggleAb = (nextMode: "dubbed" | "original") => {
    if (nextMode === abMode) return;
    const el = videoRef.current;
    if (el && isLiveJob) {
      pendingSwapRef.current = {
        sec: el.currentTime,
        shouldPlay: !el.paused || isPlaying,
      };
    }
    setAbMode(nextMode);
  };

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) {
      onPlayingChange(!isPlaying);
      return;
    }
    if (el.paused) {
      void el.play().catch(() => undefined);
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
          {job.width > 0 && (
            <span className="font-mono text-[10px] text-[#94A3B8] tabular-nums">
              {job.width}x{job.height} · {job.fps || 24} fps
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {muteMuxedAudio && (
            <Badge variant="amber">
              <VolumeX className="h-3 w-3" />
              Stem Solo/Mute
            </Badge>
          )}
          {showingMaster ? (
            <Badge variant="emerald">Master MP4 Ready</Badge>
          ) : (
            activeChunk?.rendered_video_path && (
              <Badge variant="default">Dubbed Chunk Ready</Badge>
            )
          )}
          <Badge variant="emerald">
            <ShieldCheck className="h-3 w-3" />
            -c:v copy 4K
          </Badge>
          {activeChunk && !activeChunk.bypass_stem_sep && (
            <Badge variant="emerald">
              SOURCE VOCALS REMOVED (MDX-NET)
            </Badge>
          )}

          {isMasterReady ? (
            <a
              href={`${engineUrl}/jobs/${job.id}/output?download=1`}
              download="final_master_dubbed.mp4"
              className="inline-flex h-7 items-center gap-1.5 rounded-[4px] border border-[#10B981] bg-[#10B981] px-2.5 text-[10px] font-bold uppercase tracking-[0.04em] text-[#0B0D10] hover:bg-[#4EDEA3] glow-emerald transition-colors"
            >
              <Download className="h-3 w-3" />
              Export Master MP4
            </a>
          ) : (
            <button
              type="button"
              disabled
              title="Available when final_master_dubbed.mp4 finishes rendering"
              className="inline-flex h-7 items-center gap-1.5 rounded-[4px] border border-[#242933] bg-[#181C24] px-2.5 text-[10px] font-semibold uppercase tracking-[0.04em] text-[#64748B] opacity-60 cursor-not-allowed"
            >
              <Download className="h-3 w-3" />
              Export Master MP4
            </button>
          )}
        </div>
      </CardHeader>

      {/* Master / Chunk Selector Strip */}
      {(isMasterReady || chunks.length > 0) && (
        <div className="flex items-center justify-between gap-2 border-b border-[#242933] bg-[#0B0D10]/80 px-2.5 py-1.5">
          <div className="flex items-center gap-1.5 overflow-x-auto">
            {isMasterReady && (
              <button
                type="button"
                onClick={() => onSelectMasterView?.()}
                className={cn(
                  "whitespace-nowrap rounded-[3px] border px-2 py-0.5 font-mono text-[10px] font-semibold transition-all cursor-pointer tabular-nums",
                  showingMaster
                    ? "border-[#10B981] bg-[#10B981]/20 text-[#4EDEA3] glow-emerald"
                    : "border-[#242933] bg-[#13171E] text-[#94A3B8] hover:border-[#3D494C] hover:text-[#E1E2EB]"
                )}
              >
                Master MP4
              </button>
            )}
            {chunks.map((chunk) => {
              const active = !showingMaster && chunk.chunk_index === activeChunk?.chunk_index;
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
            {showingMaster
              ? "MASTER STREAM"
              : `#${String((activeChunk?.chunk_index ?? 0) + 1).padStart(2, "0")} ACTIVE`}
          </span>
        </div>
      )}

      <CardContent className="flex flex-1 flex-col gap-2.5 p-2.5">
        <div className="relative aspect-video w-full overflow-hidden rounded-[4px] border border-[#242933] bg-[#0B0D10] flex items-center justify-center">
          {previewSrc ? (
            <video
              ref={videoRef}
              key={previewSrc}
              src={previewSrc}
              muted={muteMuxedAudio}
              controls
              playsInline
              preload="metadata"
              className="h-full w-full object-contain"
              onLoadedMetadata={(e) => {
                const pending = pendingSwapRef.current;
                if (pending) {
                  pendingSwapRef.current = null;
                  const el = e.currentTarget;
                  const maxD = Number.isFinite(el.duration) && el.duration > 0 ? el.duration : pending.sec;
                  el.currentTime = Math.min(pending.sec, maxD);
                  if (pending.shouldPlay) {
                    void el.play().catch(() => undefined);
                  }
                }
              }}
              onTimeUpdate={(e) => {
                onPlayheadChange(timeBaseSec + e.currentTarget.currentTime);
              }}
              onPlay={() => onPlayingChange(true)}
              onPause={() => onPlayingChange(false)}
              onEnded={() => onPlayingChange(false)}
            />
          ) : (
            <button
              type="button"
              onClick={() => onRequestBrowse?.()}
              className="flex flex-col items-center gap-2.5 px-6 text-center cursor-pointer group"
            >
              <div className="rounded-[6px] border border-[#06B6D4]/40 bg-[#06B6D4]/10 p-3.5 text-[#4CD7F6] group-hover:bg-[#06B6D4]/20 glow-cyan transition-colors">
                <UploadCloud className="h-6 w-6" />
              </div>
              <p className="text-xs font-semibold text-[#E1E2EB]">
                Select or drop a video file to begin
              </p>
              <p className="max-w-md text-[11px] text-[#64748B]">
                Local HTML5 preview + instant language scan loads immediately. Progressive chunk and final master streams bind directly with HTTP byte-range seeking.
              </p>
            </button>
          )}

          {/* Top-Left Timecode HUD */}
          {previewSrc && (
            <div className="pointer-events-none absolute top-2.5 left-2.5 rounded-[3px] border border-[#242933] bg-[#0B0D10]/90 px-2 py-0.5 backdrop-blur-sm">
              <span className="font-mono text-xs font-semibold text-[#4CD7F6] tabular-nums">
                {formatTimecode(playheadSec)}
              </span>
              <span className="ml-1.5 font-mono text-[11px] text-[#94A3B8] tabular-nums">
                / {formatTimecode(effectiveDurSec)}
              </span>
            </div>
          )}

          {/* Top-Right A/B Original vs Dubbed Switcher */}
          {isLiveJob && (
            <div className="absolute top-2.5 right-2.5 flex items-center rounded-full border border-[#242933] bg-[#0B0D10]/90 p-0.5 backdrop-blur-sm">
              <button
                type="button"
                onClick={() => handleToggleAb("original")}
                title="Switch monitor to original source audio/video stream"
                className={cn(
                  "rounded-full px-2.5 py-0.5 text-[10px] font-medium uppercase tracking-[0.04em] transition-colors cursor-pointer",
                  abMode === "original"
                    ? "bg-[#181C24] text-[#FFB95F] border border-[#F59E0B]/50"
                    : "text-[#94A3B8] hover:text-[#E1E2EB]"
                )}
              >
                Original
              </button>
              <button
                type="button"
                onClick={() => handleToggleAb("dubbed")}
                title="Switch monitor to dubbed audio/video stream"
                className={cn(
                  "rounded-full px-2.5 py-0.5 text-[10px] font-medium uppercase tracking-[0.04em] transition-colors cursor-pointer",
                  abMode === "dubbed"
                    ? "bg-[#06B6D4] text-[#0B0D10] font-semibold"
                    : "text-[#94A3B8] hover:text-[#E1E2EB]"
                )}
              >
                Dubbed
              </button>
            </div>
          )}

          {/* Bottom Acoustic Gate HUD */}
          {activeSegment && (
            <div className="pointer-events-none absolute bottom-12 left-2.5 right-2.5 flex items-center justify-between gap-2">
              {activeSegment.skip_dub ? (
                <Badge
                  variant={
                    activeSegment.segment_type === "sfx" ||
                    activeSegment.lock_reason === "secondary_language_locked"
                      ? "violet"
                      : "amber"
                  }
                  className="backdrop-blur-md"
                >
                  <Lock className="h-3 w-3" />
                  LOCKED (
                  {activeSegment.lock_reason === "secondary_language_locked"
                    ? `LANG ${(activeSegment.detected_lang || "ALT").toUpperCase()}`
                    : activeSegment.segment_type.toUpperCase()}
                  ) — Original Preserved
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
              disabled={!previewSrc}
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
            max={Math.max(1, effectiveDurSec)}
            step={0.1}
            value={playheadSec}
            disabled={!previewSrc}
            onChange={(e) => onPlayheadChange(parseFloat(e.target.value))}
            aria-label="Timeline playhead scrubber"
            className="h-1 flex-1 accent-[#06B6D4] cursor-pointer disabled:opacity-40"
          />

          <span className="font-mono text-[10px] uppercase tracking-[0.05em] text-[#94A3B8] tabular-nums">
            {showingMaster
              ? "Master"
              : activeChunk
                ? `Chunk #${activeChunk.chunk_index + 1}`
                : localPreviewUrl
                  ? "Source"
                  : "Idle"}
          </span>
        </div>
      </CardContent>
    </Card>
  );
}
