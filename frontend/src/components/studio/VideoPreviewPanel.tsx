import { Download, Film, Lock, Pause, Play, ShieldCheck, Volume2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatTimecode } from "@/lib/utils";
import type { ChunkInfo, JobInfo, SegmentInfo } from "@/types/studio";

interface VideoPreviewPanelProps {
  job: JobInfo;
  activeChunk: ChunkInfo | null;
  activeSegment: SegmentInfo | null;
  engineUrl: string;
  isLiveJob: boolean;
  playheadSec: number;
  previewCacheBust: number;
  onPlayheadChange: (sec: number) => void;
}

export function VideoPreviewPanel({
  job,
  activeChunk,
  activeSegment,
  engineUrl,
  isLiveJob,
  playheadSec,
  previewCacheBust,
  onPlayheadChange,
}: VideoPreviewPanelProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);

  const previewSrc =
    isLiveJob && activeChunk
      ? `${engineUrl}/jobs/${job.id}/chunks/${activeChunk.chunk_index}/preview?v=${previewCacheBust}`
      : null;

  useEffect(() => {
    const el = videoRef.current;
    if (!el || !activeChunk) return;
    const localTime = Math.max(0, playheadSec - activeChunk.start_sec);
    if (Math.abs(el.currentTime - localTime) > 0.35) {
      el.currentTime = localTime;
    }
  }, [playheadSec, activeChunk]);

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) {
      setIsPlaying((p) => !p);
      return;
    }
    if (el.paused) {
      void el.play();
      setIsPlaying(true);
    } else {
      el.pause();
      setIsPlaying(false);
    }
  };

  return (
    <Card className="flex flex-col overflow-hidden">
      <CardHeader>
        <div className="flex items-center gap-2">
          <Film className="h-3.5 w-3.5 text-cyan-400" />
          <CardTitle>Video Preview</CardTitle>
          <Badge variant="secondary">
            {job.width || 1920}x{job.height || 1080} @ {job.fps || 24}fps
          </Badge>
        </div>
        <div className="flex items-center gap-1.5">
          {activeChunk?.rendered_video_path && (
            <Badge variant="default">Dubbed Preview Ready</Badge>
          )}
          <Badge variant="emerald">
            <ShieldCheck className="h-3 w-3" />
            -c:v copy 4K Pass-Through
          </Badge>
          {isLiveJob && job.status === "completed" && (
            <a
              href={`${engineUrl}/jobs/${job.id}/output`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 rounded-full border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/25"
            >
              <Download className="h-3 w-3" />
              Master MP4
            </a>
          )}
        </div>
      </CardHeader>

      <CardContent className="flex flex-1 flex-col gap-3 p-3">
        <div className="relative aspect-video w-full overflow-hidden rounded-md border border-zinc-800 bg-zinc-950 flex items-center justify-center">
          {previewSrc ? (
            <video
              ref={videoRef}
              key={previewSrc}
              src={previewSrc}
              className="h-full w-full object-contain"
              onTimeUpdate={(e) => {
                if (activeChunk) {
                  onPlayheadChange(activeChunk.start_sec + e.currentTarget.currentTime);
                }
              }}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              controls={false}
            />
          ) : (
            <div className="flex flex-col items-center gap-2 px-6 text-center">
              <div className="rounded-full border border-cyan-500/30 bg-cyan-500/10 p-3 text-cyan-400">
                <Film className="h-6 w-6" />
              </div>
              <p className="text-xs font-medium text-zinc-200">
                {activeChunk
                  ? `Chunk #${activeChunk.chunk_index + 1} Ready (${formatTimecode(activeChunk.start_sec)} – ${formatTimecode(activeChunk.end_sec)})`
                  : "Open a local video to stream Chunk #1 preview"}
              </p>
              <p className="max-w-md text-[11px] text-zinc-500">
                Zero-upload native filesystem path handling via Tauri v2 + HTTP byte-range chunk streaming.
              </p>
            </div>
          )}

          {/* Live Acoustic Gate HUD */}
          {activeSegment && (
            <div className="pointer-events-none absolute bottom-2.5 left-2.5 right-2.5 flex items-center justify-between gap-2">
              {activeSegment.skip_dub ? (
                <Badge variant="amber" className="backdrop-blur-md">
                  <Lock className="h-3 w-3" />
                  LOCKED ({activeSegment.segment_type.toUpperCase()}) — Original Audio Preserved
                </Badge>
              ) : (
                <Badge variant="default" className="backdrop-blur-md">
                  <Volume2 className="h-3 w-3" />
                  {activeSegment.speaker_label} · Replaceable Dialogue
                </Badge>
              )}
              <Badge variant="secondary" className="font-mono backdrop-blur-md">
                {formatTimecode(playheadSec)} / {formatTimecode(job.duration_sec)}
              </Badge>
            </div>
          )}
        </div>

        {/* Transport Bar */}
        <div className="flex items-center justify-between gap-3 rounded-md border border-zinc-800/80 bg-zinc-950/80 px-3 py-1.5">
          <div className="flex items-center gap-2">
            <Button size="sm" variant="secondary" onClick={togglePlay}>
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {isPlaying ? "Pause" : "Preview"}
            </Button>
            <span className="font-mono text-xs text-zinc-400">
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
            className="h-1.5 flex-1 accent-cyan-500 cursor-pointer"
          />

          <span className="font-mono text-[11px] text-zinc-500">
            Chunk #{(activeChunk?.chunk_index ?? 0) + 1}
          </span>
        </div>
      </CardContent>
    </Card>
  );
}
