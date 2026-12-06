import { CheckCircle2, Cpu, FastForward, Layers, Music, PlayCircle } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { ScrollArea } from "@/components/ui/scroll-area";
import { cn, formatTimecode } from "@/lib/utils";
import type { ChunkInfo, SpeakerInfo } from "@/types/studio";

interface ChunkProgressQueueProps {
  chunks: ChunkInfo[];
  speakers: SpeakerInfo[];
  selectedChunkIdx: number;
  onSelectChunk: (chunkIdx: number) => void;
  jobProgress: number;
  statusMessage?: string;
}

export function ChunkProgressQueue({
  chunks,
  speakers,
  selectedChunkIdx,
  onSelectChunk,
  jobProgress,
  statusMessage,
}: ChunkProgressQueueProps) {
  return (
    <Card className="flex flex-col overflow-hidden">
      <CardHeader>
        <div className="flex items-center gap-2">
          <Layers className="h-3.5 w-3.5 text-cyan-400" />
          <CardTitle>Chunk Progress Queue</CardTitle>
        </div>
        <Badge variant="secondary">{chunks.length} Chunks</Badge>
      </CardHeader>

      <CardContent className="flex flex-1 flex-col gap-3 p-3 min-h-0">
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-[11px] text-zinc-400">
            <span className="truncate text-zinc-300">
              {statusMessage || "SQLite WAL Checkpoint Pipeline"}
            </span>
            <span className="shrink-0 font-mono text-cyan-300">{Math.round(jobProgress)}%</span>
          </div>
          <Progress value={jobProgress} />
        </div>

        <ScrollArea className="h-[220px] pr-2">
          <div className="space-y-2">
            {chunks.map((chunk) => {
              const isSelected = chunk.chunk_index === selectedChunkIdx;
              return (
                <button
                  key={chunk.chunk_index}
                  type="button"
                  onClick={() => onSelectChunk(chunk.chunk_index)}
                  className={cn(
                    "w-full rounded-md border p-2.5 text-left transition-colors cursor-pointer",
                    isSelected
                      ? "border-cyan-500/60 bg-cyan-500/10"
                      : "border-zinc-800 bg-zinc-950/60 hover:border-zinc-700"
                  )}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <PlayCircle className="h-3.5 w-3.5 text-cyan-400" />
                      <span className="text-xs font-semibold text-zinc-100">
                        Part {chunk.chunk_index + 1}
                      </span>
                      <span className="font-mono text-[11px] text-zinc-400">
                        {formatTimecode(chunk.start_sec)} – {formatTimecode(chunk.end_sec)}
                      </span>
                    </div>
                    <Badge
                      variant={
                        chunk.checkpoint_stage === "completed"
                          ? "emerald"
                          : chunk.checkpoint_stage === "diarized"
                            ? "emerald"
                            : "default"
                      }
                    >
                      <CheckCircle2 className="h-2.5 w-2.5" />
                      {chunk.rendered_video_path ? "Playable" : chunk.checkpoint_stage}
                    </Badge>
                  </div>

                  <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[10px]">
                    {chunk.bypass_stem_sep ? (
                      <Badge variant="emerald">
                        <FastForward className="h-2.5 w-2.5" />
                        Gate 1 Clean-Speech Bypass
                      </Badge>
                    ) : (
                      <Badge variant="secondary">
                        <Cpu className="h-2.5 w-2.5" />
                        3-Stem Separated
                      </Badge>
                    )}
                    <Badge variant="secondary">
                      Dialogue {Math.round(chunk.speech_ratio * 100)}%
                    </Badge>
                    {chunk.singing_locked_sec > 0 && (
                      <Badge variant="amber">
                        <Music className="h-2.5 w-2.5" />
                        {chunk.singing_locked_sec.toFixed(1)}s Song Locked
                      </Badge>
                    )}
                    {typeof chunk.metadata?.pass_through_ratio === "number" && (
                      <Badge variant="emerald">
                        4K Pass-Through {Math.round(chunk.metadata.pass_through_ratio * 100)}%
                      </Badge>
                    )}
                    {typeof chunk.metadata?.active_frames === "number" &&
                      typeof chunk.metadata?.total_frames === "number" && (
                        <Badge variant="secondary">
                          Synced {chunk.metadata.active_frames}/{chunk.metadata.total_frames}f
                        </Badge>
                      )}
                  </div>
                </button>
              );
            })}
          </div>
        </ScrollArea>

        {/* Global Speaker Bank Summary */}
        <div className="border-t border-zinc-800/80 pt-2.5">
          <div className="mb-1.5 flex items-center justify-between text-[11px] font-medium text-zinc-400">
            <span>Global Speaker Bank (8s Solo Refs)</span>
            <span className="font-mono text-zinc-500">speakers.json</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {speakers.length === 0 ? (
              <span className="text-[11px] text-zinc-500">No speakers extracted yet.</span>
            ) : (
              speakers.map((spk) => (
                <Badge key={spk.speaker_label} variant="default">
                  {spk.speaker_label} · {Math.round(spk.pitch_median_hz)}Hz · {spk.snr_db.toFixed(0)}dB
                </Badge>
              ))
            )}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
