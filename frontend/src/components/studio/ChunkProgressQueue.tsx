import { CheckCircle2, Cpu, Download, FastForward, Layers, Music, PlayCircle, Users, Volume2 } from "lucide-react";
import { useRef, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { ScrollArea } from "@/components/ui/scroll-area";
import { buildLocalMediaStreamUrl, buildVoiceBankClipAudioUrl } from "@/lib/api";
import { cn, formatTimecode } from "@/lib/utils";
import type { ChunkInfo, SpeakerInfo, VoiceBankArtist } from "@/types/studio";

interface ChunkProgressQueueProps {
  chunks: ChunkInfo[];
  speakers: SpeakerInfo[];
  selectedChunkIdx: number;
  engineUrl?: string;
  isLiveJob?: boolean;
  previewCacheBust?: number;
  voiceBankArtists?: VoiceBankArtist[];
  castingSpeakerLabel?: string | null;
  onReassignSpeaker?: (speakerLabel: string, artistId: string) => void;
  onSelectChunk: (chunkIdx: number) => void;
  jobProgress: number;
  statusMessage?: string;
}

function getChunkStagePercent(stage: string, isRendered: boolean): number {
  if (stage === "completed" || isRendered) return 100;
  if (stage === "translated") return 82;
  if (stage === "transcribed") return 65;
  if (stage === "diarized") return 55;
  if (stage === "separated") return 45;
  if (stage === "split" || stage === "chunked") return 15;
  return 0;
}

export function ChunkProgressQueue({
  chunks,
  speakers,
  selectedChunkIdx,
  engineUrl = "",
  isLiveJob = false,
  previewCacheBust = 1,
  voiceBankArtists = [],
  castingSpeakerLabel = null,
  onReassignSpeaker,
  onSelectChunk,
  jobProgress,
  statusMessage,
}: ChunkProgressQueueProps) {
  const [auditionKey, setAuditionKey] = useState<string | null>(null);
  const auditionAudioRef = useRef<HTMLAudioElement | null>(null);

  const togglePreviewUrl = (key: string | null, audioUrl: string | null) => {
    if (!key || !audioUrl) return;
    if (auditionKey === key) {
      auditionAudioRef.current?.pause();
      setAuditionKey(null);
      return;
    }
    if (auditionAudioRef.current) {
      auditionAudioRef.current.pause();
    }
    const audio = new Audio(audioUrl);
    auditionAudioRef.current = audio;
    setAuditionKey(key);
    audio.onended = () => setAuditionKey(null);
    audio.onerror = () => setAuditionKey(null);
    void audio.play().catch(() => setAuditionKey(null));
  };
  return (
    <Card className="flex h-full flex-col overflow-hidden">
      <CardHeader>
        <div className="flex items-center gap-2">
          <Layers className="h-3.5 w-3.5 text-[#06B6D4]" />
          <CardTitle>Scene-Aware Chunk Progress Queue</CardTitle>
        </div>
        <span className="font-mono text-[10px] font-medium uppercase tracking-[0.05em] text-[#4CD7F6] tabular-nums">
          {chunks.length} CHUNK{chunks.length === 1 ? "" : "S"}
        </span>
      </CardHeader>

      <CardContent className="flex flex-1 flex-col gap-2.5 p-2.5 min-h-0">
        {/* Global Pipeline Bar */}
        <div className="rounded-[4px] border border-[#242933] bg-[#0B0D10] px-2.5 py-2 space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="truncate font-medium text-[#E1E2EB]">
              {statusMessage || "Select or drop a video file to begin"}
            </span>
            <span className="shrink-0 font-mono font-semibold text-[#4CD7F6] tabular-nums">
              {Math.round(jobProgress)}%
            </span>
          </div>
          <Progress value={jobProgress} />
        </div>

        <ScrollArea className="h-[220px] pr-1.5">
          {chunks.length === 0 ? (
            <div className="flex h-[200px] items-center justify-center rounded-[4px] border border-dashed border-[#242933] bg-[#0B0D10]/70 px-4 text-center text-[11px] text-[#64748B]">
              Scene-aware chunks and per-part MP4 downloads will appear here once processing starts.
            </div>
          ) : (
            <div className="space-y-1.5">
              {chunks.map((chunk) => {
                const isSelected = chunk.chunk_index === selectedChunkIdx;
                const chunkPct = getChunkStagePercent(
                  chunk.checkpoint_stage,
                  Boolean(chunk.rendered_video_path)
                );
                const isDone =
                  chunk.checkpoint_stage === "completed" || Boolean(chunk.rendered_video_path);

                return (
                  <div
                    key={chunk.chunk_index}
                    role="button"
                    tabIndex={0}
                    onClick={() => onSelectChunk(chunk.chunk_index)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectChunk(chunk.chunk_index);
                      }
                    }}
                    className={cn(
                      "w-full rounded-[4px] border p-2 text-left transition-colors cursor-pointer",
                      isSelected
                        ? "border-[#06B6D4]/70 bg-[#181C24] glow-cyan"
                        : "border-[#242933] bg-[#0B0D10] hover:border-[#3D494C] hover:bg-[#181C24]/70"
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <PlayCircle
                          className={cn(
                            "h-3.5 w-3.5 shrink-0",
                            isSelected ? "text-[#4CD7F6]" : "text-[#94A3B8]"
                          )}
                        />
                        <span
                          className={cn(
                            "text-[11px] font-semibold tracking-[0.02em]",
                            isSelected ? "text-[#4CD7F6]" : "text-[#E1E2EB]"
                          )}
                        >
                          Chunk {String(chunk.chunk_index + 1).padStart(2, "0")}
                        </span>
                        <span className="truncate font-mono text-[10px] text-[#94A3B8] tabular-nums">
                          {formatTimecode(chunk.start_sec)} – {formatTimecode(chunk.end_sec)}
                        </span>
                      </div>

                      <div className="flex items-center gap-1.5 shrink-0">
                        <Badge variant={isDone ? "emerald" : "default"}>
                          <CheckCircle2 className="h-2.5 w-2.5" />
                          {chunk.rendered_video_path ? "Playable" : chunk.checkpoint_stage}
                        </Badge>

                        {isLiveJob && engineUrl && chunk.rendered_video_path && (
                          <a
                            href={`${engineUrl}/jobs/${chunk.job_id}/chunks/${chunk.chunk_index}/preview?download=1&t=${previewCacheBust}`}
                            download={`chunk_${chunk.chunk_index + 1}_dubbed.mp4`}
                            onClick={(e) => e.stopPropagation()}
                            title={`Download Chunk #${chunk.chunk_index + 1} Dubbed MP4`}
                            className="inline-flex h-5 w-5 items-center justify-center rounded-[3px] border border-[#10B981]/50 bg-[#10B981]/15 text-[#4EDEA3] hover:bg-[#10B981]/30 transition-colors"
                          >
                            <Download className="h-3 w-3" />
                          </a>
                        )}
                      </div>
                    </div>

                    {/* Per-chunk mini bar */}
                    <div className="my-1.5 h-1 w-full overflow-hidden rounded-[2px] bg-[#181C24]">
                      <div
                        className={cn(
                          "h-full transition-all duration-300",
                          isDone ? "bg-[#10B981]" : "bg-[#06B6D4]"
                        )}
                        style={{ width: `${chunkPct}%` }}
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-1 text-[10px]">
                      {chunk.bypass_stem_sep ? (
                        <Badge variant="emerald">
                          <FastForward className="h-2.5 w-2.5" />
                          Gate-1 Bypass
                        </Badge>
                      ) : (
                        <Badge variant="secondary">
                          <Cpu className="h-2.5 w-2.5" />
                          3-Stem Split
                        </Badge>
                      )}
                      <Badge variant="secondary" className="tabular-nums">
                        Dialogue {Math.round(chunk.speech_ratio * 100)}%
                      </Badge>
                      {chunk.singing_locked_sec > 0 && (
                        <Badge variant="amber" className="tabular-nums">
                          <Music className="h-2.5 w-2.5" />
                          {chunk.singing_locked_sec.toFixed(1)}s Locked
                        </Badge>
                      )}
                      {typeof chunk.metadata?.pass_through_ratio === "number" && (
                        <Badge variant="emerald" className="tabular-nums">
                          4K Pass {Math.round(chunk.metadata.pass_through_ratio * 100)}%
                        </Badge>
                      )}
                      {typeof chunk.metadata?.active_frames === "number" &&
                        typeof chunk.metadata?.total_frames === "number" && (
                          <Badge variant="secondary" className="tabular-nums">
                            {chunk.metadata.active_frames}/{chunk.metadata.total_frames}f Sync
                          </Badge>
                        )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </ScrollArea>

        {/* Global Speaker Bank Casting Controls */}
        <div className="border-t border-[#242933] pt-2">
          <div className="mb-1.5 flex items-center justify-between text-[10px] font-semibold uppercase tracking-[0.05em] text-[#94A3B8]">
            <span className="flex items-center gap-1.5">
              <Users className="h-3 w-3 text-[#4EDEA3]" />
              Global Speaker Bank (8s Solo Refs)
            </span>
            <span className="font-mono text-[#64748B] tabular-nums">
              {speakers.length} DETECTED
            </span>
          </div>
          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
            {speakers.length === 0 ? (
              <div className="col-span-full rounded-[4px] border border-[#242933] bg-[#0B0D10] px-2.5 py-2 text-[11px] text-[#64748B]">
                No solo speaker references extracted yet.
              </div>
            ) : (
              speakers.map((spk, idx) => {
                const currentArtistId = spk.casting_artist_id || "actor_clone";
                const matchedArtist = voiceBankArtists.find(
                  (a) => a.artist_id === currentArtistId
                );
                const sortedArtists = [...voiceBankArtists].sort((a, b) => {
                  const aGenderMatch = spk.gender && a.gender === spk.gender ? 0 : 1;
                  const bGenderMatch = spk.gender && b.gender === spk.gender ? 0 : 1;
                  if (aGenderMatch !== bGenderMatch) return aGenderMatch - bGenderMatch;
                  return a.lang_match === b.lang_match ? 0 : a.lang_match ? -1 : 1;
                });
                const isUpdatingCast = castingSpeakerLabel === spk.speaker_label;
                const previewId = matchedArtist?.preview_clip_id ?? null;
                const previewAudioUrl =
                  previewId && engineUrl
                    ? buildVoiceBankClipAudioUrl(engineUrl, previewId)
                    : isLiveJob && spk.ref_wav_path && engineUrl
                      ? buildLocalMediaStreamUrl(engineUrl, spk.ref_wav_path)
                      : null;
                const previewKey = previewId || (previewAudioUrl ? `ref:${spk.speaker_label}` : null);

                return (
                  <div
                    key={spk.speaker_label}
                    className="flex flex-col gap-1.5 rounded-[4px] border border-[#242933] bg-[#0B0D10] px-2 py-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div
                          className={cn(
                            "truncate text-[11px] font-semibold tracking-[0.03em]",
                            idx === 0
                              ? "text-[#4CD7F6]"
                              : idx === 1
                                ? "text-[#4EDEA3]"
                                : idx === 2
                                  ? "text-[#FFB95F]"
                                  : "text-[#E1E2EB]"
                          )}
                        >
                          {spk.display_name || spk.speaker_label}
                          {spk.gender === "male" ? " · ♂" : spk.gender === "female" ? " · ♀" : ""}
                        </div>
                        <div className="font-mono text-[10px] text-[#94A3B8] tabular-nums">
                          {Math.round(spk.pitch_median_hz)}Hz · {spk.snr_db.toFixed(0)}dB SNR
                          {spk.age_band ? ` · ${spk.age_band}` : ""}
                          {spk.timbre_profile ? ` · ${spk.timbre_profile}` : ""}
                        </div>
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <Badge
                          variant={spk.commercial_safe !== false ? "emerald" : "amber"}
                          title={spk.commercial_safe !== false ? "Commercial-Safe Voice/Model" : "Non-Commercial Research License"}
                        >
                          {spk.commercial_safe !== false ? "SAFE" : "NC"}
                        </Badge>
                        <Badge
                          variant={idx === 0 ? "default" : idx === 1 ? "emerald" : "secondary"}
                          className="tabular-nums"
                        >
                          {spk.total_speaking_sec.toFixed(1)}s
                        </Badge>
                      </div>
                    </div>

                    <div className="flex items-center gap-1">
                      <select
                        aria-label={`Voice cast for ${spk.display_name || spk.speaker_label}`}
                        disabled={isUpdatingCast}
                        value={currentArtistId}
                        onChange={(e) => onReassignSpeaker?.(spk.speaker_label, e.target.value)}
                        className="h-6 min-w-0 flex-1 rounded-[3px] border border-[#242933] bg-[#13171E] px-1.5 text-[10px] text-[#E1E2EB] focus:border-[#4CD7F6] focus:outline-none disabled:opacity-60"
                      >
                        <option value="actor_clone">On-Screen Actor Clone</option>
                        {sortedArtists.map((art) => (
                          <option key={art.artist_id} value={art.artist_id}>
                            {art.display_name} ({art.language.toUpperCase()} · {art.gender === "female" ? "♀" : "♂"} · {art.timbre_profile})
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        disabled={!previewAudioUrl || !previewKey}
                        onClick={() => togglePreviewUrl(previewKey, previewAudioUrl)}
                        title={
                          previewAudioUrl
                            ? "Preview locked character reference voice"
                            : "Start a job or select a studio artist from the voice bank to preview"
                        }
                        className={cn(
                          "inline-flex h-6 shrink-0 items-center gap-1 rounded-[3px] border px-1.5 text-[10px] font-medium transition-colors",
                          auditionKey && auditionKey === previewKey
                            ? "border-[#4EDEA3] bg-[#10B981]/20 text-[#4EDEA3]"
                            : "border-[#242933] bg-[#181C24] text-[#94A3B8] hover:border-[#4CD7F6]/60 hover:text-[#E1E2EB] disabled:cursor-not-allowed disabled:opacity-40"
                        )}
                      >
                        <Volume2 className="h-3 w-3" />
                        {auditionKey && auditionKey === previewKey ? "Playing" : "Preview Voice"}
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
