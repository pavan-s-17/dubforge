import { AudioWaveform, Lock, Mic, Music2, Sparkles, Volume2, VolumeX } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { fetchChunkWaveforms } from "@/lib/api";
import { cn, formatTimecode } from "@/lib/utils";
import type { ChunkInfo, SegmentInfo, WaveformBundle } from "@/types/studio";

type StemTrackKey = "dialogue" | "music" | "effects";

interface WaveformTimelinePanelProps {
  jobId: string;
  engineUrl: string;
  isLiveJob: boolean;
  activeChunk: ChunkInfo | null;
  durationSec: number;
  segments: SegmentInfo[];
  playheadSec: number;
  isPlaying: boolean;
  selectedSegmentId: string | null;
  previewCacheBust: number;
  onSelectSegment: (seg: SegmentInfo) => void;
  onSeek: (sec: number) => void;
  onStemMixOverrideChange: (hasOverride: boolean) => void;
}

function buildDemoPeaks(
  segments: SegmentInfo[],
  durationSec: number,
  bins: number,
  matchFn: (s: SegmentInfo) => boolean,
  seed: number
): number[] {
  const safeDur = Math.max(durationSec, 1);
  return Array.from({ length: bins }, (_, i) => {
    const t = ((i + 0.5) / bins) * safeDur;
    const hit = segments.some((s) => matchFn(s) && t >= s.start_sec && t <= s.end_sec);
    const wave = 0.55 + 0.4 * Math.abs(Math.sin(i * 0.47 + seed) * Math.cos(i * 0.19));
    return hit ? Number(wave.toFixed(3)) : Number((0.08 + 0.06 * Math.abs(Math.sin(i + seed))).toFixed(3));
  });
}

export function WaveformTimelinePanel({
  jobId,
  engineUrl,
  isLiveJob,
  activeChunk,
  durationSec,
  segments,
  playheadSec,
  isPlaying,
  selectedSegmentId,
  previewCacheBust,
  onSelectSegment,
  onSeek,
  onStemMixOverrideChange,
}: WaveformTimelinePanelProps) {
  const safeDuration = Math.max(durationSec, 1);
  const playheadPct = Math.min(100, Math.max(0, (playheadSec / safeDuration) * 100));

  const [waveforms, setWaveforms] = useState<WaveformBundle | null>(null);
  const [muted, setMuted] = useState<Record<StemTrackKey, boolean>>({
    dialogue: false,
    music: false,
    effects: false,
  });
  const [solo, setSolo] = useState<StemTrackKey | null>(null);

  const audioRefs = useRef<Record<StemTrackKey, HTMLAudioElement | null>>({
    dialogue: null,
    music: null,
    effects: null,
  });

  const hasOverride = solo !== null || muted.dialogue || muted.music || muted.effects;

  useEffect(() => {
    onStemMixOverrideChange(hasOverride);
  }, [hasOverride, onStemMixOverrideChange]);

  // Load real RMS stem waveforms when connected to a live job chunk
  useEffect(() => {
    if (!isLiveJob || !activeChunk || !activeChunk.dialogue_stem_path) {
      setWaveforms(null);
      return;
    }
    let cancelled = false;
    fetchChunkWaveforms(engineUrl, jobId, activeChunk.chunk_index, 140)
      .then((wf) => {
        if (!cancelled) setWaveforms(wf);
      })
      .catch(() => {
        if (!cancelled) setWaveforms(null);
      });
    return () => {
      cancelled = true;
    };
  }, [
    isLiveJob,
    engineUrl,
    jobId,
    activeChunk?.chunk_index,
    activeChunk?.dialogue_stem_path,
    activeChunk?.dubbed_audio_path,
    previewCacheBust,
  ]);

  // Synchronize stem <audio> elements with video playhead & solo/mute state
  useEffect(() => {
    const keys: StemTrackKey[] = ["dialogue", "music", "effects"];
    const chunkStart = activeChunk?.start_sec ?? 0;
    const localTime = Math.max(0, playheadSec - chunkStart);

    for (const key of keys) {
      const el = audioRefs.current[key];
      if (!el) continue;
      const audible = solo !== null ? solo === key : !muted[key];
      el.muted = !hasOverride || !audible;

      if (Math.abs(el.currentTime - localTime) > 0.35) {
        el.currentTime = localTime;
      }
      if (hasOverride && isPlaying && el.paused) {
        void el.play().catch(() => undefined);
      } else if ((!hasOverride || !isPlaying) && !el.paused) {
        el.pause();
      }
    }
  }, [hasOverride, solo, muted, isPlaying, playheadSec, activeChunk]);

  const bins = waveforms?.bins ?? 140;
  const fallbackPeaks = useMemo(
    () => ({
      original: buildDemoPeaks(segments, safeDuration, bins, () => true, 0.2),
      dialogue: buildDemoPeaks(segments, safeDuration, bins, (s) => s.segment_type === "dialogue", 1.3),
      music: buildDemoPeaks(
        segments,
        safeDuration,
        bins,
        (s) => s.segment_type === "singing" || s.segment_type === "music",
        2.7
      ),
      effects: buildDemoPeaks(segments, safeDuration, bins, (s) => s.segment_type === "sfx", 4.1),
    }),
    [segments, safeDuration, bins]
  );

  const peaks = waveforms?.tracks ?? fallbackPeaks;

  const dialogueSegs = segments.filter((s) => s.segment_type === "dialogue");
  const musicSingingSegs = segments.filter(
    (s) => s.segment_type === "singing" || s.segment_type === "music"
  );
  const sfxSegs = segments.filter((s) => s.segment_type === "sfx");

  const toggleMute = (key: StemTrackKey) => {
    setMuted((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const toggleSolo = (key: StemTrackKey) => {
    setSolo((prev) => (prev === key ? null : key));
  };

  const handleTrackScrub = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    onSeek(ratio * safeDuration);
  };

  const dialogueAudioSrc =
    isLiveJob && activeChunk
      ? `${engineUrl}/jobs/${jobId}/chunks/${activeChunk.chunk_index}/stems/${
          activeChunk.dubbed_audio_path ? "dubbed" : "dialogue"
        }?v=${previewCacheBust}`
      : null;
  const musicAudioSrc =
    isLiveJob && activeChunk && activeChunk.music_stem_path
      ? `${engineUrl}/jobs/${jobId}/chunks/${activeChunk.chunk_index}/stems/music?v=${previewCacheBust}`
      : null;
  const effectsAudioSrc =
    isLiveJob && activeChunk && activeChunk.effects_stem_path
      ? `${engineUrl}/jobs/${jobId}/chunks/${activeChunk.chunk_index}/stems/effects?v=${previewCacheBust}`
      : null;

  return (
    <Card className="overflow-hidden">
      {/* Hidden stem audio tracks for live Solo / Mute auditioning */}
      {dialogueAudioSrc && (
        <audio
          ref={(el) => {
            audioRefs.current.dialogue = el;
          }}
          src={dialogueAudioSrc}
          preload="metadata"
        />
      )}
      {musicAudioSrc && (
        <audio
          ref={(el) => {
            audioRefs.current.music = el;
          }}
          src={musicAudioSrc}
          preload="metadata"
        />
      )}
      {effectsAudioSrc && (
        <audio
          ref={(el) => {
            audioRefs.current.effects = el;
          }}
          src={effectsAudioSrc}
          preload="metadata"
        />
      )}

      <CardHeader>
        <div className="flex items-center gap-2">
          <AudioWaveform className="h-3.5 w-3.5 text-cyan-400" />
          <CardTitle>Interactive Multi-Track Waveform Timeline</CardTitle>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {hasOverride && (
            <button
              type="button"
              onClick={() => {
                setSolo(null);
                setMuted({ dialogue: false, music: false, effects: false });
              }}
              className="rounded border border-zinc-700 bg-zinc-800 px-2 py-0.5 text-[10px] font-medium text-zinc-200 hover:bg-zinc-700 cursor-pointer"
            >
              Reset Mix
            </button>
          )}
          <Badge variant="emerald">Dialogue (Replaceable)</Badge>
          <Badge variant="amber">
            <Lock className="h-2.5 w-2.5" />
            Songs / BGM (Locked)
          </Badge>
          <Badge variant="violet">
            <Lock className="h-2.5 w-2.5" />
            Fight SFX (Locked)
          </Badge>
        </div>
      </CardHeader>

      <CardContent className="space-y-2 p-3">
        {/* Click-to-Seek Time Ruler */}
        <div
          className="relative h-5 cursor-pointer rounded border border-zinc-800/80 bg-zinc-950 px-2 flex items-center justify-between font-mono text-[10px] text-zinc-500"
          onClick={handleTrackScrub}
        >
          <span>00:00.0</span>
          <span>{formatTimecode(safeDuration * 0.25)}</span>
          <span>{formatTimecode(safeDuration * 0.5)}</span>
          <span>{formatTimecode(safeDuration * 0.75)}</span>
          <span>{formatTimecode(safeDuration)}</span>
          <div
            className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-cyan-400 shadow-[0_0_8px_#22d3ee]"
            style={{ left: `${playheadPct}%` }}
          />
        </div>

        {/* Track 1: Original Mix */}
        <TimelineTrackRow
          label="Original Mix"
          icon={<AudioWaveform className="h-3 w-3 text-zinc-400" />}
          locked={false}
          peaks={peaks.original}
          barColor="bg-zinc-600/55"
          playheadPct={playheadPct}
          onScrub={handleTrackScrub}
        >
          {segments.map((seg) => (
            <SegmentBar
              key={`mix-${seg.id}`}
              seg={seg}
              safeDuration={safeDuration}
              isSelected={seg.id === selectedSegmentId}
              tone={seg.skip_dub ? "muted" : "neutral"}
              onClick={(e) => {
                e.stopPropagation();
                onSelectSegment(seg);
              }}
            />
          ))}
        </TimelineTrackRow>

        {/* Track 2: Dialogue Stem (Dubbed) */}
        <TimelineTrackRow
          label="Dialogue (Dub)"
          icon={<Mic className="h-3 w-3 text-emerald-400" />}
          locked={false}
          peaks={peaks.dialogue}
          barColor="bg-emerald-500/45"
          playheadPct={playheadPct}
          isMuted={muted.dialogue || (solo !== null && solo !== "dialogue")}
          isSolo={solo === "dialogue"}
          onToggleMute={() => toggleMute("dialogue")}
          onToggleSolo={() => toggleSolo("dialogue")}
          onScrub={handleTrackScrub}
        >
          {dialogueSegs.map((seg) => (
            <SegmentBar
              key={`dlg-${seg.id}`}
              seg={seg}
              safeDuration={safeDuration}
              isSelected={seg.id === selectedSegmentId}
              tone="emerald"
              onClick={(e) => {
                e.stopPropagation();
                onSelectSegment(seg);
              }}
            />
          ))}
        </TimelineTrackRow>

        {/* Track 3: Songs / BGM (LOCKED) */}
        <TimelineTrackRow
          label="Songs / BGM"
          icon={<Music2 className="h-3 w-3 text-amber-400" />}
          locked
          peaks={peaks.music}
          barColor="bg-amber-500/45"
          playheadPct={playheadPct}
          isMuted={muted.music || (solo !== null && solo !== "music")}
          isSolo={solo === "music"}
          onToggleMute={() => toggleMute("music")}
          onToggleSolo={() => toggleSolo("music")}
          onScrub={handleTrackScrub}
        >
          {musicSingingSegs.map((seg) => (
            <SegmentBar
              key={`mus-${seg.id}`}
              seg={seg}
              safeDuration={safeDuration}
              isSelected={seg.id === selectedSegmentId}
              tone="amber"
              onClick={(e) => {
                e.stopPropagation();
                onSelectSegment(seg);
              }}
            />
          ))}
        </TimelineTrackRow>

        {/* Track 4: Fight SFX (LOCKED) */}
        <TimelineTrackRow
          label="Fight SFX"
          icon={<Sparkles className="h-3 w-3 text-violet-400" />}
          locked
          peaks={peaks.effects}
          barColor="bg-violet-500/45"
          playheadPct={playheadPct}
          isMuted={muted.effects || (solo !== null && solo !== "effects")}
          isSolo={solo === "effects"}
          onToggleMute={() => toggleMute("effects")}
          onToggleSolo={() => toggleSolo("effects")}
          onScrub={handleTrackScrub}
        >
          {sfxSegs.map((seg) => (
            <SegmentBar
              key={`sfx-${seg.id}`}
              seg={seg}
              safeDuration={safeDuration}
              isSelected={seg.id === selectedSegmentId}
              tone="violet"
              onClick={(e) => {
                e.stopPropagation();
                onSelectSegment(seg);
              }}
            />
          ))}
        </TimelineTrackRow>
      </CardContent>
    </Card>
  );
}

function TimelineTrackRow({
  label,
  icon,
  locked,
  peaks,
  barColor,
  playheadPct,
  isMuted,
  isSolo,
  onToggleMute,
  onToggleSolo,
  onScrub,
  children,
}: {
  label: string;
  icon: React.ReactNode;
  locked: boolean;
  peaks: number[];
  barColor: string;
  playheadPct: number;
  isMuted?: boolean;
  isSolo?: boolean;
  onToggleMute?: () => void;
  onToggleSolo?: () => void;
  onScrub: (e: React.MouseEvent<HTMLDivElement>) => void;
  children: React.ReactNode;
}) {
  return (
    <div className="flex items-center gap-2">
      <div className="flex w-44 shrink-0 items-center justify-between gap-1 rounded border border-zinc-800/70 bg-zinc-950 px-2 py-1.5">
        <div className="flex items-center gap-1.5 truncate text-[11px] font-medium text-zinc-300">
          {icon}
          <span className="truncate">{label}</span>
          {locked && <Lock className="h-2.5 w-2.5 shrink-0 text-amber-400" />}
        </div>

        {onToggleMute && onToggleSolo && (
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              title="Solo track"
              onClick={onToggleSolo}
              className={cn(
                "h-5 w-5 rounded text-[10px] font-bold border transition-colors cursor-pointer",
                isSolo
                  ? "border-cyan-400 bg-cyan-500/25 text-cyan-200"
                  : "border-zinc-700 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
              )}
            >
              S
            </button>
            <button
              type="button"
              title="Mute track"
              onClick={onToggleMute}
              className={cn(
                "h-5 w-5 rounded flex items-center justify-center border transition-colors cursor-pointer",
                isMuted
                  ? "border-rose-500/60 bg-rose-500/20 text-rose-300"
                  : "border-zinc-700 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
              )}
            >
              {isMuted ? <VolumeX className="h-2.5 w-2.5" /> : <Volume2 className="h-2.5 w-2.5" />}
            </button>
          </div>
        )}
      </div>

      <div
        onClick={onScrub}
        className={cn(
          "relative h-10 flex-1 overflow-hidden rounded border border-zinc-800/80 bg-zinc-950/90 cursor-crosshair",
          isMuted && "opacity-40"
        )}
      >
        {/* Synchronized RMS Waveform Envelope */}
        <div className="pointer-events-none absolute inset-0 flex items-center gap-[1px] px-0.5">
          {peaks.map((amp, i) => (
            <div
              key={i}
              className={cn("flex-1 rounded-full transition-all", barColor)}
              style={{ height: `${Math.max(8, Math.round(amp * 92))}%` }}
            />
          ))}
        </div>

        {/* Clickable Segment Overlay */}
        {children}

        {/* Playhead Needle */}
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-cyan-400/90 shadow-[0_0_6px_#22d3ee]"
          style={{ left: `${playheadPct}%` }}
        />
      </div>
    </div>
  );
}

function SegmentBar({
  seg,
  safeDuration,
  isSelected,
  tone,
  onClick,
}: {
  seg: SegmentInfo;
  safeDuration: number;
  isSelected: boolean;
  tone: "emerald" | "amber" | "violet" | "neutral" | "muted";
  onClick: (e: React.MouseEvent<HTMLButtonElement>) => void;
}) {
  const leftPct = (seg.start_sec / safeDuration) * 100;
  const widthPct = Math.max(1.2, ((seg.end_sec - seg.start_sec) / safeDuration) * 100);

  const toneStyles: Record<typeof tone, string> = {
    emerald: "border-emerald-400/70 bg-emerald-500/20 text-emerald-100 hover:bg-emerald-500/35",
    amber: "border-amber-400/70 bg-amber-500/20 text-amber-100 hover:bg-amber-500/35",
    violet: "border-violet-400/70 bg-violet-500/25 text-violet-100 hover:bg-violet-500/40",
    neutral: "border-cyan-500/40 bg-cyan-500/15 text-cyan-200",
    muted: "border-zinc-700 bg-zinc-800/50 text-zinc-400",
  };

  return (
    <button
      type="button"
      onClick={onClick}
      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
      title={`${seg.segment_type.toUpperCase()} (${formatTimecode(seg.start_sec)} - ${formatTimecode(seg.end_sec)})`}
      className={cn(
        "absolute top-1 bottom-1 flex items-center gap-1 overflow-hidden rounded border px-1.5 text-[10px] font-medium backdrop-blur-[1px] transition-all cursor-pointer",
        toneStyles[tone],
        isSelected && "ring-1 ring-white"
      )}
    >
      {seg.skip_dub && <Lock className="h-2.5 w-2.5 shrink-0" />}
      <span className="truncate">
        {seg.skip_dub ? seg.segment_type.toUpperCase() : seg.speaker_label}
      </span>
    </button>
  );
}
