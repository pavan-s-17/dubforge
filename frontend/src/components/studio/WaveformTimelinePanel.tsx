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
          <AudioWaveform className="h-3.5 w-3.5 text-[#06B6D4]" />
          <CardTitle>Interactive Multi-Track Waveform Timeline</CardTitle>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {hasOverride && (
            <button
              type="button"
              onClick={() => {
                setSolo(null);
                setMuted({ dialogue: false, music: false, effects: false });
              }}
              className="rounded-[3px] border border-[#3D494C] bg-[#181C24] px-2 py-0.5 text-[10px] font-medium uppercase tracking-[0.04em] text-[#E1E2EB] hover:bg-[#272A30] cursor-pointer"
            >
              Reset Mix
            </button>
          )}
          <Badge variant="emerald">A1 Dialogue (Replaceable)</Badge>
          <Badge variant="amber">
            <Lock className="h-2.5 w-2.5" />
            A2 Songs / BGM (Locked)
          </Badge>
          <Badge variant="violet">
            <Lock className="h-2.5 w-2.5" />
            A3 Fight / Foley SFX (Locked)
          </Badge>
        </div>
      </CardHeader>

      <CardContent className="p-0 divide-y divide-[#242933]">
        {/* Timecode Ruler Row */}
        <div className="flex items-center bg-[#181C24]">
          <div className="w-48 shrink-0 border-r border-[#242933] px-3 py-1 text-[10px] font-semibold uppercase tracking-[0.05em] text-[#94A3B8]">
            TRACKS / METERS
          </div>
          <div
            className="relative flex-1 h-6 cursor-pointer bg-[#0B0D10] px-2 flex items-center justify-between font-mono text-[10px] text-[#94A3B8] tabular-nums"
            onClick={handleTrackScrub}
          >
            <span>00:00.0</span>
            <span>{formatTimecode(safeDuration * 0.25)}</span>
            <span className="text-[#4CD7F6]">{formatTimecode(playheadSec)}</span>
            <span>{formatTimecode(safeDuration * 0.75)}</span>
            <span>{formatTimecode(safeDuration)}</span>
            <div
              className="pointer-events-none absolute top-0 bottom-0 w-px bg-[#4CD7F6] glow-cyan"
              style={{ left: `${playheadPct}%` }}
            >
              <div className="h-2 w-2 -ml-[3.5px] -mt-0.5 rotate-45 bg-[#4CD7F6]" />
            </div>
          </div>
        </div>

        {/* Original Reference Mix */}
        <TimelineTrackRow
          label="M1 · Original Mix"
          subLabel="Reference Bus"
          accentClass="text-[#94A3B8]"
          icon={<AudioWaveform className="h-3 w-3 text-[#94A3B8]" />}
          locked={false}
          peaks={peaks.original}
          barColor="bg-[#64748B]/45"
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

        {/* A1: Active Dubbed Dialogue */}
        <TimelineTrackRow
          label="A1 · Dubbed Dialogue"
          subLabel="Active • 48kHz"
          accentClass="text-[#4EDEA3]"
          icon={<Mic className="h-3 w-3 text-[#4EDEA3]" />}
          locked={false}
          peaks={peaks.dialogue}
          barColor="bg-[#10B981]/55"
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

        {/* A2: Locked Songs & Music */}
        <TimelineTrackRow
          label="A2 · Songs & BGM"
          subLabel="Preserved • Locked"
          accentClass="text-[#FFB95F]"
          icon={<Music2 className="h-3 w-3 text-[#FFB95F]" />}
          locked
          lockColor="text-[#FFB95F]"
          peaks={peaks.music}
          barColor="bg-[#F59E0B]/55"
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

        {/* A3: Locked Fight & Foley SFX */}
        <TimelineTrackRow
          label="A3 · Action & Foley SFX"
          subLabel="Preserved • Locked"
          accentClass="text-[#A78BFA]"
          icon={<Sparkles className="h-3 w-3 text-[#A78BFA]" />}
          locked
          lockColor="text-[#A78BFA]"
          peaks={peaks.effects}
          barColor="bg-[#8B5CF6]/55"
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
  subLabel,
  accentClass,
  icon,
  locked,
  lockColor = "text-[#FFB95F]",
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
  subLabel: string;
  accentClass: string;
  icon: React.ReactNode;
  locked: boolean;
  lockColor?: string;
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
    <div className="flex items-stretch bg-[#0B0D10]">
      <div className="flex w-48 shrink-0 items-center justify-between gap-1.5 border-r border-[#242933] bg-[#13171E] px-2.5 py-2">
        <div className="min-w-0">
          <div className={cn("flex items-center gap-1.5 truncate text-[11px] font-semibold", accentClass)}>
            {icon}
            <span className="truncate">{label}</span>
            {locked && <Lock className={cn("h-2.5 w-2.5 shrink-0", lockColor)} />}
          </div>
          <div className="font-mono text-[10px] text-[#64748B]">{subLabel}</div>
        </div>

        {onToggleMute && onToggleSolo && (
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              title="Solo track"
              onClick={onToggleSolo}
              className={cn(
                "h-5 w-5 rounded-[3px] border text-[10px] font-bold transition-colors cursor-pointer",
                isSolo
                  ? "border-[#06B6D4] bg-[#06B6D4]/25 text-[#4CD7F6]"
                  : "border-[#242933] bg-[#181C24] text-[#94A3B8] hover:text-[#E1E2EB]"
              )}
            >
              S
            </button>
            <button
              type="button"
              title="Mute track"
              onClick={onToggleMute}
              className={cn(
                "h-5 w-5 rounded-[3px] flex items-center justify-center border transition-colors cursor-pointer",
                isMuted
                  ? "border-[#EF4444]/60 bg-[#EF4444]/20 text-[#FFB4AB]"
                  : "border-[#242933] bg-[#181C24] text-[#94A3B8] hover:text-[#E1E2EB]"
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
          "relative min-h-[46px] flex-1 overflow-hidden bg-[#0B0D10] cursor-crosshair",
          isMuted && "opacity-35"
        )}
      >
        <div className="pointer-events-none absolute inset-0 flex items-center gap-[1px] px-1">
          {peaks.map((amp, i) => (
            <div
              key={i}
              className={cn("flex-1 rounded-[1px] transition-all", barColor)}
              style={{ height: `${Math.max(8, Math.round(amp * 90))}%` }}
            />
          ))}
        </div>

        {children}

        <div
          className="pointer-events-none absolute top-0 bottom-0 w-px bg-[#4CD7F6] glow-cyan"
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
    emerald: "border-[#10B981]/70 bg-[#10B981]/20 text-[#6FFBBE] hover:bg-[#10B981]/35",
    amber: "border-[#F59E0B]/70 bg-[#F59E0B]/20 text-[#FFDDB8] hover:bg-[#F59E0B]/35",
    violet: "border-[#8B5CF6]/70 bg-[#8B5CF6]/25 text-[#DDD6FE] hover:bg-[#8B5CF6]/40",
    neutral: "border-[#06B6D4]/45 bg-[#06B6D4]/15 text-[#ACEDFF]",
    muted: "border-[#242933] bg-[#181C24]/70 text-[#94A3B8]",
  };

  return (
    <button
      type="button"
      onClick={onClick}
      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
      title={`${seg.segment_type.toUpperCase()} (${formatTimecode(seg.start_sec)} - ${formatTimecode(seg.end_sec)})`}
      className={cn(
        "absolute top-1.5 bottom-1.5 flex items-center gap-1 overflow-hidden rounded-[3px] border px-1.5 font-mono text-[10px] font-medium backdrop-blur-[1px] transition-all cursor-pointer",
        toneStyles[tone],
        isSelected && "ring-1 ring-[#4CD7F6]"
      )}
    >
      {seg.skip_dub && <Lock className="h-2.5 w-2.5 shrink-0" />}
      <span className="truncate">
        {seg.skip_dub ? seg.segment_type.toUpperCase() : seg.speaker_label}
      </span>
    </button>
  );
}
