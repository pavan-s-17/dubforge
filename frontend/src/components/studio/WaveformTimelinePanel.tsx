import { AudioWaveform, Lock, Mic, Music2, Sparkles } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn, formatTimecode } from "@/lib/utils";
import type { SegmentInfo } from "@/types/studio";

interface WaveformTimelinePanelProps {
  durationSec: number;
  segments: SegmentInfo[];
  playheadSec: number;
  selectedSegmentId: string | null;
  onSelectSegment: (seg: SegmentInfo) => void;
  onSeek: (sec: number) => void;
}

export function WaveformTimelinePanel({
  durationSec,
  segments,
  playheadSec,
  selectedSegmentId,
  onSelectSegment,
  onSeek,
}: WaveformTimelinePanelProps) {
  const safeDuration = Math.max(durationSec, 1);
  const playheadPct = Math.min(100, Math.max(0, (playheadSec / safeDuration) * 100));

  const dialogueSegs = segments.filter((s) => s.segment_type === "dialogue");
  const musicSingingSegs = segments.filter(
    (s) => s.segment_type === "singing" || s.segment_type === "music"
  );
  const sfxSegs = segments.filter((s) => s.segment_type === "sfx");

  return (
    <Card className="overflow-hidden">
      <CardHeader>
        <div className="flex items-center gap-2">
          <AudioWaveform className="h-3.5 w-3.5 text-cyan-400" />
          <CardTitle>Multi-Track Waveform Timeline</CardTitle>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant="default">Dialogue (Dubbed)</Badge>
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
        {/* Time Ruler */}
        <div
          className="relative h-5 cursor-pointer rounded border border-zinc-800/80 bg-zinc-950 px-2 flex items-center justify-between font-mono text-[10px] text-zinc-500"
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
            onSeek(ratio * safeDuration);
          }}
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
          playheadPct={playheadPct}
        >
          {segments.map((seg) => (
            <SegmentBar
              key={`mix-${seg.id}`}
              seg={seg}
              safeDuration={safeDuration}
              isSelected={seg.id === selectedSegmentId}
              tone={seg.skip_dub ? "muted" : "neutral"}
              onClick={() => onSelectSegment(seg)}
            />
          ))}
        </TimelineTrackRow>

        {/* Track 2: Dialogue Stem */}
        <TimelineTrackRow
          label="Dialogue Stem"
          icon={<Mic className="h-3 w-3 text-cyan-400" />}
          locked={false}
          playheadPct={playheadPct}
        >
          {dialogueSegs.map((seg) => (
            <SegmentBar
              key={`dlg-${seg.id}`}
              seg={seg}
              safeDuration={safeDuration}
              isSelected={seg.id === selectedSegmentId}
              tone="cyan"
              onClick={() => onSelectSegment(seg)}
            />
          ))}
        </TimelineTrackRow>

        {/* Track 3: Music & Singing (LOCKED) */}
        <TimelineTrackRow
          label="Music & Songs"
          icon={<Music2 className="h-3 w-3 text-amber-400" />}
          locked
          playheadPct={playheadPct}
        >
          {musicSingingSegs.map((seg) => (
            <SegmentBar
              key={`mus-${seg.id}`}
              seg={seg}
              safeDuration={safeDuration}
              isSelected={seg.id === selectedSegmentId}
              tone="amber"
              onClick={() => onSelectSegment(seg)}
            />
          ))}
        </TimelineTrackRow>

        {/* Track 4: Effects / Foley (LOCKED) */}
        <TimelineTrackRow
          label="Fight SFX / Foley"
          icon={<Sparkles className="h-3 w-3 text-violet-400" />}
          locked
          playheadPct={playheadPct}
        >
          {sfxSegs.map((seg) => (
            <SegmentBar
              key={`sfx-${seg.id}`}
              seg={seg}
              safeDuration={safeDuration}
              isSelected={seg.id === selectedSegmentId}
              tone="violet"
              onClick={() => onSelectSegment(seg)}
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
  playheadPct,
  children,
}: {
  label: string;
  icon: React.ReactNode;
  locked: boolean;
  playheadPct: number;
  children: React.ReactNode;
}) {
  return (
    <div className="flex items-center gap-2">
      <div className="flex w-36 shrink-0 items-center justify-between rounded border border-zinc-800/70 bg-zinc-950 px-2 py-1.5">
        <div className="flex items-center gap-1.5 truncate text-[11px] font-medium text-zinc-300">
          {icon}
          <span className="truncate">{label}</span>
        </div>
        {locked && <Lock className="h-3 w-3 shrink-0 text-amber-400" />}
      </div>
      <div className="relative h-8 flex-1 overflow-hidden rounded border border-zinc-800/80 bg-zinc-950/90">
        {children}
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-cyan-400/80"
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
  tone: "cyan" | "amber" | "violet" | "neutral" | "muted";
  onClick: () => void;
}) {
  const leftPct = (seg.start_sec / safeDuration) * 100;
  const widthPct = Math.max(1.2, ((seg.end_sec - seg.start_sec) / safeDuration) * 100);

  const toneStyles: Record<typeof tone, string> = {
    cyan: "border-cyan-400/60 bg-cyan-500/25 text-cyan-200 hover:bg-cyan-500/35",
    amber: "border-amber-400/60 bg-amber-500/20 text-amber-200 hover:bg-amber-500/30",
    violet: "border-violet-400/60 bg-violet-500/25 text-violet-200 hover:bg-violet-500/35",
    neutral: "border-emerald-500/40 bg-emerald-500/15 text-emerald-200",
    muted: "border-zinc-700 bg-zinc-800/60 text-zinc-400",
  };

  return (
    <button
      type="button"
      onClick={onClick}
      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
      title={`${seg.segment_type.toUpperCase()} (${formatTimecode(seg.start_sec)} - ${formatTimecode(seg.end_sec)})`}
      className={cn(
        "absolute top-1 bottom-1 flex items-center gap-1 overflow-hidden rounded border px-1.5 text-[10px] font-medium transition-all cursor-pointer",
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
