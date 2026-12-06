import { Lock, RefreshCw, ShieldAlert, Sparkles } from "lucide-react";
import { useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { cn, formatTimecode } from "@/lib/utils";
import type { SegmentInfo } from "@/types/studio";

interface SegmentScriptEditorProps {
  segments: SegmentInfo[];
  selectedSegmentId: string | null;
  onSelectSegment: (seg: SegmentInfo) => void;
  onRegenerate: (segmentId: string, translatedText: string) => Promise<void>;
}

export function SegmentScriptEditor({
  segments,
  selectedSegmentId,
  onSelectSegment,
  onRegenerate,
}: SegmentScriptEditorProps) {
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [busyId, setBusyId] = useState<string | null>(null);

  const handleRegenerate = async (seg: SegmentInfo) => {
    const text = drafts[seg.id] ?? seg.translated_text;
    setBusyId(seg.id);
    try {
      await onRegenerate(seg.id, text);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <Card className="flex flex-col overflow-hidden">
      <CardHeader>
        <div className="flex items-center gap-2">
          <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
          <CardTitle>Segment Script Editor</CardTitle>
        </div>
        <Badge variant="secondary">
          {segments.filter((s) => !s.skip_dub).length} Dialogue ·{" "}
          {segments.filter((s) => s.skip_dub).length} Locked
        </Badge>
      </CardHeader>

      <CardContent className="p-3 flex-1 min-h-0">
        <ScrollArea className="h-[340px] pr-2">
          <div className="space-y-2.5">
            {segments.map((seg) => {
              const isSelected = seg.id === selectedSegmentId;
              const currentText = drafts[seg.id] ?? seg.translated_text;

              return (
                <div
                  key={seg.id}
                  onClick={() => onSelectSegment(seg)}
                  className={cn(
                    "rounded-md border p-2.5 transition-colors cursor-pointer",
                    seg.skip_dub
                      ? "border-amber-500/25 bg-amber-950/15"
                      : isSelected
                        ? "border-cyan-500/60 bg-cyan-950/20"
                        : "border-zinc-800 bg-zinc-950/60 hover:border-zinc-700"
                  )}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      {seg.skip_dub ? (
                        <Badge variant="amber">
                          <Lock className="h-2.5 w-2.5" />
                          {seg.segment_type.toUpperCase()} LOCKED
                        </Badge>
                      ) : (
                        <Badge variant="default">{seg.speaker_label}</Badge>
                      )}
                      <span className="font-mono text-[11px] text-zinc-400">
                        {formatTimecode(seg.start_sec)} → {formatTimecode(seg.end_sec)}
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5 font-mono text-[10px] text-zinc-400">
                      {!seg.skip_dub && (
                        <>
                          <span>atempo {seg.atempo_factor.toFixed(2)}x</span>
                          <span>·</span>
                          <span>budget {seg.syllable_budget || "auto"} syl</span>
                        </>
                      )}
                      {seg.lock_reason && (
                        <span className="text-amber-300/90">{seg.lock_reason}</span>
                      )}
                    </div>
                  </div>

                  {seg.skip_dub ? (
                    <div className="mt-2 flex items-center gap-2 rounded bg-zinc-900/70 px-2.5 py-1.5 text-[11px] text-amber-200/80">
                      <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                      <span>
                        {seg.source_text ||
                          `Gate 3 locked (${seg.lock_reason ?? seg.segment_type}) — preserved untouched in final mix.`}
                      </span>
                    </div>
                  ) : (
                    <div className="mt-2 space-y-2">
                      <p className="text-[11px] text-zinc-400">
                        {seg.source_text ||
                          "Detected speech interval ready for Milestone 2 ASR & isochronous translation."}
                      </p>
                      <div className="flex gap-2">
                        <textarea
                          rows={2}
                          value={currentText}
                          onChange={(e) =>
                            setDrafts((prev) => ({ ...prev, [seg.id]: e.target.value }))
                          }
                          placeholder="Translated dialogue script (edit & regenerate segment)..."
                          className="flex-1 resize-none rounded border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-cyan-500 focus:outline-none"
                        />
                        <Button
                          size="sm"
                          variant="secondary"
                          disabled={busyId === seg.id}
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleRegenerate(seg);
                          }}
                          className="self-end"
                        >
                          <RefreshCw
                            className={cn("h-3 w-3", busyId === seg.id && "animate-spin")}
                          />
                          {busyId === seg.id ? "Synthesizing..." : "Regenerate Line"}
                        </Button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </ScrollArea>
      </CardContent>
    </Card>
  );
}
