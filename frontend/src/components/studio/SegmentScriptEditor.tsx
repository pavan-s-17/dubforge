import { Languages, Lock, RefreshCw, ShieldAlert, Sparkles } from "lucide-react";
import { useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { cn, formatTimecode } from "@/lib/utils";
import type { SegmentInfo } from "@/types/studio";

export interface SegmentRegenerateOverrides {
  emotion?: string;
  intensity?: number;
  gender?: string;
}

interface SegmentScriptEditorProps {
  segments: SegmentInfo[];
  selectedSegmentId: string | null;
  onSelectSegment: (seg: SegmentInfo) => void;
  onRegenerate: (
    segmentId: string,
    translatedText: string,
    overrides?: SegmentRegenerateOverrides
  ) => Promise<void>;
}

const EMOTION_OPTIONS: Array<{ value: string; label: string; pillClass: string }> = [
  { value: "angry", label: "Angry", pillClass: "border-[#EF4444]/60 bg-[#EF4444]/20 text-[#FCA5A5]" },
  { value: "shouting", label: "Shouting", pillClass: "border-[#EF4444]/70 bg-[#EF4444]/25 text-[#FECACA]" },
  { value: "romantic", label: "Romantic", pillClass: "border-[#EC4899]/60 bg-[#EC4899]/20 text-[#F9A8D4]" },
  { value: "pleading", label: "Pleading", pillClass: "border-[#EC4899]/50 bg-[#EC4899]/15 text-[#FBCFE8]" },
  { value: "playful", label: "Playful", pillClass: "border-[#06B6D4]/60 bg-[#06B6D4]/20 text-[#4CD7F6]" },
  { value: "happy", label: "Happy", pillClass: "border-[#10B981]/60 bg-[#10B981]/20 text-[#4EDEA3]" },
  { value: "surprised", label: "Surprised", pillClass: "border-[#8B5CF6]/60 bg-[#8B5CF6]/20 text-[#C4B5FD]" },
  { value: "tense", label: "Tense", pillClass: "border-[#F59E0B]/60 bg-[#F59E0B]/20 text-[#FFB95F]" },
  { value: "sarcastic", label: "Sarcastic", pillClass: "border-[#F59E0B]/50 bg-[#F59E0B]/15 text-[#FCD34D]" },
  { value: "neutral", label: "Neutral", pillClass: "border-[#242933] bg-[#181C24] text-[#94A3B8]" },
];

function getEmotionPillClass(emotion: string): string {
  return (
    EMOTION_OPTIONS.find((e) => e.value === emotion)?.pillClass ??
    "border-[#242933] bg-[#181C24] text-[#94A3B8]"
  );
}

function estimateDraftSyllables(text: string): number {
  const cleaned = text.trim();
  if (!cleaned) return 0;
  const latinVowels = cleaned.match(/[aeiouy]+/gi)?.length ?? 0;
  const indicVowels = (cleaned.match(/[\u0900-\u0D7F]/g)?.length ?? 0) * 0.55;
  return Math.max(1, Math.round(latinVowels + indicVowels));
}

export function SegmentScriptEditor({
  segments,
  selectedSegmentId,
  onSelectSegment,
  onRegenerate,
}: SegmentScriptEditorProps) {
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [emotionDrafts, setEmotionDrafts] = useState<Record<string, string>>({});
  const [intensityDrafts, setIntensityDrafts] = useState<Record<string, number>>({});
  const [genderDrafts, setGenderDrafts] = useState<Record<string, string>>({});
  const [busyId, setBusyId] = useState<string | null>(null);

  const handleRegenerate = async (seg: SegmentInfo) => {
    const text = drafts[seg.id] ?? seg.translated_text;
    const emotion = emotionDrafts[seg.id] ?? seg.emotion ?? "neutral";
    const intensity = intensityDrafts[seg.id] ?? seg.intensity ?? 0.55;
    const gender = genderDrafts[seg.id] ?? seg.gender ?? "male";
    setBusyId(seg.id);
    try {
      await onRegenerate(seg.id, text, { emotion, intensity, gender });
    } finally {
      setBusyId(null);
    }
  };

  return (
    <Card className="flex flex-col overflow-hidden">
      <CardHeader>
        <div className="flex items-center gap-2">
          <Sparkles className="h-3.5 w-3.5 text-[#06B6D4]" />
          <CardTitle>Segment Script &amp; Emotion Cue Sheet</CardTitle>
        </div>
        <div className="flex items-center gap-1.5 font-mono text-[10px] tabular-nums">
          <Badge variant="emerald">
            {segments.filter((s) => !s.skip_dub).length} Dialogue
          </Badge>
          <Badge variant="amber">
            {segments.filter((s) => s.skip_dub).length} Locked
          </Badge>
        </div>
      </CardHeader>

      <CardContent className="p-0 flex-1 min-h-0">
        <ScrollArea className="h-[360px]">
          {segments.length === 0 ? (
            <div className="flex h-[220px] items-center justify-center px-4 text-center text-xs text-[#64748B]">
              No timeline segments yet. Select or drop a video file and click{" "}
              <span className="mx-1 font-semibold text-[#4CD7F6]">Process Video</span> to generate cues.
            </div>
          ) : (
            <div className="divide-y divide-[#242933]">
              {segments.map((seg) => {
                const isSelected = seg.id === selectedSegmentId;
                const currentText = drafts[seg.id] ?? seg.translated_text;
                const curEmotion = emotionDrafts[seg.id] ?? seg.emotion ?? "neutral";
                const curIntensity = intensityDrafts[seg.id] ?? seg.intensity ?? 0.55;
                const curGender = genderDrafts[seg.id] ?? seg.gender ?? "male";
                const isSfx = seg.segment_type === "sfx";
                const isSecondaryLang = seg.lock_reason === "secondary_language_locked";
                const draftSyls = estimateDraftSyllables(currentText);
                const budget = seg.syllable_budget || 0;
                const overBudget = budget > 0 && draftSyls > Math.round(budget * 1.15);

                return (
                  <div
                    key={seg.id}
                    onClick={() => onSelectSegment(seg)}
                    className={cn(
                      "px-3 py-2.5 transition-colors cursor-pointer",
                      seg.skip_dub
                        ? isSfx
                          ? "bg-[#8B5CF6]/[0.06] hover:bg-[#8B5CF6]/10"
                          : isSecondaryLang
                            ? "bg-[#06B6D4]/[0.05] hover:bg-[#06B6D4]/10"
                            : "bg-[#F59E0B]/[0.06] hover:bg-[#F59E0B]/10"
                        : isSelected
                          ? "bg-[#06B6D4]/[0.09]"
                          : "bg-[#0B0D10]/70 hover:bg-[#181C24]"
                    )}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {seg.skip_dub ? (
                          <Badge variant={isSfx || isSecondaryLang ? "violet" : "amber"}>
                            {isSecondaryLang ? (
                              <Languages className="h-2.5 w-2.5" />
                            ) : (
                              <Lock className="h-2.5 w-2.5" />
                            )}
                            {isSecondaryLang
                              ? `LANG LOCK (${(seg.detected_lang || "ALT").toUpperCase()})`
                              : `${seg.segment_type.toUpperCase()} LOCKED`}
                          </Badge>
                        ) : (
                          <>
                            <Badge variant="default">{seg.speaker_label}</Badge>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setGenderDrafts((prev) => ({
                                  ...prev,
                                  [seg.id]: curGender === "female" ? "male" : "female",
                                }));
                              }}
                              title="Click to toggle speaker voice gender before Regenerate"
                              className={cn(
                                "inline-flex items-center gap-1 rounded-[2px] border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-[0.04em] cursor-pointer transition-colors",
                                curGender === "female"
                                  ? "border-[#EC4899]/50 bg-[#EC4899]/15 text-[#F9A8D4]"
                                  : "border-[#06B6D4]/50 bg-[#06B6D4]/15 text-[#4CD7F6]"
                              )}
                            >
                              {curGender === "female" ? "♀ Female" : "♂ Male"}
                            </button>

                            <select
                              aria-label="Emotion override"
                              value={curEmotion}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) =>
                                setEmotionDrafts((prev) => ({
                                  ...prev,
                                  [seg.id]: e.target.value,
                                }))
                              }
                              className={cn(
                                "h-5 rounded-[2px] border px-1.5 font-mono text-[10px] font-semibold uppercase tracking-[0.04em] focus:outline-none cursor-pointer",
                                getEmotionPillClass(curEmotion)
                              )}
                            >
                              {EMOTION_OPTIONS.map((opt) => (
                                <option
                                  key={opt.value}
                                  value={opt.value}
                                  className="bg-[#13171E] text-[#E1E2EB]"
                                >
                                  {opt.label}
                                </option>
                              ))}
                            </select>

                            <div
                              className="inline-flex items-center gap-1.5 rounded-[2px] border border-[#242933] bg-[#0B0D10] px-1.5 py-0.5"
                              onClick={(e) => e.stopPropagation()}
                            >
                              <span className="font-mono text-[9px] uppercase text-[#94A3B8]">
                                Int
                              </span>
                              <input
                                type="range"
                                aria-label="Emotion intensity"
                                min={0.2}
                                max={2.0}
                                step={0.05}
                                value={curIntensity}
                                onChange={(e) =>
                                  setIntensityDrafts((prev) => ({
                                    ...prev,
                                    [seg.id]: parseFloat(e.target.value),
                                  }))
                                }
                                className="h-1 w-16 accent-[#06B6D4] cursor-pointer"
                              />
                              <span className="font-mono text-[10px] text-[#4CD7F6] tabular-nums w-7">
                                {curIntensity.toFixed(1)}
                              </span>
                            </div>

                            {seg.detected_lang && (
                              <Badge variant="emerald">{seg.detected_lang.toUpperCase()}</Badge>
                            )}
                          </>
                        )}
                        <span className="font-mono text-[11px] text-[#94A3B8] tabular-nums">
                          {formatTimecode(seg.start_sec)} → {formatTimecode(seg.end_sec)}
                        </span>
                      </div>

                      <div className="flex items-center gap-2 font-mono text-[10px] text-[#94A3B8] tabular-nums">
                        {!seg.skip_dub && (
                          <>
                            <span>
                              {(seg.source_rms_db ?? -18).toFixed(1)} dB
                            </span>
                            <span>·</span>
                            <span>atempo {seg.atempo_factor.toFixed(2)}x</span>
                            <Badge variant={overBudget ? "amber" : "emerald"}>
                              {budget ? `${draftSyls}/${budget} syl` : "auto budget"}
                            </Badge>
                          </>
                        )}
                        {seg.lock_reason && (
                          <span
                            className={
                              isSfx || isSecondaryLang ? "text-[#A78BFA]" : "text-[#FFB95F]"
                            }
                          >
                            {seg.lock_reason}
                          </span>
                        )}
                      </div>
                    </div>

                    {seg.skip_dub ? (
                      <div
                        className={cn(
                          "mt-2 flex items-center gap-2 rounded-[4px] border px-2.5 py-1.5 text-[11px]",
                          isSfx || isSecondaryLang
                            ? "border-[#8B5CF6]/30 bg-[#181C24] text-[#A78BFA]"
                            : "border-[#F59E0B]/30 bg-[#181C24] text-[#FFB95F]"
                        )}
                      >
                        <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                        <span>
                          {isSecondaryLang
                            ? `${seg.source_text ? `"${seg.source_text}" — ` : ""}Secondary language (${(seg.detected_lang || "non-source").toUpperCase()}) preserved in original voice.`
                            : seg.source_text ||
                              `Gate 3 locked (${seg.lock_reason ?? seg.segment_type}) — preserved untouched in final mix.`}
                        </span>
                      </div>
                    ) : (
                      <div className="mt-2 grid grid-cols-1 gap-2 lg:grid-cols-12 lg:items-center">
                        <div className="lg:col-span-5 rounded-[4px] border border-[#242933] bg-[#0B0D10] px-2.5 py-1.5 text-[12px] text-[#94A3B8]">
                          {seg.source_text ||
                            "Detected speech interval ready for ASR & isochronous translation."}
                        </div>
                        <div className="lg:col-span-7 flex gap-2">
                          <textarea
                            rows={2}
                            value={currentText}
                            onChange={(e) =>
                              setDrafts((prev) => ({ ...prev, [seg.id]: e.target.value }))
                            }
                            placeholder="Translated dialogue script (edit & regenerate segment)..."
                            className="flex-1 resize-none rounded-[4px] border border-[#242933] bg-[#0B0D10] px-2.5 py-1.5 text-[12px] text-[#E1E2EB] placeholder:text-[#64748B] focus:border-[#06B6D4] focus:outline-none"
                          />
                          <Button
                            size="sm"
                            variant="secondary"
                            disabled={busyId === seg.id}
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleRegenerate(seg);
                            }}
                            className="self-end shrink-0 border-[#242933] hover:border-[#06B6D4]/60"
                          >
                            <RefreshCw
                              className={cn(
                                "h-3 w-3 text-[#4CD7F6]",
                                busyId === seg.id && "animate-spin"
                              )}
                            />
                            {busyId === seg.id ? "Synthesizing..." : "<3s Regenerate"}
                          </Button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </ScrollArea>
      </CardContent>
    </Card>
  );
}
