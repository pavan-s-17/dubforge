import {
  AudioWaveform,
  Cloud,
  Download,
  Film,
  FolderOpen,
  Languages,
  Loader2,
  Play,
  RotateCcw,
  ScanSearch,
  Settings,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { ChunkProgressQueue } from "@/components/studio/ChunkProgressQueue";
import {
  SegmentScriptEditor,
  type SegmentRegenerateOverrides,
} from "@/components/studio/SegmentScriptEditor";
import { StudioSettingsModal } from "@/components/studio/StudioSettingsModal";
import { VideoPreviewPanel } from "@/components/studio/VideoPreviewPanel";
import { WaveformTimelinePanel } from "@/components/studio/WaveformTimelinePanel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { createEmptyStudioBundle } from "@/data/demoStudioState";
import {
  analyzeVideoLanguages,
  buildLocalMediaStreamUrl,
  createDubJob,
  DEFAULT_ENGINE_URL,
  fetchAIStudioSettings,
  fetchHealth,
  fetchJobs,
  fetchJobStatus,
  fetchTTSRoute,
  fetchVoiceBankArtists,
  pickNativeVideoFile,
  reassignSpeakerCast,
  regenerateSegment,
  resolveEngineUrl,
  resolveWsUrl,
  resumeJob,
  sanitizeLocalPath,
  uploadVideoFile,
} from "@/lib/api";
import { cn } from "@/lib/utils";
import type {
  AIStudioSettings,
  AsrMode,
  HealthStatus,
  JobBundle,
  LanguageAnalysisResult,
  LipSyncMode,
  SegmentInfo,
  TTSRouteInfo,
  VoiceBankArtist,
  VoiceMode,
} from "@/types/studio";

const BASE_SOURCE_LANG_OPTIONS: Array<{ code: string; label: string }> = [
  { code: "auto", label: "AUTO" },
  { code: "en", label: "EN · English" },
  { code: "hi", label: "HI · Hindi" },
  { code: "kn", label: "KN · Kannada" },
  { code: "te", label: "TE · Telugu" },
  { code: "ta", label: "TA · Tamil" },
  { code: "ml", label: "ML · Malayalam" },
  { code: "bn", label: "BN · Bengali" },
  { code: "mr", label: "MR · Marathi" },
  { code: "es", label: "ES · Spanish" },
  { code: "fr", label: "FR · French" },
  { code: "ja", label: "JA · Japanese" },
];

export function App() {
  const [engineUrl, setEngineUrl] = useState(DEFAULT_ENGINE_URL);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [bundle, setBundle] = useState<JobBundle>(() => createEmptyStudioBundle(""));
  const [isLiveJob, setIsLiveJob] = useState(false);

  const [sourcePathInput, setSourcePathInput] = useState("");
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [sourceLang, setSourceLang] = useState("auto");
  const [targetLang, setTargetLang] = useState("hi");
  const [dubOnlySourceLang, setDubOnlySourceLang] = useState(true);
  const [voiceMode, setVoiceMode] = useState<VoiceMode>("auto");
  const [asrMode, setAsrMode] = useState<AsrMode>("whisper_large_v3");
  const [lipsyncMode, setLipsyncMode] = useState<LipSyncMode>("off");
  const [remoteWorkerUrl, setRemoteWorkerUrl] = useState("");
  const [uploading, setUploading] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);

  const [scanningLangs, setScanningLangs] = useState(false);
  const [langAnalysis, setLangAnalysis] = useState<LanguageAnalysisResult | null>(null);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [aiSettings, setAiSettings] = useState<AIStudioSettings>({
    has_api_key: false,
    api_key_preview: "",
    ai_studio_polish: false,
    gemini_model: "gemini-3.8-flash",
    available_models: ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite"],
    remote_worker_url: "",
    commercial_safe_only: false,
  });
  const [ttsRoute, setTtsRoute] = useState<TTSRouteInfo | null>(null);

  const [selectedChunkIdx, setSelectedChunkIdx] = useState(0);
  const [viewMode, setViewMode] = useState<"master" | "chunk">("chunk");
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(null);
  const [playheadSec, setPlayheadSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [muteMuxedAudio, setMuteMuxedAudio] = useState(false);
  const [previewCacheBust, setPreviewCacheBust] = useState(1);
  const [liveMessage, setLiveMessage] = useState<string>("");
  const [statusBanner, setStatusBanner] = useState<string | null>(null);
  const [voiceBankArtists, setVoiceBankArtists] = useState<VoiceBankArtist[]>([]);
  const [castingSpeakerLabel, setCastingSpeakerLabel] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const completedSwitchRef = useRef<string | null>(null);

  const clearObjectPreviewUrl = () => {
    if (blobUrlRef.current) {
      URL.revokeObjectURL(blobUrlRef.current);
      blobUrlRef.current = null;
    }
  };

  useEffect(() => {
    return () => {
      clearObjectPreviewUrl();
    };
  }, []);

  useEffect(() => {
    let active = true;
    resolveEngineUrl().then((url) => {
      if (!active) return;
      setEngineUrl(url);
      fetchHealth(url)
        .then((h) => {
          if (!active) return;
          setHealth(h);
          fetchAIStudioSettings(url)
            .then((cfg) => {
              if (!active) return;
              setAiSettings(cfg);
              if (cfg.remote_worker_url) {
                setRemoteWorkerUrl((prev) => prev || cfg.remote_worker_url);
              }
            })
            .catch(() => undefined);
          return fetchJobs(url).then((jobs) => {
            if (!active || jobs.length === 0) return;
            const candidate =
              jobs.find(
                (j) =>
                  j.status === "paused" ||
                  !["completed", "failed", "ready_for_dub"].includes(j.status)
              ) ?? jobs.find((j) => j.status === "completed");
            if (candidate) {
              return fetchJobStatus(url, candidate.id).then((loaded) => {
                if (!active) return;
                setBundle(loaded);
                setIsLiveJob(true);
                setSourcePathInput(loaded.job.source_path);
                if (loaded.job.status === "completed") {
                  completedSwitchRef.current = loaded.job.id;
                  setViewMode("master");
                }
                const msg =
                  loaded.status_message ||
                  loaded.job.config?.status_message ||
                  `Loaded job ${loaded.job.id} (${loaded.job.status})`;
                setLiveMessage(String(msg));
                if (loaded.job.status === "paused") {
                  setStatusBanner(
                    `Interrupted job ${loaded.job.id} recovered at ${Math.round(loaded.job.progress)}% — click Resume Job to continue.`
                  );
                }
              });
            }
          });
        })
        .catch(() => active && setHealth(null));
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    fetchVoiceBankArtists(engineUrl, targetLang)
      .then((res) => {
        if (active) setVoiceBankArtists(res.artists ?? []);
      })
      .catch(() => {
        if (active) setVoiceBankArtists([]);
      });
    return () => {
      active = false;
    };
  }, [engineUrl, targetLang]);

  useEffect(() => {
    if (!health) return;
    let active = true;
    fetchTTSRoute(engineUrl, targetLang, voiceMode, aiSettings.commercial_safe_only)
      .then((route) => {
        if (active) setTtsRoute(route);
      })
      .catch(() => {
        if (active) setTtsRoute(null);
      });
    return () => {
      active = false;
    };
  }, [engineUrl, health, targetLang, voiceMode, aiSettings.remote_worker_url, aiSettings.commercial_safe_only]);

  // Poll / subscribe via WebSocket when running a live job
  useEffect(() => {
    if (!isLiveJob || !bundle.job.id) return;
    const jobId = bundle.job.id;
    const wsUrl = resolveWsUrl(engineUrl, `/ws/jobs/${jobId}`);
    const ws = new WebSocket(wsUrl);

    const refresh = () => {
      fetchJobStatus(engineUrl, jobId)
        .then((fresh) => {
          setBundle(fresh);
          if (fresh.job.status === "completed" && completedSwitchRef.current !== fresh.job.id) {
            completedSwitchRef.current = fresh.job.id;
            setViewMode("master");
            setPlayheadSec(0);
            setPreviewCacheBust(Date.now());
          }
          const msg = fresh.status_message || fresh.job.config?.status_message;
          if (typeof msg === "string" && msg) {
            setLiveMessage(msg);
          }
        })
        .catch(() => undefined);
    };

    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data) as {
          event?: string;
          data?: { progress?: number; status?: string; message?: string; chunk_index?: number };
        };
        if (msg.data?.message) {
          setLiveMessage(msg.data.message);
        }
        if (typeof msg.data?.progress === "number") {
          setBundle((prev) => ({
            ...prev,
            job: {
              ...prev.job,
              progress: msg.data?.progress ?? prev.job.progress,
              status: msg.data?.status ?? prev.job.status,
            },
          }));
        }
        if (msg.event === "job_completed") {
          completedSwitchRef.current = jobId;
          setViewMode("master");
          setPlayheadSec(0);
          setPreviewCacheBust(Date.now());
          refresh();
        } else if (
          msg.event === "chunk_ready" ||
          msg.event === "segment_regenerated" ||
          msg.event === "speaker_recast"
        ) {
          setPreviewCacheBust(Date.now());
          refresh();
        } else if (
          msg.event === "chunks_ready" ||
          msg.event === "speaker_bank_ready" ||
          msg.event === "chunk_separated" ||
          msg.event === "chunk_transcribed" ||
          msg.event === "chunk_translated"
        ) {
          refresh();
        }
      } catch {
        refresh();
      }
    };
    const timer = window.setInterval(refresh, 2500);
    return () => {
      window.clearInterval(timer);
      ws.close();
    };
  }, [isLiveJob, bundle.job.id, engineUrl]);

  const activeChunk = useMemo(
    () =>
      bundle.chunks.find((c) => c.chunk_index === selectedChunkIdx) ??
      bundle.chunks[0] ??
      null,
    [bundle.chunks, selectedChunkIdx]
  );

  const activeSegment = useMemo(
    () =>
      bundle.segments.find(
        (s) => playheadSec >= s.start_sec && playheadSec <= s.end_sec
      ) ??
      bundle.segments.find((s) => s.id === selectedSegmentId) ??
      null,
    [bundle.segments, playheadSec, selectedSegmentId]
  );

  const sourceLangOptions = useMemo(() => {
    const existingCodes = new Set(BASE_SOURCE_LANG_OPTIONS.map((o) => o.code));
    const extras = (langAnalysis?.languages ?? [])
      .filter((l) => !existingCodes.has(l.lang))
      .map((l) => ({ code: l.lang, label: `${l.lang.toUpperCase()} · ${l.label}` }));
    return [...BASE_SOURCE_LANG_OPTIONS, ...extras];
  }, [langAnalysis]);

  const runLanguageScan = async (targetPath: string, baseUrl = engineUrl) => {
    const clean = sanitizeLocalPath(targetPath);
    if (!clean) {
      setStatusBanner("Select or enter a video file path first to scan languages.");
      return;
    }
    setScanningLangs(true);
    try {
      const result = await analyzeVideoLanguages(baseUrl, clean, 8);
      setLangAnalysis(result);
      if (result.recommended_major_lang) {
        setSourceLang(result.recommended_major_lang);
      }
      if (result.languages.length > 0) {
        const summary = result.languages
          .map((l) => `${l.label} ${Math.round(l.share * 100)}%`)
          .join(", ");
        setStatusBanner(
          `Detected speech languages: ${summary}. Recommended major input: ${result.recommended_major_lang.toUpperCase()}.`
        );
      } else {
        setStatusBanner("Scan finished — no clear spoken intervals detected; using AUTO.");
      }
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Audio language scan failed");
    } finally {
      setScanningLangs(false);
    }
  };

  const resetWorkspaceForNewMedia = (cleanPath: string, nextPreviewUrl: string | null) => {
    setBundle(createEmptyStudioBundle(cleanPath));
    setIsLiveJob(false);
    completedSwitchRef.current = null;
    setSelectedChunkIdx(0);
    setSelectedSegmentId(null);
    setViewMode("chunk");
    setPlayheadSec(0);
    setIsPlaying(false);
    setLangAnalysis(null);
    setLiveMessage(cleanPath ? "Source video loaded — ready to dub" : "");
    setLocalPreviewUrl(nextPreviewUrl);
  };

  const handleFileObject = async (file: File) => {
    clearObjectPreviewUrl();
    const objectUrl = URL.createObjectURL(file);
    blobUrlRef.current = objectUrl;
    resetWorkspaceForNewMedia(file.name, objectUrl);

    try {
      setUploading(true);
      setStatusBanner(`Uploading ${file.name} (${(file.size / 1e6).toFixed(1)} MB) to local sidecar...`);
      const res = await uploadVideoFile(engineUrl, file);
      setSourcePathInput(res.uploaded_path);
      setBundle(createEmptyStudioBundle(res.uploaded_path));
      setStatusBanner(`Loaded ${res.filename} — scanning spoken languages...`);
      await runLanguageScan(res.uploaded_path, engineUrl);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Failed to upload video file");
    } finally {
      setUploading(false);
    }
  };

  const handlePickFile = async () => {
    const picked = await pickNativeVideoFile();
    if (picked) {
      clearObjectPreviewUrl();
      const cleaned = sanitizeLocalPath(picked);
      setSourcePathInput(cleaned);
      resetWorkspaceForNewMedia(cleaned, buildLocalMediaStreamUrl(engineUrl, cleaned));
      setStatusBanner(`Selected ${cleaned} — scanning spoken languages...`);
      await runLanguageScan(cleaned, engineUrl);
      return;
    }
    fileInputRef.current?.click();
  };

  const handleBrowserFileSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    await handleFileObject(file);
  };

  const handleStartJob = async () => {
    const cleanPath = sanitizeLocalPath(sourcePathInput);
    setSourcePathInput(cleanPath);
    if (!cleanPath) {
      setStatusBanner("Provide or browse a local video file first.");
      return;
    }
    if (lipsyncMode === "remote_t4" && !remoteWorkerUrl.trim()) {
      setStatusBanner("Enter your Kaggle / Colab T4 trycloudflare.com URL before starting Remote T4 mode.");
      return;
    }
    try {
      clearObjectPreviewUrl();
      setLocalPreviewUrl(null);
      completedSwitchRef.current = null;
      setLiveMessage("Submitting job...");
      setStatusBanner("Submitting job to local FastAPI sidecar...");
      const created = await createDubJob(engineUrl, {
        source_path: cleanPath,
        source_language: sourceLang,
        target_language: targetLang,
        dub_only_source_lang: dubOnlySourceLang,
        voice_mode: voiceMode,
        casting_mode: voiceMode === "dubbing_artist_bank" ? "dubbing_artist_bank" : "actor_clone",
        asr_mode: asrMode,
        lipsync_mode: lipsyncMode,
        remote_worker_url: remoteWorkerUrl.trim() || aiSettings.remote_worker_url || null,
      });
      const initial = await fetchJobStatus(engineUrl, created.job.id);
      setBundle(initial);
      setIsLiveJob(true);
      setViewMode("chunk");
      setSelectedChunkIdx(0);
      setPlayheadSec(0);
      setIsPlaying(false);
      setPreviewCacheBust(Date.now());
      setStatusBanner(
        `Running dubbing (${sourceLang.toUpperCase()} → ${targetLang.toUpperCase()}, ${
          sourceLang !== "auto" && dubOnlySourceLang ? "Major-Lang Lock ON" : "All Dialogue"
        }, lipsync=${lipsyncMode}) on job ${created.job.id}`
      );
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Failed to start job");
    }
  };

  const handleResumeJob = async () => {
    if (!isLiveJob) return;
    try {
      await resumeJob(engineUrl, bundle.job.id);
      setLiveMessage("Resuming from SQLite WAL checkpoint...");
      setStatusBanner(`Resumed job ${bundle.job.id} from last checkpoint.`);
      const fresh = await fetchJobStatus(engineUrl, bundle.job.id);
      setBundle(fresh);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Failed to resume job");
    }
  };

  const handleSelectSegment = (seg: SegmentInfo) => {
    setSelectedSegmentId(seg.id);
    setSelectedChunkIdx(seg.chunk_index);
    setPlayheadSec(seg.start_sec);
  };

  const handleRegenerate = async (
    segmentId: string,
    translatedText: string,
    overrides?: SegmentRegenerateOverrides
  ) => {
    if (!isLiveJob) {
      setBundle((prev) => ({
        ...prev,
        segments: prev.segments.map((s) =>
          s.id === segmentId
            ? { ...s, translated_text: translatedText, ...overrides, status: "edited" }
            : s
        ),
      }));
      setStatusBanner("Start processing a job before regenerating audio segments.");
      return;
    }
    const res = await regenerateSegment(engineUrl, segmentId, {
      translated_text: translatedText,
      emotion: overrides?.emotion,
      intensity: overrides?.intensity,
      gender: overrides?.gender,
    });
    setBundle((prev) => ({
      ...prev,
      segments: prev.segments.map((s) => (s.id === segmentId ? res.segment : s)),
    }));
    setPreviewCacheBust(Date.now());
    setStatusBanner(
      `Regenerated segment in ${res.elapsed_sec?.toFixed(2) ?? "<3"}s — chunk preview refreshed.`
    );
  };

  const isPausedJob = isLiveJob && bundle.job.status === "paused";
  const isMasterReady = Boolean(
    isLiveJob &&
      bundle.job.id &&
      (bundle.final_master_ready ||
        bundle.job.final_master_ready ||
        bundle.job.status === "completed")
  );
  const aiPolishActive = Boolean(aiSettings.ai_studio_polish && aiSettings.has_api_key);

  return (
    <div
      className={cn(
        "min-h-screen bg-[#0B0D10] text-[#E1E2EB] flex flex-col transition-colors",
        isDraggingFile && "ring-2 ring-inset ring-[#06B6D4]"
      )}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDraggingFile(true);
      }}
      onDragLeave={() => setIsDraggingFile(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDraggingFile(false);
        const file = e.dataTransfer.files?.[0];
        if (file) {
          void handleFileObject(file);
        }
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*,audio/*"
        className="hidden"
        onChange={(e) => void handleBrowserFileSelected(e)}
      />

      <StudioSettingsModal
        open={settingsOpen}
        engineUrl={engineUrl}
        sidecarOnline={Boolean(health)}
        initialSettings={aiSettings}
        remoteWorkerUrl={remoteWorkerUrl}
        onRemoteWorkerUrlChange={setRemoteWorkerUrl}
        onSaved={(updated) => {
          setAiSettings(updated);
          if (updated.remote_worker_url !== undefined) {
            setRemoteWorkerUrl(updated.remote_worker_url);
          }
          setStatusBanner(
            updated.ai_studio_polish && updated.has_api_key
              ? `Saved ${updated.use_vertexai ? "Vertex AI Express Mode" : "Google AI Studio Polisher"} (${updated.gemini_model}) to workspace/settings.json.`
              : "Saved settings — running 100% offline with local IndicTrans2 CT2."
          );
        }}
        onClose={() => setSettingsOpen(false)}
      />

      {/* Obsidian Fairlight Top Transport & Job Console Bar */}
      <header className="sticky top-0 z-40 border-b border-[#242933] bg-[#13171E] px-3 py-2">
        <div className="mx-auto flex max-w-[1640px] flex-col gap-2">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex items-center gap-2.5">
              <div className="flex h-7 w-7 items-center justify-center rounded-[4px] bg-[#06B6D4] text-[#0B0D10] glow-cyan">
                <AudioWaveform className="h-4 w-4" />
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-sm font-semibold tracking-[-0.01em] text-[#E1E2EB]">
                  DubForge Studio
                </h1>
                <Badge variant="emerald">₹0 Local-First</Badge>
                <div className="inline-flex items-center gap-1.5 rounded-[2px] border border-[#242933] bg-[#0B0D10] px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.04em]">
                  <span
                    className={
                      health
                        ? "h-1.5 w-1.5 rounded-full bg-[#10B981] glow-emerald"
                        : "h-1.5 w-1.5 rounded-full bg-[#64748B]"
                    }
                  />
                  <span className={health ? "text-[#4EDEA3]" : "text-[#94A3B8]"}>
                    {health
                      ? `Sidecar Online (${health.sqlite_journal_mode.toUpperCase()})`
                      : "Sidecar Offline"}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(true)}
                  title="Configure optional Google AI Studio script polisher & T4 GPU worker"
                  className={
                    aiPolishActive
                      ? "inline-flex items-center gap-1 rounded-[2px] border border-[#06B6D4]/50 bg-[#06B6D4]/15 px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-[0.04em] text-[#4CD7F6] cursor-pointer"
                      : "inline-flex items-center gap-1 rounded-[2px] border border-[#242933] bg-[#0B0D10] px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-[0.04em] text-[#94A3B8] hover:text-[#E1E2EB] cursor-pointer"
                  }
                >
                  {aiPolishActive ? `AI Studio: ${aiSettings.gemini_model}` : "Offline IndicTrans2"}
                </button>
                {aiSettings.commercial_safe_only && (
                  <Badge variant="emerald">Commercial-Safe Only</Badge>
                )}
                {ttsRoute && (
                  <Badge
                    variant={ttsRoute.remote_required ? "amber" : ttsRoute.worker_reachable ? "default" : "secondary"}
                    title={ttsRoute.draft_cpu_fallback_warning || "Resolved Stage 6 Voice Engine"}
                  >
                    {voiceMode === "auto" ? `Auto → ${ttsRoute.label}` : ttsRoute.label}
                  </Badge>
                )}
                <button
                  type="button"
                  onClick={() => setLipsyncMode((m) => (m === "remote_t4" ? "off" : "remote_t4"))}
                  title={
                    ttsRoute?.worker_health?.musetalk_error
                      ? `MuseTalk 1.5 T4: ${String(ttsRoute.worker_health.musetalk_error)}`
                      : "Toggle Stage 8 Selective Lip-Sync (MuseTalk 1.5 T4)"
                  }
                  className={cn(
                    "inline-flex items-center gap-1 rounded-[2px] border px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-[0.04em] transition-colors cursor-pointer",
                    lipsyncMode !== "off" && ttsRoute?.worker_health?.musetalk_loaded
                      ? "border-[#10B981]/60 bg-[#10B981]/15 text-[#4EDEA3]"
                      : lipsyncMode !== "off"
                        ? "border-[#FFB95F]/60 bg-[#FFB95F]/15 text-[#FFB95F]"
                        : "border-[#242933] bg-[#0B0D10] text-[#94A3B8] hover:text-[#E1E2EB]"
                  )}
                >
                  <span>
                    {ttsRoute?.worker_health?.musetalk_loaded
                      ? `MuseTalk 1.5 T4 (${ttsRoute.worker_health.musetalk_device || "GPU"})`
                      : lipsyncMode !== "off"
                        ? "MuseTalk 1.5 T4: Standby"
                        : "Lip-Sync (MuseTalk 1.5 T4): Off"}
                  </span>
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <div className="flex items-center rounded-[4px] border border-[#242933] bg-[#0B0D10] overflow-hidden">
                <Film className="ml-2 h-3.5 w-3.5 shrink-0 text-[#64748B]" />
                <input
                  type="text"
                  value={sourcePathInput}
                  onChange={(e) => setSourcePathInput(e.target.value)}
                  onBlur={() => {
                    const cleaned = sanitizeLocalPath(sourcePathInput);
                    setSourcePathInput(cleaned);
                    if (cleaned && !isLiveJob && !blobUrlRef.current) {
                      setLocalPreviewUrl(buildLocalMediaStreamUrl(engineUrl, cleaned));
                    }
                  }}
                  placeholder="Select or drop a video file to begin..."
                  className="h-7 w-64 bg-transparent px-2 font-mono text-[11px] text-[#E1E2EB] placeholder:text-[#64748B] focus:outline-none"
                />
                <button
                  type="button"
                  disabled={uploading}
                  onClick={() => void handlePickFile()}
                  className="flex h-7 items-center gap-1 border-l border-[#242933] bg-[#181C24] px-2.5 text-[11px] font-medium text-[#BCC9CD] hover:bg-[#272A30] hover:text-[#E1E2EB] disabled:opacity-45 cursor-pointer"
                >
                  {uploading ? (
                    <Upload className="h-3 w-3 animate-pulse text-[#4CD7F6]" />
                  ) : (
                    <FolderOpen className="h-3 w-3 text-[#4CD7F6]" />
                  )}
                  {uploading ? "Uploading..." : "Browse"}
                </button>
              </div>

              <Button
                variant="secondary"
                size="default"
                onClick={() => setSettingsOpen(true)}
                title="AI Studio & T4 Worker Settings"
              >
                <Settings className="h-3.5 w-3.5 text-[#4CD7F6]" />
                Settings
              </Button>

              {isPausedJob && (
                <Button variant="secondary" size="default" onClick={() => void handleResumeJob()}>
                  <RotateCcw className="h-3.5 w-3.5 text-[#FFB95F]" />
                  Resume Job
                </Button>
              )}

              <Button size="default" disabled={uploading} onClick={() => void handleStartJob()}>
                <Play className="h-3.5 w-3.5" />
                Process Video
              </Button>

              {isMasterReady ? (
                <a
                  href={`${engineUrl}/jobs/${bundle.job.id}/output?download=1`}
                  download="final_master_dubbed.mp4"
                  className="inline-flex h-7 items-center gap-1.5 rounded-[4px] border border-[#10B981] bg-[#10B981] px-3 text-[11px] font-bold uppercase tracking-[0.03em] text-[#0B0D10] hover:bg-[#4EDEA3] glow-emerald transition-colors"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export Master MP4
                </a>
              ) : (
                <Button
                  size="default"
                  variant="secondary"
                  disabled
                  title="Completes once final_master_dubbed.mp4 is ready"
                >
                  <Download className="h-3.5 w-3.5 text-[#64748B]" />
                  Export Master MP4
                </Button>
              )}
            </div>
          </div>

          {/* Pipeline Controls Console Sub-row */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#242933] pt-2">
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-1 rounded-[4px] border border-[#242933] bg-[#0B0D10] px-2 h-7">
                <span className="text-[10px] font-semibold uppercase tracking-[0.04em] text-[#94A3B8]">
                  Lang:
                </span>
                <select
                  aria-label="Source language"
                  value={sourceLang}
                  onChange={(e) => setSourceLang(e.target.value)}
                  className="bg-transparent font-mono text-[11px] text-[#E1E2EB] focus:outline-none cursor-pointer"
                >
                  {sourceLangOptions.map((opt) => (
                    <option key={opt.code} value={opt.code} className="bg-[#13171E]">
                      {opt.label}
                    </option>
                  ))}
                </select>
                <span className="font-mono text-[11px] text-[#06B6D4]">→</span>
              </div>

              <Button
                size="sm"
                variant="secondary"
                disabled={scanningLangs || !sourcePathInput.trim()}
                onClick={() => void runLanguageScan(sourcePathInput)}
                title="Sample Silero VAD speech intervals to detect all spoken languages"
              >
                {scanningLangs ? (
                  <Loader2 className="h-3 w-3 animate-spin text-[#4CD7F6]" />
                ) : (
                  <ScanSearch className="h-3 w-3 text-[#4CD7F6]" />
                )}
                {scanningLangs ? "Scanning..." : "Scan Audio"}
              </Button>

              {sourceLang !== "auto" && (
                <button
                  type="button"
                  onClick={() => setDubOnlySourceLang((v) => !v)}
                  title="Preserve secondary languages untouched while dubbing only the selected major language"
                  className={cn(
                    "inline-flex h-7 items-center gap-1 rounded-[4px] border px-2 font-mono text-[10px] uppercase tracking-[0.04em] transition-colors cursor-pointer",
                    dubOnlySourceLang
                      ? "border-[#8B5CF6]/60 bg-[#8B5CF6]/20 text-[#A78BFA]"
                      : "border-[#242933] bg-[#0B0D10] text-[#94A3B8] hover:text-[#E1E2EB]"
                  )}
                >
                  <Languages className="h-3 w-3" />
                  {dubOnlySourceLang
                    ? `Only ${sourceLang.toUpperCase()} Dubbed`
                    : "Dub All Spoken"}
                </button>
              )}

              <Tabs value={targetLang} onValueChange={setTargetLang}>
                <TabsList>
                  <TabsTrigger value="hi">Hindi</TabsTrigger>
                  <TabsTrigger value="kn">Kannada</TabsTrigger>
                  <TabsTrigger value="te">Telugu</TabsTrigger>
                  <TabsTrigger value="ta">Tamil</TabsTrigger>
                  <TabsTrigger value="es">Spanish</TabsTrigger>
                </TabsList>
              </Tabs>

              <span className="ml-1 text-[10px] font-semibold uppercase tracking-[0.05em] text-[#94A3B8]">
                Voice Engine:
              </span>
              <Tabs
                value={voiceMode}
                onValueChange={(v) => setVoiceMode(v as VoiceMode)}
              >
                <TabsList>
                  <TabsTrigger value="auto">Auto (Recommended)</TabsTrigger>
                  <TabsTrigger value="indic_f5">IndicF5 Clone</TabsTrigger>
                  <TabsTrigger value="dubbing_artist_bank">Artist Bank</TabsTrigger>
                  <TabsTrigger value="indic_parler">Indic-Parler</TabsTrigger>
                  <TabsTrigger value="chatterbox">Chatterbox</TabsTrigger>
                  <TabsTrigger value="fast_cpu">Fast CPU</TabsTrigger>
                </TabsList>
              </Tabs>

              <span className="ml-1 text-[10px] font-semibold uppercase tracking-[0.05em] text-[#94A3B8]">
                ASR Quality:
              </span>
              <Tabs
                value={asrMode}
                onValueChange={(v) => setAsrMode(v as AsrMode)}
              >
                <TabsList>
                  <TabsTrigger value="whisper_large_v3">Whisper Large-v3</TabsTrigger>
                  <TabsTrigger value="gemini_cinema">Gemini Cinema Audio</TabsTrigger>
                  <TabsTrigger value="fast_small">Fast Small</TabsTrigger>
                </TabsList>
              </Tabs>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-[#94A3B8]">
                Lip-Sync:
              </span>
              <Tabs
                value={lipsyncMode}
                onValueChange={(v) => setLipsyncMode(v as LipSyncMode)}
              >
                <TabsList>
                  <TabsTrigger value="off">Off (-c:v copy)</TabsTrigger>
                  <TabsTrigger value="draft_musetalk">Draft 256</TabsTrigger>
                  <TabsTrigger value="master_latentsync">Master 512</TabsTrigger>
                  <TabsTrigger value="remote_t4">
                    <Cloud className="mr-1 h-3 w-3" />
                    MuseTalk 1.5 T4
                  </TabsTrigger>
                </TabsList>
              </Tabs>

              {lipsyncMode === "remote_t4" && (
                <input
                  type="url"
                  value={remoteWorkerUrl}
                  onChange={(e) => setRemoteWorkerUrl(e.target.value)}
                  placeholder="https://xxxx.trycloudflare.com"
                  className="h-7 w-52 rounded-[4px] border border-[#06B6D4]/50 bg-[#0B0D10] px-2 font-mono text-[11px] text-[#4CD7F6] placeholder:text-[#64748B] focus:border-[#4CD7F6] focus:outline-none"
                />
              )}
            </div>
          </div>

          {/* Detected Multi-Language Telemetry Strip */}
          {langAnalysis && langAnalysis.languages.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 border-t border-[#242933] pt-1.5 text-[10px]">
              <span className="font-mono uppercase tracking-[0.05em] text-[#94A3B8]">
                Detected Speech ({langAnalysis.sampled_intervals} VAD intervals):
              </span>
              {langAnalysis.languages.map((item) => {
                const isMajor = item.lang === langAnalysis.recommended_major_lang;
                const isSelected = item.lang === sourceLang;
                return (
                  <button
                    key={item.lang}
                    type="button"
                    onClick={() => setSourceLang(item.lang)}
                    className={cn(
                      "inline-flex items-center gap-1 rounded-[3px] border px-2 py-0.5 font-mono transition-colors cursor-pointer tabular-nums",
                      isSelected
                        ? "border-[#06B6D4] bg-[#06B6D4]/20 text-[#4CD7F6]"
                        : "border-[#242933] bg-[#0B0D10] text-[#94A3B8] hover:text-[#E1E2EB]"
                    )}
                  >
                    <span>{item.label}</span>
                    <span className="font-semibold">{Math.round(item.share * 100)}%</span>
                    {isMajor && (
                      <span className="rounded-[2px] bg-[#10B981]/20 px-1 text-[9px] text-[#4EDEA3]">
                        MAJOR
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </header>

      {statusBanner && (
        <div className="border-b border-[#06B6D4]/25 bg-[#181C24] px-3 py-1.5 text-[11px] text-[#ACEDFF] flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5">
            <ShieldCheck className="h-3.5 w-3.5 text-[#06B6D4]" />
            {statusBanner}
          </span>
          <div className="flex items-center gap-2">
            {isPausedJob && (
              <Button size="sm" variant="default" onClick={() => void handleResumeJob()}>
                <RotateCcw className="h-3 w-3" />
                Resume Job
              </Button>
            )}
            <button
              type="button"
              onClick={() => setStatusBanner(null)}
              className="text-[#94A3B8] hover:text-[#E1E2EB] cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Main 4-Panel Fairlight Workstation Grid */}
      <main className="mx-auto flex w-full max-w-[1640px] flex-1 flex-col gap-2.5 p-2.5">
        <div className="grid grid-cols-1 gap-2.5 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <VideoPreviewPanel
              job={bundle.job}
              chunks={bundle.chunks}
              activeChunk={activeChunk}
              activeSegment={activeSegment}
              engineUrl={engineUrl}
              isLiveJob={isLiveJob}
              localPreviewUrl={localPreviewUrl}
              finalMasterReady={bundle.final_master_ready}
              viewMode={viewMode}
              playheadSec={playheadSec}
              isPlaying={isPlaying}
              muteMuxedAudio={muteMuxedAudio}
              previewCacheBust={previewCacheBust}
              onSelectMasterView={() => {
                setViewMode("master");
                setPlayheadSec(0);
              }}
              onSelectChunk={(idx) => {
                setSelectedChunkIdx(idx);
                setViewMode("chunk");
                const c = bundle.chunks.find((ch) => ch.chunk_index === idx);
                if (c) setPlayheadSec(c.start_sec);
              }}
              onPlayheadChange={setPlayheadSec}
              onPlayingChange={setIsPlaying}
              onRequestBrowse={() => void handlePickFile()}
            />
          </div>
          <div className="lg:col-span-5">
            <ChunkProgressQueue
              chunks={bundle.chunks}
              speakers={bundle.speakers}
              selectedChunkIdx={selectedChunkIdx}
              engineUrl={engineUrl}
              isLiveJob={isLiveJob}
              previewCacheBust={previewCacheBust}
              voiceBankArtists={voiceBankArtists}
              castingSpeakerLabel={castingSpeakerLabel}
              onReassignSpeaker={async (speakerLabel, artistId) => {
                if (!isLiveJob) {
                  const chosen = voiceBankArtists.find((a) => a.artist_id === artistId);
                  setBundle((prev) => ({
                    ...prev,
                    speakers: prev.speakers.map((s) =>
                      s.speaker_label === speakerLabel
                        ? {
                            ...s,
                            casting_mode: artistId === "actor_clone" ? "actor_clone" : "dubbing_artist_bank",
                            casting_artist_id: artistId,
                            casting_artist_name:
                              artistId === "actor_clone"
                                ? "On-Screen Actor Clone"
                                : chosen?.display_name || artistId,
                          }
                        : s
                    ),
                  }));
                  return;
                }
                setCastingSpeakerLabel(speakerLabel);
                try {
                  const res = await reassignSpeakerCast(engineUrl, bundle.job.id, speakerLabel, {
                    casting_artist_id: artistId,
                    casting_mode: artistId === "actor_clone" ? "actor_clone" : "dubbing_artist_bank",
                    regenerate: true,
                  });
                  const fresh = await fetchJobStatus(engineUrl, bundle.job.id);
                  setBundle(fresh);
                  setPreviewCacheBust(Date.now());
                  setStatusBanner(
                    `Locked ${speakerLabel} → ${res.speaker.casting_artist_name || artistId} (${res.regenerated_segments} line(s) re-rendered).`
                  );
                } catch (err) {
                  setStatusBanner(
                    err instanceof Error ? err.message : "Failed to reassign character voice"
                  );
                } finally {
                  setCastingSpeakerLabel(null);
                }
              }}
              onSelectChunk={(idx) => {
                setSelectedChunkIdx(idx);
                setViewMode("chunk");
                const c = bundle.chunks.find((ch) => ch.chunk_index === idx);
                if (c) setPlayheadSec(c.start_sec);
              }}
              jobProgress={bundle.job.progress}
              statusMessage={liveMessage || bundle.status_message}
            />
          </div>
        </div>

        <WaveformTimelinePanel
          jobId={bundle.job.id}
          engineUrl={engineUrl}
          isLiveJob={isLiveJob}
          activeChunk={activeChunk}
          durationSec={bundle.job.duration_sec}
          segments={bundle.segments}
          playheadSec={playheadSec}
          isPlaying={isPlaying}
          selectedSegmentId={selectedSegmentId}
          previewCacheBust={previewCacheBust}
          onSelectSegment={handleSelectSegment}
          onSeek={setPlayheadSec}
          onStemMixOverrideChange={setMuteMuxedAudio}
        />

        <SegmentScriptEditor
          segments={bundle.segments}
          selectedSegmentId={selectedSegmentId}
          onSelectSegment={handleSelectSegment}
          onRegenerate={handleRegenerate}
        />
      </main>
    </div>
  );
}

export default App;
