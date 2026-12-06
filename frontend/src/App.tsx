import { AudioWaveform, Cloud, Film, FolderOpen, Play, RotateCcw, Settings, ShieldCheck, Upload } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { ChunkProgressQueue } from "@/components/studio/ChunkProgressQueue";
import { SegmentScriptEditor } from "@/components/studio/SegmentScriptEditor";
import { StudioSettingsModal } from "@/components/studio/StudioSettingsModal";
import { VideoPreviewPanel } from "@/components/studio/VideoPreviewPanel";
import { WaveformTimelinePanel } from "@/components/studio/WaveformTimelinePanel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { DEMO_STUDIO_BUNDLE } from "@/data/demoStudioState";
import {
  createDubJob,
  DEFAULT_ENGINE_URL,
  fetchAIStudioSettings,
  fetchHealth,
  fetchJobs,
  fetchJobStatus,
  pickNativeVideoFile,
  regenerateSegment,
  resolveEngineUrl,
  resolveWsUrl,
  resumeJob,
  sanitizeLocalPath,
  uploadVideoFile,
} from "@/lib/api";
import type { AIStudioSettings, HealthStatus, JobBundle, LipSyncMode, SegmentInfo } from "@/types/studio";

export function App() {
  const [engineUrl, setEngineUrl] = useState(DEFAULT_ENGINE_URL);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [bundle, setBundle] = useState<JobBundle>(DEMO_STUDIO_BUNDLE);
  const [isLiveJob, setIsLiveJob] = useState(false);

  const [sourcePathInput, setSourcePathInput] = useState("");
  const [targetLang, setTargetLang] = useState("hi");
  const [sourceLang, setSourceLang] = useState("auto");
  const [voiceMode, setVoiceMode] = useState<"fast_cpu" | "cloned">("fast_cpu");
  const [lipsyncMode, setLipsyncMode] = useState<LipSyncMode>("off");
  const [remoteWorkerUrl, setRemoteWorkerUrl] = useState("");
  const [uploading, setUploading] = useState(false);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [aiSettings, setAiSettings] = useState<AIStudioSettings>({
    has_api_key: false,
    api_key_preview: "",
    ai_studio_polish: false,
    gemini_model: "gemini-3.8-flash",
    available_models: ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite"],
    remote_worker_url: "",
  });

  const [selectedChunkIdx, setSelectedChunkIdx] = useState(0);
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(
    DEMO_STUDIO_BUNDLE.segments[1]?.id ?? null
  );
  const [playheadSec, setPlayheadSec] = useState(2.5);
  const [isPlaying, setIsPlaying] = useState(false);
  const [muteMuxedAudio, setMuteMuxedAudio] = useState(false);
  const [previewCacheBust, setPreviewCacheBust] = useState(1);
  const [liveMessage, setLiveMessage] = useState<string>("");
  const [statusBanner, setStatusBanner] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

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
            const pausedOrActive = jobs.find(
              (j) => j.status === "paused" || !["completed", "failed", "ready_for_dub"].includes(j.status)
            );
            if (pausedOrActive) {
              return fetchJobStatus(url, pausedOrActive.id).then((loaded) => {
                if (!active) return;
                setBundle(loaded);
                setIsLiveJob(true);
                setSourcePathInput(loaded.job.source_path);
                const msg =
                  loaded.status_message ||
                  loaded.job.config?.status_message ||
                  `Recovered job ${loaded.job.id} (${loaded.job.status})`;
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

  // Poll / subscribe via WebSocket when running a live job
  useEffect(() => {
    if (!isLiveJob) return;
    const jobId = bundle.job.id;
    const wsUrl = resolveWsUrl(engineUrl, `/ws/jobs/${jobId}`);
    const ws = new WebSocket(wsUrl);

    const refresh = () => {
      fetchJobStatus(engineUrl, jobId)
        .then((fresh) => {
          setBundle(fresh);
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
        if (msg.event === "chunk_ready" || msg.event === "segment_regenerated" || msg.event === "job_completed") {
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

  const handlePickFile = async () => {
    const picked = await pickNativeVideoFile();
    if (picked) {
      const cleaned = sanitizeLocalPath(picked);
      setSourcePathInput(cleaned);
      setStatusBanner(`Selected native file: ${cleaned}`);
      return;
    }
    fileInputRef.current?.click();
  };

  const handleBrowserFileSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      setUploading(true);
      setStatusBanner(`Uploading ${file.name} (${(file.size / 1e6).toFixed(1)} MB) to local sidecar...`);
      const res = await uploadVideoFile(engineUrl, file);
      setSourcePathInput(res.uploaded_path);
      setStatusBanner(`Uploaded ${res.filename} -> ${res.uploaded_path}`);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Failed to upload video file");
    } finally {
      setUploading(false);
    }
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
      setLiveMessage("Submitting job...");
      setStatusBanner("Submitting job to local FastAPI sidecar...");
      const created = await createDubJob(engineUrl, {
        source_path: cleanPath,
        source_language: sourceLang,
        target_language: targetLang,
        voice_mode: voiceMode,
        lipsync_mode: lipsyncMode,
        remote_worker_url: lipsyncMode === "remote_t4" ? remoteWorkerUrl.trim() : null,
      });
      const initial = await fetchJobStatus(engineUrl, created.job.id);
      setBundle(initial);
      setIsLiveJob(true);
      setSelectedChunkIdx(0);
      setPlayheadSec(0);
      setIsPlaying(false);
      setPreviewCacheBust(Date.now());
      setStatusBanner(
        `Running dubbing (${voiceMode}, lipsync=${lipsyncMode}) on job ${created.job.id}`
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

  const handleRegenerate = async (segmentId: string, translatedText: string) => {
    if (!isLiveJob) {
      setBundle((prev) => ({
        ...prev,
        segments: prev.segments.map((s) =>
          s.id === segmentId ? { ...s, translated_text: translatedText, status: "edited" } : s
        ),
      }));
      setStatusBanner("Demo edit saved locally. Connect live Python sidecar to persist to SQLite WAL.");
      return;
    }
    const res = await regenerateSegment(engineUrl, segmentId, { translated_text: translatedText });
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
  const aiPolishActive = Boolean(aiSettings.ai_studio_polish && aiSettings.has_api_key);

  return (
    <div className="min-h-screen bg-[#0B0D10] text-[#E1E2EB] flex flex-col">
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
              ? `Saved Google AI Studio Polisher (${updated.gemini_model}) to workspace/settings.json.`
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
                      : "Demo Preview"}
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
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <div className="flex items-center rounded-[4px] border border-[#242933] bg-[#0B0D10] overflow-hidden">
                <Film className="ml-2 h-3.5 w-3.5 shrink-0 text-[#64748B]" />
                <input
                  type="text"
                  value={sourcePathInput}
                  onChange={(e) => setSourcePathInput(e.target.value)}
                  onBlur={() => setSourcePathInput((prev) => sanitizeLocalPath(prev))}
                  placeholder="D:\Media\movie_4k.mkv or Browse"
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
                  <option value="auto" className="bg-[#13171E]">AUTO</option>
                  <option value="en" className="bg-[#13171E]">EN</option>
                  <option value="hi" className="bg-[#13171E]">HI</option>
                  <option value="kn" className="bg-[#13171E]">KN</option>
                  <option value="te" className="bg-[#13171E]">TE</option>
                  <option value="ta" className="bg-[#13171E]">TA</option>
                </select>
                <span className="font-mono text-[11px] text-[#06B6D4]">→</span>
              </div>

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
                Voice:
              </span>
              <Tabs
                value={voiceMode}
                onValueChange={(v) => setVoiceMode(v as "fast_cpu" | "cloned")}
              >
                <TabsList>
                  <TabsTrigger value="fast_cpu">Fast CPU</TabsTrigger>
                  <TabsTrigger value="cloned">Cloned</TabsTrigger>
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
                    T4 Worker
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
              playheadSec={playheadSec}
              isPlaying={isPlaying}
              muteMuxedAudio={muteMuxedAudio}
              previewCacheBust={previewCacheBust}
              onSelectChunk={(idx) => {
                setSelectedChunkIdx(idx);
                const c = bundle.chunks.find((ch) => ch.chunk_index === idx);
                if (c) setPlayheadSec(c.start_sec);
              }}
              onPlayheadChange={setPlayheadSec}
              onPlayingChange={setIsPlaying}
            />
          </div>
          <div className="lg:col-span-5">
            <ChunkProgressQueue
              chunks={bundle.chunks}
              speakers={bundle.speakers}
              selectedChunkIdx={selectedChunkIdx}
              onSelectChunk={(idx) => {
                setSelectedChunkIdx(idx);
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
