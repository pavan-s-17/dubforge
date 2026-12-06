import { Cloud, FolderOpen, Play, Radio, RotateCcw, ShieldCheck, Sparkles, Upload } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { ChunkProgressQueue } from "@/components/studio/ChunkProgressQueue";
import { SegmentScriptEditor } from "@/components/studio/SegmentScriptEditor";
import { VideoPreviewPanel } from "@/components/studio/VideoPreviewPanel";
import { WaveformTimelinePanel } from "@/components/studio/WaveformTimelinePanel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { DEMO_STUDIO_BUNDLE } from "@/data/demoStudioState";
import {
  createDubJob,
  DEFAULT_ENGINE_URL,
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
import type { HealthStatus, JobBundle, LipSyncMode, SegmentInfo } from "@/types/studio";

export function App() {
  const [engineUrl, setEngineUrl] = useState(DEFAULT_ENGINE_URL);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [bundle, setBundle] = useState<JobBundle>(DEMO_STUDIO_BUNDLE);
  const [isLiveJob, setIsLiveJob] = useState(false);

  const [sourcePathInput, setSourcePathInput] = useState("");
  const [targetLang, setTargetLang] = useState("hi");
  const [voiceMode, setVoiceMode] = useState<"fast_cpu" | "cloned">("fast_cpu");
  const [lipsyncMode, setLipsyncMode] = useState<LipSyncMode>("off");
  const [remoteWorkerUrl, setRemoteWorkerUrl] = useState("");
  const [uploading, setUploading] = useState(false);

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
        source_language: "auto",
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

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col">
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*,audio/*"
        className="hidden"
        onChange={(e) => void handleBrowserFileSelected(e)}
      />

      {/* Studio Top Bar */}
      <header className="border-b border-zinc-800/90 bg-zinc-900/75 px-4 py-2.5 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1600px] flex-col gap-2">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 items-center justify-center rounded-md bg-cyan-500/15 border border-cyan-500/40 text-cyan-400">
                <Sparkles className="h-4 w-4" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-sm font-bold tracking-tight text-zinc-100">DubForge Studio</h1>
                  <Badge variant="emerald">₹0 Local-First</Badge>
                  <Badge variant={health ? "default" : "secondary"}>
                    <Radio className="h-2.5 w-2.5" />
                    {health
                      ? `Sidecar Online (${health.sqlite_journal_mode.toUpperCase()})`
                      : "Demo Preview Mode"}
                  </Badge>
                </div>
                <p className="text-[11px] text-zinc-400">
                  Scene-Aware 4K Pass-Through · 3-Gate Dialogue Isolation · Interactive Stem Timeline
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={sourcePathInput}
                onChange={(e) => setSourcePathInput(e.target.value)}
                onBlur={() => setSourcePathInput((prev) => sanitizeLocalPath(prev))}
                placeholder="Local video path (e.g. D:\Media\movie_4k.mkv) or Browse"
                className="h-8 w-72 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-cyan-500 focus:outline-none"
              />
              <Button
                variant="secondary"
                size="default"
                disabled={uploading}
                onClick={() => void handlePickFile()}
              >
                {uploading ? (
                  <Upload className="h-3.5 w-3.5 animate-pulse" />
                ) : (
                  <FolderOpen className="h-3.5 w-3.5" />
                )}
                {uploading ? "Uploading..." : "Browse"}
              </Button>

              {isPausedJob && (
                <Button variant="secondary" size="default" onClick={() => void handleResumeJob()}>
                  <RotateCcw className="h-3.5 w-3.5 text-amber-400" />
                  Resume Job
                </Button>
              )}

              <Button size="default" disabled={uploading} onClick={() => void handleStartJob()}>
                <Play className="h-3.5 w-3.5" />
                Process Video
              </Button>
            </div>
          </div>

          {/* Pipeline Controls Row */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/60 pt-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-medium text-zinc-400">Target:</span>
              <Tabs value={targetLang} onValueChange={setTargetLang}>
                <TabsList>
                  <TabsTrigger value="hi">Hindi</TabsTrigger>
                  <TabsTrigger value="kn">Kannada</TabsTrigger>
                  <TabsTrigger value="te">Telugu</TabsTrigger>
                  <TabsTrigger value="ta">Tamil</TabsTrigger>
                  <TabsTrigger value="es">Spanish</TabsTrigger>
                </TabsList>
              </Tabs>

              <span className="ml-1 text-[11px] font-medium text-zinc-400">Voice:</span>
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
              <span className="text-[11px] font-medium text-zinc-400">Lip-Sync:</span>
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
                  className="h-8 w-56 rounded-md border border-cyan-500/40 bg-zinc-950 px-2.5 text-xs text-cyan-100 placeholder:text-zinc-600 focus:border-cyan-400 focus:outline-none"
                />
              )}
            </div>
          </div>
        </div>
      </header>

      {statusBanner && (
        <div className="border-b border-cyan-500/20 bg-cyan-950/30 px-4 py-1.5 text-xs text-cyan-200 flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5">
            <ShieldCheck className="h-3.5 w-3.5 text-cyan-400" />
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
              className="text-zinc-400 hover:text-zinc-100 cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Main 4-Panel NLE Workspace */}
      <main className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-3 p-3">
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <VideoPreviewPanel
              job={bundle.job}
              activeChunk={activeChunk}
              activeSegment={activeSegment}
              engineUrl={engineUrl}
              isLiveJob={isLiveJob}
              playheadSec={playheadSec}
              isPlaying={isPlaying}
              muteMuxedAudio={muteMuxedAudio}
              previewCacheBust={previewCacheBust}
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
