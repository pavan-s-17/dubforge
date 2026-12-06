import { FolderOpen, Play, Radio, ShieldCheck, Sparkles } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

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
  fetchJobStatus,
  pickNativeVideoFile,
  regenerateSegment,
  resolveEngineUrl,
} from "@/lib/api";
import type { HealthStatus, JobBundle, SegmentInfo } from "@/types/studio";

export function App() {
  const [engineUrl, setEngineUrl] = useState(DEFAULT_ENGINE_URL);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [bundle, setBundle] = useState<JobBundle>(DEMO_STUDIO_BUNDLE);
  const [isLiveJob, setIsLiveJob] = useState(false);

  const [sourcePathInput, setSourcePathInput] = useState("");
  const [targetLang, setTargetLang] = useState("hi");
  const [voiceMode, setVoiceMode] = useState<"fast_cpu" | "cloned">("fast_cpu");
  const [selectedChunkIdx, setSelectedChunkIdx] = useState(0);
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(
    DEMO_STUDIO_BUNDLE.segments[1]?.id ?? null
  );
  const [playheadSec, setPlayheadSec] = useState(2.5);
  const [previewCacheBust, setPreviewCacheBust] = useState(1);
  const [statusBanner, setStatusBanner] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    resolveEngineUrl().then((url) => {
      if (!active) return;
      setEngineUrl(url);
      fetchHealth(url)
        .then((h) => active && setHealth(h))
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
    const wsUrl = engineUrl.replace(/^http/, "ws") + `/ws/jobs/${jobId}`;
    const ws = new WebSocket(wsUrl);

    const refresh = () => {
      fetchJobStatus(engineUrl, jobId)
        .then((fresh) => setBundle(fresh))
        .catch(() => undefined);
    };

    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data) as { event?: string; data?: { chunk_index?: number } };
        if (msg.event === "chunk_ready" || msg.event === "segment_regenerated") {
          setPreviewCacheBust(Date.now());
        }
      } catch {
        // ignore non-json frames
      }
      refresh();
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
      setSourcePathInput(picked);
      setStatusBanner(`Selected native file: ${picked}`);
    } else {
      setStatusBanner("Enter a local Windows file path (e.g. D:\\Videos\\film.mkv) in web mode.");
    }
  };

  const handleStartJob = async () => {
    const cleanPath = sourcePathInput.trim();
    if (!cleanPath) {
      setStatusBanner("Provide a local media file path first.");
      return;
    }
    try {
      setStatusBanner("Submitting job to local FastAPI sidecar...");
      const created = await createDubJob(engineUrl, {
        source_path: cleanPath,
        source_language: "auto",
        target_language: targetLang,
        voice_mode: voiceMode,
      });
      const initial = await fetchJobStatus(engineUrl, created.job.id);
      setBundle(initial);
      setIsLiveJob(true);
      setSelectedChunkIdx(0);
      setPlayheadSec(0);
      setPreviewCacheBust(Date.now());
      setStatusBanner(`Running rolling dubbing pipeline (${voiceMode}) on job ${created.job.id}`);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Failed to start job");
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

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col">
      {/* Studio Top Bar */}
      <header className="border-b border-zinc-800/90 bg-zinc-900/75 px-4 py-2.5 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3">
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
                  {health ? `Sidecar Online (${health.sqlite_journal_mode.toUpperCase()})` : "Demo Preview Mode"}
                </Badge>
              </div>
              <p className="text-[11px] text-zinc-400">
                Scene-Aware 4K Pass-Through · 3-Gate Dialogue Isolation · Global Speaker Bank
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={sourcePathInput}
              onChange={(e) => setSourcePathInput(e.target.value)}
              placeholder="Local video path (e.g. D:\Media\movie_4k.mkv)"
              className="h-8 w-72 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-cyan-500 focus:outline-none"
            />
            <Button variant="secondary" size="default" onClick={() => void handlePickFile()}>
              <FolderOpen className="h-3.5 w-3.5" />
              Browse
            </Button>

            <Tabs value={targetLang} onValueChange={setTargetLang}>
              <TabsList>
                <TabsTrigger value="hi">Hindi</TabsTrigger>
                <TabsTrigger value="kn">Kannada</TabsTrigger>
                <TabsTrigger value="te">Telugu</TabsTrigger>
                <TabsTrigger value="ta">Tamil</TabsTrigger>
                <TabsTrigger value="es">Spanish</TabsTrigger>
              </TabsList>
            </Tabs>

            <Tabs
              value={voiceMode}
              onValueChange={(v) => setVoiceMode(v as "fast_cpu" | "cloned")}
            >
              <TabsList>
                <TabsTrigger value="fast_cpu">Fast CPU</TabsTrigger>
                <TabsTrigger value="cloned">Cloned</TabsTrigger>
              </TabsList>
            </Tabs>

            <Button size="default" onClick={() => void handleStartJob()}>
              <Play className="h-3.5 w-3.5" />
              Process Video
            </Button>
          </div>
        </div>
      </header>

      {statusBanner && (
        <div className="border-b border-cyan-500/20 bg-cyan-950/30 px-4 py-1.5 text-xs text-cyan-200 flex items-center justify-between">
          <span className="flex items-center gap-1.5">
            <ShieldCheck className="h-3.5 w-3.5 text-cyan-400" />
            {statusBanner}
          </span>
          <button
            type="button"
            onClick={() => setStatusBanner(null)}
            className="text-zinc-400 hover:text-zinc-100 cursor-pointer"
          >
            Dismiss
          </button>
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
              previewCacheBust={previewCacheBust}
              onPlayheadChange={setPlayheadSec}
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
            />
          </div>
        </div>

        <WaveformTimelinePanel
          durationSec={bundle.job.duration_sec}
          segments={bundle.segments}
          playheadSec={playheadSec}
          selectedSegmentId={selectedSegmentId}
          onSelectSegment={handleSelectSegment}
          onSeek={setPlayheadSec}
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
