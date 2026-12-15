import type {
  AIStudioModelsResult,
  AIStudioSettings,
  AIStudioTestResult,
  AsrMode,
  CastingMode,
  HealthStatus,
  JobBundle,
  JobInfo,
  LanguageAnalysisResult,
  LipSyncMode,
  RemoteWorkerTestResult,
  SegmentInfo,
  SpeakerInfo,
  TTSRouteInfo,
  VoiceBankArtist,
  VoiceMode,
  WaveformBundle,
} from "@/types/studio";

export const DEFAULT_ENGINE_URL = "http://127.0.0.1:8000";

export function sanitizeLocalPath(rawPath: string): string {
  return rawPath.trim().replace(/^["']+|["']+$/g, "").trim();
}

export async function resolveEngineUrl(): Promise<string> {
  const isTauri = Boolean(
    (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__
  );
  if (isTauri) {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      return await invoke<string>("get_engine_url");
    } catch {
      return DEFAULT_ENGINE_URL;
    }
  }
  // In Vite dev server (localhost:5173), prefer Vite's /api proxy to avoid IPv6/CORS issues;
  // fall back to direct IPv4 127.0.0.1:8000 when served statically.
  if (import.meta.env.DEV) {
    try {
      const res = await fetch("/api/health");
      if (res.ok) return "/api";
    } catch {
      // fall back to direct 127.0.0.1:8000
    }
  }
  return DEFAULT_ENGINE_URL;
}

export function resolveWsUrl(baseUrl: string, path: string): string {
  if (baseUrl.startsWith("/")) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}${baseUrl}${path}`;
  }
  return baseUrl.replace(/^http/, "ws") + path;
}

export async function pickNativeVideoFile(): Promise<string | null> {
  const isTauri = Boolean(
    (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__
  );
  if (!isTauri) return null;
  const { invoke } = await import("@tauri-apps/api/core");
  return await invoke<string | null>("pick_video_file");
}

export async function fetchHealth(baseUrl: string): Promise<HealthStatus> {
  const res = await fetch(`${baseUrl}/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return (await res.json()) as HealthStatus;
}

export async function uploadVideoFile(
  baseUrl: string,
  file: File
): Promise<{ uploaded_path: string; filename: string; size_bytes: number }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${baseUrl}/jobs/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Upload failed (${res.status})`);
  }
  return (await res.json()) as {
    uploaded_path: string;
    filename: string;
    size_bytes: number;
  };
}

export async function createDubJob(
  baseUrl: string,
  payload: {
    source_path: string;
    source_language: string;
    target_language: string;
    dub_only_source_lang?: boolean;
    voice_mode?: VoiceMode;
    casting_mode?: CastingMode;
    asr_mode?: AsrMode;
    lipsync_mode?: LipSyncMode;
    remote_worker_url?: string | null;
    min_chunk_sec?: number;
    max_chunk_sec?: number;
  }
): Promise<{ job: JobBundle["job"] }> {
  const cleanPayload = {
    ...payload,
    source_path: sanitizeLocalPath(payload.source_path),
  };
  const res = await fetch(`${baseUrl}/jobs/create`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cleanPayload),
  });
  if (!res.ok) {
    let message = `Create job failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) message = body.detail;
    } catch {
      const text = await res.text();
      if (text) message = text;
    }
    throw new Error(message);
  }
  return (await res.json()) as { job: JobBundle["job"] };
}

export async function fetchJobStatus(baseUrl: string, jobId: string): Promise<JobBundle> {
  const res = await fetch(`${baseUrl}/jobs/${jobId}/status`);
  if (!res.ok) throw new Error(`Job status failed (${res.status})`);
  return (await res.json()) as JobBundle;
}

export async function fetchJobs(baseUrl: string): Promise<JobInfo[]> {
  const res = await fetch(`${baseUrl}/jobs`);
  if (!res.ok) throw new Error(`List jobs failed (${res.status})`);
  const data = (await res.json()) as { jobs?: JobInfo[] };
  return data.jobs ?? [];
}

export async function resumeJob(baseUrl: string, jobId: string): Promise<{ status: string; job_id: string }> {
  const res = await fetch(`${baseUrl}/jobs/${jobId}/resume`, { method: "POST" });
  if (!res.ok) throw new Error(`Resume job failed (${res.status})`);
  return (await res.json()) as { status: string; job_id: string };
}

export async function fetchChunkWaveforms(
  baseUrl: string,
  jobId: string,
  chunkIdx: number,
  bins = 160
): Promise<WaveformBundle> {
  const res = await fetch(`${baseUrl}/jobs/${jobId}/chunks/${chunkIdx}/waveforms?bins=${bins}`);
  if (!res.ok) throw new Error(`Waveforms fetch failed (${res.status})`);
  return (await res.json()) as WaveformBundle;
}

export async function regenerateSegment(
  baseUrl: string,
  segmentId: string,
  payload: {
    translated_text?: string;
    speaker_label?: string;
    atempo_factor?: number;
    emotion?: string;
    intensity?: number;
    gender?: string;
    delivery_style?: string;
  }
): Promise<{ status: string; elapsed_sec?: number; preview_url?: string; segment: SegmentInfo }> {
  const res = await fetch(`${baseUrl}/segments/${segmentId}/regenerate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Regenerate segment failed (${res.status})`);
  }
  return (await res.json()) as {
    status: string;
    elapsed_sec?: number;
    preview_url?: string;
    segment: SegmentInfo;
  };
}

export async function fetchAIStudioSettings(baseUrl: string): Promise<AIStudioSettings> {
  const res = await fetch(`${baseUrl}/settings/ai-studio`);
  if (!res.ok) throw new Error(`Settings fetch failed (${res.status})`);
  return (await res.json()) as AIStudioSettings;
}

export async function fetchAIStudioModels(baseUrl: string): Promise<AIStudioModelsResult> {
  const res = await fetch(`${baseUrl}/settings/ai-studio/models`);
  if (!res.ok) throw new Error(`Models fetch failed (${res.status})`);
  return (await res.json()) as AIStudioModelsResult;
}

export async function saveAIStudioSettings(
  baseUrl: string,
  payload: {
    gemini_api_key?: string | null;
    ai_studio_polish?: boolean;
    gemini_model?: string;
    remote_worker_url?: string;
    use_vertexai?: boolean;
    commercial_safe_only?: boolean;
  }
): Promise<AIStudioSettings> {
  const res = await fetch(`${baseUrl}/settings/ai-studio`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Settings save failed (${res.status})`);
  }
  return (await res.json()) as AIStudioSettings;
}

export async function fetchTTSRoute(
  baseUrl: string,
  targetLang: string,
  voiceMode: string,
  commercialSafeOnly?: boolean
): Promise<TTSRouteInfo> {
  const q = new URLSearchParams({
    target_lang: targetLang,
    voice_mode: voiceMode,
    probe_worker: "true",
  });
  if (typeof commercialSafeOnly === "boolean") {
    q.set("commercial_safe_only", String(commercialSafeOnly));
  }
  const res = await fetch(`${baseUrl}/settings/tts-route?${q.toString()}`);
  if (!res.ok) throw new Error(`TTS route probe failed (${res.status})`);
  return (await res.json()) as TTSRouteInfo;
}

export async function testAIStudioKey(
  baseUrl: string,
  payload: { gemini_api_key?: string; gemini_model?: string }
): Promise<AIStudioTestResult> {
  const res = await fetch(`${baseUrl}/settings/ai-studio/test`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `AI Studio test failed (${res.status})`);
  }
  return (await res.json()) as AIStudioTestResult;
}

export async function analyzeVideoLanguages(
  baseUrl: string,
  sourcePath: string,
  maxSamples = 8
): Promise<LanguageAnalysisResult> {
  const res = await fetch(`${baseUrl}/jobs/analyze-languages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source_path: sanitizeLocalPath(sourcePath),
      max_samples: maxSamples,
    }),
  });
  if (!res.ok) {
    let message = `Language scan failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) message = body.detail;
    } catch {
      const txt = await res.text();
      if (txt) message = txt;
    }
    throw new Error(message);
  }
  return (await res.json()) as LanguageAnalysisResult;
}

export function buildLocalMediaStreamUrl(baseUrl: string, localPath: string): string {
  return `${baseUrl}/media/stream?path=${encodeURIComponent(sanitizeLocalPath(localPath))}`;
}

export async function fetchVoiceBankArtists(
  baseUrl: string,
  targetLang?: string
): Promise<{ artists: VoiceBankArtist[]; available: boolean }> {
  const q = targetLang ? `?lang=${encodeURIComponent(targetLang)}` : "";
  const res = await fetch(`${baseUrl}/voice-bank/artists${q}`);
  if (!res.ok) throw new Error(`Voice bank fetch failed (${res.status})`);
  return (await res.json()) as { artists: VoiceBankArtist[]; available: boolean };
}

export function buildVoiceBankClipAudioUrl(baseUrl: string, clipId: string): string {
  return `${baseUrl}/voice-bank/clips/${encodeURIComponent(clipId)}/audio`;
}

export async function reassignSpeakerCast(
  baseUrl: string,
  jobId: string,
  speakerLabel: string,
  payload: {
    casting_artist_id: string;
    casting_mode?: string;
    regenerate?: boolean;
  }
): Promise<{ status: string; speaker: SpeakerInfo; regenerated_segments: number }> {
  const res = await fetch(
    `${baseUrl}/jobs/${encodeURIComponent(jobId)}/speakers/${encodeURIComponent(speakerLabel)}/cast`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Speaker cast update failed (${res.status})`);
  }
  return (await res.json()) as {
    status: string;
    speaker: SpeakerInfo;
    regenerated_segments: number;
  };
}

export async function testRemoteWorker(
  baseUrl: string,
  remoteWorkerUrl: string
): Promise<RemoteWorkerTestResult> {
  const res = await fetch(`${baseUrl}/settings/remote-worker/test`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ remote_worker_url: remoteWorkerUrl }),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Worker test failed (${res.status})`);
  }
  return (await res.json()) as RemoteWorkerTestResult;
}
