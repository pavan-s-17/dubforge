import type { HealthStatus, JobBundle, SegmentInfo } from "@/types/studio";

export const DEFAULT_ENGINE_URL = "http://127.0.0.1:8420";

export async function resolveEngineUrl(): Promise<string> {
  const isTauri = Boolean((window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__);
  if (isTauri) {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      return await invoke<string>("get_engine_url");
    } catch {
      return DEFAULT_ENGINE_URL;
    }
  }
  return DEFAULT_ENGINE_URL;
}

export async function pickNativeVideoFile(): Promise<string | null> {
  const isTauri = Boolean((window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__);
  if (!isTauri) return null;
  const { invoke } = await import("@tauri-apps/api/core");
  return await invoke<string | null>("pick_video_file");
}

export async function fetchHealth(baseUrl: string): Promise<HealthStatus> {
  const res = await fetch(`${baseUrl}/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return (await res.json()) as HealthStatus;
}

export async function createDubJob(
  baseUrl: string,
  payload: {
    source_path: string;
    source_language: string;
    target_language: string;
    voice_mode?: "fast_cpu" | "cloned";
    min_chunk_sec?: number;
    max_chunk_sec?: number;
  }
): Promise<{ job: JobBundle["job"] }> {
  const res = await fetch(`${baseUrl}/jobs/create`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Create job failed (${res.status})`);
  }
  return (await res.json()) as { job: JobBundle["job"] };
}

export async function fetchJobStatus(baseUrl: string, jobId: string): Promise<JobBundle> {
  const res = await fetch(`${baseUrl}/jobs/${jobId}/status`);
  if (!res.ok) throw new Error(`Job status failed (${res.status})`);
  return (await res.json()) as JobBundle;
}

export async function regenerateSegment(
  baseUrl: string,
  segmentId: string,
  payload: { translated_text?: string; speaker_label?: string; atempo_factor?: number }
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
