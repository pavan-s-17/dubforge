export type SegmentType = "dialogue" | "singing" | "music" | "sfx" | "silence";
export type LipSyncMode = "off" | "draft_musetalk" | "master_latentsync" | "remote_t4";
export type VoiceMode =
  | "auto"
  | "indic_f5"
  | "indicf5_actor_clone"
  | "dubbing_artist_bank"
  | "artist_bank"
  | "chatterbox"
  | "chatterbox_hi"
  | "indic_parler"
  | "fast_cpu"
  | "cloned";
export type CastingMode = "actor_clone" | "dubbing_artist_bank";
export type AsrMode = "whisper_large_v3" | "gemini_cinema" | "fast_small";
export type EmotionType =
  | "angry"
  | "shouting"
  | "playful"
  | "happy"
  | "surprised"
  | "romantic"
  | "pleading"
  | "tense"
  | "sarcastic"
  | "neutral";

export interface JobInfo {
  id: string;
  source_path: string;
  source_language: string;
  target_language: string;
  status: string;
  progress: number;
  duration_sec: number;
  width: number;
  height: number;
  fps: number;
  audio_sample_rate: number;
  has_video: boolean;
  output_path: string | null;
  final_master_ready?: boolean;
  workspace_dir: string;
  config?: Record<string, unknown> & { status_message?: string };
  created_at: string;
  updated_at: string;
}

export interface ChunkInfo {
  id?: number;
  job_id: string;
  chunk_index: number;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  video_path: string;
  audio_path: string | null;
  dialogue_stem_path: string | null;
  music_stem_path: string | null;
  effects_stem_path: string | null;
  dubbed_audio_path?: string | null;
  rendered_video_path?: string | null;
  status: string;
  bypass_stem_sep: boolean;
  speech_ratio: number;
  music_ratio: number;
  singing_locked_sec: number;
  checkpoint_stage: string;
  metadata: Record<string, unknown> & {
    pass_through_ratio?: number;
    active_frames?: number;
    total_frames?: number;
    lipsync_mode?: string;
    detector_backend?: string;
    compositor_backend?: string;
  };
}

export interface SpeakerInfo {
  id?: number;
  job_id: string;
  speaker_label: string;
  display_name: string;
  ref_wav_path: string;
  ref_start_sec: number;
  ref_end_sec: number;
  snr_db: number;
  total_speaking_sec: number;
  pitch_median_hz: number;
  gender?: string;
  timbre_profile?: string;
  age_band?: string;
  commercial_safe?: boolean;
  casting_mode?: string;
  casting_artist_id?: string | null;
  casting_artist_name?: string | null;
}

export interface VoiceBankArtist {
  artist_id: string;
  display_name: string;
  dataset_source: string;
  language: string;
  gender: string;
  timbre_profile: string;
  emotions: string[];
  median_f0_hz: number;
  formant_vtl_hz: number;
  preview_clip_id: string | null;
  preview_url: string | null;
  clip_count: number;
  lang_match: boolean;
}

export interface SegmentInfo {
  id: string;
  job_id: string;
  chunk_index: number;
  segment_index: number;
  speaker_label: string;
  start_sec: number;
  end_sec: number;
  chunk_start_sec: number;
  chunk_end_sec: number;
  segment_type: SegmentType;
  skip_dub: boolean;
  lock_reason: string | null;
  confidence: number;
  source_text: string;
  translated_text: string;
  syllable_budget: number;
  atempo_factor: number;
  has_visible_face: boolean;
  lipsync_applied: boolean;
  detected_lang?: string;
  emotion?: string;
  intensity?: number;
  source_rms_db?: number;
  speaking_rate?: number;
  gender?: string;
  delivery_style?: string;
  status: string;
}

export interface DetectedLanguageShare {
  lang: string;
  label: string;
  share: number;
}

export interface LanguageAnalysisResult {
  languages: DetectedLanguageShare[];
  recommended_major_lang: string;
  duration_sec: number;
  sampled_intervals: number;
}

export interface HealthStatus {
  status: string;
  version: string;
  sqlite_journal_mode: string;
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  onnxruntime_providers: string[];
  models_present: string[];
  whisper_ready?: boolean;
  indictrans2_ready?: boolean;
  kokoro_ready?: boolean;
  ai_studio_configured?: boolean;
  ai_studio_polish?: boolean;
  gemini_model?: string;
}

export interface AIStudioSettings {
  has_api_key: boolean;
  api_key_preview: string;
  ai_studio_polish: boolean;
  gemini_model: string;
  available_models: string[];
  remote_worker_url: string;
  worker_url?: string;
  use_vertexai?: boolean;
  commercial_safe_only?: boolean;
}

export interface TTSRouteInfo {
  requested_engine: string;
  engine: string;
  display_label?: string;
  label: string;
  uses_t4_worker?: boolean;
  remote_required: boolean;
  commercial_safe: boolean;
  draft_cpu_fallback_warning: string | null;
  worker_url?: string;
  worker_reachable?: boolean;
  worker_health?: {
    musetalk_loaded?: boolean;
    musetalk_device?: string | null;
    musetalk_error?: string | null;
    version?: string;
    [key: string]: unknown;
  } | null;
}

export interface AIStudioTestResult {
  ok: boolean;
  model: string;
  message: string;
  use_vertexai?: boolean;
  available_models?: string[];
}

export interface AIStudioModelsResult {
  models: string[];
  source: string;
  use_vertexai?: boolean;
  error?: string | null;
}

export interface RemoteWorkerTestResult {
  ok: boolean;
  url: string;
  status_code: number | null;
  detail: unknown;
}

export interface JobBundle {
  job: JobInfo;
  final_master_ready?: boolean;
  status_message?: string;
  chunks: ChunkInfo[];
  speakers: SpeakerInfo[];
  segments: SegmentInfo[];
}

export interface WaveformBundle {
  chunk_index: number;
  duration_sec: number;
  bins: number;
  tracks: {
    original: number[];
    dialogue: number[];
    music: number[];
    effects: number[];
  };
}
