"""Runtime configuration for the DubForge Python engine."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    return name


class DubForgeSettings(BaseSettings):
    """Typed configuration settings loaded from environment or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="DUBFORGE_",
        env_file=".env",
        extra="ignore",
    )

    repo_root: Path = Field(default_factory=_default_repo_root)
    workspace_dir: Path = Field(default_factory=lambda: _default_repo_root() / "workspace")
    models_dir: Path = Field(default_factory=lambda: _default_repo_root() / "models")
    db_path: Path = Field(default_factory=lambda: _default_repo_root() / "workspace" / "dubforge.sqlite")

    ffmpeg_bin: str = Field(default_factory=lambda: _resolve_binary("ffmpeg"))
    ffprobe_bin: str = Field(default_factory=lambda: _resolve_binary("ffprobe"))

    # Progressive scene-aware chunking (default 2-5 min chunks)
    target_chunk_min_sec: float = 120.0
    target_chunk_max_sec: float = 300.0
    silence_min_duration_sec: float = 0.35
    silence_threshold_db: float = -36.0
    scene_threshold: float = 27.0

    # Audio processing rates
    analysis_sample_rate: int = 16000
    stem_sample_rate: int = 44100

    # 3-Gate audio filter thresholds
    clean_speech_bypass_threshold: float = 0.78
    singing_lock_threshold: float = 0.56
    sfx_lock_threshold: float = 0.58

    # Global speaker bank
    max_speakers: int = 8
    speaker_distance_threshold: float = 0.36
    ref_clip_duration_sec: float = 8.0

    # Milestone 2/v2.0: ASR, Emotion, Translation & Voice Cloning
    whisper_compute_type: str = "int8"
    ct2_compute_type: str = "int8"
    default_asr_mode: str = "whisper_large_v3"  # "whisper_large_v3" | "gemini_cinema" | "fast_small"
    default_voice_mode: str = "auto"  # "auto" | "indic_f5" | "indic_parler" | "chatterbox" | "fast_cpu" | "dubbing_artist_bank"
    default_lipsync_mode: str = "off"  # "off" | "draft_musetalk" | "master_latentsync" | "remote_t4"
    cpu_threads: int = Field(default_factory=lambda: max(2, min(8, os.cpu_count() or 4)))

    # FastAPI server
    host: str = "127.0.0.1"
    port: int = 8000

    # Optional free GPU bridge (Google Colab / Kaggle T4) for Milestone 4 lip-sync
    remote_worker_url: str | None = None

    @model_validator(mode="after")
    def _derive_db_path_from_workspace(self) -> "DubForgeSettings":
        """Derive default db_path inside workspace_dir unless explicitly overridden."""
        if "db_path" not in self.model_fields_set:
            env_db = os.environ.get("DUBFORGE_DB_PATH")
            if env_db:
                self.db_path = Path(env_db)
            else:
                self.db_path = self.workspace_dir / "dubforge.sqlite"
        return self

    def ensure_directories(self) -> None:
        """Create required runtime directories safely."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def model_path(self, filename: str) -> Path:
        """Resolve an ONNX or CTranslate2 asset path under models_dir."""
        return self.models_dir / filename

    @property
    def whisper_model_dir(self) -> Path:
        """Prefer whisper-large-v3 / whisper-turbo if present, else faster-whisper-small."""
        large_v3 = self.models_dir / "whisper-large-v3"
        if (large_v3 / "model.bin").exists():
            return large_v3
        turbo = self.models_dir / "whisper-turbo"
        if (turbo / "model.bin").exists():
            return turbo
        return self.models_dir / "whisper"

    @property
    def whisper_small_dir(self) -> Path:
        return self.models_dir / "whisper"

    @property
    def mdx_stem_onnx_path(self) -> Path:
        return self.models_dir / "stems" / "UVR-MDX-NET-Voc_FT.onnx"

    @property
    def indictrans_en_indic_dir(self) -> Path:
        return self.models_dir / "indictrans2" / "en-indic"

    @property
    def indictrans_indic_en_dir(self) -> Path:
        return self.models_dir / "indictrans2" / "indic-en"

    @property
    def indictrans_indic_indic_dir(self) -> Path:
        return self.models_dir / "indictrans2" / "indic-indic"

    @property
    def kokoro_onnx_path(self) -> Path:
        return self.models_dir / "kokoro" / "kokoro-v1.0.int8.onnx"

    @property
    def kokoro_voices_path(self) -> Path:
        return self.models_dir / "kokoro" / "voices-v1.0.bin"


def get_settings() -> DubForgeSettings:
    """Create and initialize runtime settings."""
    settings = DubForgeSettings()
    env_db = os.environ.get("DUBFORGE_DB_PATH")
    if env_db:
        settings.db_path = Path(env_db)
    settings.ensure_directories()
    return settings
