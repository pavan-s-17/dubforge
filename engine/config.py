"""Runtime configuration for the DubForge Python engine."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from pydantic import Field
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

    # FastAPI server
    host: str = "127.0.0.1"
    port: int = 8420

    # Optional free GPU bridge (Google Colab / Kaggle T4) for Milestone 4 lip-sync
    remote_worker_url: str | None = None

    def ensure_directories(self) -> None:
        """Create required runtime directories safely."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def model_path(self, filename: str) -> Path:
        """Resolve an ONNX or CTranslate2 asset path under models_dir."""
        return self.models_dir / filename


def get_settings() -> DubForgeSettings:
    """Create and initialize runtime settings."""
    settings = DubForgeSettings()
    env_db = os.environ.get("DUBFORGE_DB_PATH")
    if env_db:
        settings.db_path = Path(env_db)
    settings.ensure_directories()
    return settings
