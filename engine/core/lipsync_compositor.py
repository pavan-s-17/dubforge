"""Milestone 4 interface: MediaPipe FaceMesh gating, BiSeNet masking, MuseTalk/LatentSync + Colab/Kaggle T4 bridge."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from engine.config import DubForgeSettings


class LipSyncBackend(str, Enum):
    """Supported zero-cost lip-sync synthesis engines."""

    PASSTHROUGH_ONLY = "passthrough_copy"
    MUSETALK_15_LOCAL = "musetalk-1.5"
    LATENTSYNC_16_LOCAL = "latentsync-1.6"
    REMOTE_COLAB_KAGGLE_T4 = "remote-t4-worker"


@dataclass(slots=True)
class FaceVisibilityWindow:
    """Detected active-mouth visibility window from MediaPipe FaceMesh."""

    start_sec: float
    end_sec: float
    face_confidence: float
    mouth_open_score: float
    requires_lipsync: bool


@dataclass(slots=True)
class RemoteWorkerConfig:
    """Optional free Google Colab or Kaggle T4 worker endpoint configuration."""

    worker_url: str
    auth_token: str | None = None
    timeout_sec: float = 300.0


@dataclass(slots=True)
class CompositePlan:
    """Frame-routing plan: copy non-speaking 4K frames losslessly; blend active faces."""

    chunk_index: int
    total_frames: int
    lipsync_windows: list[FaceVisibilityWindow]
    passthrough_ratio: float
    backend: LipSyncBackend


class LipSyncCompositor:
    """
    Interface for Milestone 4:
    1. Gate lip-sync strictly on active visible mouths via MediaPipe FaceMesh.
    2. Use BiSeNet jawline masking + MuseTalk 1.5 / LatentSync 1.6 with 4K Laplacian blend.
    3. Keep non-speaking frames at native 4K pass-through (-c:v copy).
    4. Optionally offload heavy diffusion/inpainting frames to a free Colab/Kaggle T4 worker.
    """

    def __init__(
        self,
        settings: DubForgeSettings,
        backend: LipSyncBackend = LipSyncBackend.PASSTHROUGH_ONLY,
        remote_worker: RemoteWorkerConfig | None = None,
    ) -> None:
        self.settings = settings
        self.backend = backend
        self.remote_worker = remote_worker

    def scan_visible_faces(self, chunk_video_path: Path) -> list[FaceVisibilityWindow]:
        """Run MediaPipe FaceMesh mouth-visibility gating on a chunk (Milestone 4)."""
        raise NotImplementedError(
            "LipSyncCompositor.scan_visible_faces is scheduled for Milestone 4 "
            "(MediaPipe FaceMesh active-speaker gating)."
        )

    def composite_chunk(
        self,
        chunk_video_path: Path,
        dubbed_audio_path: Path,
        output_video_path: Path,
        plan: CompositePlan | None = None,
    ) -> Path:
        """Render lip-synced active windows with 4K Laplacian blend & -c:v copy pass-through."""
        raise NotImplementedError(
            "LipSyncCompositor.composite_chunk is scheduled for Milestone 4 "
            "(BiSeNet + MuseTalk 1.5 / LatentSync 1.6)."
        )

    async def dispatch_remote_lipsync(
        self,
        chunk_video_path: Path,
        dubbed_audio_path: Path,
        windows: list[FaceVisibilityWindow],
    ) -> dict[str, Any]:
        """Bridge contract for optional free Google Colab / Kaggle T4 remote worker."""
        if not self.remote_worker or not self.remote_worker.worker_url:
            raise ValueError("No remote Colab/Kaggle T4 worker URL configured.")
        raise NotImplementedError(
            "Remote T4 lip-sync worker bridge is scheduled for Milestone 4."
        )
