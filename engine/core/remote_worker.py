"""₹0 Kaggle / Google Colab T4 Remote GPU Lip-Sync Worker Bridge Client."""

from __future__ import annotations

import json
import logging
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RemoteSyncResult:
    """Result returned by RemoteWorkerClient after syncing compressed face crops."""

    synced_crop_paths: dict[int, Path]
    worker_url: str
    elapsed_sec: float
    backend: str


class RemoteWorkerClient:
    """
    Uploads ONLY compressed active-speaker face crops (256x256 / 512x512) +
    dubbed_dialogue.wav to a free Kaggle/Colab T4 FastAPI worker exposed over
    cloudflared (₹0), then downloads the synced crop strip for local 4K Laplacian
    compositing on Windows.
    """

    def __init__(
        self,
        worker_url: str,
        auth_token: str | None = None,
        timeout_sec: float = 300.0,
    ) -> None:
        clean = (worker_url or "").strip().rstrip("/")
        if not clean:
            raise ValueError("Remote T4 worker URL cannot be empty.")
        self.worker_url = clean
        self.auth_token = auth_token
        self.timeout_sec = timeout_sec

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/octet-stream, application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        return headers

    def health_check(self) -> dict[str, Any]:
        """Probe remote Kaggle/Colab T4 FastAPI worker availability."""
        with httpx2.Client(timeout=15.0, follow_redirects=True) as client:
            resp = client.get(f"{self.worker_url}/health", headers=self._headers())
            resp.raise_for_status()
            return dict(resp.json())

    def dispatch_crops(
        self,
        crop_paths: dict[int, Path],
        manifest: dict[str, Any],
        dubbed_dialogue_wav: Path,
        output_dir: Path,
        mode: str = "master_latentsync",
    ) -> RemoteSyncResult:
        """
        Package active-speaker crops + dubbed_dialogue.wav into a compressed zip,
        POST to remote T4 worker, and extract synced crops into output_dir.
        """
        if not crop_paths:
            return RemoteSyncResult(
                synced_crop_paths={},
                worker_url=self.worker_url,
                elapsed_sec=0.0,
                backend="remote_t4_empty",
            )
        if not dubbed_dialogue_wav.exists():
            raise FileNotFoundError(f"Missing dubbed dialogue audio: {dubbed_dialogue_wav}")

        t0 = time.perf_counter()
        output_dir.mkdir(parents=True, exist_ok=True)
        upload_zip = output_dir / "active_crops_payload.zip"
        synced_zip = output_dir / "synced_crops_response.zip"
        synced_dir = output_dir / "synced_crops"
        synced_dir.mkdir(parents=True, exist_ok=True)

        # Pack compressed JPEG/PNG crops + manifest.json
        with zipfile.ZipFile(upload_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("crop_manifest.json", json.dumps(manifest))
            for frame_idx, crop_file in sorted(crop_paths.items()):
                if crop_file.exists():
                    zf.write(crop_file, arcname=f"crops/{frame_idx:06d}{crop_file.suffix}")

        with (
            open(upload_zip, "rb") as fp_zip,
            open(dubbed_dialogue_wav, "rb") as fp_wav,
            httpx2.Client(
                timeout=httpx2.Timeout(30.0, read=self.timeout_sec, write=120.0),
                follow_redirects=True,
            ) as client,
        ):
            files = {
                "crops_zip": ("active_crops_payload.zip", fp_zip, "application/zip"),
                "audio_wav": (dubbed_dialogue_wav.name, fp_wav, "audio/wav"),
            }
            data = {"mode": mode}
            resp = client.post(
                f"{self.worker_url}/api/v1/lipsync/process",
                headers=self._headers(),
                files=files,
                data=data,
            )
            resp.raise_for_status()
            synced_zip.write_bytes(resp.content)
            backend = resp.headers.get("X-DubForge-Worker-Backend", "remote_t4_worker")

        synced_map: dict[int, Path] = {}
        with zipfile.ZipFile(synced_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/") or member.startswith("__MACOSX"):
                    continue
                stem = Path(member).stem
                if not stem.isdigit():
                    continue
                frame_idx = int(stem)
                target_file = synced_dir / Path(member).name
                target_file.write_bytes(zf.read(member))
                synced_map[frame_idx] = target_file

        elapsed = round(time.perf_counter() - t0, 3)
        logger.info(
            "Remote T4 worker (%s) synced %d crops in %.2fs",
            self.worker_url,
            len(synced_map),
            elapsed,
        )
        return RemoteSyncResult(
            synced_crop_paths=synced_map,
            worker_url=self.worker_url,
            elapsed_sec=elapsed,
            backend=backend,
        )

    def transcribe_audio(
        self,
        audio_wav: Path,
        source_language: str = "auto",
        initial_prompt: str = "",
        beam_size: int = 5,
    ) -> dict[str, Any]:
        """Offload faster-whisper-large-v3 CUDA FP16 ASR to free Kaggle/Colab T4 worker."""
        if not audio_wav.exists():
            raise FileNotFoundError(f"Missing audio file for T4 ASR: {audio_wav}")
        with (
            open(audio_wav, "rb") as fp_wav,
            httpx2.Client(
                timeout=httpx2.Timeout(20.0, read=self.timeout_sec, write=120.0),
                follow_redirects=True,
            ) as client,
        ):
            files = {"audio_wav": (audio_wav.name, fp_wav, "audio/wav")}
            data = {
                "source_language": source_language,
                "initial_prompt": initial_prompt,
                "beam_size": str(beam_size),
            }
            resp = client.post(
                f"{self.worker_url}/api/v1/asr/transcribe",
                headers=self._headers(),
                files=files,
                data=data,
            )
            resp.raise_for_status()
            return dict(resp.json())

    def synthesize_emotional(
        self,
        text: str,
        target_language: str,
        output_wav: Path,
        voice_engine: str = "indicf5",
        emotion: str = "neutral",
        intensity: float = 0.55,
        exaggeration: float = 0.65,
        cfg_weight: float = 0.0,
        description: str = "",
        speaker_ref_wav: Path | None = None,
        ref_text: str = "",
    ) -> tuple[Path, str]:
        """Offload IndicF5 / Chatterbox-Multilingual / Indic-Parler emotional synthesis to free T4 GPU."""
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        files: dict[str, Any] = {}
        ref_fp = None
        try:
            if speaker_ref_wav is not None and speaker_ref_wav.exists():
                ref_fp = open(speaker_ref_wav, "rb")
                files["speaker_ref_wav"] = (speaker_ref_wav.name, ref_fp, "audio/wav")

            data = {
                "text": text,
                "target_language": target_language,
                "voice_engine": voice_engine,
                "emotion": emotion,
                "intensity": str(intensity),
                "exaggeration": str(exaggeration),
                "cfg_weight": str(cfg_weight),
                "description": description,
                "ref_text": ref_text,
            }
            with httpx2.Client(
                timeout=httpx2.Timeout(20.0, read=self.timeout_sec, write=60.0),
                follow_redirects=True,
            ) as client:
                resp = client.post(
                    f"{self.worker_url}/api/v1/tts/synthesize-emotional",
                    headers=self._headers(),
                    files=files or None,
                    data=data,
                )
                resp.raise_for_status()
                output_wav.write_bytes(resp.content)
                backend = resp.headers.get("X-DubForge-TTS-Backend", f"t4:{voice_engine}")
                return output_wav, backend
        finally:
            if ref_fp is not None:
                ref_fp.close()
