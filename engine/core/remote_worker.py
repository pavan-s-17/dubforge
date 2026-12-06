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
