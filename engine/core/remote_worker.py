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
        timeout_sec: float = 120.0,
    ) -> None:
        clean = (worker_url or "").strip().rstrip("/")
        if not clean:
            raise ValueError("Remote T4 worker URL cannot be empty.")
        self.worker_url = clean
        self.auth_token = auth_token
        self.timeout_sec = timeout_sec
        self._tts_warmed = False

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
        read_timeout_sec: float | None = None,
        retry_delay_sec: float = 0.5,
    ) -> tuple[Path, str]:
        """
        Offload IndicF5 / Chatterbox-Multilingual / Indic-Parler emotional synthesis to free T4 GPU.
        Uses explicit connect=15s, read=120s warmup / 90s steady-state timeouts with 1 retry on
        transient read-timeout or HTTP 502/504, logging exact HTTP status or exception details.
        """
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        ref_bytes: bytes | None = None
        ref_name = "ref.wav"
        if speaker_ref_wav is not None and speaker_ref_wav.exists():
            ref_bytes = speaker_ref_wav.read_bytes()
            ref_name = speaker_ref_wav.name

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
        eff_read = float(
            read_timeout_sec
            if read_timeout_sec is not None
            else (90.0 if self._tts_warmed else max(120.0, min(self.timeout_sec, 180.0)))
        )

        last_exc: Exception | None = None
        for attempt in range(1, 3):
            files = (
                {"speaker_ref_wav": (ref_name, ref_bytes, "audio/wav")}
                if ref_bytes is not None
                else None
            )
            try:
                with httpx2.Client(
                    timeout=httpx2.Timeout(15.0, read=eff_read, write=60.0),
                    follow_redirects=True,
                ) as client:
                    resp = client.post(
                        f"{self.worker_url}/api/v1/tts/synthesize-emotional",
                        headers=self._headers(),
                        files=files,
                        data=data,
                    )
                    resp.raise_for_status()
                    output_wav.write_bytes(resp.content)
                    self._tts_warmed = True
                    backend = resp.headers.get("X-DubForge-TTS-Backend", f"t4:{voice_engine}")
                    return output_wav, backend
            except httpx2.HTTPStatusError as exc:
                last_exc = exc
                code = exc.response.status_code if exc.response is not None else 0
                body_snip = ""
                if exc.response is not None:
                    try:
                        body_snip = (exc.response.text or "")[:200].replace("\n", " ")
                    except Exception:
                        body_snip = ""
                detail_msg = f"HTTP {code}: {body_snip or exc}"
                if code in (502, 504) and attempt == 1:
                    logger.warning(
                        "Remote T4 TTS (%s) transient %s on attempt 1/2; retrying cleanly...",
                        voice_engine,
                        detail_msg,
                    )
                    if retry_delay_sec > 0:
                        time.sleep(retry_delay_sec)
                    continue
                logger.warning("Remote T4 TTS (%s) failed: %s", voice_engine, detail_msg)
                raise RuntimeError(f"Remote T4 {detail_msg}") from exc
            except (httpx2.TimeoutException, TimeoutError) as exc:
                last_exc = exc
                if attempt == 1:
                    logger.warning(
                        "Remote T4 TTS (%s) read/connect timeout after %.0fs (%s); retrying cleanly (attempt 2/2)...",
                        voice_engine,
                        eff_read,
                        exc or type(exc).__name__,
                    )
                    if retry_delay_sec > 0:
                        time.sleep(retry_delay_sec)
                    continue
                logger.warning(
                    "Remote T4 TTS (%s) timed out twice (read=%.0fs): %s",
                    voice_engine,
                    eff_read,
                    exc or type(exc).__name__,
                )
                raise RuntimeError(f"Remote T4 timeout ({eff_read:.0f}s): {exc or type(exc).__name__}") from exc
            except Exception as exc:
                logger.warning("Remote T4 TTS (%s) error: %s: %s", voice_engine, type(exc).__name__, exc)
                raise

        assert last_exc is not None
        raise last_exc

    def call_remote_lipsync_segment(
        self,
        *,
        turn_id: str,
        video_file: Path,
        audio_file: Path,
        output_mp4: Path,
        bboxes: list[dict[str, Any]] | None = None,
        target_fps: float = 25.0,
        read_timeout_sec: float = 240.0,
        retry_delay_sec: float = 1.0,
    ) -> dict[str, Any]:
        """
        Dispatch one eligible on-camera dialogue segment (MP4 slice + 16 kHz dubbed WAV +
        smoothed Stage 3 bboxes) to the T4 MuseTalk 1.5 endpoint `/api/v1/lipsync/segment`.
        Uses split connect=15s / read=240s timeouts with 1 transient retry.
        """
        if not video_file.exists():
            raise FileNotFoundError(f"Missing video segment for lip-sync: {video_file}")
        if not audio_file.exists():
            raise FileNotFoundError(f"Missing audio segment for lip-sync: {audio_file}")

        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        bboxes_payload = json.dumps(bboxes or [])
        t0 = time.perf_counter()
        print(f"[Stage 8] Lip-syncing {turn_id} (fps={target_fps:.2f})...", flush=True)

        last_exc: Exception | None = None
        for attempt in range(1, 3):
            try:
                with (
                    open(video_file, "rb") as fp_vid,
                    open(audio_file, "rb") as fp_aud,
                    httpx2.Client(
                        timeout=httpx2.Timeout(15.0, read=float(read_timeout_sec), write=120.0),
                        follow_redirects=True,
                    ) as client,
                ):
                    files = {
                        "video_file": (video_file.name, fp_vid, "video/mp4"),
                        "audio_file": (audio_file.name, fp_aud, "audio/wav"),
                    }
                    data = {
                        "bboxes_json": bboxes_payload,
                        "target_fps": f"{float(target_fps):.6f}",
                    }
                    resp = client.post(
                        f"{self.worker_url}/api/v1/lipsync/segment",
                        headers=self._headers(),
                        files=files,
                        data=data,
                    )
                    resp.raise_for_status()
                    output_mp4.write_bytes(resp.content)
                    elapsed = round(time.perf_counter() - t0, 3)
                    backend = resp.headers.get("X-DubForge-Worker-Backend", "t4:musetalk-1.5")
                    frames_hdr = resp.headers.get("X-DubForge-Frames-Out")
                    print(
                        f"[Stage 8] Lip-sync {turn_id} done in {elapsed:.1f}s ({backend})",
                        flush=True,
                    )
                    return {
                        "output_mp4": output_mp4,
                        "backend": backend,
                        "elapsed_sec": elapsed,
                        "frames_out": int(frames_hdr) if frames_hdr and frames_hdr.isdigit() else None,
                    }
            except httpx2.HTTPStatusError as exc:
                last_exc = exc
                code = exc.response.status_code if exc.response is not None else 0
                if code in (502, 504) and attempt == 1:
                    logger.warning(
                        "Remote T4 lip-sync (%s) transient HTTP %s; retrying once...",
                        turn_id,
                        code,
                    )
                    if retry_delay_sec > 0:
                        time.sleep(retry_delay_sec)
                    continue
                raise RuntimeError(f"Remote T4 lip-sync HTTP {code}: {exc}") from exc
            except (httpx2.TimeoutException, httpx2.ConnectError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt == 1:
                    logger.warning(
                        "Remote T4 lip-sync (%s) transient transport error (%s); retrying once...",
                        turn_id,
                        exc,
                    )
                    if retry_delay_sec > 0:
                        time.sleep(retry_delay_sec)
                    continue
                raise RuntimeError(f"Remote T4 lip-sync transport failure ({turn_id}): {exc}") from exc

        assert last_exc is not None
        raise last_exc
