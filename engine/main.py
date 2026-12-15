"""DubForge Python FastAPI sidecar server with REST + WebSocket rolling pipeline endpoints."""

from __future__ import annotations

import asyncio
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from engine import __version__
from engine.config import DubForgeSettings, get_settings
from engine.core.media_utils import read_wav_float32, to_mono
from engine.core.pipeline_runner import RollingPipelineRunner
from engine.core.voice_casting import ActorVoiceBank
from engine.core.voice_cloner import resolve_tts_engine
from engine.db.database import DatabaseManager, JobRecord
from engine.settings_store import (
    clean_gemini_api_key,
    fetch_live_gemini_models,
    load_runtime_settings,
    save_runtime_settings,
    verify_gemini_api_key,
)

logger = logging.getLogger("dubforge.engine")


def sanitize_local_path(raw_path: str | None) -> str:
    """Strip surrounding quotes and whitespace from pasted Windows file paths."""
    if not raw_path:
        return ""
    return raw_path.strip().strip('"').strip("'").strip()


def sanitize_worker_url(raw_url: str | None) -> str:
    """Strip whitespace, quotes, trailing slashes '/', and accidental pipes '|' from worker URLs."""
    if not raw_url:
        return ""
    cleaned = raw_url.strip().strip('"').strip("'").strip()
    while cleaned and cleaned[-1] in "|/ \t\r\n":
        cleaned = cleaned[:-1]
    while cleaned and cleaned[0] in "| \t\r\n":
        cleaned = cleaned[1:]
    return cleaned.strip()


# ----------------------------------------------------------------------
# Pydantic API Schemas
# ----------------------------------------------------------------------
class CreateJobRequest(BaseModel):
    """Payload to create and launch a dubbing job on a local media path."""

    source_path: str | None = Field(default=None, description="Local path to input video/audio file")
    video_path: str | None = Field(default=None, description="Alias for source_path")
    source_language: str = Field(default="auto", max_length=16)
    target_language: str = Field(default="hi", min_length=2, max_length=16)
    dub_only_source_lang: bool = Field(
        default=True,
        description="When source_language is concrete (not 'auto'), lock secondary languages untouched",
    )
    voice_mode: str = Field(
        default="auto",
        pattern="^(auto|indic_f5|indicf5_actor_clone|dubbing_artist_bank|artist_bank|chatterbox|chatterbox_hi|indic_parler|fast_cpu|cloned)$",
    )
    casting_mode: str | None = Field(
        default=None,
        pattern="^(actor_clone|dubbing_artist_bank|artist_bank)$",
    )
    asr_mode: str = Field(
        default="whisper_large_v3",
        pattern="^(whisper_large_v3|gemini_cinema|fast_small)$",
    )
    lipsync_mode: str = Field(
        default="off",
        pattern="^(off|draft_musetalk|master_latentsync|remote_t4)$",
    )
    remote_worker_url: str | None = Field(default=None, max_length=512)
    min_chunk_sec: float | None = Field(default=None, ge=5.0, le=600.0)
    max_chunk_sec: float | None = Field(default=None, ge=10.0, le=900.0)
    auto_start: bool = Field(default=True)


class AnalyzeLanguagesRequest(BaseModel):
    """Payload for fast pre-dub multi-language distribution scanning."""

    source_path: str | None = Field(default=None, description="Local path to input video/audio file")
    video_path: str | None = Field(default=None, description="Alias for source_path")
    max_samples: int = Field(default=8, ge=1, le=20)


class RegenerateSegmentRequest(BaseModel):
    """Payload to edit and trigger fast <3s re-synthesis for a dialogue segment."""

    translated_text: str | None = Field(default=None, max_length=2000)
    speaker_label: str | None = Field(default=None, max_length=64)
    atempo_factor: float | None = Field(default=None, ge=0.85, le=1.28)
    emotion: str | None = Field(
        default=None,
        pattern="^(angry|shouting|playful|happy|surprised|romantic|pleading|tense|sarcastic|neutral)$",
    )
    intensity: float | None = Field(default=None, ge=0.2, le=2.0)
    gender: str | None = Field(default=None, pattern="^(male|female)$")
    delivery_style: str | None = Field(default=None, max_length=300)


class AIStudioSettingsRequest(BaseModel):
    """Optional free Google AI Studio & remote T4 worker configuration."""

    gemini_api_key: str | None = Field(default=None, max_length=512)
    ai_studio_polish: bool | None = Field(default=None)
    gemini_model: str | None = Field(default=None, max_length=64)
    remote_worker_url: str | None = Field(default=None, max_length=512)
    worker_url: str | None = Field(default=None, max_length=512)
    use_vertexai: bool | None = Field(default=None)
    commercial_safe_only: bool | None = Field(default=None)


class TestAIStudioKeyRequest(BaseModel):
    """Test an API key (or the currently saved key) against Google AI Studio."""

    gemini_api_key: str | None = Field(default=None, max_length=512)
    gemini_model: str | None = Field(default=None, max_length=64)
    run_generate_probe: bool = Field(default=False)


class TestRemoteWorkerRequest(BaseModel):
    """Probe a Kaggle / Colab T4 FastAPI worker URL via the local sidecar."""

    remote_worker_url: str | None = Field(default=None, max_length=512)
    worker_url: str | None = Field(default=None, max_length=512)


# ----------------------------------------------------------------------
# WebSocket Connection Hub
# ----------------------------------------------------------------------
class JobConnectionManager:
    """Tracks WebSocket subscribers per job_id for real-time studio progress."""

    def __init__(self) -> None:
        self._connections: dict[str, set[WebSocket]] = {}
        self._lock = asyncio.Lock()

    async def connect(self, job_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.setdefault(job_id, set()).add(websocket)

    async def disconnect(self, job_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            peers = self._connections.get(job_id)
            if peers is not None:
                peers.discard(websocket)
                if not peers:
                    self._connections.pop(job_id, None)

    async def broadcast(self, job_id: str, event: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._connections.get(job_id, ()))
        if not targets:
            return
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(event)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                peers = self._connections.get(job_id)
                if peers is not None:
                    for ws in dead:
                        peers.discard(ws)


# ----------------------------------------------------------------------
# Background Job Task Manager
# ----------------------------------------------------------------------
class PipelineCoordinator:
    """Manages async RollingPipelineRunner background tasks per job."""

    def __init__(
        self,
        settings: DubForgeSettings,
        db: DatabaseManager,
        ws_hub: JobConnectionManager,
    ) -> None:
        self.settings = settings
        self.db = db
        self.ws_hub = ws_hub
        self.runner = RollingPipelineRunner(settings, db)
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def start_job(
        self,
        job_id: str,
        min_chunk_sec: float | None = None,
        max_chunk_sec: float | None = None,
    ) -> None:
        existing = self._tasks.get(job_id)
        if existing and not existing.done():
            return
        task = asyncio.create_task(
            self.runner.run_job(
                job_id,
                emit=self._emit,
                min_chunk_sec=min_chunk_sec,
                max_chunk_sec=max_chunk_sec,
            ),
            name=f"dubforge-job-{job_id}",
        )
        self._tasks[job_id] = task

    async def shutdown(self) -> None:
        pending = [t for t in self._tasks.values() if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def _emit(self, job_id: str, event_type: str, data: dict[str, Any]) -> None:
        await self.ws_hub.broadcast(
            job_id,
            {"event": event_type, "job_id": job_id, "data": data},
        )


# ----------------------------------------------------------------------
# Application Factory
# ----------------------------------------------------------------------
def create_app(custom_settings: DubForgeSettings | None = None) -> FastAPI:
    """Create and configure the DubForge FastAPI application."""
    settings = custom_settings or get_settings()
    settings.ensure_directories()
    db = DatabaseManager(settings.db_path)
    ws_hub = JobConnectionManager()
    coordinator = PipelineCoordinator(settings, db, ws_hub)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        recovered = db.recover_interrupted_jobs()
        if recovered:
            logger.info(
                "Recovered %d interrupted job(s) into 'paused' state for one-click resume.",
                len(recovered),
            )
        app.state.settings = settings
        app.state.db = db
        app.state.ws_hub = ws_hub
        app.state.coordinator = coordinator
        app.state.recovered_job_ids = [j.id for j in recovered]
        yield
        await coordinator.shutdown()

    app = FastAPI(
        title="DubForge AI Sidecar",
        description="Local-first ₹0 Video Translation, Voice Cloning & Lip-Sync Engine",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:1420",
            "http://127.0.0.1:1420",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        ffmpeg_ok = shutil.which(settings.ffmpeg_bin) is not None or Path(settings.ffmpeg_bin).exists()
        ffprobe_ok = shutil.which(settings.ffprobe_bin) is not None or Path(settings.ffprobe_bin).exists()
        try:
            import onnxruntime as ort  # type: ignore

            ort_providers = ort.get_available_providers()
        except ImportError:
            ort_providers = []

        installed_models: list[str] = []
        for p in settings.models_dir.rglob("*"):
            if p.is_file() and p.name != "README.md":
                installed_models.append(p.relative_to(settings.models_dir).as_posix())

        rt_settings = load_runtime_settings(settings)
        return {
            "status": "ok",
            "version": __version__,
            "sqlite_journal_mode": db.get_journal_mode(),
            "ffmpeg_available": ffmpeg_ok,
            "ffprobe_available": ffprobe_ok,
            "onnxruntime_providers": ort_providers,
            "models_present": sorted(installed_models),
            "whisper_ready": (settings.whisper_model_dir / "model.bin").exists(),
            "indictrans2_ready": (settings.indictrans_en_indic_dir / "model.bin").exists(),
            "kokoro_ready": settings.kokoro_onnx_path.exists() and settings.kokoro_voices_path.exists(),
            "workspace_dir": str(settings.workspace_dir),
            "ai_studio_configured": rt_settings.has_api_key,
            "ai_studio_polish": rt_settings.ai_studio_polish,
            "gemini_model": rt_settings.gemini_model,
        }

    @app.get("/settings/ai-studio")
    @app.get("/api/settings")
    def get_ai_studio_settings() -> dict[str, Any]:
        """Return masked AI Studio and T4 remote worker settings stored locally."""
        pub = load_runtime_settings(settings).to_public_dict()
        pub["worker_url"] = pub.get("remote_worker_url", "")
        return pub

    @app.post("/settings/ai-studio")
    @app.post("/api/settings")
    def update_ai_studio_settings(payload: AIStudioSettingsRequest) -> dict[str, Any]:
        """Persist optional Gemini API key, AI Studio toggle, and T4 worker URL to workspace/settings.json."""
        raw_worker = payload.remote_worker_url if payload.remote_worker_url is not None else payload.worker_url
        cleaned_worker = sanitize_worker_url(raw_worker) if raw_worker is not None else None
        updated = save_runtime_settings(
            settings,
            gemini_api_key=payload.gemini_api_key,
            ai_studio_polish=payload.ai_studio_polish,
            gemini_model=payload.gemini_model,
            remote_worker_url=cleaned_worker,
            use_vertexai=payload.use_vertexai,
            commercial_safe_only=payload.commercial_safe_only,
        )
        if updated.remote_worker_url:
            settings.remote_worker_url = updated.remote_worker_url
        elif raw_worker is not None:
            settings.remote_worker_url = None
        pub = updated.to_public_dict()
        pub["worker_url"] = pub.get("remote_worker_url", "")
        return pub

    @app.get("/settings/tts-route")
    async def get_tts_route(
        target_lang: str = Query(default="hi"),
        voice_mode: str = Query(default="auto"),
        commercial_safe_only: bool | None = Query(default=None),
        probe_worker: bool = Query(default=True),
    ) -> dict[str, Any]:
        """Resolve which neural TTS backend Stage 6 will select for `(target_lang, voice_mode)`."""
        current = load_runtime_settings(settings)
        eff_comm_safe = (
            bool(commercial_safe_only)
            if commercial_safe_only is not None
            else bool(current.commercial_safe_only)
        )
        worker_url = sanitize_worker_url(current.remote_worker_url or settings.remote_worker_url)
        worker_health: dict[str, Any] | None = None
        if probe_worker and worker_url and (worker_url.startswith("http://") or worker_url.startswith("https://")):
            try:
                async with httpx.AsyncClient(timeout=3.0, follow_redirects=True) as client:
                    r = await client.get(f"{worker_url}/health")
                    if r.status_code < 400:
                        body = r.json()
                        if isinstance(body, dict):
                            worker_health = body
            except Exception:
                worker_health = None
        route = resolve_tts_engine(
            target_lang=target_lang,
            requested_engine=voice_mode,
            worker_health=worker_health,
            commercial_safe_only=eff_comm_safe,
        )
        return {
            **route,
            "label": route.get("display_label", route.get("engine", "")),
            "remote_required": bool(route.get("engine") == "commercial_safe_action_required"),
            "worker_url": worker_url,
            "worker_reachable": bool(worker_health),
            "worker_health": worker_health,
        }

    @app.get("/settings/ai-studio/models")
    async def list_ai_studio_models() -> dict[str, Any]:
        """List available live gemini-* models for the currently saved API key."""
        current = load_runtime_settings(settings)
        models, source, used_vertex, err = await asyncio.to_thread(
            fetch_live_gemini_models, current.gemini_api_key, settings=settings
        )
        return {
            "models": models,
            "source": source,
            "use_vertexai": used_vertex,
            "error": err,
        }

    @app.post("/settings/ai-studio/test")
    async def test_ai_studio_key(payload: TestAIStudioKeyRequest) -> dict[str, Any]:
        """Live connection test for Google AI Studio or Vertex AI Express Mode without exposing keys."""
        current = load_runtime_settings(settings)
        key = clean_gemini_api_key(payload.gemini_api_key) or current.gemini_api_key
        model = (payload.gemini_model or "").strip() or current.gemini_model
        logger.info("Testing Gemini API key against selected model=%s", model)
        ok, message = await asyncio.to_thread(
            verify_gemini_api_key,
            key,
            model,
            settings=settings,
            run_generate_probe=bool(payload.run_generate_probe),
        )
        if not ok:
            logger.warning("Gemini API verification failed (model=%s): %s", model, message)
        updated = load_runtime_settings(settings)
        live_models: list[str] | None = None
        if ok and key:
            models, source, _, _ = await asyncio.to_thread(
                fetch_live_gemini_models, key, settings=settings
            )
            if source == "live" and models:
                live_models = models
        out: dict[str, Any] = {
            "ok": ok,
            "model": model,
            "message": message,
            "use_vertexai": updated.use_vertexai,
        }
        if live_models:
            out["available_models"] = live_models
        return out

    @app.post("/settings/remote-worker/test")
    async def test_remote_worker(payload: TestRemoteWorkerRequest) -> dict[str, Any]:
        """Server-side health probe against a Kaggle / Colab T4 Cloudflare tunnel URL."""
        clean_url = sanitize_worker_url(payload.remote_worker_url or payload.worker_url)
        if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
            return {
                "ok": False,
                "url": clean_url,
                "status_code": None,
                "detail": "Worker URL must start with http:// or https://",
            }
        health_url = f"{clean_url}/health"
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
                    resp = await client.get(health_url)
                try:
                    body: Any = resp.json()
                except Exception:
                    body = resp.text[:300]
                return {
                    "ok": resp.status_code < 400,
                    "url": health_url,
                    "sanitized_url": clean_url,
                    "status_code": resp.status_code,
                    "detail": body,
                }
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    await asyncio.sleep(3.0)

        err_str = str(last_exc or "Connection failed")
        if "getaddrinfo failed" in err_str.lower() or "11001" in err_str or "name or service not known" in err_str.lower():
            hint = (
                f"DNS lookup failed ({err_str}). If using Kaggle/Colab trycloudflare.com, wait 5s after "
                "starting the tunnel, verify there is no trailing '|' or typo in the URL, or run 'ipconfig /flushdns' "
                "on Windows if switching tunnels."
            )
        else:
            hint = err_str
        return {
            "ok": False,
            "url": health_url,
            "sanitized_url": clean_url,
            "status_code": None,
            "detail": hint,
        }

    @app.post("/jobs/upload", status_code=status.HTTP_201_CREATED)
    async def upload_media_file(file: UploadFile = File(...)) -> dict[str, Any]:
        """Stream browser-picked video/audio files to workspace/uploads/ with no size cap."""
        uploads_dir = settings.workspace_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        raw_name = Path(file.filename or "uploaded_media.mp4").name
        safe_name = "".join(
            ch if (ch.isalnum() or ch in "._-") else "_" for ch in raw_name
        ) or "uploaded_media.mp4"
        dest = uploads_dir / f"{str(uuid.uuid4())[:8]}_{safe_name}"

        total_bytes = 0
        try:
            with open(dest, "wb") as out_fp:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fp.write(chunk)
                    total_bytes += len(chunk)
        finally:
            await file.close()

        return {
            "uploaded_path": str(dest.resolve()),
            "filename": safe_name,
            "size_bytes": total_bytes,
        }

    @app.post("/jobs/analyze-languages")
    async def analyze_languages(payload: AnalyzeLanguagesRequest) -> dict[str, Any]:
        """Sample Silero VAD speech intervals and report detected language shares."""
        cleaned_path = sanitize_local_path(payload.source_path or payload.video_path)
        if not cleaned_path:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="source_path (or video_path) is required and cannot be empty.",
            )
        source = Path(cleaned_path)
        if not source.exists() or not source.is_file():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Source file does not exist or is not a file: {cleaned_path}",
            )
        return await asyncio.to_thread(
            coordinator.runner.asr.analyze_languages,
            source,
            payload.max_samples,
        )

    @app.get("/media/stream")
    def stream_local_media(path: str = Query(..., min_length=1)) -> FileResponse:
        """Byte-range stream a local media file for pre-dub preview in the browser."""
        cleaned = sanitize_local_path(path)
        target = Path(cleaned)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Media file not found: {cleaned}")
        allowed = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".wav", ".mp3", ".m4a", ".aac", ".flac"}
        ext = target.suffix.lower()
        if ext not in allowed:
            raise HTTPException(status_code=400, detail=f"Unsupported media extension: {ext}")
        media_map = {
            ".mkv": "video/x-matroska",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
        }
        return FileResponse(
            path=str(target),
            media_type=media_map.get(ext, "video/mp4"),
            filename=target.name,
            content_disposition_type="inline",
        )

    @app.post("/jobs/create", status_code=status.HTTP_201_CREATED)
    async def create_job(payload: CreateJobRequest) -> dict[str, Any]:
        cleaned_path = sanitize_local_path(payload.source_path or payload.video_path)
        if not cleaned_path:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="source_path (or video_path) is required and cannot be empty.",
            )
        source = Path(cleaned_path)
        if not source.exists() or not source.is_file():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Source file does not exist or is not a file: {cleaned_path}",
            )

        job_id = str(uuid.uuid4())[:12]
        job_workspace = settings.workspace_dir / job_id
        job_workspace.mkdir(parents=True, exist_ok=True)

        ext = source.suffix.lower() if source.suffix.lower() in {".mp4", ".mkv"} else ".mp4"
        job = JobRecord(
            id=job_id,
            source_path=str(source.resolve()),
            source_language=payload.source_language,
            target_language=payload.target_language,
            status="queued",
            progress=0.0,
            duration_sec=0.0,
            width=0,
            height=0,
            fps=0.0,
            audio_sample_rate=48000,
            has_video=True,
            output_path=str(job_workspace / f"final_master_dubbed{ext}"),
            workspace_dir=str(job_workspace),
            config={
                "voice_mode": payload.voice_mode,
                "casting_mode": (
                    ("dubbing_artist_bank" if payload.casting_mode == "artist_bank" else payload.casting_mode)
                    or ("dubbing_artist_bank" if payload.voice_mode in ("dubbing_artist_bank", "artist_bank") else "actor_clone")
                ),
                "asr_mode": payload.asr_mode,
                "lipsync_mode": payload.lipsync_mode,
                "dub_only_source_lang": payload.dub_only_source_lang,
                "commercial_safe_only": bool(load_runtime_settings(settings).commercial_safe_only),
                "remote_worker_url": (
                    sanitize_worker_url(payload.remote_worker_url)
                    or sanitize_worker_url(load_runtime_settings(settings).remote_worker_url)
                    or None
                ),
                "min_chunk_sec": payload.min_chunk_sec or settings.target_chunk_min_sec,
                "max_chunk_sec": payload.max_chunk_sec or settings.target_chunk_max_sec,
            },
        )
        db.create_job(job)

        if payload.auto_start:
            coordinator.start_job(
                job_id,
                min_chunk_sec=payload.min_chunk_sec,
                max_chunk_sec=payload.max_chunk_sec,
            )

        return {"job": job.to_dict()}

    @app.get("/jobs")
    def list_jobs() -> dict[str, Any]:
        jobs = db.list_jobs()
        out = []
        for j in jobs:
            d = j.to_dict()
            d["final_master_ready"] = bool(
                j.status == "completed" and j.output_path and Path(j.output_path).exists()
            )
            out.append(d)
        return {"jobs": out}

    @app.get("/jobs/{job_id}/status")
    def get_job_status(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        chunks = db.get_chunks(job_id)
        speakers = db.get_speakers(job_id)
        segments = db.get_segments(job_id)
        final_ready = bool(
            job.status == "completed" and job.output_path and Path(job.output_path).exists()
        )
        job_dict = job.to_dict()
        job_dict["final_master_ready"] = final_ready
        return {
            "job": job_dict,
            "final_master_ready": final_ready,
            "status_message": job.config.get("status_message", ""),
            "chunks": [c.to_dict() for c in chunks],
            "speakers": [s.to_dict() for s in speakers],
            "segments": [seg.to_dict() for seg in segments],
        }

    @app.post("/jobs/{job_id}/resume")
    async def resume_job(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        min_c = job.config.get("min_chunk_sec")
        max_c = job.config.get("max_chunk_sec")
        coordinator.start_job(job_id, min_chunk_sec=min_c, max_chunk_sec=max_c)
        return {"status": "resuming", "job_id": job_id}

    @app.get("/jobs/{job_id}/source")
    def stream_source_video(job_id: str) -> FileResponse:
        """Byte-range stream the original untouched source video for Master A/B comparison."""
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        src_path = Path(job.source_path)
        if not src_path.exists():
            raise HTTPException(status_code=404, detail="Original source file no longer on disk.")
        media_type = "video/x-matroska" if src_path.suffix.lower() == ".mkv" else "video/mp4"
        return FileResponse(
            path=str(src_path),
            media_type=media_type,
            filename=src_path.name,
            content_disposition_type="inline",
        )

    @app.get("/jobs/{job_id}/output")
    def download_final_output(job_id: str, download: bool = Query(default=False)) -> FileResponse:
        job = db.get_job(job_id)
        if not job or not job.output_path:
            raise HTTPException(status_code=404, detail=f"Output not found for job {job_id}")
        out_path = Path(job.output_path)
        if not out_path.exists():
            raise HTTPException(status_code=404, detail="Final dubbed master not ready yet.")
        media_type = "video/x-matroska" if out_path.suffix.lower() == ".mkv" else "video/mp4"
        return FileResponse(
            path=str(out_path),
            media_type=media_type,
            filename=out_path.name,
            content_disposition_type="attachment" if download else "inline",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/jobs/{job_id}/chunks/{chunk_idx}/preview")
    def preview_chunk(
        job_id: str,
        chunk_idx: int,
        variant: str = Query(default="dubbed", pattern="^(dubbed|original)$"),
        download: bool = Query(default=False),
    ) -> FileResponse:
        chunk = db.get_chunk(job_id, chunk_idx)
        if not chunk:
            raise HTTPException(
                status_code=404,
                detail=f"Chunk {chunk_idx} not found for job {job_id}",
            )
        if variant == "original":
            target = Path(chunk.video_path)
        else:
            target = (
                Path(chunk.rendered_video_path)
                if chunk.rendered_video_path and Path(chunk.rendered_video_path).exists()
                else Path(chunk.video_path)
            )
        if not target.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Chunk video file missing on disk: {target}",
            )
        media_type = "video/x-matroska" if target.suffix.lower() == ".mkv" else "video/mp4"
        return FileResponse(
            path=str(target),
            media_type=media_type,
            filename=target.name,
            content_disposition_type="attachment" if download else "inline",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/jobs/{job_id}/chunks/{chunk_idx}/stems/{stem_name}")
    def get_chunk_stem(job_id: str, chunk_idx: int, stem_name: str) -> FileResponse:
        chunk = db.get_chunk(job_id, chunk_idx)
        if not chunk:
            raise HTTPException(status_code=404, detail=f"Chunk {chunk_idx} not found")
        stem_map = {
            "audio": chunk.audio_path,
            "dialogue": chunk.dialogue_stem_path,
            "music": chunk.music_stem_path,
            "effects": chunk.effects_stem_path,
            "dubbed": chunk.dubbed_audio_path,
        }
        if stem_name not in stem_map or not stem_map[stem_name]:
            raise HTTPException(status_code=404, detail=f"Stem '{stem_name}' unavailable")
        stem_path = Path(str(stem_map[stem_name]))
        if not stem_path.exists():
            raise HTTPException(status_code=404, detail=f"Stem file missing: {stem_path}")
        return FileResponse(path=str(stem_path), media_type="audio/wav", filename=stem_path.name)

    @app.get("/jobs/{job_id}/chunks/{chunk_idx}/waveforms")
    def get_chunk_waveforms(
        job_id: str, chunk_idx: int, bins: int = Query(default=180, ge=32, le=512)
    ) -> dict[str, Any]:
        """Return normalized downsampled RMS peak envelopes for multi-track waveform display."""
        chunk = db.get_chunk(job_id, chunk_idx)
        if not chunk:
            raise HTTPException(status_code=404, detail=f"Chunk {chunk_idx} not found")

        def _envelope(path_str: str | None) -> list[float]:
            if not path_str or not Path(path_str).exists():
                return [0.0] * bins
            pcm, _ = read_wav_float32(Path(path_str))
            mono = np.abs(to_mono(pcm))
            if mono.size == 0:
                return [0.0] * bins
            pad = (-len(mono)) % bins
            if pad:
                mono = np.pad(mono, (0, pad))
            reshaped = mono.reshape(bins, -1)
            peaks = np.max(reshaped, axis=1)
            max_p = float(np.max(peaks))
            if max_p > 1e-6:
                peaks = peaks / max_p
            return [round(float(v), 3) for v in peaks]

        return {
            "chunk_index": chunk_idx,
            "duration_sec": chunk.duration_sec,
            "bins": bins,
            "tracks": {
                "original": _envelope(chunk.audio_path),
                "dialogue": _envelope(chunk.dubbed_audio_path or chunk.dialogue_stem_path),
                "music": _envelope(chunk.music_stem_path),
                "effects": _envelope(chunk.effects_stem_path),
            },
        }

    @app.post("/segments/{segment_id}/regenerate")
    async def regenerate_segment(
        segment_id: str, payload: RegenerateSegmentRequest
    ) -> dict[str, Any]:
        try:
            return await coordinator.runner.regenerate_segment(
                segment_id=segment_id,
                translated_text=payload.translated_text,
                speaker_label=payload.speaker_label,
                atempo_factor=payload.atempo_factor,
                emotion=payload.emotion,
                intensity=payload.intensity,
                gender=payload.gender,
                delivery_style=payload.delivery_style,
                emit=coordinator._emit,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.websocket("/ws/jobs/{job_id}")
    @app.websocket("/jobs/{job_id}/ws")
    async def job_websocket(websocket: WebSocket, job_id: str) -> None:
        await ws_hub.connect(job_id, websocket)
        try:
            job = db.get_job(job_id)
            if job:
                await websocket.send_json(
                    {
                        "event": "snapshot",
                        "job_id": job_id,
                        "data": {
                            "job": job.to_dict(),
                            "chunks": [c.to_dict() for c in db.get_chunks(job_id)],
                            "speakers": [s.to_dict() for s in db.get_speakers(job_id)],
                        },
                    }
                )
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    await websocket.send_json({"event": "pong", "job_id": job_id})
        except WebSocketDisconnect:
            await ws_hub.disconnect(job_id, websocket)

    @app.get("/voice-bank/artists")
    def list_voice_bank_artists(
        lang: str | None = None,
        commercial_safe_only: bool | None = None,
    ) -> dict[str, Any]:
        """List indexed studio dubbing artists from `models/actor_voice_bank/actor_bank.json`."""
        rt_cfg = load_runtime_settings(settings)
        eff_commercial = (
            bool(commercial_safe_only)
            if commercial_safe_only is not None
            else bool(rt_cfg.commercial_safe_only)
        )
        bank = ActorVoiceBank(settings, commercial_safe_only=eff_commercial)
        return {
            "artists": bank.list_artists(target_language=lang, commercial_safe_only=eff_commercial),
            "commercial_safe_only": eff_commercial,
            "manifest_path": str(bank.manifest_path),
            "available": bank.manifest_path.exists(),
        }

    @app.get("/voice-bank/clips/{clip_id}/audio")
    def stream_voice_bank_clip(clip_id: str) -> FileResponse:
        """Stream a studio dubbing-artist WAV clip for Character Voice Bank auditioning."""
        bank = ActorVoiceBank(settings)
        clip = bank.get_clip(clip_id)
        if clip is None:
            raise HTTPException(status_code=404, detail=f"Voice bank clip not found: {clip_id}")
        wav_path = bank.resolve_clip_path(clip)
        if not wav_path.exists():
            raise HTTPException(status_code=404, detail=f"Voice bank WAV missing on disk: {wav_path}")
        return FileResponse(path=str(wav_path), media_type="audio/wav", filename=wav_path.name)

    @app.post("/jobs/{job_id}/speakers/{speaker_label}/cast")
    async def reassign_speaker_cast(job_id: str, speaker_label: str, req: dict[str, Any]) -> dict[str, Any]:
        """Reassign a character's voice bank artist or return to on-screen actor clone and re-render dialogue."""
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        artist_id = str(req.get("casting_artist_id") or "actor_clone").strip()
        mode = str(req.get("casting_mode") or ("actor_clone" if artist_id == "actor_clone" else "dubbing_artist_bank")).strip()
        regenerate_segs = bool(req.get("regenerate", True))

        bank = ActorVoiceBank(settings)
        if artist_id != "actor_clone":
            art = bank.get_artist(artist_id)
            if art is None:
                raise HTTPException(status_code=404, detail=f"Voice bank artist not found: {artist_id}")
            artist_name = art.display_name
        else:
            mode = "actor_clone"
            artist_name = "On-Screen Actor Clone"

        updated_spk = db.update_speaker_casting(
            job_id,
            speaker_label,
            casting_mode=mode,
            casting_artist_id=artist_id,
            casting_artist_name=artist_name,
            commercial_safe=(bool(art.commercial_safe) if artist_id != "actor_clone" else True),
        )
        if updated_spk is None:
            raise HTTPException(status_code=404, detail=f"Speaker not found: {speaker_label}")

        re_rendered = 0
        if regenerate_segs:
            re_rendered = await coordinator.runner.recast_speaker(job_id, speaker_label)

        speakers = db.get_speakers(job_id)
        await coordinator._emit(
            job_id,
            "speaker_recast",
            {
                "speaker": updated_spk.to_dict(),
                "speakers": [s.to_dict() for s in speakers],
                "regenerated_segments": re_rendered,
            },
        )
        return {
            "status": "ok",
            "speaker": updated_spk.to_dict(),
            "regenerated_segments": re_rendered,
        }

    return app


app = create_app()


def main() -> None:
    """Launch DubForge FastAPI sidecar via uvicorn (reload safely scoped to engine/)."""
    settings = get_settings()
    uvicorn.run(
        "engine.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        reload_dirs=["engine"],
        reload_excludes=["workspace", "workspace/*", "*.sqlite*"],
        log_level="info",
    )


if __name__ == "__main__":
    main()
