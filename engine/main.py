"""DubForge Python FastAPI sidecar server with REST + WebSocket pipeline endpoints."""

from __future__ import annotations

import asyncio
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from engine import __version__
from engine.config import DubForgeSettings, get_settings
from engine.core.chunker import SceneAwareChunker
from engine.core.speaker_bank import SpeakerBankBuilder
from engine.core.stem_separator import ThreeGateStemSeparator
from engine.core.translator import estimate_syllable_budget
from engine.db.database import DatabaseManager, JobRecord

logger = logging.getLogger("dubforge.engine")


# ----------------------------------------------------------------------
# Pydantic API Schemas
# ----------------------------------------------------------------------
class CreateJobRequest(BaseModel):
    """Payload to create and launch a dubbing job on a local media path."""

    source_path: str = Field(..., min_length=1, description="Local path to input video/audio file")
    source_language: str = Field(default="auto", max_length=16)
    target_language: str = Field(default="hi", min_length=2, max_length=16)
    min_chunk_sec: float | None = Field(default=None, ge=5.0, le=600.0)
    max_chunk_sec: float | None = Field(default=None, ge=10.0, le=900.0)
    auto_start: bool = Field(default=True)


class RegenerateSegmentRequest(BaseModel):
    """Payload to edit and trigger regeneration for a dialogue segment."""

    translated_text: str | None = Field(default=None, max_length=2000)
    speaker_label: str | None = Field(default=None, max_length=64)
    atempo_factor: float | None = Field(default=None, ge=0.88, le=1.12)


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
# Pipeline Runner (Milestone 1: Chunking + 3-Gate Separation + Speaker Bank)
# ----------------------------------------------------------------------
class PipelineCoordinator:
    """Executes Milestone 1 progressive chunking, 3-gate separation, and speaker scan."""

    def __init__(
        self,
        settings: DubForgeSettings,
        db: DatabaseManager,
        ws_hub: JobConnectionManager,
    ) -> None:
        self.settings = settings
        self.db = db
        self.ws_hub = ws_hub
        self.chunker = SceneAwareChunker(settings)
        self.separator = ThreeGateStemSeparator(settings)
        self.speaker_bank = SpeakerBankBuilder(settings)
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
            self._run_milestone1(job_id, min_chunk_sec=min_chunk_sec, max_chunk_sec=max_chunk_sec),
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

    async def _run_milestone1(
        self,
        job_id: str,
        min_chunk_sec: float | None = None,
        max_chunk_sec: float | None = None,
    ) -> None:
        job = self.db.get_job(job_id)
        if not job:
            return

        source_path = Path(job.source_path)
        job_ws = Path(job.workspace_dir)
        job_ws.mkdir(parents=True, exist_ok=True)

        try:
            # Stage 1: Lossless keyframe + scene + silence chunking
            self.db.update_job_status(job_id, "chunking", progress=8.0)
            await self._emit(job_id, "job_status", {"status": "chunking", "progress": 8.0})

            media, chunks = await asyncio.to_thread(
                self.chunker.chunk_video,
                job_id,
                source_path,
                job_ws,
                self.db,
                min_chunk_sec,
                max_chunk_sec,
            )
            await self._emit(
                job_id,
                "chunks_ready",
                {"chunk_count": len(chunks), "duration_sec": media.duration_sec},
            )

            # Stage 2: 3-Gate audio separation & singing/SFX locking per chunk
            self.db.update_job_status(job_id, "separating", progress=25.0)
            await self._emit(job_id, "job_status", {"status": "separating", "progress": 25.0})

            pending_sep = self.db.get_resumable_chunks(job_id, "separated")
            total_chunks = max(len(chunks), 1)
            for idx, chunk in enumerate(pending_sep):
                result = await asyncio.to_thread(
                    self.separator.process_chunk,
                    job_id,
                    chunk,
                    job_ws,
                    self.db,
                )
                pct = 25.0 + 50.0 * ((idx + 1) / len(pending_sep))
                self.db.update_job_status(job_id, "separating", progress=pct)
                await self._emit(
                    job_id,
                    "chunk_separated",
                    {
                        "chunk_index": chunk.chunk_index,
                        "bypassed": result.bypassed_separation,
                        "speech_ratio": result.speech_ratio,
                        "music_ratio": result.music_ratio,
                        "singing_locked_sec": result.singing_locked_sec,
                        "segment_count": len(result.segments),
                        "progress": round(pct, 1),
                    },
                )

            # Stage 3: Global Speaker Bank Scan (before chunk rendering starts)
            self.db.update_job_status(job_id, "diarizing", progress=82.0)
            await self._emit(job_id, "job_status", {"status": "diarizing", "progress": 82.0})

            fresh_chunks = self.db.get_chunks(job_id)
            speakers, speakers_json = await asyncio.to_thread(
                self.speaker_bank.build_speaker_bank,
                job_id,
                fresh_chunks,
                job_ws,
                self.db,
            )

            self.db.update_job_status(job_id, "ready_for_dub", progress=100.0)
            await self._emit(
                job_id,
                "milestone1_complete",
                {
                    "status": "ready_for_dub",
                    "progress": 100.0,
                    "chunks": len(fresh_chunks),
                    "speakers": len(speakers),
                    "speakers_json": str(speakers_json),
                    "total_chunks": total_chunks,
                },
            )
        except asyncio.CancelledError:
            self.db.update_job_status(job_id, "paused")
            raise
        except Exception as exc:
            logger.exception("Pipeline failed for job %s", job_id)
            self.db.update_job_status(job_id, "failed", error_message=str(exc))
            await self._emit(job_id, "job_failed", {"error": str(exc)})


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
        app.state.settings = settings
        app.state.db = db
        app.state.ws_hub = ws_hub
        app.state.coordinator = coordinator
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

        installed_models = sorted(
            p.name for p in settings.models_dir.glob("*") if p.is_file() and p.name != "README.md"
        )
        return {
            "status": "ok",
            "version": __version__,
            "sqlite_journal_mode": db.get_journal_mode(),
            "ffmpeg_available": ffmpeg_ok,
            "ffprobe_available": ffprobe_ok,
            "onnxruntime_providers": ort_providers,
            "models_present": installed_models,
            "workspace_dir": str(settings.workspace_dir),
        }

    @app.post("/jobs/create", status_code=status.HTTP_201_CREATED)
    def create_job(payload: CreateJobRequest) -> dict[str, Any]:
        source = Path(payload.source_path)
        if not source.exists() or not source.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Source file does not exist: {payload.source_path}",
            )

        job_id = str(uuid.uuid4())[:12]
        job_workspace = settings.workspace_dir / job_id
        job_workspace.mkdir(parents=True, exist_ok=True)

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
            output_path=str(job_workspace / f"dubbed_{source.stem}_{payload.target_language}.mp4"),
            workspace_dir=str(job_workspace),
            config={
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
        return {"jobs": [j.to_dict() for j in jobs]}

    @app.get("/jobs/{job_id}/status")
    def get_job_status(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        chunks = db.get_chunks(job_id)
        speakers = db.get_speakers(job_id)
        segments = db.get_segments(job_id)
        return {
            "job": job.to_dict(),
            "chunks": [c.to_dict() for c in chunks],
            "speakers": [s.to_dict() for s in speakers],
            "segments": [seg.to_dict() for seg in segments],
        }

    @app.post("/jobs/{job_id}/resume")
    def resume_job(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        min_c = job.config.get("min_chunk_sec")
        max_c = job.config.get("max_chunk_sec")
        coordinator.start_job(job_id, min_chunk_sec=min_c, max_chunk_sec=max_c)
        return {"status": "resuming", "job_id": job_id}

    @app.get("/jobs/{job_id}/chunks/{chunk_idx}/preview")
    def preview_chunk(job_id: str, chunk_idx: int) -> FileResponse:
        chunk = db.get_chunk(job_id, chunk_idx)
        if not chunk:
            raise HTTPException(
                status_code=404,
                detail=f"Chunk {chunk_idx} not found for job {job_id}",
            )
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
        return FileResponse(path=str(target), media_type=media_type, filename=target.name)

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

    @app.post("/segments/{segment_id}/regenerate")
    async def regenerate_segment(
        segment_id: str, payload: RegenerateSegmentRequest
    ) -> dict[str, Any]:
        segment = db.get_segment(segment_id)
        if not segment:
            raise HTTPException(status_code=404, detail=f"Segment not found: {segment_id}")
        if segment.skip_dub:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Segment {segment_id} is locked ({segment.segment_type}: "
                    f"{segment.lock_reason}) and cannot be overwritten."
                ),
            )

        job = db.get_job(segment.job_id)
        target_lang = job.target_language if job else "en"
        dur = max(0.25, segment.end_sec - segment.start_sec)

        updated = db.update_segment_edit(
            segment_id=segment_id,
            translated_text=payload.translated_text,
            speaker_label=payload.speaker_label,
            atempo_factor=payload.atempo_factor,
            status="edited",
        )
        if updated and updated.syllable_budget == 0:
            updated.syllable_budget = estimate_syllable_budget(dur, target_lang)

        if updated:
            await ws_hub.broadcast(
                updated.job_id,
                {
                    "event": "segment_updated",
                    "job_id": updated.job_id,
                    "data": updated.to_dict(),
                },
            )
            return {
                "status": "queued_for_resynthesis",
                "note": "Segment edits saved to SQLite WAL; voice resynthesis executes in Milestone 3.",
                "segment": updated.to_dict(),
            }
        raise HTTPException(status_code=500, detail="Failed to update segment")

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

    return app


app = create_app()


def main() -> None:
    """Launch DubForge FastAPI sidecar via uvicorn."""
    settings = get_settings()
    uvicorn.run(
        "engine.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
