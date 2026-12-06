"""Rolling progressive chunk pipeline worker (Chunker -> SpeakerScan -> Chunk0..N Render -> Final Concat)."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from engine.config import DubForgeSettings
from engine.core.asr_engine import ASREngine
from engine.core.chunker import SceneAwareChunker
from engine.core.lipsync_compositor import (
    LipSyncCompositor,
    LipSyncMode,
    RemoteWorkerConfig,
)
from engine.core.speaker_bank import SpeakerBankBuilder
from engine.core.stem_separator import ThreeGateStemSeparator
from engine.core.translator import IsochronousTranslator
from engine.core.voice_cloner import VoiceCloner
from engine.db.database import CHUNK_STAGE_ORDER, ChunkRecord, DatabaseManager, SegmentRecord

logger = logging.getLogger(__name__)

EmitFn = Callable[[str, str, dict[str, Any]], Awaitable[None]]


class RollingPipelineRunner:
    """
    Executes the progressive Milestone 1 + Milestone 2 pipeline:
    1. Lossless keyframe/scene/silence chunking (chunker.py)
    2. Global Speaker Scan across sampled speech intervals (speakers.json locked before Chunk 0)
    3. Sequential rolling chunks (Chunk 0 -> Chunk 1 -> ...):
       3-Gate Stem Separation -> faster-whisper INT8 ASR -> CTranslate2 IndicTrans2
       isochronous translation -> Kokoro/Qwen3 TTS + atempo + ducked mux
    4. Auto-concatenate rendered chunks into final_master_dubbed.mp4
    """

    def __init__(self, settings: DubForgeSettings, db: DatabaseManager) -> None:
        self.settings = settings
        self.db = db
        self.chunker = SceneAwareChunker(settings)
        self.speaker_bank = SpeakerBankBuilder(settings)
        self.separator = ThreeGateStemSeparator(settings)
        self.asr = ASREngine(settings)
        self.translator = IsochronousTranslator(settings)

    def _cloner_for_job(self, job_config: dict[str, Any]) -> VoiceCloner:
        mode = str(job_config.get("voice_mode") or self.settings.default_voice_mode)
        return VoiceCloner(self.settings, mode=mode)

    def _compositor_for_job(self, job_config: dict[str, Any]) -> LipSyncCompositor:
        mode_raw = str(job_config.get("lipsync_mode") or self.settings.default_lipsync_mode)
        worker_url = job_config.get("remote_worker_url") or self.settings.remote_worker_url
        remote_cfg = RemoteWorkerConfig(worker_url=str(worker_url)) if worker_url else None
        return LipSyncCompositor(
            self.settings,
            mode=LipSyncMode(mode_raw),
            remote_worker=remote_cfg,
        )

    @staticmethod
    def _stage_lt(chunk: ChunkRecord, stage: str) -> bool:
        return (
            chunk.status == "failed"
            or CHUNK_STAGE_ORDER.get(chunk.checkpoint_stage, 0) < CHUNK_STAGE_ORDER.get(stage, 99)
        )

    async def run_job(
        self,
        job_id: str,
        emit: EmitFn,
        min_chunk_sec: float | None = None,
        max_chunk_sec: float | None = None,
    ) -> None:
        """Run full progressive pipeline with SQLite WAL checkpoints and live WebSocket updates."""
        job = self.db.get_job(job_id)
        if not job:
            return

        source_path = Path(job.source_path)
        job_ws = Path(job.workspace_dir)
        job_ws.mkdir(parents=True, exist_ok=True)
        cloner = self._cloner_for_job(job.config)
        compositor = self._compositor_for_job(job.config)

        try:
            # 1. Lossless scene-aware chunking
            self.db.update_job_status(job_id, "chunking", progress=5.0)
            await emit(job_id, "job_status", {"status": "chunking", "progress": 5.0})

            media, chunks = await asyncio.to_thread(
                self.chunker.chunk_video,
                job_id,
                source_path,
                job_ws,
                self.db,
                min_chunk_sec,
                max_chunk_sec,
            )
            await emit(
                job_id,
                "chunks_ready",
                {"chunk_count": len(chunks), "duration_sec": media.duration_sec, "progress": 12.0},
            )

            # 2. Global Speaker Scan across sampled speech intervals BEFORE Chunk 0 renders
            self.db.update_job_status(job_id, "scanning_speakers", progress=15.0)
            await emit(job_id, "job_status", {"status": "scanning_speakers", "progress": 15.0})

            source_16k = job_ws / "source_16k.wav"
            speakers, speakers_json = await asyncio.to_thread(
                self.speaker_bank.scan_sampled_speakers,
                job_id,
                chunks,
                source_16k,
                job_ws,
                self.db,
            )
            await emit(
                job_id,
                "speaker_bank_ready",
                {"speakers": len(speakers), "speakers_json": str(speakers_json), "progress": 18.0},
            )

            # 3. Rolling Sequential Chunk Pipeline (Chunk 0 becomes playable immediately)
            total_chunks = max(len(chunks), 1)
            base_pct = 20.0
            span_per_chunk = 72.0 / total_chunks
            detected_source_lang = job.source_language

            for idx, chunk in enumerate(chunks):
                chunk_base = base_pct + idx * span_per_chunk

                # 3a. 3-Gate Stem Separation + Singing/SFX Lock
                if self._stage_lt(chunk, "separated"):
                    self.db.update_job_status(
                        job_id, f"separating_chunk_{chunk.chunk_index}", progress=chunk_base + 0.1 * span_per_chunk
                    )
                    sep_res = await asyncio.to_thread(
                        self.separator.process_chunk,
                        job_id,
                        chunk,
                        job_ws,
                        self.db,
                    )
                    await emit(
                        job_id,
                        "chunk_separated",
                        {
                            "chunk_index": chunk.chunk_index,
                            "bypassed": sep_res.bypassed_separation,
                            "speech_ratio": sep_res.speech_ratio,
                            "music_ratio": sep_res.music_ratio,
                            "singing_locked_sec": sep_res.singing_locked_sec,
                            "segment_count": len(sep_res.segments),
                        },
                    )
                    chunk = self.db.get_chunk(job_id, chunk.chunk_index) or chunk

                chunk_segs = self.db.get_segments(job_id, chunk_index=chunk.chunk_index)

                # 3b. ASR (faster-whisper INT8 strictly on unlocked dialogue intervals)
                if self._stage_lt(chunk, "transcribed"):
                    self.db.update_job_status(
                        job_id, f"transcribing_chunk_{chunk.chunk_index}", progress=chunk_base + 0.35 * span_per_chunk
                    )
                    asr_res = await asyncio.to_thread(
                        self.asr.transcribe_chunk,
                        job_id,
                        chunk,
                        chunk_segs,
                        speakers,
                        detected_source_lang,
                        job.target_language,
                        self.db,
                        job_ws,
                    )
                    if detected_source_lang in ("", "auto") and asr_res.detected_language:
                        detected_source_lang = asr_res.detected_language
                    await emit(
                        job_id,
                        "chunk_transcribed",
                        {
                            "chunk_index": chunk.chunk_index,
                            "detected_language": asr_res.detected_language,
                            "transcribed_count": asr_res.transcribed_count,
                        },
                    )
                    chunk = self.db.get_chunk(job_id, chunk.chunk_index) or chunk
                    chunk_segs = self.db.get_segments(job_id, chunk_index=chunk.chunk_index)

                # 3c. Isochronous Translation (CTranslate2 IndicTrans2 INT8)
                if self._stage_lt(chunk, "translated"):
                    self.db.update_job_status(
                        job_id, f"translating_chunk_{chunk.chunk_index}", progress=chunk_base + 0.60 * span_per_chunk
                    )
                    eff_src = (
                        chunk.metadata.get("detected_language")
                        or (detected_source_lang if detected_source_lang not in ("", "auto") else "en")
                    )
                    trans_res = await asyncio.to_thread(
                        self.translator.translate_segments,
                        chunk_segs,
                        eff_src,
                        job.target_language,
                        self.db,
                        job_id,
                        chunk,
                    )
                    await emit(
                        job_id,
                        "chunk_translated",
                        {
                            "chunk_index": chunk.chunk_index,
                            "translated_count": len(trans_res),
                        },
                    )
                    chunk = self.db.get_chunk(job_id, chunk.chunk_index) or chunk
                    chunk_segs = self.db.get_segments(job_id, chunk_index=chunk.chunk_index)

                # 3d. Voice Synthesis + Timing Lock + Sidechain Ducking + Chunk MP4 Mux
                if self._stage_lt(chunk, "completed"):
                    self.db.update_job_status(
                        job_id, f"dubbing_chunk_{chunk.chunk_index}", progress=chunk_base + 0.80 * span_per_chunk
                    )
                    rendered_mp4 = await asyncio.to_thread(
                        cloner.synthesize_and_mux_chunk,
                        job_id,
                        chunk,
                        chunk_segs,
                        speakers,
                        job.target_language,
                        job_ws,
                        self.db,
                    )
                    chunk = self.db.get_chunk(job_id, chunk.chunk_index) or chunk

                    # 3e. Milestone 3 Visual Lip-Sync Compositor (active-speaker gated + 4K Laplacian)
                    if compositor.mode != LipSyncMode.OFF and chunk.dubbed_audio_path:
                        self.db.update_job_status(
                            job_id,
                            f"lipsync_chunk_{chunk.chunk_index}",
                            progress=chunk_base + 0.92 * span_per_chunk,
                        )
                        comp_res = await asyncio.to_thread(
                            compositor.composite_chunk,
                            chunk,
                            chunk_segs,
                            rendered_mp4,
                            Path(chunk.dubbed_audio_path),
                            job_ws,
                        )
                        rendered_mp4 = comp_res.output_video_path
                        chunk.rendered_video_path = str(rendered_mp4)
                        chunk.metadata = {
                            **(chunk.metadata or {}),
                            "lipsync_mode": comp_res.mode,
                            "pass_through_ratio": comp_res.pass_through_ratio,
                            "active_frames": comp_res.active_frames,
                            "total_frames": comp_res.total_frames,
                            "detector_backend": comp_res.detector_backend,
                            "compositor_backend": comp_res.compositor_backend,
                        }
                        self.db.upsert_chunk(chunk)
                    else:
                        chunk.metadata = {
                            **(chunk.metadata or {}),
                            "lipsync_mode": "off",
                            "pass_through_ratio": 1.0,
                        }
                        self.db.upsert_chunk(chunk)

                    done_pct = base_pct + (idx + 1) * span_per_chunk
                    self.db.update_job_status(job_id, "dubbing", progress=done_pct)
                    await emit(
                        job_id,
                        "chunk_ready",
                        {
                            "chunk_index": chunk.chunk_index,
                            "rendered_video_path": str(rendered_mp4),
                            "preview_url": f"/jobs/{job_id}/chunks/{chunk.chunk_index}/preview",
                            "pass_through_ratio": chunk.metadata.get("pass_through_ratio", 1.0),
                            "progress": round(done_pct, 1),
                        },
                    )

            # 4. Auto-concatenate all rendered chunks into final_master_dubbed.mp4
            self.db.update_job_status(job_id, "concatenating", progress=95.0)
            await emit(job_id, "job_status", {"status": "concatenating", "progress": 95.0})

            final_chunks = self.db.get_chunks(job_id)
            rendered_paths = [
                Path(c.rendered_video_path)
                for c in final_chunks
                if c.rendered_video_path and Path(c.rendered_video_path).exists()
            ]
            if not rendered_paths:
                raise RuntimeError("No rendered chunk videos produced for final concatenation.")

            final_output = Path(job.output_path or (job_ws / "final_master_dubbed.mp4"))
            await asyncio.to_thread(
                self.chunker.concatenate_chunks,
                rendered_paths,
                final_output,
                True,
            )

            self.db.update_job_status(
                job_id,
                "completed",
                progress=100.0,
                output_path=str(final_output),
            )
            await emit(
                job_id,
                "job_completed",
                {
                    "status": "completed",
                    "progress": 100.0,
                    "output_path": str(final_output),
                    "download_url": f"/jobs/{job_id}/output",
                },
            )
        except asyncio.CancelledError:
            self.db.update_job_status(job_id, "paused")
            raise
        except Exception as exc:
            logger.exception("Rolling pipeline failed for job %s", job_id)
            self.db.update_job_status(job_id, "failed", error_message=str(exc))
            await emit(job_id, "job_failed", {"error": str(exc)})

    async def regenerate_segment(
        self,
        segment_id: str,
        translated_text: str | None = None,
        speaker_label: str | None = None,
        atempo_factor: float | None = None,
        emit: EmitFn | None = None,
    ) -> dict[str, Any]:
        """Re-synthesize only the edited segment, remux its chunk MP4 in <3s, and refresh final MP4 if ready."""
        t0 = time.perf_counter()
        seg = self.db.get_segment(segment_id)
        if not seg:
            raise KeyError(f"Segment not found: {segment_id}")
        if seg.skip_dub:
            raise PermissionError(
                f"Segment {segment_id} is locked ({seg.segment_type}: {seg.lock_reason}) and cannot be overwritten."
            )

        updated = self.db.update_segment_edit(
            segment_id=segment_id,
            translated_text=translated_text,
            speaker_label=speaker_label,
            atempo_factor=atempo_factor,
            status="edited",
        )
        if not updated:
            raise RuntimeError("Failed to persist segment edit in SQLite.")

        job = self.db.get_job(updated.job_id)
        if not job:
            raise KeyError(f"Parent job not found: {updated.job_id}")
        chunk = self.db.get_chunk(updated.job_id, updated.chunk_index)
        if not chunk:
            raise KeyError(f"Parent chunk not found: {updated.chunk_index}")

        speakers = self.db.get_speakers(updated.job_id)
        all_chunk_segs = self.db.get_segments(updated.job_id, chunk_index=updated.chunk_index)
        job_ws = Path(job.workspace_dir)
        cloner = self._cloner_for_job(job.config)

        final_seg, rendered_mp4 = await asyncio.to_thread(
            cloner.regenerate_single_segment,
            updated.job_id,
            updated,
            chunk,
            all_chunk_segs,
            speakers,
            job.target_language,
            job_ws,
            self.db,
        )

        # If full job was already completed, refresh final_master_dubbed.mp4 losslessly
        if job.status == "completed" and job.output_path:
            all_chunks = self.db.get_chunks(job.id)
            rendered_paths = [
                Path(c.rendered_video_path)
                for c in all_chunks
                if c.rendered_video_path and Path(c.rendered_video_path).exists()
            ]
            if rendered_paths:
                await asyncio.to_thread(
                    self.chunker.concatenate_chunks,
                    rendered_paths,
                    Path(job.output_path),
                    True,
                )

        elapsed = round(time.perf_counter() - t0, 3)
        preview_url = f"/jobs/{job.id}/chunks/{chunk.chunk_index}/preview?v={int(time.time() * 1000)}"
        if emit is not None:
            await emit(
                job.id,
                "segment_regenerated",
                {
                    "segment": final_seg.to_dict(),
                    "chunk_index": chunk.chunk_index,
                    "preview_url": preview_url,
                    "elapsed_sec": elapsed,
                },
            )

        return {
            "status": "regenerated",
            "elapsed_sec": elapsed,
            "preview_url": preview_url,
            "rendered_video_path": str(rendered_mp4),
            "segment": final_seg.to_dict(),
        }
