"""Rolling progressive chunk pipeline worker (Chunker -> SpeakerScan -> Chunk0..N Render -> Final Concat)."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from engine.config import DubForgeSettings
from engine.core.asr_engine import (
    ASREngine,
    enforce_singing_locks,
    merge_contiguous_dialogue_segments,
)
from engine.core.chunker import SceneAwareChunker
from engine.core.lipsync_compositor import (
    LipSyncCompositor,
    LipSyncMode,
    RemoteWorkerConfig,
)
from engine.core.speaker_bank import SpeakerBankBuilder, partition_speakers_by_gender
from engine.core.stage_checkpoints import (
    StageCheckpointManager,
    compute_video_hash,
    get_checkpoint_dir,
)
from engine.core.stem_separator import ThreeGateStemSeparator
from engine.core.translator import IsochronousTranslator
from engine.core.voice_casting import ActorVoiceBank
from engine.core.voice_cloner import VoiceCloner
from engine.db.database import (
    CHUNK_STAGE_ORDER,
    ChunkRecord,
    DatabaseManager,
    JobRecord,
    SegmentRecord,
    SpeakerRecord,
)
from engine.settings_store import load_runtime_settings

logger = logging.getLogger(__name__)

EmitFn = Callable[[str, str, dict[str, Any]], Awaitable[None]]


class RollingPipelineRunner:
    """
    Executes the progressive Milestone 1-4 pipeline:
    1. Lossless keyframe/scene/silence chunking (10%)
    2. Global Speaker Scan across sampled speech intervals (25%)
    3. Sequential rolling chunks (Chunk 0 -> Chunk 1 -> ...):
       3-Gate Stem Separation (45%) -> faster-whisper INT8 ASR (52->65%) ->
       CTranslate2 IndicTrans2 translation (68->78%) -> Kokoro/Qwen3 TTS (80->92%) ->
       Lip-sync compositing & audio mastering (95%)
    4. Auto-concatenate rendered chunks into final_master_dubbed.mp4 (100%)
    """

    def __init__(self, settings: DubForgeSettings, db: DatabaseManager) -> None:
        self.settings = settings
        self.db = db
        self.chunker = SceneAwareChunker(settings)
        self.speaker_bank = SpeakerBankBuilder(settings)
        self.separator = ThreeGateStemSeparator(settings)
        self.asr = ASREngine(settings)
        self.translator = IsochronousTranslator(settings)
        self.actor_bank = ActorVoiceBank(settings)
        self._cloner_cache: dict[tuple[str, str, str, bool], VoiceCloner] = {}

    def _casting_mode_for_job(self, job_config: dict[str, Any]) -> str:
        mode = str(job_config.get("voice_mode") or self.settings.default_voice_mode)
        return str(
            job_config.get("casting_mode")
            or ("dubbing_artist_bank" if mode in ("dubbing_artist_bank", "artist_bank") else "actor_clone")
        )

    def _cloner_for_job(self, job_config: dict[str, Any]) -> VoiceCloner:
        mode = str(job_config.get("voice_mode") or self.settings.default_voice_mode)
        worker_url = job_config.get("remote_worker_url") or self.settings.remote_worker_url
        casting_mode = self._casting_mode_for_job(job_config)
        comm_safe = bool(
            job_config["commercial_safe_only"]
            if "commercial_safe_only" in job_config and job_config["commercial_safe_only"] is not None
            else load_runtime_settings(self.settings).commercial_safe_only
        )
        cache_key = (mode, str(worker_url or ""), casting_mode, comm_safe)
        cached = self._cloner_cache.get(cache_key)
        if cached is not None:
            return cached
        cloner = VoiceCloner(
            self.settings,
            mode=mode,
            remote_worker_url=worker_url,
            casting_mode=casting_mode,
            commercial_safe_only=comm_safe,
        )
        self._cloner_cache[cache_key] = cloner
        return cloner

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
        loop = asyncio.get_running_loop()

        def report_from_thread(status_name: str, pct: float, message: str) -> None:
            rounded = round(pct, 1)
            self.db.update_job_status(
                job_id, status_name, progress=rounded, status_message=message
            )
            asyncio.run_coroutine_threadsafe(
                emit(
                    job_id,
                    "job_progress",
                    {"status": status_name, "progress": rounded, "message": message},
                ),
                loop,
            )

        try:
            # 1. Lossless scene-aware chunking (10%)
            msg_chunk = "Splitting scene-aware chunks (FFmpeg -c:v copy)..."
            self.db.update_job_status(job_id, "chunking", progress=10.0, status_message=msg_chunk)
            await emit(
                job_id,
                "job_progress",
                {"status": "chunking", "progress": 10.0, "message": msg_chunk},
            )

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
                {
                    "chunk_count": len(chunks),
                    "duration_sec": media.duration_sec,
                    "progress": 15.0,
                    "message": f"Split into {len(chunks)} lossless chunk(s)",
                },
            )

            if len(chunks) == 1:
                if self._stage_lt(chunks[0], "completed"):
                    await self._run_staged_single_chunk_job(
                        job=job,
                        chunk=chunks[0],
                        job_ws=job_ws,
                        compositor=compositor,
                        emit=emit,
                        report_from_thread=report_from_thread,
                    )
                await self._finalize_master_output(job, job_ws, emit)
                return

            # 2. Global Speaker Bank Scan across sampled speech intervals BEFORE Chunk 0 renders (25%)
            msg_spk = "Scanning global speaker bank (speakers.json)..."
            self.db.update_job_status(
                job_id, "scanning_speakers", progress=20.0, status_message=msg_spk
            )
            await emit(
                job_id,
                "job_progress",
                {"status": "scanning_speakers", "progress": 20.0, "message": msg_spk},
            )

            source_16k = job_ws / "source_16k.wav"
            speakers, speakers_json = await asyncio.to_thread(
                self.speaker_bank.scan_sampled_speakers,
                job_id,
                chunks,
                source_16k,
                job_ws,
                self.db,
            )
            eff_casting_mode = self._casting_mode_for_job(job.config)
            speakers = await asyncio.to_thread(
                self.actor_bank.cast_speakers_for_job,
                speakers,
                [],
                job.target_language,
                eff_casting_mode,
            )
            self.db.replace_speakers(job_id, speakers)
            msg_spk_done = f"Global Speaker Bank locked ({len(speakers)} speaker(s))"
            self.db.update_job_status(
                job_id, "scanning_speakers", progress=25.0, status_message=msg_spk_done
            )
            await emit(
                job_id,
                "speaker_bank_ready",
                {
                    "speakers": [s.to_dict() for s in speakers],
                    "speaker_count": len(speakers),
                    "speakers_json": str(speakers_json),
                    "progress": 25.0,
                    "message": msg_spk_done,
                },
            )

            # 3. Rolling Sequential Chunk Pipeline (25% -> 95%)
            total_chunks = max(len(chunks), 1)
            detected_source_lang = job.source_language

            def chunk_pct(chunk_pos: int, local_u: float) -> float:
                # For 1 chunk: maps u in [0, 1] directly across [25%, 95%], hitting
                # 45% (u=0.2857), 52-65% (u=0.3857..0.5714), 68-78% (u=0.6143..0.7571),
                # 80-92% (u=0.7857..0.9571), 95% (u=1.0).
                chunk_span = 70.0 / total_chunks
                return 25.0 + chunk_pos * chunk_span + local_u * chunk_span

            for idx, chunk in enumerate(chunks):
                prefix = f"Chunk {idx + 1}/{total_chunks} · " if total_chunks > 1 else ""

                # 3a. 3-Gate Stem Separation + Singing/SFX Lock -> 45%
                if self._stage_lt(chunk, "separated"):
                    p_sep_start = round(chunk_pct(idx, 0.14), 1)
                    msg_sep_start = f"{prefix}Running 3-Gate Stem Separation..."
                    self.db.update_job_status(
                        job_id,
                        f"separating_chunk_{chunk.chunk_index}",
                        progress=p_sep_start,
                        status_message=msg_sep_start,
                    )
                    await emit(
                        job_id,
                        "job_progress",
                        {
                            "status": f"separating_chunk_{chunk.chunk_index}",
                            "progress": p_sep_start,
                            "message": msg_sep_start,
                        },
                    )
                    sep_res = await asyncio.to_thread(
                        self.separator.process_chunk,
                        job_id,
                        chunk,
                        job_ws,
                        self.db,
                    )
                    p_sep_done = round(chunk_pct(idx, 20.0 / 70.0), 1)  # 45.0% when N=1
                    msg_sep_done = f"{prefix}3-Gate Stem Separation & Singing/SFX lock complete"
                    self.db.update_job_status(
                        job_id,
                        "separated",
                        progress=p_sep_done,
                        status_message=msg_sep_done,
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
                            "progress": p_sep_done,
                            "message": msg_sep_done,
                        },
                    )
                    chunk = self.db.get_chunk(job_id, chunk.chunk_index) or chunk

                chunk_segs = self.db.get_segments(job_id, chunk_index=chunk.chunk_index)

                # 3b. ASR (faster-whisper INT8) -> 52% .. 65%
                if self._stage_lt(chunk, "transcribed"):
                    p_asr_0 = round(chunk_pct(idx, 27.0 / 70.0), 1)  # 52.0% when N=1
                    msg_asr_0 = f"{prefix}Starting faster-whisper INT8 transcription..."
                    self.db.update_job_status(
                        job_id,
                        f"transcribing_chunk_{chunk.chunk_index}",
                        progress=p_asr_0,
                        status_message=msg_asr_0,
                    )
                    await emit(
                        job_id,
                        "job_progress",
                        {
                            "status": f"transcribing_chunk_{chunk.chunk_index}",
                            "progress": p_asr_0,
                            "message": msg_asr_0,
                        },
                    )

                    def on_asr_step(done_i: int, tot_i: int, spk_lbl: str) -> None:
                        frac = done_i / max(tot_i, 1)
                        u = (27.0 + frac * 13.0) / 70.0  # 52% -> 65% when N=1
                        report_from_thread(
                            f"transcribing_chunk_{chunk.chunk_index}",
                            chunk_pct(idx, u),
                            f"{prefix}Transcribing dialogue {done_i}/{tot_i} ({spk_lbl})...",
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
                        on_asr_step,
                        bool(job.config.get("dub_only_source_lang", True)),
                        str(job.config.get("asr_mode") or self.settings.default_asr_mode),
                        job.config.get("remote_worker_url") or self.settings.remote_worker_url,
                    )
                    if detected_source_lang in ("", "auto") and asr_res.detected_language:
                        detected_source_lang = asr_res.detected_language
                    p_asr_end = round(chunk_pct(idx, 40.0 / 70.0), 1)  # 65.0% when N=1
                    await emit(
                        job_id,
                        "chunk_transcribed",
                        {
                            "chunk_index": chunk.chunk_index,
                            "detected_language": asr_res.detected_language,
                            "transcribed_count": asr_res.transcribed_count,
                            "progress": p_asr_end,
                            "message": f"{prefix}Transcribed {asr_res.transcribed_count} line(s) [{asr_res.detected_language}]",
                        },
                    )
                    chunk = self.db.get_chunk(job_id, chunk.chunk_index) or chunk
                    chunk_segs = self.db.get_segments(job_id, chunk_index=chunk.chunk_index)

                    # Always cross-check YAMNet singing windows & merge fragmented <0.35s dialogue turns
                    singing_wins = (chunk.metadata or {}).get("singing_windows", [])
                    chunk_segs = enforce_singing_locks(
                        chunk_segs, singing_windows=singing_wins
                    )
                    chunk_segs = merge_contiguous_dialogue_segments(
                        chunk_segs, target_language=job.target_language, max_gap_sec=0.35
                    )
                    chunk_segs, updated_spks = partition_speakers_by_gender(
                        chunk_segs, self.db.get_speakers(job_id), job_id
                    )
                    self.db.replace_speakers(job_id, updated_spks)
                    self.db.replace_chunk_segments(job_id, chunk.chunk_index, chunk_segs)

                    # Re-lock canonical character gender & studio artist across verified dialogue lines
                    cur_speakers = self.db.get_speakers(job_id)
                    all_job_segs = self.db.get_segments(job_id)
                    eff_casting_mode = self._casting_mode_for_job(job.config)
                    cast_speakers = await asyncio.to_thread(
                        self.actor_bank.cast_speakers_for_job,
                        cur_speakers,
                        all_job_segs,
                        job.target_language,
                        eff_casting_mode,
                    )
                    self.db.replace_speakers(job_id, cast_speakers)
                    speakers = cast_speakers
                    await emit(
                        job_id,
                        "speaker_bank_ready",
                        {
                            "speakers": [s.to_dict() for s in cast_speakers],
                            "speaker_count": len(cast_speakers),
                            "message": f"Character cast locked ({len(cast_speakers)} character(s))",
                        },
                    )

                # 3c. Isochronous Translation (CTranslate2 IndicTrans2 INT8) -> 68% .. 78%
                if self._stage_lt(chunk, "translated"):
                    eff_src = (
                        chunk.metadata.get("detected_language")
                        or (detected_source_lang if detected_source_lang not in ("", "auto") else "en")
                    )
                    p_tr_0 = round(chunk_pct(idx, 43.0 / 70.0), 1)  # 68.0% when N=1
                    msg_tr_0 = f"{prefix}Translating ({eff_src} -> {job.target_language})..."
                    self.db.update_job_status(
                        job_id,
                        f"translating_chunk_{chunk.chunk_index}",
                        progress=p_tr_0,
                        status_message=msg_tr_0,
                    )
                    await emit(
                        job_id,
                        "job_progress",
                        {
                            "status": f"translating_chunk_{chunk.chunk_index}",
                            "progress": p_tr_0,
                            "message": msg_tr_0,
                        },
                    )

                    def on_tr_step(done_i: int, tot_i: int, spk_lbl: str) -> None:
                        frac = done_i / max(tot_i, 1)
                        u = (43.0 + frac * 10.0) / 70.0  # 68% -> 78% when N=1
                        report_from_thread(
                            f"translating_chunk_{chunk.chunk_index}",
                            chunk_pct(idx, u),
                            f"{prefix}Translating line {done_i}/{tot_i} ({eff_src} -> {job.target_language})...",
                        )

                    trans_res = await asyncio.to_thread(
                        self.translator.translate_segments,
                        chunk_segs,
                        eff_src,
                        job.target_language,
                        self.db,
                        job_id,
                        chunk,
                        on_tr_step,
                    )
                    p_tr_end = round(chunk_pct(idx, 53.0 / 70.0), 1)  # 78.0% when N=1
                    await emit(
                        job_id,
                        "chunk_translated",
                        {
                            "chunk_index": chunk.chunk_index,
                            "translated_count": len(trans_res),
                            "progress": p_tr_end,
                            "message": f"{prefix}Translated {len(trans_res)} dialogue line(s)",
                        },
                    )
                    chunk = self.db.get_chunk(job_id, chunk.chunk_index) or chunk
                    chunk_segs = self.db.get_segments(job_id, chunk_index=chunk.chunk_index)

                    # Always cross-check YAMNet singing windows & merge fragmented <0.35s dialogue turns
                    singing_wins = (chunk.metadata or {}).get("singing_windows", [])
                    chunk_segs = enforce_singing_locks(
                        chunk_segs, singing_windows=singing_wins
                    )
                    chunk_segs = merge_contiguous_dialogue_segments(
                        chunk_segs, target_language=job.target_language, max_gap_sec=0.35
                    )
                    chunk_segs, updated_spks = partition_speakers_by_gender(
                        chunk_segs, self.db.get_speakers(job_id), job_id
                    )
                    self.db.replace_speakers(job_id, updated_spks)
                    self.db.replace_chunk_segments(job_id, chunk.chunk_index, chunk_segs)

                    # Re-lock canonical character gender & studio artist across verified dialogue lines
                    cur_speakers = self.db.get_speakers(job_id)
                    all_job_segs = self.db.get_segments(job_id)
                    eff_casting_mode = self._casting_mode_for_job(job.config)
                    cast_speakers = await asyncio.to_thread(
                        self.actor_bank.cast_speakers_for_job,
                        cur_speakers,
                        all_job_segs,
                        job.target_language,
                        eff_casting_mode,
                    )
                    self.db.replace_speakers(job_id, cast_speakers)
                    speakers = cast_speakers
                    await emit(
                        job_id,
                        "speaker_bank_ready",
                        {
                            "speakers": [s.to_dict() for s in cast_speakers],
                            "speaker_count": len(cast_speakers),
                            "message": f"Character cast locked ({len(cast_speakers)} character(s))",
                        },
                    )

                # 3d. Voice Synthesis + Timing Lock + Audio Mastering -> 80% .. 92%
                if self._stage_lt(chunk, "completed"):
                    p_tts_0 = round(chunk_pct(idx, 55.0 / 70.0), 1)  # 80.0% when N=1
                    msg_tts_0 = f"{prefix}Synthesizing & time-aligning dialogue..."
                    self.db.update_job_status(
                        job_id,
                        f"dubbing_chunk_{chunk.chunk_index}",
                        progress=p_tts_0,
                        status_message=msg_tts_0,
                    )
                    await emit(
                        job_id,
                        "job_progress",
                        {
                            "status": f"dubbing_chunk_{chunk.chunk_index}",
                            "progress": p_tts_0,
                            "message": msg_tts_0,
                        },
                    )

                    def on_tts_step(done_i: int, tot_i: int, spk_lbl: str) -> None:
                        frac = done_i / max(tot_i, 1)
                        u = (55.0 + frac * 12.0) / 70.0  # 80% -> 92% when N=1
                        report_from_thread(
                            f"dubbing_chunk_{chunk.chunk_index}",
                            chunk_pct(idx, u),
                            f"{prefix}Synthesizing line {done_i}/{tot_i} ({spk_lbl})...",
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
                        on_tts_step,
                    )
                    chunk = self.db.get_chunk(job_id, chunk.chunk_index) or chunk

                    # 3e. Lip-Sync Compositing + Final Chunk Mastering -> 95%
                    p_master = round(chunk_pct(idx, 1.0), 1)  # 95.0% when N=1
                    if compositor.mode != LipSyncMode.OFF and chunk.dubbed_audio_path:
                        msg_ls = f"{prefix}Lip-sync compositing & sidechain BGM/SFX mastering..."
                        self.db.update_job_status(
                            job_id,
                            f"lipsync_chunk_{chunk.chunk_index}",
                            progress=p_master,
                            status_message=msg_ls,
                        )
                        await emit(
                            job_id,
                            "job_progress",
                            {
                                "status": f"lipsync_chunk_{chunk.chunk_index}",
                                "progress": p_master,
                                "message": msg_ls,
                            },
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

                    msg_ready = (
                        f"{prefix}Lip-sync skipped (GPU model not loaded) — preserving native video"
                        if (chunk.metadata or {}).get("compositor_backend") == "passthrough_copy_no_gpu_model"
                        else f"{prefix}Audio mastered & chunk ready for preview"
                    )
                    self.db.update_job_status(
                        job_id, "dubbing", progress=p_master, status_message=msg_ready
                    )
                    await emit(
                        job_id,
                        "chunk_ready",
                        {
                            "chunk_index": chunk.chunk_index,
                            "rendered_video_path": str(rendered_mp4),
                            "preview_url": f"/jobs/{job_id}/chunks/{chunk.chunk_index}/preview",
                            "pass_through_ratio": chunk.metadata.get("pass_through_ratio", 1.0),
                            "progress": p_master,
                            "message": msg_ready,
                        },
                    )

            await self._finalize_master_output(job, job_ws, emit)
        except asyncio.CancelledError:
            self.db.update_job_status(
                job_id, "paused", status_message="Paused — click Resume Job to continue."
            )
            raise
        except Exception as exc:
            logger.exception("Rolling pipeline failed for job %s", job_id)
            self.db.update_job_status(
                job_id, "failed", error_message=str(exc), status_message=str(exc)
            )
            await emit(job_id, "job_failed", {"error": str(exc)})

    async def _finalize_master_output(
        self,
        job: JobRecord,
        job_ws: Path,
        emit: EmitFn,
    ) -> None:
        """Auto-concatenate all rendered chunks into final_master_dubbed.mp4 (95% -> 100%)."""
        job_id = job.id
        msg_cat = "Concatenating rendered chunks into final_master_dubbed.mp4..."
        self.db.update_job_status(
            job_id, "concatenating", progress=95.0, status_message=msg_cat
        )
        await emit(
            job_id,
            "job_progress",
            {"status": "concatenating", "progress": 95.0, "message": msg_cat},
        )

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

        msg_done = "Completed — final_master_dubbed.mp4 ready"
        self.db.update_job_status(
            job_id,
            "completed",
            progress=100.0,
            output_path=str(final_output),
            status_message=msg_done,
        )
        await emit(
            job_id,
            "job_completed",
            {
                "status": "completed",
                "progress": 100.0,
                "message": msg_done,
                "output_path": str(final_output),
                "download_url": f"/jobs/{job_id}/output",
            },
        )

    async def _run_staged_single_chunk_job(
        self,
        *,
        job: JobRecord,
        chunk: ChunkRecord,
        job_ws: Path,
        compositor: LipSyncCompositor,
        emit: EmitFn,
        report_from_thread: Callable[[str, float, str], None],
    ) -> None:
        """Drive unified Stage 1-7 checkpoint pipeline for single-chunk Studio & benchmark jobs."""
        job_id = job.id
        source_path = Path(job.source_path)
        rt_cfg = load_runtime_settings(self.settings)
        eff_comm_safe = bool(
            job.config["commercial_safe_only"]
            if "commercial_safe_only" in job.config and job.config["commercial_safe_only"] is not None
            else rt_cfg.commercial_safe_only
        )
        eff_polish = bool(rt_cfg.ai_studio_polish and rt_cfg.gemini_api_key)
        eff_worker_url = (
            job.config.get("remote_worker_url")
            or rt_cfg.remote_worker_url
            or self.settings.remote_worker_url
        )
        voice_mode = str(job.config.get("voice_mode") or self.settings.default_voice_mode)
        asr_mode = str(job.config.get("asr_mode") or self.settings.default_asr_mode)
        dub_only = bool(job.config.get("dub_only_source_lang", True))
        eff_casting_mode = self._casting_mode_for_job(job.config)

        mgr = StageCheckpointManager(self.settings)
        vhash = compute_video_hash(source_path)
        cdir = get_checkpoint_dir(self.settings, source_path, vhash)

        # Stage 1: Neural vocal separation -> 25%
        msg_s1 = "Separating vocals & music stems (Stage 1)..."
        self.db.update_job_status(job_id, "separating_chunk_0", progress=25.0, status_message=msg_s1)
        await emit(
            job_id,
            "job_progress",
            {"status": "separating_chunk_0", "progress": 25.0, "message": msg_s1},
        )
        st1 = await asyncio.to_thread(mgr.run_stage1, source_path, ckpt_dir=cdir)

        # Stage 2: Speech/song timeline + singing lock -> 45%
        st2 = await asyncio.to_thread(mgr.run_stage2, source_path, ckpt_dir=cdir)
        stems_dir = job_ws / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        dlg_dst = stems_dir / f"chunk_{chunk.chunk_index:04d}_dialogue.wav"
        mus_dst = stems_dir / f"chunk_{chunk.chunk_index:04d}_music.wav"
        sfx_dst = stems_dir / f"chunk_{chunk.chunk_index:04d}_effects.wav"
        if st1.get("stage1_dialogue_wav") and Path(str(st1["stage1_dialogue_wav"])).exists():
            shutil.copy2(str(st1["stage1_dialogue_wav"]), dlg_dst)
            chunk.dialogue_stem_path = str(dlg_dst)
        if st1.get("stage1_music_wav") and Path(str(st1["stage1_music_wav"])).exists():
            shutil.copy2(str(st1["stage1_music_wav"]), mus_dst)
            chunk.music_stem_path = str(mus_dst)
        sfx_src = st1.get("stage1_effects_wav") or st1.get("stage1_music_wav")
        if sfx_src and Path(str(sfx_src)).exists():
            shutil.copy2(str(sfx_src), sfx_dst)
            chunk.effects_stem_path = str(sfx_dst)

        sing_zones = st2.get("locked_singing_zones") or []
        sing_sec = sum(max(0.0, float(z["end_s"]) - float(z["start_s"])) for z in sing_zones)
        chunk.bypass_stem_sep = bool(st1.get("bypassed_separation", False))
        chunk.singing_locked_sec = round(sing_sec, 3)
        chunk.checkpoint_stage = "separated"
        chunk.status = "separated"
        chunk.metadata = {
            **(chunk.metadata or {}),
            "singing_windows": [
                {
                    "start": float(z["start_s"]),
                    "end": float(z["end_s"]),
                    "reason": str(z.get("reason") or "LOCKED_SONG"),
                }
                for z in sing_zones
            ],
        }
        self.db.upsert_chunk(chunk)

        msg_s2 = f"Stage 2 timeline & singing lock complete ({len(sing_zones)} song zone(s))"
        self.db.update_job_status(job_id, "separated", progress=45.0, status_message=msg_s2)
        await emit(
            job_id,
            "chunk_separated",
            {
                "chunk_index": chunk.chunk_index,
                "bypassed": chunk.bypass_stem_sep,
                "speech_ratio": chunk.speech_ratio,
                "music_ratio": chunk.music_ratio,
                "singing_locked_sec": chunk.singing_locked_sec,
                "segment_count": len(st2.get("speech_segments") or []),
                "progress": 45.0,
                "message": msg_s2,
            },
        )

        # Stage 4: Decoupled verbatim source ASR -> 52% .. 60%
        msg_s4_0 = "Transcribing dialogue verbatim (Stage 4)..."
        self.db.update_job_status(job_id, "transcribing_chunk_0", progress=52.0, status_message=msg_s4_0)
        await emit(
            job_id,
            "job_progress",
            {"status": "transcribing_chunk_0", "progress": 52.0, "message": msg_s4_0},
        )
        st4 = await asyncio.to_thread(
            mgr.run_stage4,
            source_path,
            ckpt_dir=cdir,
            source_language=job.source_language,
            asr_mode=asr_mode,
            use_t4_worker=bool(eff_worker_url),
            dub_only_source_lang=dub_only,
        )
        det_lang = str(st4.get("source_language") or job.source_language or "en")
        if job.source_language in ("", "auto") and det_lang and det_lang != "auto":
            self.db.update_job_source_language(job_id, det_lang)
        chunk.metadata = {
            **(chunk.metadata or {}),
            "detected_language": det_lang,
            "asr_backend": st4.get("asr_backend"),
        }
        chunk.checkpoint_stage = "transcribed"
        chunk.status = "transcribed"
        self.db.upsert_chunk(chunk)
        st4_segs = st4.get("segments") or []
        await emit(
            job_id,
            "chunk_transcribed",
            {
                "chunk_index": chunk.chunk_index,
                "detected_language": det_lang,
                "transcribed_count": len(st4_segs),
                "progress": 60.0,
                "message": f"Transcribed dialogue {len(st4_segs)}/{len(st4_segs)} [{det_lang}]",
            },
        )

        # Stage 3: Neural speaker diarization & audio-visual cast lock -> 65%
        st3_raw = await asyncio.to_thread(
            mgr.run_stage3,
            source_path,
            ckpt_dir=cdir,
            source_language=job.source_language,
            target_language=job.target_language,
            commercial_safe_only=eff_comm_safe,
            asr_mode=asr_mode,
            use_t4_worker=bool(eff_worker_url),
            dub_only_source_lang=dub_only,
        )
        st3 = StageCheckpointManager._retarget_cast_view(
            self.settings, st3_raw, job.target_language, eff_comm_safe
        )
        db_speakers: list[SpeakerRecord] = []
        for idx_c, ch in enumerate(st3.get("characters") or []):
            if eff_casting_mode == "dubbing_artist_bank" and ch.get("locked_artist_id"):
                c_mode = "dubbing_artist_bank"
                c_aid = str(ch["locked_artist_id"])
                c_aname = str(ch.get("locked_artist_name") or c_aid)
                c_safe = bool(ch.get("locked_artist_commercial_safe", True))
            else:
                c_mode = "actor_clone"
                c_aid = "actor_clone"
                c_aname = "On-Screen Actor Clone"
                c_safe = True
            ref_wav = str(ch.get("ref_wav_path") or "")
            db_speakers.append(
                SpeakerRecord(
                    job_id=job_id,
                    speaker_label=str(ch.get("speaker_id") or f"SPEAKER_{idx_c:02d}"),
                    display_name=str(ch.get("speaker_id") or f"SPEAKER_{idx_c:02d}"),
                    ref_wav_path=ref_wav if ref_wav and Path(ref_wav).exists() else "",
                    ref_start_sec=0.0,
                    ref_end_sec=float(ch.get("ref_duration_s") or ch.get("total_speech_s") or 4.0),
                    snr_db=float(ch.get("ref_snr_db") or 20.0),
                    total_speaking_sec=float(ch.get("total_speech_s") or 0.0),
                    pitch_median_hz=float(ch.get("median_f0_hz") or 140.0),
                    gender=str(ch.get("gender") or "male"),
                    timbre_profile=str(ch.get("timbre_profile") or "young_lead"),
                    age_band=str(ch.get("age_band") or "young_adult"),
                    casting_mode=c_mode,
                    casting_artist_id=c_aid,
                    casting_artist_name=c_aname,
                    commercial_safe=c_safe,
                )
            )
        self.db.replace_speakers(job_id, db_speakers)
        msg_s3 = f"Character cast locked ({len(db_speakers)} character(s))"
        self.db.update_job_status(job_id, "scanning_speakers", progress=65.0, status_message=msg_s3)
        await emit(
            job_id,
            "speaker_bank_ready",
            {
                "speakers": [s.to_dict() for s in db_speakers],
                "speaker_count": len(db_speakers),
                "progress": 65.0,
                "message": msg_s3,
            },
        )

        # Stage 5: Direct cinema script translation & colloquial adaptation -> 68% .. 78%
        msg_s5_0 = f"Translating cinema script ({det_lang} -> {job.target_language})..."
        self.db.update_job_status(job_id, "translating_chunk_0", progress=68.0, status_message=msg_s5_0)
        await emit(
            job_id,
            "job_progress",
            {"status": "translating_chunk_0", "progress": 68.0, "message": msg_s5_0},
        )
        st5 = await asyncio.to_thread(
            mgr.run_stage5,
            source_path,
            source_lang=job.source_language,
            target_lang=job.target_language,
            polish=eff_polish,
            commercial_safe_only=eff_comm_safe,
            ckpt_dir=cdir,
            asr_mode=asr_mode,
            use_t4_worker=bool(eff_worker_url),
            dub_only_source_lang=dub_only,
            gemini_api_key=rt_cfg.gemini_api_key,
            gemini_model=rt_cfg.gemini_model,
        )
        chunk.checkpoint_stage = "translated"
        chunk.status = "translated"
        self.db.upsert_chunk(chunk)
        st5_turns = st5.get("turns") or []
        await emit(
            job_id,
            "chunk_translated",
            {
                "chunk_index": chunk.chunk_index,
                "translated_count": len(st5_turns),
                "progress": 78.0,
                "message": f"Translated {len(st5_turns)} dialogue turn(s)",
            },
        )

        # Stage 6: Smart emotional TTS synthesis & zero-lag trim -> 80% .. 92%
        msg_s6_0 = f"Synthesizing voices (mode={voice_mode})..."
        self.db.update_job_status(job_id, "dubbing_chunk_0", progress=80.0, status_message=msg_s6_0)
        await emit(
            job_id,
            "job_progress",
            {"status": "dubbing_chunk_0", "progress": 80.0, "message": msg_s6_0},
        )

        def on_tts_step(done_i: int, tot_i: int, spk_lbl: str) -> None:
            frac = done_i / max(tot_i, 1)
            report_from_thread(
                "dubbing_chunk_0",
                80.0 + frac * 12.0,
                f"Synthesizing line {done_i}/{tot_i} ({spk_lbl})...",
            )

        st6 = await asyncio.to_thread(
            mgr.run_stage6,
            source_path,
            target_lang=job.target_language,
            source_lang=job.source_language,
            voice_engine=voice_mode,
            polish=eff_polish,
            commercial_safe_only=eff_comm_safe,
            use_t4_worker=bool(eff_worker_url),
            dub_only_source_lang=dub_only,
            remote_worker_url=eff_worker_url,
            progress_callback=on_tts_step,
            ckpt_dir=cdir,
            asr_mode=asr_mode,
        )

        # Stage 7: Broadcast EBU R128 mastering & clean subtitle mux -> 93% .. 95%
        st7 = await asyncio.to_thread(
            mgr.run_stage7,
            source_path,
            target_lang=job.target_language,
            source_lang=job.source_language,
            voice_engine=voice_mode,
            polish=eff_polish,
            commercial_safe_only=eff_comm_safe,
            use_t4_worker=bool(eff_worker_url),
            dub_only_source_lang=dub_only,
            remote_worker_url=eff_worker_url,
            ckpt_dir=cdir,
            asr_mode=asr_mode,
        )

        mix_dir = job_ws / "mix"
        mix_dir.mkdir(parents=True, exist_ok=True)
        dub_dlg_dst = mix_dir / f"chunk_{chunk.chunk_index:04d}_dubbed_dialogue.wav"
        if st7.get("dubbed_dialogue_wav_path") and Path(str(st7["dubbed_dialogue_wav_path"])).exists():
            shutil.copy2(str(st7["dubbed_dialogue_wav_path"]), dub_dlg_dst)
            chunk.dubbed_audio_path = str(dub_dlg_dst)

        ext = source_path.suffix.lower() if source_path.suffix.lower() in {".mp4", ".mkv"} else ".mp4"
        rendered_dir = job_ws / "rendered"
        rendered_dir.mkdir(parents=True, exist_ok=True)
        rendered_mp4 = rendered_dir / f"chunk_{chunk.chunk_index:04d}_dubbed{ext}"
        if st7.get("master_mp4_path") and Path(str(st7["master_mp4_path"])).exists():
            shutil.copy2(str(st7["master_mp4_path"]), rendered_mp4)
        chunk.rendered_video_path = str(rendered_mp4)

        clip_by_tid = {str(c.get("turn_id") or ""): c for c in (st6.get("clips") or [])}
        seg_records: list[SegmentRecord] = []
        for idx_t, t in enumerate(st5_turns):
            tid = str(t.get("turn_id") or f"turn_{idx_t + 1:03d}")
            db_seg_id = tid if tid.startswith(job_id) else f"{job_id}_c{chunk.chunk_index:04d}_{tid}"
            cinfo = clip_by_tid.get(tid) or {}
            ts = float(t.get("start_s", 0.0))
            te = float(t.get("end_s", ts + 0.5))
            seg_records.append(
                SegmentRecord(
                    id=db_seg_id,
                    job_id=job_id,
                    chunk_index=chunk.chunk_index,
                    segment_index=idx_t,
                    speaker_label=str(t.get("speaker_id") or "SPEAKER_00"),
                    start_sec=ts,
                    end_sec=te,
                    chunk_start_sec=ts,
                    chunk_end_sec=te,
                    segment_type="dialogue",
                    skip_dub=False,
                    confidence=0.95,
                    detected_lang=str(det_lang if det_lang not in ("", "auto") else ""),
                    source_text=str(t.get("source_text") or ""),
                    translated_text=str(t.get("target_text") or ""),
                    tts_audio_path=str(cinfo.get("wav_path") or "") or None,
                    atempo_factor=float(cinfo.get("atempo_factor") or 1.0),
                    emotion=str(t.get("emotion") or "neutral"),
                    intensity=float(t.get("intensity") or 0.5),
                    source_rms_db=float(t.get("rms_db") or -18.0),
                    speaking_rate=float(t.get("words_per_sec") or 0.0),
                    gender=str(t.get("gender") or "male"),
                    delivery_style=str(t.get("register") or "cinema_colloquial"),
                    status="synthesized",
                )
            )
        for z_idx, z in enumerate(sing_zones):
            zs, ze = float(z["start_s"]), float(z["end_s"])
            seg_records.append(
                SegmentRecord(
                    id=f"{job_id}_c{chunk.chunk_index:04d}_song_{z_idx:03d}",
                    job_id=job_id,
                    chunk_index=chunk.chunk_index,
                    segment_index=1000 + z_idx,
                    speaker_label="LOCKED",
                    start_sec=zs,
                    end_sec=ze,
                    chunk_start_sec=zs,
                    chunk_end_sec=ze,
                    segment_type="singing",
                    skip_dub=True,
                    lock_reason="singing_detected",
                    confidence=float(z.get("max_singing_prob") or 0.8),
                    status="locked",
                )
            )
        for sec_idx, sec_seg in enumerate(st4.get("locked_secondary_segments") or []):
            ss = float(sec_seg.get("start_sec", 0.0))
            se = float(sec_seg.get("end_sec", ss + 0.5))
            seg_records.append(
                SegmentRecord(
                    id=f"{job_id}_c{chunk.chunk_index:04d}_seclang_{sec_idx:03d}",
                    job_id=job_id,
                    chunk_index=chunk.chunk_index,
                    segment_index=2000 + sec_idx,
                    speaker_label=str(sec_seg.get("speaker_label") or "LOCKED"),
                    start_sec=ss,
                    end_sec=se,
                    chunk_start_sec=ss,
                    chunk_end_sec=se,
                    segment_type=str(sec_seg.get("segment_type") or "dialogue"),
                    skip_dub=True,
                    lock_reason=str(sec_seg.get("lock_reason") or "secondary_language_locked"),
                    detected_lang=str(sec_seg.get("detected_lang") or ""),
                    source_text=str(sec_seg.get("source_text") or ""),
                    status="locked",
                )
            )
        seg_records.sort(key=lambda s: (s.start_sec, s.end_sec))
        for new_i, seg_r in enumerate(seg_records):
            seg_r.segment_index = new_i
        self.db.replace_chunk_segments(job_id, chunk.chunk_index, seg_records)

        if compositor.mode != LipSyncMode.OFF and chunk.dubbed_audio_path:
            msg_ls = "Stage 8 selective MuseTalk 1.5 lip-sync compositing..."
            self.db.update_job_status(
                job_id, f"lipsync_chunk_{chunk.chunk_index}", progress=95.0, status_message=msg_ls
            )
            await emit(
                job_id,
                "job_progress",
                {"status": f"lipsync_chunk_{chunk.chunk_index}", "progress": 95.0, "message": msg_ls},
            )
            st8 = await asyncio.to_thread(
                mgr.run_stage8,
                source_path,
                target_lang=job.target_language,
                source_lang=job.source_language,
                voice_engine=voice_mode,
                polish=eff_polish,
                commercial_safe_only=eff_comm_safe,
                use_t4_worker=bool(eff_worker_url),
                dub_only_source_lang=dub_only,
                enable_lipsync=True,
                remote_worker_url=eff_worker_url,
                ckpt_dir=cdir,
                asr_mode=asr_mode,
            )
            st8_master = Path(str(st8.get("master_mp4_path") or ""))
            if st8.get("status") == "completed" and st8_master.exists():
                shutil.copy2(str(st8_master), rendered_mp4)
                chunk.rendered_video_path = str(rendered_mp4)
            st8_by_tid = {str(t.get("turn_id") or ""): t for t in (st8.get("turns") or [])}
            for seg_r in seg_records:
                if seg_r.skip_dub:
                    continue
                t_key = seg_r.id.split(f"_c{chunk.chunk_index:04d}_")[-1]
                st8_t = st8_by_tid.get(t_key)
                if st8_t:
                    seg_r.has_visible_face = bool(st8_t.get("eligible") or st8_t.get("face_coverage", 0.0) >= 0.4)
                    seg_r.lipsync_applied = bool(st8.get("status") == "completed" and st8_t.get("eligible"))
            self.db.replace_chunk_segments(job_id, chunk.chunk_index, seg_records)
            tot_t = max(1, int(st8.get("eligible_turns", 0)) + int(st8.get("skipped_turns", 0)))
            pt_ratio = round(float(st8.get("skipped_turns", 0)) / float(tot_t), 3) if st8.get("status") == "completed" else 1.0
            chunk.metadata = {
                **(chunk.metadata or {}),
                "lipsync_mode": compositor.mode.value,
                "pass_through_ratio": pt_ratio,
                "compositor_backend": str(st8.get("backend") or "passthrough_copy"),
                "stage8": {
                    "status": st8.get("status"),
                    "skip_reason": st8.get("skip_reason"),
                    "eligible_turns": st8.get("eligible_turns"),
                    "skipped_turns": st8.get("skipped_turns"),
                    "frames_in": st8.get("frames_in"),
                    "frames_out": st8.get("frames_out"),
                    "device": st8.get("device"),
                },
            }
        else:
            chunk.metadata = {
                **(chunk.metadata or {}),
                "lipsync_mode": "off",
                "pass_through_ratio": 1.0,
            }

        chunk.metadata = {
            **(chunk.metadata or {}),
            "resolved_tts_route": st6.get("resolved_route"),
            "draft_cpu_fallback_warning": st6.get("draft_cpu_fallback_warning"),
            "stage7": {
                "lufs_delta": st7.get("lufs_delta"),
                "lra_delta": st7.get("lra_delta"),
                "song_lock_preserved": st7.get("song_lock_preserved"),
                "subtitle_tag_leaks": st7.get("subtitle_tag_leaks"),
            },
        }
        chunk.checkpoint_stage = "completed"
        chunk.status = "completed"
        self.db.upsert_chunk(chunk)

        warn_txt = str(st6.get("draft_cpu_fallback_warning") or "").strip()
        msg_ready = (
            f"Audio mastered ({warn_txt})"
            if warn_txt
            else "Audio mastered & chunk ready for preview"
        )
        self.db.update_job_status(job_id, "dubbing", progress=95.0, status_message=msg_ready)
        await emit(
            job_id,
            "chunk_ready",
            {
                "chunk_index": chunk.chunk_index,
                "rendered_video_path": str(rendered_mp4),
                "preview_url": f"/jobs/{job_id}/chunks/{chunk.chunk_index}/preview",
                "pass_through_ratio": chunk.metadata.get("pass_through_ratio", 1.0),
                "progress": 95.0,
                "message": msg_ready,
            },
        )

    async def regenerate_segment(
        self,
        segment_id: str,
        translated_text: str | None = None,
        speaker_label: str | None = None,
        atempo_factor: float | None = None,
        emotion: str | None = None,
        intensity: float | None = None,
        gender: str | None = None,
        delivery_style: str | None = None,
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
            emotion=emotion,
            intensity=intensity,
            gender=gender,
            delivery_style=delivery_style,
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

    async def recast_speaker(
        self,
        job_id: str,
        speaker_label: str,
    ) -> int:
        """Re-synthesize every unlocked dialogue line of `speaker_label` and remux affected chunks."""
        job = self.db.get_job(job_id)
        if not job:
            return 0
        speakers = self.db.get_speakers(job_id)
        spk = next((s for s in speakers if s.speaker_label == speaker_label), None)
        all_segs = self.db.get_segments(job_id)
        by_chunk: dict[int, list[Any]] = {}
        for seg in all_segs:
            by_chunk.setdefault(seg.chunk_index, []).append(seg)

        cloner = self._cloner_for_job(job.config)
        job_ws = Path(job.workspace_dir)
        re_rendered = 0

        for chunk in self.db.get_chunks(job_id):
            c_segs = by_chunk.get(chunk.chunk_index, [])
            targets = [
                s for s in c_segs
                if s.speaker_label == speaker_label and not s.skip_dub and s.segment_type == "dialogue"
            ]
            if not targets or not chunk.audio_path:
                continue

            tts_dir = job_ws / "tts" / f"chunk_{chunk.chunk_index:04d}"
            dlg_path = Path(chunk.dialogue_stem_path) if chunk.dialogue_stem_path else None
            for seg in targets:
                res = await asyncio.to_thread(
                    cloner.synthesize_segment,
                    seg,
                    spk,
                    job.target_language,
                    tts_dir,
                    dlg_path,
                    not chunk.bypass_stem_sep,
                )
                seg.tts_audio_path = str(res.tts_wav_path)
                seg.atempo_factor = res.atempo_factor
                seg.status = "regenerated"
                re_rendered += 1

            self.db.replace_chunk_segments(job_id, chunk.chunk_index, c_segs)
            rendered_mp4 = await asyncio.to_thread(
                cloner.compose_and_mux_chunk,
                chunk,
                c_segs,
                job_ws,
            )
            chunk.rendered_video_path = str(rendered_mp4)
            self.db.upsert_chunk(chunk)

        if re_rendered > 0 and job.status == "completed" and job.output_path:
            rendered_paths = [
                Path(c.rendered_video_path)
                for c in self.db.get_chunks(job_id)
                if c.rendered_video_path and Path(c.rendered_video_path).exists()
            ]
            if rendered_paths:
                await asyncio.to_thread(
                    self.chunker.concatenate_chunks,
                    rendered_paths,
                    Path(job.output_path),
                    True,
                )

        return re_rendered
