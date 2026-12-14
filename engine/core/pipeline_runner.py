"""Rolling progressive chunk pipeline worker (Chunker -> SpeakerScan -> Chunk0..N Render -> Final Concat)."""

from __future__ import annotations

import asyncio
import logging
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
from engine.core.stem_separator import ThreeGateStemSeparator
from engine.core.translator import IsochronousTranslator
from engine.core.voice_casting import ActorVoiceBank
from engine.core.voice_cloner import VoiceCloner
from engine.db.database import CHUNK_STAGE_ORDER, ChunkRecord, DatabaseManager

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

    def _casting_mode_for_job(self, job_config: dict[str, Any]) -> str:
        mode = str(job_config.get("voice_mode") or self.settings.default_voice_mode)
        return str(
            job_config.get("casting_mode")
            or ("dubbing_artist_bank" if mode == "dubbing_artist_bank" else "actor_clone")
        )

    def _cloner_for_job(self, job_config: dict[str, Any]) -> VoiceCloner:
        mode = str(job_config.get("voice_mode") or self.settings.default_voice_mode)
        worker_url = job_config.get("remote_worker_url") or self.settings.remote_worker_url
        return VoiceCloner(
            self.settings,
            mode=mode,
            remote_worker_url=worker_url,
            casting_mode=self._casting_mode_for_job(job_config),
        )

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

            # 4. Auto-concatenate all rendered chunks into final_master_dubbed.mp4 (95% -> 100%)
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
