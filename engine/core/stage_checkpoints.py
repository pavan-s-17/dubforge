"""Resumable stage-by-stage checkpoint manager for Stage 1 (stems), Stage 2 (VAD/song lock),
and Stage 4 (grounded verbatim source ASR).

Persists human-readable artifacts under `workspace/checkpoints/<video_hash>/`:
  - stage1_stems.json (+ orig_48k.wav, stage1_dialogue.wav, stage1_music.wav, stage1_effects.wav)
  - stage2_timeline.json
  - stage4_source_asr.json
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from engine.config import DubForgeSettings
from engine.core.asr_engine import ASREngine, ASRChunkResult, normalize_whisper_language
from engine.core.media_utils import (
    extract_wav,
    probe_media,
    read_wav_float32,
    resample_mono,
    slice_audio,
    to_mono,
)
from engine.core.remote_worker import RemoteWorkerClient
from engine.core.stage3_diarizer import Stage3NeuralDiarizer
from engine.core.stem_separator import ThreeGateStemSeparator
from engine.db.database import ChunkRecord, DatabaseManager, JobRecord, SegmentRecord
from engine.settings_store import load_runtime_settings

logger = logging.getLogger(__name__)


def compute_video_hash(video_path: Path | str) -> str:
    """Compute a fast, deterministic 16-char hash from file size + head/tail 64 KB."""
    p = Path(video_path).resolve()
    h = hashlib.sha256()
    if p.exists() and p.is_file():
        size = p.stat().st_size
        h.update(f"{p.name}:{size}:".encode("utf-8"))
        with open(p, "rb") as fp:
            head = fp.read(65536)
            h.update(head)
            if size > 65536:
                fp.seek(max(0, size - 65536))
                h.update(fp.read(65536))
    else:
        h.update(str(p).encode("utf-8"))
    return h.hexdigest()[:16]


def get_checkpoint_dir(
    settings: DubForgeSettings,
    video_path: Path | str,
    video_hash: str | None = None,
) -> Path:
    """Return `workspace/checkpoints/<video_hash>/`."""
    vh = video_hash or compute_video_hash(video_path)
    ckpt_dir = settings.workspace_dir / "checkpoints" / vh
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir


def _wav_rms_db(wav_path: Path | None) -> float:
    if wav_path is None or not wav_path.exists():
        return -96.0
    try:
        pcm, _ = read_wav_float32(wav_path)
        mono = to_mono(pcm)
        if mono.size == 0:
            return -96.0
        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        return round(20.0 * math.log10(max(rms, 1e-5)), 2)
    except Exception:
        return -96.0


def _read_json_if_valid(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)
    return path


def find_uncovered_speech_gaps(
    dialogue_wav_path: Path,
    speech_segments: list[dict[str, Any]],
    locked_singing_zones: list[dict[str, Any]],
    min_gap_sec: float = 1.0,
    min_rms_db: float = -32.0,
) -> list[dict[str, Any]]:
    """
    Scan `stage1_dialogue.wav` outside all Stage 2 speech segments and locked singing zones
    and return intervals >= `min_gap_sec` whose active vocal energy exceeds `min_rms_db` dBFS.
    """
    if not dialogue_wav_path.exists():
        return []
    pcm, sr = read_wav_float32(dialogue_wav_path)
    mono = resample_mono(to_mono(pcm), sr, 16000) if sr != 16000 else to_mono(pcm)
    if mono.size < 1600:
        return []

    total_dur = len(mono) / 16000.0
    covered: list[tuple[float, float]] = []
    for seg in speech_segments:
        s_t = float(seg.get("start_s", 0.0))
        e_t = float(seg.get("end_s", 0.0))
        if e_t > s_t:
            covered.append((s_t, e_t))
    for zone in locked_singing_zones:
        s_t = float(zone.get("start_s", 0.0))
        e_t = float(zone.get("end_s", 0.0))
        if e_t > s_t:
            covered.append((s_t, e_t))
    covered.sort(key=lambda x: x[0])

    # Merge covered spans
    merged_cov: list[tuple[float, float]] = []
    for s_t, e_t in covered:
        if merged_cov and s_t <= merged_cov[-1][1] + 0.05:
            merged_cov[-1] = (merged_cov[-1][0], max(merged_cov[-1][1], e_t))
        else:
            merged_cov.append((s_t, e_t))

    uncovered_raw: list[tuple[float, float]] = []
    cursor = 0.0
    for s_t, e_t in merged_cov:
        if s_t - cursor >= min_gap_sec:
            uncovered_raw.append((cursor, s_t))
        cursor = max(cursor, e_t)
    if total_dur - cursor >= min_gap_sec:
        uncovered_raw.append((cursor, total_dur))

    # Measure sliding 0.25s frames inside each uncovered gap to find contiguous speech pockets > min_rms_db
    hop = int(0.10 * 16000)
    win = int(0.25 * 16000)
    gaps_out: list[dict[str, Any]] = []
    for g_s, g_e in uncovered_raw:
        sl = slice_audio(mono, 16000, g_s, g_e)
        if sl.size < win:
            continue
        active_wins: list[tuple[float, float, float]] = []
        cur_start: float | None = None
        cur_end = 0.0
        cur_dbs: list[float] = []
        for off in range(0, len(sl) - win + 1, hop):
            frm = sl[off : off + win]
            frm_rms = float(np.sqrt(np.mean(frm * frm) + 1e-12))
            frm_db = 20.0 * math.log10(max(frm_rms, 1e-5))
            t0 = g_s + off / 16000.0
            t1 = min(g_e, t0 + 0.25)
            if frm_db > min_rms_db:
                if cur_start is None:
                    cur_start = t0
                cur_end = t1
                cur_dbs.append(frm_db)
            else:
                if cur_start is not None and (cur_end - cur_start) >= min_gap_sec:
                    active_wins.append((cur_start, cur_end, float(np.max(cur_dbs))))
                cur_start = None
                cur_dbs = []
        if cur_start is not None and (cur_end - cur_start) >= min_gap_sec:
            active_wins.append((cur_start, cur_end, float(np.max(cur_dbs))))

        for ws, we, pk_db in active_wins:
            gaps_out.append(
                {
                    "start_s": round(ws, 3),
                    "end_s": round(we, 3),
                    "duration_s": round(we - ws, 3),
                    "peak_rms_db": round(pk_db, 2),
                }
            )
    return gaps_out


class StageCheckpointManager:
    """Orchestrates resumable Stage 1, Stage 2, and Stage 4 execution & JSON artifacts."""

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings
        self.separator = ThreeGateStemSeparator(settings)
        self.asr = ASREngine(settings)
        self.stage3 = Stage3NeuralDiarizer(settings)

    def load_stage1_stems(self, ckpt_dir: Path) -> dict[str, Any] | None:
        data = _read_json_if_valid(ckpt_dir / "stage1_stems.json")
        if data is None:
            return None
        required = ("stage1_dialogue_wav", "stage1_music_wav", "orig_48k_wav")
        for key in required:
            p_str = data.get(key)
            if not p_str:
                return None
            p = Path(str(p_str))
            if not p.exists() or p.stat().st_size <= 44:
                return None
        return data

    def load_stage2_timeline(self, ckpt_dir: Path) -> dict[str, Any] | None:
        return _read_json_if_valid(ckpt_dir / "stage2_timeline.json")

    def load_stage4_source_asr(self, ckpt_dir: Path) -> dict[str, Any] | None:
        return _read_json_if_valid(ckpt_dir / "stage4_source_asr.json")

    def load_stage3_cast(self, ckpt_dir: Path) -> dict[str, Any] | None:
        return _read_json_if_valid(ckpt_dir / "stage3_cast.json")

    def save_stage1_stems(self, ckpt_dir: Path, payload: dict[str, Any]) -> Path:
        return _write_json_atomic(ckpt_dir / "stage1_stems.json", payload)

    def save_stage2_timeline(self, ckpt_dir: Path, payload: dict[str, Any]) -> Path:
        return _write_json_atomic(ckpt_dir / "stage2_timeline.json", payload)

    def save_stage4_source_asr(self, ckpt_dir: Path, payload: dict[str, Any]) -> Path:
        return _write_json_atomic(ckpt_dir / "stage4_source_asr.json", payload)

    def save_stage3_cast(self, ckpt_dir: Path, payload: dict[str, Any]) -> Path:
        return _write_json_atomic(ckpt_dir / "stage3_cast.json", payload)

    def run_stage1(
        self,
        video_path: Path | str,
        ckpt_dir: Path | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Run or resume Stage 1 (48 kHz extraction + Frozen Gate 2 MDX-Net stem separation)."""
        src = Path(video_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Source video/audio file not found: {src}")
        vhash = compute_video_hash(src)
        cdir = ckpt_dir or get_checkpoint_dir(self.settings, src, vhash)

        if not force:
            cached = self.load_stage1_stems(cdir)
            if cached is not None:
                return {**cached, "cache_hit": True}

        orig_48k = cdir / "orig_48k.wav"
        extract_wav(
            ffmpeg_bin=self.settings.ffmpeg_bin,
            input_path=src,
            output_wav=orig_48k,
            sample_rate=48000,
            channels=2,
        )
        media = probe_media(src, self.settings.ffprobe_bin)
        audio, sr = read_wav_float32(orig_48k)
        duration_sec = round(float(media.duration_sec or (len(audio) / max(1, sr))), 3)

        gate1 = self.separator.detect_clean_speech(audio, sr)
        raw_stems_dir = cdir / "stems_raw"
        dlg_raw, mus_raw, sfx_raw, sep_backend = self.separator.separate_stems(
            audio=audio,
            sample_rate=sr,
            output_dir=raw_stems_dir,
            chunk_index=0,
            bypass=gate1.is_clean_speech,
        )

        st1_dlg = cdir / "stage1_dialogue.wav"
        st1_mus = cdir / "stage1_music.wav"
        st1_sfx = cdir / "stage1_effects.wav"
        shutil.copy2(dlg_raw, st1_dlg)
        shutil.copy2(mus_raw, st1_mus)
        shutil.copy2(sfx_raw, st1_sfx)

        payload = {
            "video_path": str(src),
            "video_hash": vhash,
            "duration_sec": duration_sec,
            "sample_rate": int(self.settings.stem_sample_rate if not gate1.is_clean_speech else sr),
            "orig_48k_wav": str(orig_48k),
            "stage1_dialogue_wav": str(st1_dlg),
            "stage1_music_wav": str(st1_mus),
            "stage1_effects_wav": str(st1_sfx),
            "separation_backend": sep_backend,
            "bypassed_separation": bool(gate1.is_clean_speech),
            "gate1_reason": gate1.reason,
            "telemetry": {
                "orig_rms_db": _wav_rms_db(orig_48k),
                "dialogue_rms_db": _wav_rms_db(st1_dlg),
                "music_rms_db": _wav_rms_db(st1_mus),
                "effects_rms_db": _wav_rms_db(st1_sfx),
            },
            "cache_hit": False,
        }
        self.save_stage1_stems(cdir, payload)
        return payload

    def run_stage2(
        self,
        video_path: Path | str,
        ckpt_dir: Path | None = None,
        force: bool = False,
        force_stage1: bool = False,
    ) -> dict[str, Any]:
        """Run or resume Stage 2 (VAD + impenetrable song lock + zero-lag vocal onset snapping)."""
        src = Path(video_path).resolve()
        vhash = compute_video_hash(src)
        cdir = ckpt_dir or get_checkpoint_dir(self.settings, src, vhash)

        st1 = self.run_stage1(src, ckpt_dir=cdir, force=force_stage1)
        if not force and not force_stage1:
            cached = self.load_stage2_timeline(cdir)
            if cached is not None:
                return {**cached, "cache_hit": True, "stage1": st1}

        st1_dlg = Path(st1["stage1_dialogue_wav"])
        st1_mus = Path(st1["stage1_music_wav"])
        st1_sfx = Path(st1.get("stage1_effects_wav") or st1["stage1_music_wav"])
        st1_orig = Path(st1["orig_48k_wav"]) if st1.get("orig_48k_wav") else None

        job_id = f"ckpt_{vhash}"
        segments, cls_backend = self.separator.classify_and_lock_segments(
            job_id=job_id,
            chunk_index=0,
            chunk_start_sec=0.0,
            dialogue_wav=st1_dlg,
            music_wav=st1_mus,
            effects_wav=st1_sfx,
            orig_audio_wav=st1_orig,
            video_path=src if src.exists() else None,
        )
        speech_meta, singing_meta, bgm_meta = self.separator.build_stage2_timeline_payload(
            segments=segments,
            dialogue_wav=st1_dlg,
            vad_source=getattr(self.separator, "_last_vad_backend", "silero_vad"),
        )
        uncovered = find_uncovered_speech_gaps(
            st1_dlg, speech_meta, singing_meta, min_gap_sec=1.0, min_rms_db=-32.0
        )

        payload = {
            "video_hash": vhash,
            "duration_sec": float(st1["duration_sec"]),
            "classifier_backend": cls_backend,
            "speech_segments": speech_meta,
            "locked_singing_zones": singing_meta,
            "locked_bgm_gaps": bgm_meta,
            "uncovered_speech_gaps": uncovered,
            "segments": [s.to_dict() for s in segments],
            "cache_hit": False,
        }
        self.save_stage2_timeline(cdir, payload)
        return {**payload, "stage1": st1}

    def run_stage4(
        self,
        video_path: Path | str,
        ckpt_dir: Path | None = None,
        source_language: str = "auto",
        asr_mode: str = "whisper_large_v3",
        use_t4_worker: bool = False,
        verify_with_gemini: bool = False,
        force: bool = False,
        force_stage2: bool = False,
        force_stage1: bool = False,
    ) -> dict[str, Any]:
        """Run or resume Stage 4 (decoupled zero-hallucination verbatim source ASR)."""
        src = Path(video_path).resolve()
        vhash = compute_video_hash(src)
        cdir = ckpt_dir or get_checkpoint_dir(self.settings, src, vhash)

        st2 = self.run_stage2(src, ckpt_dir=cdir, force=force_stage2, force_stage1=force_stage1)
        st1 = st2["stage1"]

        eff_asr_mode = "gemini_cinema" if verify_with_gemini else asr_mode
        if not force and not force_stage2 and not force_stage1:
            cached = self.load_stage4_source_asr(cdir)
            if cached is not None and cached.get("source_language_requested", source_language) == source_language:
                return {**cached, "cache_hit": True, "stage1": st1, "stage2": st2}

        audit_db_path = cdir / "stage4_audit.db"
        for stale_suffix in ("", "-wal", "-shm"):
            stale_p = Path(f"{audit_db_path}{stale_suffix}")
            if stale_p.exists():
                try:
                    stale_p.unlink()
                except OSError:
                    pass
        db = DatabaseManager(audit_db_path)
        job_id = f"audit_{vhash}_{uuid.uuid4().hex[:8]}"
        if db.get_job(job_id) is not None:
            db.delete_job(job_id)
        dur = float(st1["duration_sec"])
        db.create_job(
            JobRecord(
                id=job_id,
                source_path=str(src),
                source_language=source_language,
                target_language="en" if normalize_whisper_language(source_language) != "en" else "hi",
                status="running",
                progress=0.0,
                duration_sec=dur,
                width=1280,
                height=720,
                fps=24.0,
                audio_sample_rate=int(st1.get("sample_rate", 44100)),
                has_video=True,
                output_path=str(cdir / "audit_out.mp4"),
                workspace_dir=str(cdir),
            )
        )
        sing_windows = [
            [float(z["start_s"]), float(z["end_s"])]
            for z in st2.get("locked_singing_zones") or []
        ]
        chunk = ChunkRecord(
            job_id=job_id,
            chunk_index=0,
            start_sec=0.0,
            end_sec=dur,
            duration_sec=dur,
            video_path=str(src),
            audio_path=st1["orig_48k_wav"],
            dialogue_stem_path=st1["stage1_dialogue_wav"],
            music_stem_path=st1["stage1_music_wav"],
            effects_stem_path=st1.get("stage1_effects_wav") or "",
            metadata={"singing_windows": sing_windows},
        )
        db.upsert_chunk(chunk)

        segs: list[SegmentRecord] = []
        raw_segs = st2.get("segments") or []
        if raw_segs:
            for idx, item in enumerate(raw_segs):
                valid_fields = {f: item[f] for f in SegmentRecord.__dataclass_fields__ if f in item}
                valid_fields["job_id"] = job_id
                if not valid_fields.get("id"):
                    valid_fields["id"] = f"{job_id}_c0000_s{idx:04d}"
                elif db.get_segment(str(valid_fields["id"])) is not None:
                    valid_fields["id"] = f"{job_id}_c0000_s{idx:04d}"
                segs.append(SegmentRecord(**valid_fields))
        else:
            for idx, sp in enumerate(st2.get("speech_segments") or []):
                s_t = float(sp["start_s"])
                e_t = float(sp["end_s"])
                segs.append(
                    SegmentRecord(
                        id=str(sp.get("id") or f"{job_id}_c0000_s{idx:04d}"),
                        job_id=job_id,
                        chunk_index=0,
                        segment_index=idx,
                        speaker_label="SPEAKER_00",
                        start_sec=s_t,
                        end_sec=e_t,
                        chunk_start_sec=s_t,
                        chunk_end_sec=e_t,
                        segment_type="dialogue",
                        skip_dub=False,
                        confidence=float(sp.get("confidence", 0.9)),
                        status="detected",
                    )
                )
        db.replace_chunk_segments(job_id, 0, segs)

        remote_url: str | None = None
        if use_t4_worker:
            cfg = load_runtime_settings(self.settings)
            cand_url = cfg.remote_worker_url or self.settings.remote_worker_url
            if cand_url:
                try:
                    RemoteWorkerClient(cand_url).health_check()
                    remote_url = cand_url
                except Exception as exc:
                    logger.warning("T4 worker unreachable (%s); running Stage 4 locally.", exc)

        target_lang = "en" if normalize_whisper_language(source_language) != "en" else "hi"
        asr_res: ASRChunkResult = self.asr.transcribe_chunk(
            job_id=job_id,
            chunk=chunk,
            segments=segs,
            speakers=[],
            source_language=source_language,
            target_language=target_lang,
            db=db,
            job_workspace=cdir,
            dub_only_source_lang=(source_language not in ("", "auto", None)),
            asr_mode=eff_asr_mode,
            remote_worker_url=remote_url,
        )

        raw_map = getattr(asr_res, "raw_segment_metrics", None) or asr_res.segment_metrics
        ordered_metrics: list[dict[str, Any]] = []
        if raw_map:
            ordered_metrics = sorted(
                (dict(m) for m in raw_map.values()),
                key=lambda x: (float(x.get("start_s", 0.0)), float(x.get("end_s", 0.0))),
            )
        else:
            updated_segs = db.get_segments(job_id, chunk_index=0)
            for s in updated_segs:
                if s.skip_dub or s.segment_type != "dialogue":
                    continue
                ordered_metrics.append(
                    {
                        "id": s.id,
                        "start_s": float(s.start_sec),
                        "end_s": float(s.end_sec),
                        "refined_start_s": float(s.start_sec),
                        "refined_end_s": float(s.end_sec),
                        "language": s.detected_lang or asr_res.detected_language,
                        "source_text": s.source_text,
                        "words": asr_res.words_by_segment.get(s.id, []),
                        "asr_backend": asr_res.backend,
                        "avg_logprob": -0.35,
                        "no_speech_prob": 0.0,
                        "hallucination_warning": False,
                        "warning_reason": "",
                    }
                )

        payload = {
            "video_hash": vhash,
            "source_language_requested": source_language,
            "source_language": asr_res.detected_language,
            "asr_backend": asr_res.backend,
            "segments": ordered_metrics,
            "cache_hit": False,
        }
        self.save_stage4_source_asr(cdir, payload)
        return {**payload, "stage1": st1, "stage2": st2}

    def run_stage3(
        self,
        video_path: Path | str,
        ckpt_dir: Path | None = None,
        source_language: str = "auto",
        target_language: str = "hi",
        commercial_safe_only: bool | None = None,
        asr_mode: str = "whisper_large_v3",
        use_t4_worker: bool = False,
        force: bool = False,
        force_stage4: bool = False,
        force_stage2: bool = False,
        force_stage1: bool = False,
    ) -> dict[str, Any]:
        """
        Run or resume Stage 3 (Neural Speaker Diarization, Cross-Speaker Turn Splitting,
        Visual Face/Age Casting & Clean Reference WAV Building) cleanly from cached Stage 1/2/4 artifacts.
        """
        src = Path(video_path).resolve()
        vhash = compute_video_hash(src)
        cdir = ckpt_dir or get_checkpoint_dir(self.settings, src, vhash)

        st4 = self.run_stage4(
            src,
            ckpt_dir=cdir,
            source_language=source_language,
            asr_mode=asr_mode,
            use_t4_worker=use_t4_worker,
            force=force_stage4,
            force_stage2=force_stage2,
            force_stage1=force_stage1,
        )
        st1 = st4["stage1"]
        st2 = st4["stage2"]

        if not force and not force_stage4 and not force_stage2 and not force_stage1:
            cached = self.load_stage3_cast(cdir)
            if cached is not None:
                return {**cached, "cache_hit": True, "stage1": st1, "stage2": st2, "stage4": st4}

        payload = self.stage3.run(
            stage1_stems=st1,
            stage2_timeline=st2,
            stage4_source_asr=st4,
            ckpt_dir=cdir,
            video_path=src if src.exists() else None,
            target_language=target_language,
            commercial_safe_only=commercial_safe_only,
        )
        self.save_stage3_cast(cdir, payload)
        return {**payload, "stage1": st1, "stage2": st2, "stage4": st4}
