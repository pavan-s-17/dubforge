"""Global speaker diarization scanner and 8-second solo reference WAV extractor."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.fft import dct

from engine.config import DubForgeSettings
from engine.core.media_utils import (
    read_wav_float32,
    resample_mono,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.db.database import ChunkRecord, DatabaseManager, SegmentRecord, SpeakerRecord

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dep
    ort = None


@dataclass(slots=True)
class _AnalyzedSegment:
    segment: SegmentRecord
    audio_24k: np.ndarray
    embedding: np.ndarray
    pitch_hz: float
    snr_db: float
    cleanliness_score: float


class SpeakerBankBuilder:
    """
    Scans dialogue segments globally across all chunks before rendering starts,
    clusters speaker identities consistently, extracts the cleanest <=8s solo
    reference WAV per speaker (ref_SPEAKER_00.wav, ...), and writes speakers.json.
    """

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings

    def build_speaker_bank(
        self,
        job_id: str,
        chunks: list[ChunkRecord],
        job_workspace: Path,
        db: DatabaseManager,
    ) -> tuple[list[SpeakerRecord], Path]:
        """Build global speaker bank, persist to SQLite, and emit speakers.json."""
        speakers_dir = job_workspace / "speakers"
        speakers_dir.mkdir(parents=True, exist_ok=True)
        speakers_json_path = speakers_dir / "speakers.json"

        all_segments = db.get_segments(job_id)
        dialogue_segments = [s for s in all_segments if not s.skip_dub and s.segment_type == "dialogue"]

        if not dialogue_segments:
            speakers_json_path.write_text(
                json.dumps({"job_id": job_id, "speakers": []}, indent=2),
                encoding="utf-8",
            )
            db.replace_speakers(job_id, [])
            return [], speakers_json_path

        chunk_map = {c.chunk_index: c for c in chunks}
        stem_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}

        analyzed: list[_AnalyzedSegment] = []
        onnx_model = self._find_speaker_onnx_model()

        for seg in dialogue_segments:
            chunk = chunk_map.get(seg.chunk_index)
            if not chunk or not chunk.dialogue_stem_path:
                continue
            dlg_path = Path(chunk.dialogue_stem_path)
            if not dlg_path.exists():
                continue

            if seg.chunk_index not in stem_cache:
                dlg_pcm, sr = read_wav_float32(dlg_path)
                mus_pcm = (
                    read_wav_float32(Path(chunk.music_stem_path))[0]
                    if chunk.music_stem_path and Path(chunk.music_stem_path).exists()
                    else np.zeros_like(dlg_pcm)
                )
                sfx_pcm = (
                    read_wav_float32(Path(chunk.effects_stem_path))[0]
                    if chunk.effects_stem_path and Path(chunk.effects_stem_path).exists()
                    else np.zeros_like(dlg_pcm)
                )
                stem_cache[seg.chunk_index] = (
                    to_mono(dlg_pcm),
                    to_mono(mus_pcm),
                    to_mono(sfx_pcm),
                    sr,
                )

            dlg_mono, mus_mono, sfx_mono, sr = stem_cache[seg.chunk_index]
            dlg_slice = slice_audio(dlg_mono, sr, seg.chunk_start_sec, seg.chunk_end_sec)
            if len(dlg_slice) < int(0.25 * sr):
                continue

            mus_slice = slice_audio(mus_mono, sr, seg.chunk_start_sec, seg.chunk_end_sec)
            sfx_slice = slice_audio(sfx_mono, sr, seg.chunk_start_sec, seg.chunk_end_sec)

            dlg_16k = resample_mono(dlg_slice, sr, 16000)
            dlg_24k = resample_mono(dlg_slice, sr, 24000)

            embedding, pitch_hz = self._extract_embedding(dlg_16k, 16000, onnx_model)
            snr_db = self._estimate_snr_db(dlg_slice, mus_slice, sfx_slice)
            dur = max(0.1, seg.end_sec - seg.start_sec)
            peak = float(np.max(np.abs(dlg_slice))) if dlg_slice.size else 0.0
            clip_penalty = 12.0 if peak > 0.98 else 0.0
            clean_score = snr_db + min(6.0, dur) * 0.8 - clip_penalty

            analyzed.append(
                _AnalyzedSegment(
                    segment=seg,
                    audio_24k=dlg_24k,
                    embedding=embedding,
                    pitch_hz=pitch_hz,
                    snr_db=snr_db,
                    cleanliness_score=clean_score,
                )
            )

        if not analyzed:
            speakers_json_path.write_text(
                json.dumps({"job_id": job_id, "speakers": []}, indent=2),
                encoding="utf-8",
            )
            db.replace_speakers(job_id, [])
            return [], speakers_json_path

        cluster_ids = self._cluster_embeddings([item.embedding for item in analyzed])

        # Group segments by cluster and sort clusters by total speaking duration descending
        grouped: dict[int, list[_AnalyzedSegment]] = {}
        for item, cid in zip(analyzed, cluster_ids):
            grouped.setdefault(int(cid), []).append(item)

        sorted_clusters = sorted(
            grouped.values(),
            key=lambda grp: sum(max(0.1, g.segment.end_sec - g.segment.start_sec) for g in grp),
            reverse=True,
        )[: self.settings.max_speakers]

        speaker_records: list[SpeakerRecord] = []
        seg_speaker_updates: list[tuple[str, str]] = []

        for spk_idx, group in enumerate(sorted_clusters):
            label = f"SPEAKER_{spk_idx:02d}"
            for item in group:
                seg_speaker_updates.append((item.segment.id, label))

            ref_wav, ref_start, ref_end, best_snr = self._build_reference_clip(
                group, sample_rate=24000, target_sec=self.settings.ref_clip_duration_sec
            )
            ref_wav_path = speakers_dir / f"ref_{label}.wav"
            write_wav_pcm16(ref_wav_path, ref_wav, 24000)

            total_sec = sum(max(0.0, g.segment.end_sec - g.segment.start_sec) for g in group)
            pitches = [g.pitch_hz for g in group if g.pitch_hz > 50.0]
            median_pitch = float(np.median(pitches)) if pitches else 0.0
            mean_emb = np.mean(np.stack([g.embedding for g in group], axis=0), axis=0)
            norm = float(np.linalg.norm(mean_emb)) + 1e-9
            mean_emb = (mean_emb / norm).tolist()

            speaker_records.append(
                SpeakerRecord(
                    job_id=job_id,
                    speaker_label=label,
                    display_name=f"Speaker {spk_idx + 1}",
                    ref_wav_path=str(ref_wav_path),
                    ref_start_sec=round(ref_start, 3),
                    ref_end_sec=round(ref_end, 3),
                    snr_db=round(best_snr, 2),
                    total_speaking_sec=round(total_sec, 3),
                    pitch_median_hz=round(median_pitch, 2),
                    embedding=[round(float(v), 5) for v in mean_emb],
                )
            )

        if seg_speaker_updates:
            db.bulk_update_segment_speakers(seg_speaker_updates)
        db.replace_speakers(job_id, speaker_records)

        for chunk in chunks:
            if chunk.checkpoint_stage in {"chunked", "separated"}:
                chunk.checkpoint_stage = "diarized"
                chunk.status = "diarized"
                db.upsert_chunk(chunk)

        payload: dict[str, Any] = {
            "job_id": job_id,
            "target_ref_duration_sec": self.settings.ref_clip_duration_sec,
            "speakers": [
                {
                    "speaker_label": s.speaker_label,
                    "display_name": s.display_name,
                    "ref_wav_path": s.ref_wav_path,
                    "ref_start_sec": s.ref_start_sec,
                    "ref_end_sec": s.ref_end_sec,
                    "snr_db": s.snr_db,
                    "total_speaking_sec": s.total_speaking_sec,
                    "pitch_median_hz": s.pitch_median_hz,
                }
                for s in speaker_records
            ],
        }
        speakers_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return speaker_records, speakers_json_path

    def _find_speaker_onnx_model(self) -> Path | None:
        for name in ("wespeaker.onnx", "ecapa_tdnn.onnx"):
            candidate = self.settings.model_path(name)
            if candidate.exists():
                return candidate
        return None

    def _extract_embedding(
        self, audio_16k: np.ndarray, sr: int, onnx_model: Path | None
    ) -> tuple[np.ndarray, float]:
        pitch_hz = self._estimate_median_pitch(audio_16k, sr)

        if onnx_model is not None and ort is not None:
            try:
                session = ort.InferenceSession(
                    str(onnx_model), providers=["CPUExecutionProvider"]
                )
                inp = session.get_inputs()[0]
                fbank = self._compute_log_mel(audio_16k, sr, n_mels=80)
                if len(inp.shape) == 3:
                    x = fbank[np.newaxis, :, :].astype(np.float32)
                    emb = np.asarray(session.run(None, {inp.name: x})[0]).squeeze()
                    emb = emb / (np.linalg.norm(emb) + 1e-9)
                    return emb.astype(np.float32), pitch_hz
            except Exception as exc:
                logger.debug("Speaker ONNX embedding fallback triggered: %s", exc)

        # Deterministic CPU-fast MFCC (excluding C0 energy) + pitch acoustic voiceprint
        log_mel = self._compute_log_mel(audio_16k, sr, n_mels=26)
        mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, 1:21]
        mfcc_mean = np.mean(mfcc, axis=0)
        mfcc_std = np.std(mfcc, axis=0)

        spec = np.abs(np.fft.rfft(audio_16k * np.hanning(len(audio_16k)))) + 1e-9
        freqs = np.fft.rfftfreq(len(audio_16k), d=1.0 / sr)
        centroid = float(np.sum(freqs * spec) / np.sum(spec)) / 4000.0
        rolloff_idx = int(np.searchsorted(np.cumsum(spec), 0.85 * np.sum(spec)))
        rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)]) / 8000.0
        pitch_feat = ((pitch_hz - 150.0) / 80.0) * 3.5 if pitch_hz > 0.0 else 0.0

        emb = np.concatenate(
            [
                mfcc_mean,
                0.5 * mfcc_std,
                np.array([pitch_feat, centroid * 2.5, rolloff * 2.5], dtype=np.float32),
            ]
        ).astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-9)
        return emb, pitch_hz

    @staticmethod
    def _compute_log_mel(audio_16k: np.ndarray, sr: int, n_mels: int = 26) -> np.ndarray:
        frame_len = 400  # 25ms
        hop_len = 160    # 10ms
        if len(audio_16k) < frame_len:
            audio_16k = np.pad(audio_16k, (0, frame_len - len(audio_16k)))
        n_frames = 1 + (len(audio_16k) - frame_len) // hop_len
        frames = np.lib.stride_tricks.sliding_window_view(audio_16k, frame_len)[::hop_len][:n_frames]
        windowed = frames * np.hanning(frame_len).astype(np.float32)
        power = np.abs(np.fft.rfft(windowed, n=512, axis=1)) ** 2

        # Triangular mel filterbank
        low_mel = 2595.0 * np.log10(1.0 + 60.0 / 700.0)
        high_mel = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
        mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
        hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
        bins = np.floor((512 + 1) * hz_pts / sr).astype(int)

        fbank = np.zeros((n_mels, 257), dtype=np.float32)
        for m in range(1, n_mels + 1):
            left, center, right = bins[m - 1], bins[m], bins[m + 1]
            if center > left:
                fbank[m - 1, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False)
            if right > center:
                fbank[m - 1, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False)

        mel_energy = np.maximum(power @ fbank.T, 1e-10)
        return np.log(mel_energy).astype(np.float32)

    @staticmethod
    def _estimate_median_pitch(audio_16k: np.ndarray, sr: int) -> float:
        frame_len = 480  # 30ms
        hop_len = 240    # 15ms
        if len(audio_16k) < frame_len:
            return 0.0
        n_frames = 1 + (len(audio_16k) - frame_len) // hop_len
        frames = np.lib.stride_tricks.sliding_window_view(audio_16k, frame_len)[::hop_len][:n_frames]
        lag_min = max(1, int(sr / 380))
        lag_max = min(frame_len - 1, int(sr / 75))
        pitches: list[float] = []
        win = np.hanning(frame_len).astype(np.float32)
        for i in range(n_frames):
            f = frames[i] * win
            if float(np.sqrt(np.mean(f * f))) < 0.015:
                continue
            ac = np.correlate(f, f, mode="full")[frame_len - 1 :]
            ac0 = float(ac[0]) + 1e-12
            sub = ac[lag_min:lag_max] / ac0
            best = int(np.argmax(sub))
            if float(sub[best]) >= 0.48:
                pitches.append(float(sr) / float(lag_min + best))
        return float(np.median(pitches)) if pitches else 0.0

    @staticmethod
    def _estimate_snr_db(
        dlg: np.ndarray, mus: np.ndarray, sfx: np.ndarray
    ) -> float:
        dlg_rms = float(np.sqrt(np.mean(dlg * dlg) + 1e-12))
        noise = mus + sfx
        noise_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
        # When Gate 1 bypassed separation (noise==0), estimate pause floor inside dialogue
        if noise_rms < 1e-6:
            frame = max(1, len(dlg) // 20)
            blocks = dlg[: frame * 20].reshape(20, frame)
            block_rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
            noise_rms = max(float(np.percentile(block_rms, 15)), 1e-5)
        return float(np.clip(20.0 * np.log10((dlg_rms + 1e-6) / (noise_rms + 1e-6)), -10.0, 45.0))

    def _cluster_embeddings(self, embeddings: list[np.ndarray]) -> list[int]:
        if len(embeddings) <= 1:
            return [1] * len(embeddings)
        mat = np.stack(embeddings, axis=0)
        # Cosine distance agglomerative clustering
        Z = linkage(mat, method="average", metric="cosine")
        labels = fcluster(Z, t=self.settings.speaker_distance_threshold, criterion="distance")
        return [int(lbl) for lbl in labels]

    @staticmethod
    def _build_reference_clip(
        group: list[_AnalyzedSegment],
        sample_rate: int = 24000,
        target_sec: float = 8.0,
    ) -> tuple[np.ndarray, float, float, float]:
        """Select and splice cleanest solo slices up to target_sec (8.0s)."""
        ranked = sorted(group, key=lambda g: g.cleanliness_score, reverse=True)
        target_samples = int(round(target_sec * sample_rate))
        fade_samples = int(0.040 * sample_rate)

        # If top single segment is already >= target_sec, return its cleanest 8.0s core
        top = ranked[0]
        if len(top.audio_24k) >= target_samples:
            clip = top.audio_24k[:target_samples].copy()
            ref_start = top.segment.start_sec
            ref_end = min(top.segment.end_sec, ref_start + target_sec)
            return _normalize_peak(clip), ref_start, ref_end, top.snr_db

        pieces: list[np.ndarray] = []
        collected = 0
        used: list[_AnalyzedSegment] = []

        for item in ranked:
            if collected >= target_samples:
                break
            needed = target_samples - collected
            piece = item.audio_24k[:needed].copy()
            if piece.size == 0:
                continue
            if pieces and len(piece) > fade_samples and len(pieces[-1]) > fade_samples:
                fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
                fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
                pieces[-1][-fade_samples:] *= fade_out
                piece[:fade_samples] *= fade_in
            pieces.append(piece)
            collected += len(piece)
            used.append(item)

        combined = np.concatenate(pieces) if pieces else np.zeros(sample_rate, dtype=np.float32)
        mean_snr = float(np.mean([u.snr_db for u in used])) if used else 0.0
        return (
            _normalize_peak(combined),
            used[0].segment.start_sec if used else 0.0,
            used[-1].segment.end_sec if used else 0.0,
            mean_snr,
        )


def _normalize_peak(audio: np.ndarray, target_peak: float = 0.707) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-6:
        return audio.astype(np.float32)
    return (audio * (target_peak / peak)).astype(np.float32)
