"""Milestone 2: faster-whisper INT8 ASR strictly on unlocked dialogue segments."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from engine.config import DubForgeSettings
from engine.core.media_utils import (
    detect_vad_intervals,
    extract_wav,
    probe_media,
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    slice_audio,
    to_mono,
)
from engine.core.speaker_bank import SpeakerBankBuilder
from engine.core.translator import estimate_syllable_budget
from engine.db.database import ChunkRecord, DatabaseManager, SegmentRecord, SpeakerRecord

logger = logging.getLogger(__name__)

try:
    from faster_whisper import WhisperModel  # type: ignore

    HAS_FASTER_WHISPER = True
except ImportError:  # pragma: no cover - optional runtime dep
    WhisperModel = None  # type: ignore
    HAS_FASTER_WHISPER = False


@dataclass(slots=True)
class WordTiming:
    """Single word timestamp extracted from faster-whisper."""

    word: str
    start_sec: float
    end_sec: float
    probability: float


@dataclass(slots=True)
class ASRChunkResult:
    """ASR summary for one processed chunk."""

    chunk_index: int
    detected_language: str
    language_probability: float
    transcribed_count: int
    words_by_segment: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    backend: str = "faster-whisper-int8"


_WHISPER_LANG_ALIASES: dict[str, str] = {
    "english": "en",
    "hindi": "hi",
    "telugu": "te",
    "kannada": "kn",
    "tamil": "ta",
    "malayalam": "ml",
    "bengali": "bn",
    "marathi": "mr",
    "gujarati": "gu",
    "punjabi": "pa",
    "odia": "or",
    "oriya": "or",
    "urdu": "ur",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "japanese": "ja",
    "korean": "ko",
    "portuguese": "pt",
    "italian": "it",
    "chinese": "zh",
}

LANGUAGE_LABELS: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "te": "Telugu",
    "ta": "Tamil",
    "ml": "Malayalam",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "or": "Odia",
    "ur": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "it": "Italian",
    "zh": "Chinese",
}


def normalize_whisper_language(lang: str | None) -> str:
    """Normalize Whisper language string/name into a 2-letter ISO code."""
    clean = (lang or "en").strip().lower()
    if clean in _WHISPER_LANG_ALIASES:
        return _WHISPER_LANG_ALIASES[clean]
    return clean[:2] if len(clean) >= 2 else "en"


class ASREngine:
    """
    Runs CTranslate2-accelerated faster-whisper (int8, vad_filter=False)
    strictly on Gate-3 unlocked dialogue intervals and binds global speaker IDs.
    """

    _MODEL_LOCK = threading.Lock()
    _MODEL_CACHE: dict[tuple[str, str, str], Any] = {}

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings
        self.speaker_bank = SpeakerBankBuilder(settings)

    def _get_model(self) -> tuple[Any, str]:
        if not HAS_FASTER_WHISPER:
            raise RuntimeError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            )
        model_dir = self.settings.whisper_model_dir
        if not (model_dir / "model.bin").exists():
            raise FileNotFoundError(
                f"Whisper CTranslate2 model not found in {model_dir}. "
                "Run: python scripts/download_models.py --preset minimal"
            )

        device = "cpu"
        compute_type = self.settings.whisper_compute_type
        key = (str(model_dir.resolve()), device, compute_type)
        with self._MODEL_LOCK:
            if key not in self._MODEL_CACHE:
                logger.info("Loading faster-whisper INT8 from %s", model_dir)
                self._MODEL_CACHE[key] = WhisperModel(
                    str(model_dir),
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=self.settings.cpu_threads,
                    local_files_only=True,
                )
            return self._MODEL_CACHE[key], f"faster-whisper:{model_dir.name}:{compute_type}"

    def analyze_languages(
        self,
        source_path: Path,
        max_samples: int = 8,
    ) -> dict[str, Any]:
        """
        Pre-dub language auto-scanner:
        Samples active speech intervals (Silero VAD) from source_path and runs fast
        Whisper language detection to report detected language shares & recommend major language.
        """
        media = probe_media(source_path, self.settings.ffprobe_bin)
        if not media.has_audio or media.duration_sec <= 0.1:
            return {
                "languages": [],
                "recommended_major_lang": "en",
                "duration_sec": round(media.duration_sec, 3),
                "sampled_intervals": 0,
            }

        model, _ = self._get_model()
        silero_path = self.settings.model_path("silero_vad.onnx")
        tmp_dir = Path(tempfile.mkdtemp(prefix="dubforge_lang_scan_"))
        try:
            candidate_slices: list[tuple[float, np.ndarray]] = []
            if media.duration_sec <= 120.0:
                wav_path = tmp_dir / "full_16k.wav"
                extract_wav(
                    source_path,
                    wav_path,
                    sample_rate=16000,
                    channels=1,
                    ffmpeg_bin=self.settings.ffmpeg_bin,
                )
                pcm, _ = read_wav_float32(wav_path)
                mono = to_mono(pcm)
                ivs, _ = detect_vad_intervals(
                    mono,
                    sample_rate=16000,
                    silero_onnx_path=silero_path,
                    min_speech_sec=0.45,
                    min_silence_sec=0.25,
                )
                for iv in ivs:
                    seg_audio = slice_audio(mono, 16000, iv.start_sec, min(iv.end_sec, iv.start_sec + 12.0))
                    if seg_audio.size >= 4000:
                        candidate_slices.append((max(0.25, iv.end_sec - iv.start_sec), seg_audio))
            else:
                # Sample evenly distributed 25s windows across long movies so scan takes seconds
                n_win = 4
                for w_idx in range(n_win):
                    start_t = max(
                        0.0,
                        (media.duration_sec - 25.0) * (w_idx / max(1, n_win - 1)),
                    )
                    win_wav = tmp_dir / f"win_{w_idx}.wav"
                    run_media_cmd(
                        [
                            self.settings.ffmpeg_bin,
                            "-y",
                            "-nostdin",
                            "-v",
                            "error",
                            "-ss",
                            f"{start_t:.3f}",
                            "-t",
                            "25",
                            "-i",
                            str(source_path),
                            "-vn",
                            "-acodec",
                            "pcm_s16le",
                            "-ar",
                            "16000",
                            "-ac",
                            "1",
                            str(win_wav),
                        ]
                    )
                    pcm, _ = read_wav_float32(win_wav)
                    mono = to_mono(pcm)
                    ivs, _ = detect_vad_intervals(
                        mono,
                        sample_rate=16000,
                        silero_onnx_path=silero_path,
                        min_speech_sec=0.45,
                        min_silence_sec=0.25,
                    )
                    for iv in ivs:
                        seg_audio = slice_audio(mono, 16000, iv.start_sec, min(iv.end_sec, iv.start_sec + 12.0))
                        if seg_audio.size >= 4000:
                            candidate_slices.append((max(0.25, iv.end_sec - iv.start_sec), seg_audio))

            # Fall back to whole extracted 16k slice if VAD found sparse intervals
            if not candidate_slices:
                fallback_wav = tmp_dir / "fallback_16k.wav"
                extract_wav(
                    source_path,
                    fallback_wav,
                    sample_rate=16000,
                    channels=1,
                    ffmpeg_bin=self.settings.ffmpeg_bin,
                )
                pcm, _ = read_wav_float32(fallback_wav)
                mono = to_mono(pcm)
                if mono.size >= 3200:
                    candidate_slices.append((min(15.0, len(mono) / 16000.0), mono[: 16000 * 15]))

            if not candidate_slices:
                return {
                    "languages": [],
                    "recommended_major_lang": "en",
                    "duration_sec": round(media.duration_sec, 3),
                    "sampled_intervals": 0,
                }

            # Pick evenly across time/duration while honoring max_samples budget
            if len(candidate_slices) > max_samples:
                step = len(candidate_slices) / float(max_samples)
                picked = [candidate_slices[int(i * step)] for i in range(max_samples)]
            else:
                picked = candidate_slices

            pad_samples = int(0.15 * 16000)
            lang_weights: dict[str, float] = {}
            for dur_sec, audio_slice in picked:
                padded = np.pad(audio_slice, (pad_samples, pad_samples), mode="constant").astype(
                    np.float32
                )
                raw_lang, prob, _ = model.detect_language(audio=padded)
                norm = normalize_whisper_language(raw_lang)
                lang_weights[norm] = lang_weights.get(norm, 0.0) + dur_sec * max(0.25, float(prob))

            total_w = sum(lang_weights.values()) or 1.0
            ordered = sorted(lang_weights.items(), key=lambda kv: kv[1], reverse=True)
            languages = [
                {
                    "lang": code,
                    "label": LANGUAGE_LABELS.get(code, code.upper()),
                    "share": round(w / total_w, 3),
                }
                for code, w in ordered
            ]
            return {
                "languages": languages,
                "recommended_major_lang": languages[0]["lang"] if languages else "en",
                "duration_sec": round(media.duration_sec, 3),
                "sampled_intervals": len(picked),
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def transcribe_chunk(
        self,
        job_id: str,
        chunk: ChunkRecord,
        segments: list[SegmentRecord],
        speakers: list[SpeakerRecord],
        source_language: str,
        target_language: str,
        db: DatabaseManager,
        job_workspace: Path | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        dub_only_source_lang: bool = True,
    ) -> ASRChunkResult:
        """
        Transcribe unlocked dialogue segments in a chunk using faster-whisper INT8,
        extract word-level timestamps, and lock global speaker IDs.
        """
        if not chunk.dialogue_stem_path or not Path(chunk.dialogue_stem_path).exists():
            raise FileNotFoundError(
                f"Chunk {chunk.chunk_index} dialogue stem missing: {chunk.dialogue_stem_path}"
            )

        # Assign global speaker IDs before transcription so speaker_label is populated
        if speakers:
            segments = self.speaker_bank.assign_chunk_speakers(
                chunk=chunk, segments=segments, speakers=speakers, db=db
            )

        dialogue_segs = [
            s for s in segments if not s.skip_dub and s.segment_type == "dialogue"
        ]
        if not dialogue_segs:
            chunk.checkpoint_stage = "transcribed"
            chunk.status = "transcribed"
            db.upsert_chunk(chunk)
            return ASRChunkResult(
                chunk_index=chunk.chunk_index,
                detected_language=source_language if source_language != "auto" else "en",
                language_probability=1.0,
                transcribed_count=0,
            )

        model, backend_name = self._get_model()
        pcm, sr = read_wav_float32(Path(chunk.dialogue_stem_path))
        dlg_16k = resample_mono(to_mono(pcm), sr, 16000)

        concrete_src = (
            None
            if source_language in ("", "auto", None)
            else normalize_whisper_language(source_language)
        )
        lang_hint: str | None = concrete_src

        lang_votes: dict[str, float] = {}
        words_by_segment: dict[str, list[dict[str, Any]]] = {}
        pad_samples = int(0.15 * 16000)  # 150ms silence pad prevents clipped first/last phonemes

        total_dlg = len(dialogue_segs)
        for seg_pos, seg in enumerate(dialogue_segs):
            if progress_callback is not None:
                progress_callback(seg_pos + 1, total_dlg, seg.speaker_label)
            audio_slice = slice_audio(
                dlg_16k, 16000, seg.chunk_start_sec, seg.chunk_end_sec
            )
            if audio_slice.size < 1600:
                continue

            padded = np.pad(audio_slice, (pad_samples, pad_samples), mode="constant").astype(
                np.float32
            )

            # Check per-segment language before locking to lang_hint when selective major-lang dubbing is enabled
            seg_transcribe_lang = lang_hint
            locked_secondary = False
            seg_dur = max(0.0, seg.chunk_end_sec - seg.chunk_start_sec)

            if concrete_src is not None and dub_only_source_lang and seg_dur >= 0.65:
                det_raw, det_lang_prob, _ = model.detect_language(audio=padded)
                seg_det_norm = normalize_whisper_language(det_raw)
                if seg_det_norm != concrete_src and float(det_lang_prob) >= 0.55:
                    locked_secondary = True
                    seg.detected_lang = seg_det_norm
                    seg.skip_dub = True
                    seg.lock_reason = "secondary_language_locked"
                    seg.syllable_budget = 0
                    seg.status = "locked"
                    seg_transcribe_lang = seg_det_norm
                else:
                    seg.detected_lang = concrete_src

            wh_segments, info = model.transcribe(
                padded,
                language=seg_transcribe_lang,
                beam_size=2 if locked_secondary else 4,
                vad_filter=False,  # Gate 3 Silero VAD + singing lock already filtered segments
                word_timestamps=True,
                condition_on_previous_text=False,
                without_timestamps=False,
            )

            collected_texts: list[str] = []
            seg_words: list[dict[str, Any]] = []
            offset_pad = 0.15

            for wseg in wh_segments:
                txt = (wseg.text or "").strip()
                if txt:
                    collected_texts.append(txt)
                if getattr(wseg, "words", None):
                    for w in wseg.words:
                        w_start = max(
                            0.0, float(w.start) - offset_pad + seg.start_sec
                        )
                        w_end = max(w_start, float(w.end) - offset_pad + seg.start_sec)
                        seg_words.append(
                            {
                                "word": w.word,
                                "start_sec": round(w_start, 3),
                                "end_sec": round(w_end, 3),
                                "probability": round(float(getattr(w, "probability", 0.0)), 3),
                            }
                        )

            full_text = " ".join(collected_texts).strip()
            det_lang = normalize_whisper_language(
                seg.detected_lang or getattr(info, "language", None) or (lang_hint or "en")
            )
            det_prob = float(getattr(info, "language_probability", 0.9))
            lang_votes[det_lang] = lang_votes.get(det_lang, 0.0) + det_prob * max(
                0.2, seg.end_sec - seg.start_sec
            )

            seg.detected_lang = det_lang
            seg.source_text = full_text
            if locked_secondary:
                seg.skip_dub = True
                seg.lock_reason = "secondary_language_locked"
                seg.status = "locked"
                seg.syllable_budget = 0
            else:
                seg.syllable_budget = estimate_syllable_budget(
                    max(0.25, seg.end_sec - seg.start_sec), target_language
                )
                seg.status = "transcribed"
            words_by_segment[seg.id] = seg_words

        # Persist updated segments & word timestamps metadata
        db.replace_chunk_segments(job_id, chunk.chunk_index, segments)

        best_lang = (
            max(lang_votes.items(), key=lambda kv: kv[1])[0]
            if lang_votes
            else normalize_whisper_language(lang_hint or "en")
        )
        if source_language in ("", "auto", None) and best_lang:
            db.update_job_source_language(job_id, best_lang)
        best_prob = (
            min(1.0, max(lang_votes.values()) / max(0.1, sum(lang_votes.values())))
            if lang_votes
            else 1.0
        )

        if job_workspace is not None:
            asr_dir = job_workspace / "asr"
            asr_dir.mkdir(parents=True, exist_ok=True)
            (asr_dir / f"chunk_{chunk.chunk_index:04d}_words.json").write_text(
                json.dumps(words_by_segment, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        chunk.checkpoint_stage = "transcribed"
        chunk.status = "transcribed"
        chunk.metadata = {
            **(chunk.metadata or {}),
            "asr_backend": backend_name,
            "detected_language": best_lang,
        }
        db.upsert_chunk(chunk)

        return ASRChunkResult(
            chunk_index=chunk.chunk_index,
            detected_language=best_lang,
            language_probability=round(best_prob, 3),
            transcribed_count=sum(1 for s in dialogue_segs if s.source_text),
            words_by_segment=words_by_segment,
            backend=backend_name,
        )
