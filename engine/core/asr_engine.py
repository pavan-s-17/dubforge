"""Milestone 2: faster-whisper INT8 ASR strictly on unlocked dialogue segments."""

from __future__ import annotations

import io
import json
import logging
import math
import re
import shutil
import tempfile
import threading
import wave
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, Field

from engine.config import DubForgeSettings
from engine.core.emotion_analyzer import VALID_EMOTIONS, analyze_segment_emotion
from engine.core.indic_asr import (
    INDIC_22_LANGS,
    IndicConformerASR,
    is_indic_22_language,
    normalize_indic_language,
)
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
from engine.core.remote_worker import RemoteWorkerClient
from engine.core.speaker_bank import SpeakerBankBuilder, partition_speakers_by_gender
from engine.core.translator import estimate_syllable_budget
from engine.db.database import ChunkRecord, DatabaseManager, SegmentRecord, SpeakerRecord
from engine.settings_store import (
    DEFAULT_GEMINI_MODEL,
    clean_gemini_api_key,
    create_gemini_client,
    execute_gemini_generation,
    load_runtime_settings,
)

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
    segment_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    raw_segment_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(slots=True)
class ASRValidationResult:
    """Automatic anti-hallucination and script-consistency verdict for one Stage 4 segment."""

    is_valid: bool
    hallucination_warning: bool
    warning_reason: str = ""
    action: str = "keep"  # keep | fallback_whisper | drop_silence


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


_INDIC_CODEMIX_CODES = {"hi", "te", "kn", "ta", "ml", "bn", "mr", "gu", "pa", "or", "ur", "as", "ne"}

_EXPECTED_NATIVE_SCRIPT: dict[str, str] = {
    "hi": "devanagari",
    "mr": "devanagari",
    "ne": "devanagari",
    "sa": "devanagari",
    "te": "telugu",
    "kn": "kannada",
    "ta": "tamil",
    "ml": "malayalam",
    "bn": "bengali",
    "as": "bengali",
    "gu": "gujarati",
    "pa": "gurmukhi",
    "or": "oriya",
    "ur": "arabic",
    "ks": "arabic",
    "sd": "arabic",
    "mai": "devanagari",
    "kok": "devanagari",
    "doi": "devanagari",
    "brx": "devanagari",
    "ar": "arabic",
    "fa": "arabic",
    "ja": "japanese",
    "ko": "hangul",
    "zh": "cjk",
    "en": "latin",
    "es": "latin",
    "fr": "latin",
    "de": "latin",
    "pt": "latin",
    "it": "latin",
}

_WHISPER_BOILERPLATE_EXACT = {
    "thanks for watching",
    "thank you for watching",
    "thank you very much for watching",
    "please subscribe",
    "like and subscribe",
    "subscribe",
    "mbc",
    "mbc news",
    "sbs",
    "subtitles by",
    "captioned by",
    "all rights reserved",
}

_WHISPER_BOILERPLATE_SUBSTR = (
    "thanks for watching",
    "thank you for watching",
    "like and subscribe",
    "please subscribe",
    "amara.org",
    "subtitles by",
    "translated by",
    "captioned by",
    "copyright",
    "retranscribed by",
)


def _classify_char_script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    cp = ord(ch)
    if cp <= 0x024F:
        return "latin"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    if 0x0C00 <= cp <= 0x0C7F:
        return "telugu"
    if 0x0C80 <= cp <= 0x0CFF:
        return "kannada"
    if 0x0B80 <= cp <= 0x0BFF:
        return "tamil"
    if 0x0D00 <= cp <= 0x0D7F:
        return "malayalam"
    if 0x0980 <= cp <= 0x09FF:
        return "bengali"
    if 0x0A80 <= cp <= 0x0AFF:
        return "gujarati"
    if 0x0A00 <= cp <= 0x0A7F:
        return "gurmukhi"
    if 0x0B00 <= cp <= 0x0B7F:
        return "oriya"
    if 0x0600 <= cp <= 0x06FF:
        return "arabic"
    if (0x3040 <= cp <= 0x30FF) or (0x4E00 <= cp <= 0x9FFF):
        return "japanese"
    if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF):
        return "hangul"
    return "other"


def _has_looping_ngram(words: list[str]) -> bool:
    if len(words) < 5:
        return False
    norm = [re.sub(r"[^\w]", "", w.lower()) for w in words]
    norm = [w for w in norm if w]
    if len(norm) < 5:
        return False
    consec = 1
    for i in range(1, len(norm)):
        if norm[i] == norm[i - 1]:
            consec += 1
            if consec >= 3:
                return True
        else:
            consec = 1
    bigrams: dict[tuple[str, str], int] = {}
    for i in range(len(norm) - 1):
        bg = (norm[i], norm[i + 1])
        bigrams[bg] = bigrams.get(bg, 0) + 1
        if bigrams[bg] >= 3 and len(norm) >= 7:
            return True
    return False


def validate_asr_segment(
    text: str,
    source_language: str,
    duration_sec: float,
    active_rms_db: float = -20.0,
    no_speech_prob: float = 0.0,
    compression_ratio: float = 1.0,
    whisper_draft_text: str = "",
    target_language: str | None = None,
) -> ASRValidationResult:
    """
    Validate a Stage 4 verbatim transcript against silent noise, Whisper boilerplate,
    cross-script hallucination/translation leaks, and physically impossible speaking rates.
    """
    clean = (text or "").strip()
    if float(no_speech_prob) > 0.80 and float(active_rms_db) < -38.0:
        return ASRValidationResult(
            is_valid=False,
            hallucination_warning=True,
            warning_reason="silence_no_speech_and_low_rms",
            action="drop_silence",
        )
    if not clean:
        return ASRValidationResult(is_valid=True, hallucination_warning=False, action="keep")

    norm_plain = re.sub(r"[^\w\s.]", "", clean.lower()).strip().strip(".")
    is_boiler = norm_plain in _WHISPER_BOILERPLATE_EXACT or (
        len(norm_plain) <= 72 and any(tok in norm_plain for tok in _WHISPER_BOILERPLATE_SUBSTR)
    )
    if is_boiler:
        draft_clean = (whisper_draft_text or "").strip()
        if draft_clean and draft_clean != clean:
            draft_norm = re.sub(r"[^\w\s.]", "", draft_clean.lower()).strip().strip(".")
            if draft_norm not in _WHISPER_BOILERPLATE_EXACT:
                return ASRValidationResult(
                    is_valid=False,
                    hallucination_warning=True,
                    warning_reason=f"whisper_boilerplate:{norm_plain[:32]}",
                    action="fallback_whisper",
                )
        return ASRValidationResult(
            is_valid=False,
            hallucination_warning=True,
            warning_reason=f"whisper_boilerplate:{norm_plain[:32]}",
            action="drop_silence",
        )

    # Script consistency check: allow native source script + Latin English movie loanwords,
    # reject disallowed foreign/target scripts (e.g., Devanagari returned for source_lang="te").
    src_norm = (
        normalize_whisper_language(source_language)
        if source_language not in ("", "auto", None)
        else "auto"
    )
    expected = _EXPECTED_NATIVE_SCRIPT.get(src_norm)
    counts: dict[str, int] = {}
    total_alpha = 0
    for ch in clean:
        sc = _classify_char_script(ch)
        if sc:
            total_alpha += 1
            counts[sc] = counts.get(sc, 0) + 1

    if expected and total_alpha > 0:
        if expected == "latin":
            foreign = {k: v for k, v in counts.items() if k != "latin"}
        else:
            # Permit source native script + ASCII Latin loanwords; treat Japanese/CJK interchangeably for ja
            allowed = {expected, "latin"}
            if expected == "japanese":
                allowed.add("cjk")
            foreign = {k: v for k, v in counts.items() if k not in allowed}
        if foreign:
            bad_script, bad_cnt = max(foreign.items(), key=lambda kv: kv[1])
            if bad_cnt >= 2 or (bad_cnt / max(1, total_alpha)) >= 0.12:
                return ASRValidationResult(
                    is_valid=False,
                    hallucination_warning=True,
                    warning_reason=f"script_mismatch:expected_{expected}_got_{bad_script}",
                    action="fallback_whisper",
                )

        # For non-Latin Indic source languages, reject >=5-word 100% pure ASCII English translations
        # while allowing short 1-4 word English movie loanwords ("love letter?", "leave letter").
        ascii_words = [
            w
            for w in re.split(r"\s+", clean)
            if w and re.fullmatch(r"[A-Za-z0-9'\-\.,!?;:\"]+", w) and re.search(r"[A-Za-z]", w)
        ]
        if (
            expected != "latin"
            and src_norm in (_INDIC_CODEMIX_CODES | INDIC_22_LANGS)
            and counts.get(expected, 0) == 0
            and counts.get("latin", 0) == total_alpha
            and len(ascii_words) >= 5
        ):
            return ASRValidationResult(
                is_valid=False,
                hallucination_warning=True,
                warning_reason="script_mismatch:unexpected_full_english_translation",
                action="fallback_whisper",
            )

        # If source language expects a non-Latin script and Gemini translated Whisper's native
        # draft into pure English/Latin when target is English, reject the translation leak.
        if (
            expected != "latin"
            and target_language
            and normalize_whisper_language(target_language) == "en"
            and counts.get(expected, 0) == 0
            and whisper_draft_text
        ):
            draft_native = sum(1 for c in whisper_draft_text if _classify_char_script(c) == expected)
            if draft_native >= 3:
                return ASRValidationResult(
                    is_valid=False,
                    hallucination_warning=True,
                    warning_reason="script_mismatch:translated_to_english",
                    action="fallback_whisper",
                )

    # Speaking rate & looping repetition guard
    eff_dur = max(0.85, float(duration_sec))
    non_ws_chars = len(re.sub(r"\s+", "", clean))
    words = [w for w in re.split(r"\s+", clean) if w]
    chars_per_sec = non_ws_chars / eff_dur
    words_per_sec = len(words) / eff_dur
    raw_bytes = clean.encode("utf-8")
    zlib_ratio = (len(raw_bytes) / max(1, len(zlib.compress(raw_bytes)))) if len(raw_bytes) >= 48 else 1.0

    if (
        (float(duration_sec) >= 0.80 and (chars_per_sec > 26.0 or words_per_sec > 6.5))
        or float(compression_ratio) > 2.2
        or zlib_ratio > 2.2
        or _has_looping_ngram(words)
    ):
        return ASRValidationResult(
            is_valid=False,
            hallucination_warning=True,
            warning_reason=(
                f"rate_or_loop_guard(cps={chars_per_sec:.1f},wps={words_per_sec:.1f},comp={compression_ratio:.2f})"
            ),
            action="fallback_whisper",
        )

    return ASRValidationResult(is_valid=True, hallucination_warning=False, action="keep")


def build_indic_codemixed_prompt(source_language: str | None) -> str:
    """Build Whisper initial_prompt appropriate for the explicit source language."""
    if source_language in ("", "auto", None):
        return "Verbatim natural spoken cinema dialogue."
    code = normalize_whisper_language(source_language)
    label = LANGUAGE_LABELS.get(code, code.upper())
    if code in _INDIC_CODEMIX_CODES:
        return (
            f"Verbatim {label} cinema dialogue with natural spoken English loanwords: "
            "love letter, leave letter, madam, sir, problem, case, police, tension, sorry, thank you."
        )
    return f"Verbatim natural spoken {label} dialogue."


class _GeminiCinemaLine(BaseModel):
    """Structured multimodal Gemini extraction per spoken dialogue window."""

    segment_id: str = Field(description="Exact segment_id from requested time windows")
    source_text: str = Field(description="Word-accurate transcript keeping English loanwords naturally")
    translated_text: str = Field(
        description="Idiomatic, natural cinema dubbing translation fitting the original syllable cadence"
    )
    detected_lang: str = Field(default="te", description="ISO 639-1 2-letter spoken language code")
    speaker_id: str = Field(default="SPEAKER_00", description="Speaker turn identifier")
    gender: str = Field(default="male", description="Verified biological voice gender: male or female")
    is_singing: bool = Field(
        default=False,
        description="True for sung lyrics, background vocals, chorus, or title songs; leave translated_text empty.",
    )
    emotion: str = Field(
        default="neutral",
        description="One of: angry, shouting, playful, romantic, pleading, tense, sarcastic, neutral",
    )
    intensity: float = Field(default=0.55, ge=0.1, le=2.0, description="Vocal delivery intensity")


def enforce_singing_locks(
    segments: list[SegmentRecord],
    singing_windows: list[list[float]] | list[tuple[float, float]] | None = None,
    gemini_lines: dict[str, _GeminiCinemaLine] | None = None,
    overlap_threshold: float = 0.55,
) -> list[SegmentRecord]:
    """
    Re-enforce singing locks after Gemini Cinema Audio / ASR:
    Any segment overlapping a YAMNet + pitch-stability singing window by >=0.55 OR
    marked `is_singing=True` MUST stay skip_dub=True, lock_reason='singing_detected'.
    Spoken dialogue lines near faint background music (<0.55 overlap) remain dubbable.
    """
    windows: list[tuple[float, float]] = []
    for win in singing_windows or []:
        if len(win) >= 2:
            s_w, e_w = float(win[0]), float(win[1])
            if e_w > s_w:
                windows.append((s_w, e_w))
    for seg in segments:
        if seg.segment_type == "singing" or seg.lock_reason == "singing_detected":
            windows.append((float(seg.chunk_start_sec), float(seg.chunk_end_sec)))

    for seg in segments:
        g_line = gemini_lines.get(seg.id) if gemini_lines else None
        is_g_singing = bool(g_line and getattr(g_line, "is_singing", False))

        seg_dur = max(0.05, float(seg.chunk_end_sec) - float(seg.chunk_start_sec))
        max_overlap_frac = 0.0
        if seg.segment_type != "singing" and windows:
            for w_s, w_e in windows:
                ov = min(float(seg.chunk_end_sec), w_e) - max(float(seg.chunk_start_sec), w_s)
                if ov > 0.0:
                    max_overlap_frac = max(max_overlap_frac, ov / seg_dur)

        if is_g_singing or max_overlap_frac >= overlap_threshold or seg.segment_type == "singing":
            seg.segment_type = "singing"
            seg.skip_dub = True
            seg.lock_reason = "singing_detected"
            seg.speaker_label = "LOCKED"
            seg.translated_text = ""
            seg.syllable_budget = 0
            seg.status = "locked"
    return segments


def merge_contiguous_dialogue_segments(
    segments: list[SegmentRecord],
    target_language: str = "hi",
    max_gap_sec: float = 0.35,
    max_merged_dur_sec: float = 14.0,
) -> list[SegmentRecord]:
    """
    Merge fragmented consecutive unlocked dialogue segments ONLY when speaker_label matches
    AND verified gender matches identically (guarding rapid <1.5s back-and-forth exchanges
    where male/female speakers alternate quickly).
    """
    if len(segments) <= 1:
        return segments

    ordered = sorted(segments, key=lambda s: (float(s.chunk_start_sec), int(s.segment_index)))
    merged: list[SegmentRecord] = []

    for seg in ordered:
        gap = (float(seg.chunk_start_sec) - float(merged[-1].chunk_end_sec)) if merged else 999.0
        same_gender = (
            bool(seg.gender)
            and bool(merged[-1].gender)
            and seg.gender == merged[-1].gender
        ) if merged else False
        if (
            merged
            and not seg.skip_dub
            and not merged[-1].skip_dub
            and seg.segment_type == "dialogue"
            and merged[-1].segment_type == "dialogue"
            and seg.speaker_label == merged[-1].speaker_label
            and seg.speaker_label != "LOCKED"
            and same_gender
            and gap < max_gap_sec
            and (float(seg.chunk_end_sec) - float(merged[-1].chunk_start_sec)) <= max_merged_dur_sec
        ):
            prev = merged[-1]
            prev.end_sec = max(float(prev.end_sec), float(seg.end_sec))
            prev.chunk_end_sec = max(float(prev.chunk_end_sec), float(seg.chunk_end_sec))
            if seg.source_text.strip():
                prev.source_text = (
                    f"{prev.source_text.strip()} {seg.source_text.strip()}".strip()
                    if prev.source_text.strip()
                    else seg.source_text.strip()
                )
            if seg.translated_text.strip():
                prev.translated_text = (
                    f"{prev.translated_text.strip()} {seg.translated_text.strip()}".strip()
                    if prev.translated_text.strip()
                    else seg.translated_text.strip()
                )
            prev.intensity = max(float(prev.intensity), float(seg.intensity))
            prev.source_rms_db = max(float(prev.source_rms_db), float(seg.source_rms_db))
            prev.syllable_budget = estimate_syllable_budget(
                max(0.25, float(prev.end_sec) - float(prev.start_sec)),
                target_language,
            )
            if prev.status == "gemini_cinema_done" and not prev.translated_text:
                prev.status = "transcribed"
        else:
            merged.append(seg)

    for idx, seg in enumerate(merged):
        seg.segment_index = idx
    return merged


class _GeminiCinemaChunkResponse(BaseModel):
    """Batch response from multimodal Gemini Cinema Audio analysis."""

    segments: list[_GeminiCinemaLine] = Field(default_factory=list)


class _GeminiTranscriptOnlyLine(BaseModel):
    """Grounded transcription-only Gemini output (never translated target text)."""

    segment_id: str = Field(description="Exact segment_id from requested time windows")
    source_text: str = Field(
        default="",
        description="Exact verbatim spoken words ONLY in source_language (keeping natural English loanwords).",
    )
    detected_lang: str = Field(default="te", description="ISO 639-1 2-letter spoken language code")
    speaker_id: str = Field(default="SPEAKER_00", description="Speaker turn identifier")
    gender: str = Field(default="male", description="Verified biological voice gender: male or female")
    is_singing: bool = Field(
        default=False,
        description="True ONLY for sung lyrics, chorus, or title songs; return empty source_text.",
    )
    emotion: str = Field(
        default="neutral",
        description="One of: angry, shouting, playful, romantic, pleading, tense, sarcastic, neutral",
    )
    intensity: float = Field(default=0.55, ge=0.1, le=2.0, description="Vocal delivery intensity")


class _GeminiTranscriptOnlyResponse(BaseModel):
    """Grounded transcription-only batch response."""

    segments: list[_GeminiTranscriptOnlyLine] = Field(default_factory=list)


def _encode_pcm_wav_bytes(audio_16k: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    clipped = np.clip(audio_16k, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _describe_whisper_model_size(model_dir: Path) -> str:
    """Resolve concrete Whisper model size label (tiny/base/small/medium/large-v3) from dir/config/bytes."""
    name_low = model_dir.name.lower()
    for tag in ("large-v3-turbo", "large-v3", "large-v2", "medium", "small", "base", "tiny"):
        if tag in name_low:
            return tag
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            layers = int(cfg.get("decoder_layers") or cfg.get("num_layers") or 0)
            n_mels = int(cfg.get("num_mel_bins") or cfg.get("n_mels") or 80)
            if layers == 4:
                return "large-v3-turbo" if n_mels >= 128 else "tiny"
            if layers == 6:
                return "base"
            if layers == 12:
                return "small"
            if layers == 24:
                return "medium"
            if layers >= 32:
                return "large-v3" if n_mels >= 128 else "large-v2"
        except Exception:
            pass
    bin_path = model_dir / "model.bin"
    if bin_path.exists():
        size_mb = bin_path.stat().st_size / (1024.0 * 1024.0)
        if size_mb < 65.0:
            return "tiny"
        if size_mb < 140.0:
            return "base"
        if size_mb < 620.0:
            return "small"
        if size_mb < 1600.0:
            return "medium"
        return "large-v3"
    return model_dir.name


class ASREngine:
    """
    Runs CTranslate2-accelerated faster-whisper (int8, vad_filter=False) and
    loop-free IndicConformer-600M-ONNX CTC strictly on unlocked dialogue segments.
    """

    _MODEL_LOCK = threading.Lock()
    _MODEL_CACHE: dict[tuple[str, str, str], Any] = {}

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings
        self.speaker_bank = SpeakerBankBuilder(settings)
        self.indic_asr = IndicConformerASR(settings)

    def _get_model(self, asr_mode: str = "whisper_large_v3") -> tuple[Any, str]:
        if not HAS_FASTER_WHISPER:
            raise RuntimeError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            )
        model_dir = (
            self.settings.whisper_small_dir
            if asr_mode == "fast_small" and (self.settings.whisper_small_dir / "model.bin").exists()
            else self.settings.whisper_model_dir
        )
        if not (model_dir / "model.bin").exists():
            raise FileNotFoundError(
                f"Whisper CTranslate2 model not found in {model_dir}. "
                "Run: python scripts/download_models.py --preset minimal"
            )

        device = "cpu"
        compute_type = self.settings.whisper_compute_type
        size_label = _describe_whisper_model_size(model_dir)
        key = (str(model_dir.resolve()), device, compute_type)
        with self._MODEL_LOCK:
            if key not in self._MODEL_CACHE:
                logger.info("Loading faster-whisper (%s) INT8 from %s", size_label, model_dir)
                self._MODEL_CACHE[key] = WhisperModel(
                    str(model_dir),
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=self.settings.cpu_threads,
                    local_files_only=True,
                )
            return self._MODEL_CACHE[key], f"faster-whisper:{size_label}:{compute_type}"

    def analyze_chunk_cinema_gemini(
        self,
        dialogue_wav_path: Path,
        segments: list[SegmentRecord],
        source_language: str,
        target_language: str,
        api_key: str,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
        timeout_ms: int = 180_000,
    ) -> dict[str, _GeminiCinemaLine]:
        """
        Optional AI Studio Multimodal Cinema Audio Mode:
        Sends the clean separated dialogue.wav stem to Gemini to extract transcript,
        cinematic idiomatic translation, speaker gender, and delivery emotion in one pass.
        Returns {} cleanly on any error so local Whisper+IndicTrans2 takes over seamlessly.
        """
        clean_key = clean_gemini_api_key(api_key)
        if not clean_key or not segments or not dialogue_wav_path.exists():
            return {}
        try:
            from google import genai  # noqa: F401
            from google.genai import types
        except ImportError:
            return {}

        pcm, sr = read_wav_float32(dialogue_wav_path)
        mono_16k = resample_mono(to_mono(pcm), sr, 16000)
        wav_bytes = _encode_pcm_wav_bytes(mono_16k, 16000)
        if len(wav_bytes) > 19_000_000:
            logger.warning("dialogue.wav exceeds 19MB inline limit; falling back cleanly.")
            return {}

        cue_windows = [
            {
                "segment_id": s.id,
                "start_sec": round(s.chunk_start_sec, 2),
                "end_sec": round(s.chunk_end_sec, 2),
                "max_words": max(2, int(3.8 * max(0.4, s.chunk_end_sec - s.chunk_start_sec))),
                "speaker_hint": s.speaker_label,
            }
            for s in segments
        ]
        src_hint = (
            "auto-detected mixed speech"
            if source_language in ("", "auto", None)
            else LANGUAGE_LABELS.get(normalize_whisper_language(source_language), source_language)
        )
        tgt_label = LANGUAGE_LABELS.get(normalize_whisper_language(target_language), target_language)

        prompt_text = (
            f"Source audio cues ({src_hint}) -> Target dubbing language ({tgt_label}):\n"
            + json.dumps(cue_windows, ensure_ascii=False)
        )
        system_instruction = (
            f"You are an expert cinema dubbing director analyzing a clean movie dialogue stem.\n"
            f"For EVERY segment_id in the cue windows:\n"
            f"1. Listen directly to the exact time window [start_sec, end_sec] in the WAV audio.\n"
            f"2. Mark ONLY genuine sung lyrics, chorus, or title songs as is_singing=true and leave translated_text empty. "
            f"Do NOT mark spoken dialogue right before a song as is_singing.\n"
            f"3. For spoken lines, transcribe word-accurately in source_text keeping English movie loanwords naturally.\n"
            f"4. Write translated_text as concise, cultural, idiomatic spoken {tgt_label} strictly in native target script "
            f"(for Hindi use pure Devanagari Unicode only—like लव लेटर, लीव लेटर, पैन-इंडिया, प्रॉब्लम; NEVER Romanized Hinglish or '(en)'/'In' markers). "
            f"Stay strictly within `max_words` (2.2-3.8 words/sec, NEVER > 4.2 words/sec), keep syllable count within +/- 15%, "
            f"and retain the core verb/object punchline without filler repetition.\n"
            f"5. Verify biological vocal gender ('male' or 'female' strictly from vocal-tract formants, ignoring high shouting F0) "
            f"and assign distinct speaker_id labels to different characters (NEVER share a speaker_id across male and female characters or distinct male voices).\n"
            f"6. Classify emotion from {list(VALID_EMOTIONS)} and vocal intensity from 0.1 to 1.0."
        )

        chosen_model = (gemini_model or DEFAULT_GEMINI_MODEL).strip()
        try:
            audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")

            def _run_cinema_audio(client: Any, target_model: str) -> Any:
                return client.models.generate_content(
                    model=target_model,
                    contents=[audio_part, prompt_text],
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=_GeminiCinemaChunkResponse,
                    ),
                )

            resp, used_model, _ = execute_gemini_generation(
                clean_key,
                chosen_model,
                _run_cinema_audio,
                settings=self.settings,
                timeout_ms=timeout_ms,
            )
            if used_model != chosen_model:
                logger.info("Gemini Cinema Audio failed over from %s to %s.", chosen_model, used_model)
            parsed = getattr(resp, "parsed", None)
            if isinstance(parsed, _GeminiCinemaChunkResponse):
                batch = parsed
            else:
                raw = (getattr(resp, "text", None) or "").strip()
                if not raw:
                    return {}
                batch = _GeminiCinemaChunkResponse.model_validate_json(raw)
        except Exception as exc:
            logger.warning("Gemini Cinema Audio pass failed (%s); falling back to offline ASR.", exc)
            return {}

        valid_ids = {s.id for s in segments}
        out: dict[str, _GeminiCinemaLine] = {}
        for item in batch.segments:
            if item.segment_id in valid_ids and (item.source_text.strip() or item.is_singing):
                out[item.segment_id] = item
        return out

    def refine_chunk_transcripts_gemini(
        self,
        dialogue_wav_path: Path,
        segments: list[SegmentRecord],
        source_language: str,
        target_language: str,
        api_key: str,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
        timeout_ms: int = 180_000,
    ) -> dict[str, _GeminiTranscriptOnlyLine]:
        """
        v2.4 Grounded Transcription-Only Gemini Refiner:
        Receives ONLY clean stage1_dialogue.wav + Whisper's verbatim drafts and refines
        verbatim source-language words (preserving English loanwords). Strictly forbidden
        from translating to target_language or inventing dramatic thriller lines.
        """
        clean_key = clean_gemini_api_key(api_key)
        if not clean_key or not segments or not dialogue_wav_path.exists():
            return {}
        try:
            from google import genai  # noqa: F401
            from google.genai import types
        except ImportError:
            return {}

        pcm, sr = read_wav_float32(dialogue_wav_path)
        mono_16k = resample_mono(to_mono(pcm), sr, 16000)
        wav_bytes = _encode_pcm_wav_bytes(mono_16k, 16000)
        if len(wav_bytes) > 19_000_000:
            logger.warning("dialogue.wav exceeds 19MB inline limit; keeping Whisper transcripts.")
            return {}

        cue_windows = [
            {
                "segment_id": s.id,
                "start_sec": round(s.chunk_start_sec, 2),
                "end_sec": round(s.chunk_end_sec, 2),
                "whisper_draft": s.source_text,
                "speaker_hint": s.speaker_label,
            }
            for s in segments
        ]
        src_code = (
            "auto"
            if source_language in ("", "auto", None)
            else normalize_whisper_language(source_language)
        )
        src_hint = (
            "auto-detected original spoken language"
            if src_code == "auto"
            else LANGUAGE_LABELS.get(src_code, src_code)
        )
        tgt_hint = LANGUAGE_LABELS.get(normalize_whisper_language(target_language), target_language)

        prompt_text = (
            f"TRANSCRIPTION-ONLY PASS ({src_hint}). Refine verbatim `source_text` using clean dialogue WAV + whisper_draft:\n"
            + json.dumps(cue_windows, ensure_ascii=False)
        )
        system_instruction = (
            f"You are a precision cinema stenographer.\n"
            f"CRITICAL RULES (TRANSCRIPTION-ONLY):\n"
            f"1. Listen ONLY to the exact [start_sec, end_sec] slice in the clean dialogue WAV alongside whisper_draft.\n"
            f"2. Output `source_text` strictly in the ORIGINAL spoken language ({src_hint}), preserving natural spoken "
            f"English loanwords verbatim (e.g., love letter, leave letter, Pan-India, madam, sorry, tension).\n"
            f"3. FORBIDDEN: NEVER translate into {tgt_hint} or any other language. NEVER invent dramatic/action/thriller lines.\n"
            f"4. If speech in a slice is unclear, return `whisper_draft` verbatim; if silence or music/singing only, set `is_singing=true` and `source_text=''`.\n"
            f"5. Verify vocal gender ('male' or 'female' from vocal-tract formants, never pitch spikes), distinct character speaker_id, emotion from {list(VALID_EMOTIONS)}, and intensity (0.1-1.0)."
        )

        chosen_model = (gemini_model or DEFAULT_GEMINI_MODEL).strip()
        try:
            audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")

            def _run_transcript_refine(client: Any, target_model: str) -> Any:
                return client.models.generate_content(
                    model=target_model,
                    contents=[audio_part, prompt_text],
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                        response_mime_type="application/json",
                        response_schema=_GeminiTranscriptOnlyResponse,
                    ),
                )

            resp, used_model, _ = execute_gemini_generation(
                clean_key,
                chosen_model,
                _run_transcript_refine,
                settings=self.settings,
                timeout_ms=timeout_ms,
            )
            if used_model != chosen_model:
                logger.info("Gemini transcript refiner failed over from %s to %s.", chosen_model, used_model)
            parsed = getattr(resp, "parsed", None)
            if isinstance(parsed, _GeminiTranscriptOnlyResponse):
                batch = parsed
            else:
                raw = (getattr(resp, "text", None) or "").strip()
                if not raw:
                    return {}
                batch = _GeminiTranscriptOnlyResponse.model_validate_json(raw)
        except Exception as exc:
            logger.warning("Gemini transcript refiner failed (%s); keeping Whisper grounded ASR.", exc)
            return {}

        valid_ids = {s.id for s in segments}
        out: dict[str, _GeminiTranscriptOnlyLine] = {}
        for item in batch.segments:
            if item.segment_id in valid_ids:
                out[item.segment_id] = item
        return out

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

    @staticmethod
    def _remote_worker_has_whisper_large_v3(remote_client: RemoteWorkerClient) -> bool:
        try:
            health = remote_client.health_check()
            caps = health.get("capabilities") or []
            return "whisper_large_v3" in caps or bool(health.get("cuda_available"))
        except Exception:
            return False

    @staticmethod
    def _remote_worker_has_indic_flex(remote_client: RemoteWorkerClient) -> bool:
        try:
            health = remote_client.health_check()
            caps = health.get("capabilities") or []
            return (
                "indic-transcribe-flex" in caps
                or "indic_conformer" in caps
                or bool(health.get("indic_conformer_loaded"))
            )
        except Exception:
            return False

    def _run_hardened_whisper(
        self,
        model: Any,
        padded_16k: np.ndarray,
        language: str | None,
        beam_size: int,
        initial_prompt: str | None,
        temperature: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8),
        chunk_base: float = 0.0,
        ctx_s: float = 0.0,
    ) -> tuple[str, list[dict[str, Any]], Any, float, float, float]:
        """Run anti-loop faster-whisper decoding (`task=transcribe`, repetition_penalty=1.15, no_repeat_ngram_size=3)."""
        wh_segments, info = model.transcribe(
            padded_16k,
            language=language,
            task="transcribe",
            beam_size=beam_size,
            vad_filter=False,  # Gate 3 / Stage 2 Silero VAD + singing wall already filtered segments
            word_timestamps=True,
            condition_on_previous_text=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            temperature=temperature,
            no_speech_threshold=0.60,
            compression_ratio_threshold=2.0,
            log_prob_threshold=-1.2,
            initial_prompt=initial_prompt,
            without_timestamps=False,
        )
        collected_texts: list[str] = []
        seg_words: list[dict[str, Any]] = []
        seg_logprobs: list[float] = []
        seg_noprobs: list[float] = []
        seg_comp_ratios: list[float] = []
        for wseg in wh_segments:
            txt = (wseg.text or "").strip()
            if txt:
                collected_texts.append(txt)
            seg_logprobs.append(float(getattr(wseg, "avg_logprob", -0.35)))
            seg_noprobs.append(float(getattr(wseg, "no_speech_prob", 0.05)))
            seg_comp_ratios.append(float(getattr(wseg, "compression_ratio", 1.0)))
            if getattr(wseg, "words", None):
                for w in wseg.words:
                    w_start = max(chunk_base, chunk_base + ctx_s + float(w.start))
                    w_end = max(w_start, chunk_base + ctx_s + float(w.end))
                    seg_words.append(
                        {
                            "word": w.word,
                            "start_sec": round(w_start, 3),
                            "end_sec": round(w_end, 3),
                            "probability": round(float(getattr(w, "probability", 0.0)), 3),
                        }
                    )
        text = " ".join(collected_texts).strip()
        avg_lp = float(np.mean(seg_logprobs)) if seg_logprobs else -0.35
        nsp = float(np.max(seg_noprobs)) if seg_noprobs else 0.0
        comp_r = float(np.max(seg_comp_ratios)) if seg_comp_ratios else 1.0
        return text, seg_words, info, avg_lp, nsp, comp_r

    @staticmethod
    def _run_remote_asr_slice(
        remote_client: RemoteWorkerClient,
        padded_16k: np.ndarray,
        slice_wav: Path,
        language: str,
        initial_prompt: str,
        beam_size: int,
        chunk_base: float,
        ctx_s: float,
        default_backend: str,
    ) -> tuple[str, list[dict[str, Any]], float, float, float, str, str, float]:
        """Dispatch single slice to remote T4 ASR worker and normalize word timestamps."""
        slice_wav.write_bytes(_encode_pcm_wav_bytes(padded_16k, 16000))
        try:
            rem = remote_client.transcribe_audio(
                audio_wav=slice_wav,
                source_language=language,
                initial_prompt=initial_prompt,
                beam_size=beam_size,
            )
            rem_txt = str(rem.get("text") or "").strip()
            seg_words: list[dict[str, Any]] = []
            seg_logprobs: list[float] = []
            seg_noprobs: list[float] = []
            seg_comp_ratios: list[float] = []
            for rseg in rem.get("segments") or []:
                if "avg_logprob" in rseg:
                    seg_logprobs.append(float(rseg["avg_logprob"]))
                if "no_speech_prob" in rseg:
                    seg_noprobs.append(float(rseg["no_speech_prob"]))
                if "compression_ratio" in rseg:
                    seg_comp_ratios.append(float(rseg["compression_ratio"]))
                for w in rseg.get("words") or []:
                    ws_rel = float(w.get("start_sec", w.get("start", 0.0)))
                    we_rel = float(w.get("end_sec", w.get("end", ws_rel)))
                    w_abs_s = max(chunk_base, chunk_base + ctx_s + ws_rel)
                    w_abs_e = max(w_abs_s, chunk_base + ctx_s + we_rel)
                    seg_words.append(
                        {
                            "word": w.get("word", ""),
                            "start_sec": round(w_abs_s, 3),
                            "end_sec": round(w_abs_e, 3),
                            "probability": round(float(w.get("probability", w.get("prob", 0.9))), 3),
                        }
                    )
            det_lang_val = normalize_whisper_language(rem.get("language") or language)
            det_prob = float(rem.get("language_probability", 0.95))
            backend = str(rem.get("backend") or default_backend)
            avg_lp = float(np.mean(seg_logprobs)) if seg_logprobs else -0.35
            nsp = float(np.max(seg_noprobs)) if seg_noprobs else 0.0
            comp_r = float(np.max(seg_comp_ratios)) if seg_comp_ratios else 1.0
            return rem_txt, seg_words, avg_lp, nsp, comp_r, backend, det_lang_val, det_prob
        finally:
            slice_wav.unlink(missing_ok=True)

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
        asr_mode: str = "whisper_large_v3",
        remote_worker_url: str | None = None,
    ) -> ASRChunkResult:
        """
        v2.4.1 Grounded Stage 4 Source ASR (All Languages):
        - Decouples verbatim source transcription from target translation permanently.
        - Routes Indic-22 languages to loop-free CTC (`IndicConformer-600M-ONNX` or T4 `indic-transcribe-flex`),
          and global languages / rescues to hardened `faster-whisper` (`task=transcribe`,
          `repetition_penalty=1.15`, `no_repeat_ngram_size=3`, full temperature retry ladder).
        - Runs secondary rescue chain on active speech (`>-32 dBFS`) so Stage 2 cues are never silently dropped.
        - Guards word-level onset refinement with `not hallucination_warning and abs(first_w_s - orig_s) <= 0.45s`.
        - Optionally refines verbatim source tokens via Transcription-Only Gemini, preserving a 1:1 raw Stage 2->4 map.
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

        pcm, sr = read_wav_float32(Path(chunk.dialogue_stem_path))
        dlg_16k = resample_mono(to_mono(pcm), sr, 16000)
        chunk_dur_sec = len(dlg_16k) / 16000.0

        concrete_src = (
            None
            if source_language in ("", "auto", None)
            else normalize_whisper_language(source_language)
        )
        lang_hint: str | None = concrete_src
        indic_lang = normalize_indic_language(concrete_src) if concrete_src else ""
        spk_gender_map = {s.speaker_label: s.gender for s in speakers}

        # Check T4 Worker `/health` for `indic-transcribe-flex` and/or `whisper_large_v3`
        remote_whisper_client: RemoteWorkerClient | None = None
        remote_indic_client: RemoteWorkerClient | None = None
        if remote_worker_url and asr_mode in ("whisper_large_v3", "gemini_cinema"):
            try:
                cand_client = RemoteWorkerClient(str(remote_worker_url))
                if concrete_src and is_indic_22_language(concrete_src) and self._remote_worker_has_indic_flex(cand_client):
                    remote_indic_client = cand_client
                if self._remote_worker_has_whisper_large_v3(cand_client):
                    remote_whisper_client = cand_client
            except Exception:
                remote_whisper_client = None
                remote_indic_client = None

        local_indic_ok = self.indic_asr.is_available_local()
        use_indic_primary = bool(
            concrete_src
            and is_indic_22_language(concrete_src)
            and asr_mode != "fast_small"
            and (remote_indic_client is not None or local_indic_ok)
        )

        model: Any = None
        local_whisper_backend = "faster-whisper:unavailable:int8"
        if use_indic_primary:
            try:
                model, local_whisper_backend = self._get_model(asr_mode)
            except FileNotFoundError:
                model = None
        else:
            model, local_whisper_backend = self._get_model(asr_mode)

        backend_name = f"indic-conformer-600m-onnx:{indic_lang}" if use_indic_primary else local_whisper_backend

        codemix_prompt = build_indic_codemixed_prompt(concrete_src)
        beam_n = 5 if asr_mode in ("whisper_large_v3", "gemini_cinema") else 3
        lang_votes: dict[str, float] = {}
        words_by_segment: dict[str, list[dict[str, Any]]] = {}
        segment_metrics: dict[str, dict[str, Any]] = {}

        total_dlg = len(dialogue_segs)
        tmp_asr_dir = (
            (job_workspace / "asr" / "tmp_slices") if job_workspace is not None else None
        )
        if (remote_whisper_client is not None or remote_indic_client is not None) and tmp_asr_dir is not None:
            tmp_asr_dir.mkdir(parents=True, exist_ok=True)

        # Stage 4A: Primary grounded transcription on every clean Stage 2 dialogue slice (+-80ms context)
        seg_ctx_meta: dict[str, dict[str, Any]] = {}
        for seg_pos, seg in enumerate(dialogue_segs):
            if progress_callback is not None:
                progress_callback(seg_pos + 1, total_dlg, seg.speaker_label)
            orig_cs = float(seg.chunk_start_sec)
            orig_ce = float(seg.chunk_end_sec)
            orig_s = float(seg.start_sec)
            orig_e = float(seg.end_sec)
            chunk_base = orig_s - orig_cs

            audio_slice = slice_audio(dlg_16k, 16000, orig_cs, orig_ce)
            if audio_slice.size < 1600:
                continue

            # Measure active RMS of the dialogue slice directly for low-RMS silence guard
            pk_amp = float(np.max(np.abs(audio_slice)))
            act_samples = audio_slice[np.abs(audio_slice) >= max(1e-5, pk_amp * 0.08)]
            act_rms = float(np.sqrt(np.mean(act_samples * act_samples) + 1e-12)) if act_samples.size else 1e-5
            seg_rms_db = round(20.0 * math.log10(max(act_rms, 1e-5)), 2)

            ctx_s = max(0.0, orig_cs - 0.08)
            ctx_e = min(chunk_dur_sec, orig_ce + 0.08)
            padded = slice_audio(dlg_16k, 16000, ctx_s, ctx_e).astype(np.float32)
            if padded.size < 3200:
                padded = np.pad(padded, (0, 3200 - padded.size), mode="constant").astype(np.float32)

            spk_prior_gender = spk_gender_map.get(seg.speaker_label, "unknown")
            seg_transcribe_lang = lang_hint
            locked_secondary = False
            seg_dur = max(0.0, orig_ce - orig_cs)

            if concrete_src is not None and dub_only_source_lang and seg_dur >= 0.75 and model is not None:
                det_raw, det_lang_prob, _ = model.detect_language(audio=padded)
                seg_det_norm = normalize_whisper_language(det_raw)
                # Guard Indic small-model lang-ID noise while honoring genuine English/foreign locking
                lock_thresh = (0.85 if seg_det_norm == "en" else 0.90) if is_indic_22_language(concrete_src) else 0.68
                if seg_det_norm != concrete_src and float(det_lang_prob) >= lock_thresh:
                    locked_secondary = True
                    seg.detected_lang = seg_det_norm
                    seg.skip_dub = True
                    seg.lock_reason = "secondary_language_locked"
                    seg.syllable_budget = 0
                    seg.status = "locked"
                    seg_transcribe_lang = seg_det_norm
                else:
                    seg.detected_lang = concrete_src

            used_indic_primary = False
            seg_backend = local_whisper_backend
            primary_text = ""
            seg_words: list[dict[str, Any]] = []
            det_prob = 0.92
            info = None
            avg_logprob = -0.35
            no_speech_prob = 0.0
            comp_ratio = 1.0

            # 1) Primary ASR Dispatch (IndicConformer ONNX CTC for Indic-22; hardened Whisper for global/fast_small)
            if not locked_secondary and use_indic_primary:
                if remote_indic_client is not None and tmp_asr_dir is not None:
                    try:
                        (
                            primary_text,
                            seg_words,
                            avg_logprob,
                            no_speech_prob,
                            comp_ratio,
                            seg_backend,
                            det_val,
                            det_prob,
                        ) = self._run_remote_asr_slice(
                            remote_indic_client,
                            padded,
                            tmp_asr_dir / f"{seg.id}_indic.wav",
                            indic_lang,
                            codemix_prompt,
                            beam_n,
                            chunk_base,
                            ctx_s,
                            f"t4:indic-transcribe-flex:{indic_lang}",
                        )
                        seg.detected_lang = det_val
                        used_indic_primary = True
                    except Exception as exc:
                        logger.debug("Remote T4 Indic ASR fallback: %s", exc)

                if not used_indic_primary and local_indic_ok:
                    try:
                        ind_res = self.indic_asr.transcribe_slice(
                            padded,
                            language=indic_lang,
                            offset_sec=max(0.0, chunk_base + ctx_s),
                            auto_download=False,
                        )
                        primary_text = ind_res.text
                        seg_words = list(ind_res.words)
                        avg_logprob = float(ind_res.avg_logprob)
                        no_speech_prob = float(ind_res.no_speech_prob)
                        comp_ratio = 1.0
                        seg_backend = ind_res.backend
                        seg.detected_lang = ind_res.language
                        det_prob = 0.96
                        used_indic_primary = True
                    except Exception as exc:
                        logger.warning("Local IndicConformer fallback to Whisper on %s: %s", seg.id, exc)

            if not used_indic_primary:
                used_remote_wh = False
                if remote_whisper_client is not None and tmp_asr_dir is not None and not locked_secondary:
                    try:
                        (
                            primary_text,
                            seg_words,
                            avg_logprob,
                            no_speech_prob,
                            comp_ratio,
                            seg_backend,
                            det_val,
                            det_prob,
                        ) = self._run_remote_asr_slice(
                            remote_whisper_client,
                            padded,
                            tmp_asr_dir / f"{seg.id}.wav",
                            seg_transcribe_lang or "auto",
                            codemix_prompt,
                            beam_n,
                            chunk_base,
                            ctx_s,
                            "t4:faster-whisper-large-v3:fp16",
                        )
                        seg.detected_lang = det_val
                        used_remote_wh = True
                    except Exception as exc:
                        logger.debug("Remote T4 ASR fallback to local Whisper: %s", exc)

                if not used_remote_wh and model is not None:
                    (
                        primary_text,
                        seg_words,
                        info,
                        avg_logprob,
                        no_speech_prob,
                        comp_ratio,
                    ) = self._run_hardened_whisper(
                        model=model,
                        padded_16k=padded,
                        language=seg_transcribe_lang,
                        beam_size=2 if locked_secondary else beam_n,
                        initial_prompt=codemix_prompt if (codemix_prompt and not locked_secondary) else None,
                        temperature=(0.0, 0.2, 0.4, 0.6, 0.8),
                        chunk_base=chunk_base,
                        ctx_s=ctx_s,
                    )
                    seg_backend = local_whisper_backend

            det_lang = normalize_whisper_language(
                seg.detected_lang or (getattr(info, "language", None) if info else None) or (lang_hint or "en")
            )
            if info is not None:
                det_prob = float(getattr(info, "language_probability", 0.9))

            # 2) Validate primary ASR BEFORE applying word-level timestamp refinement
            v_prim = validate_asr_segment(
                primary_text,
                source_language=concrete_src or det_lang,
                duration_sec=max(0.25, orig_e - orig_s),
                active_rms_db=seg_rms_db,
                no_speech_prob=no_speech_prob,
                compression_ratio=comp_ratio,
                whisper_draft_text=primary_text,
                target_language=target_language,
            )
            final_text = "" if (not v_prim.is_valid and v_prim.action == "drop_silence") else primary_text
            hallucination_warn = v_prim.hallucination_warning
            warning_reason = v_prim.warning_reason

            # 3) Active-speech Secondary Rescue Chain (`rms > -32 dBFS` never silently dropped!)
            if not locked_secondary and seg_rms_db > -32.0 and (not final_text or not v_prim.is_valid):
                rescue_text = ""
                rescue_words: list[dict[str, Any]] = []
                rescue_lp = avg_logprob
                rescue_nsp = no_speech_prob
                rescue_comp = comp_ratio
                rescue_backend = seg_backend
                try:
                    if used_indic_primary and model is not None:
                        (
                            rescue_text,
                            rescue_words,
                            _,
                            rescue_lp,
                            rescue_nsp,
                            rescue_comp,
                        ) = self._run_hardened_whisper(
                            model=model,
                            padded_16k=padded,
                            language=seg_transcribe_lang,
                            beam_size=beam_n,
                            initial_prompt=codemix_prompt,
                            temperature=(0.4, 0.6, 0.8),
                            chunk_base=chunk_base,
                            ctx_s=ctx_s,
                        )
                        rescue_backend = f"{local_whisper_backend}+rescue"
                    elif (
                        not used_indic_primary
                        and concrete_src
                        and is_indic_22_language(concrete_src)
                        and local_indic_ok
                        and asr_mode != "fast_small"
                    ):
                        ind_res = self.indic_asr.transcribe_slice(
                            padded,
                            language=indic_lang,
                            offset_sec=max(0.0, chunk_base + ctx_s),
                            auto_download=False,
                        )
                        rescue_text = ind_res.text
                        rescue_words = list(ind_res.words)
                        rescue_lp = float(ind_res.avg_logprob)
                        rescue_nsp = float(ind_res.no_speech_prob)
                        rescue_comp = 1.0
                        rescue_backend = f"{ind_res.backend}+rescue"
                    elif model is not None:
                        (
                            rescue_text,
                            rescue_words,
                            _,
                            rescue_lp,
                            rescue_nsp,
                            rescue_comp,
                        ) = self._run_hardened_whisper(
                            model=model,
                            padded_16k=padded,
                            language=seg_transcribe_lang,
                            beam_size=beam_n,
                            initial_prompt=codemix_prompt,
                            temperature=(0.4, 0.6, 0.8),
                            chunk_base=chunk_base,
                            ctx_s=ctx_s,
                        )
                        rescue_backend = f"{local_whisper_backend}+retry"
                except Exception as exc:
                    logger.debug("ASR secondary rescue attempt skipped on %s: %s", seg.id, exc)

                if rescue_text:
                    v_res = validate_asr_segment(
                        rescue_text,
                        source_language=concrete_src or det_lang,
                        duration_sec=max(0.25, orig_e - orig_s),
                        active_rms_db=seg_rms_db,
                        no_speech_prob=rescue_nsp,
                        compression_ratio=rescue_comp,
                        whisper_draft_text=rescue_text,
                        target_language=target_language,
                    )
                    if v_res.is_valid:
                        final_text = rescue_text
                        seg_words = rescue_words
                        avg_logprob = rescue_lp
                        no_speech_prob = rescue_nsp
                        comp_ratio = rescue_comp
                        seg_backend = rescue_backend
                        hallucination_warn = False
                        warning_reason = ""
                    elif not v_prim.is_valid:
                        final_text = ""
                        seg_words = []
                        hallucination_warn = True
                        warning_reason = v_prim.warning_reason or v_res.warning_reason
                elif not v_prim.is_valid:
                    final_text = ""
                    seg_words = []

            # 4) Anchor-Guarded Onset & Offset Refinement (never let hallucinated words corrupt Stage 2 anchors)
            refined_start_s = orig_s
            refined_end_s = orig_e
            usable_words = [w for w in seg_words if str(w.get("word") or "").strip()]
            if (
                usable_words
                and not locked_secondary
                and not hallucination_warn
            ):
                first_w_s = min(float(w["start_sec"]) for w in usable_words)
                last_w_e = max(float(w["end_sec"]) for w in usable_words)
                if abs(first_w_s - orig_s) <= 0.45:
                    cand_rs = max(chunk_base, max(orig_s - 0.05, first_w_s))
                    cand_re = (
                        min(chunk_base + chunk_dur_sec, min(orig_e + 0.10, last_w_e))
                        if abs(last_w_e - orig_e) <= 0.45
                        else orig_e
                    )
                    if cand_re - cand_rs >= 0.20:
                        refined_start_s = round(cand_rs, 3)
                        refined_end_s = round(cand_re, 3)
                        seg.start_sec = refined_start_s
                        seg.end_sec = refined_end_s
                        seg.chunk_start_sec = round(max(0.0, refined_start_s - chunk_base), 3)
                        seg.chunk_end_sec = round(min(chunk_dur_sec, refined_end_s - chunk_base), 3)

            seg.detected_lang = det_lang
            seg.source_text = final_text
            # Stage 4 strictly leaves translated_text empty so Stage 5 always translates verified source_text
            seg.translated_text = ""

            is_true_silence = (seg_rms_db < -38.0 and no_speech_prob > 0.80) or (
                seg_rms_db <= -32.0 and not v_prim.is_valid and v_prim.action == "drop_silence"
            )
            if is_true_silence and not locked_secondary:
                seg.skip_dub = True
                seg.lock_reason = "silence_detected"
                seg.status = "locked"
                seg.syllable_budget = 0
            elif locked_secondary:
                seg.skip_dub = True
                seg.lock_reason = "secondary_language_locked"
                seg.status = "locked"
                seg.syllable_budget = 0
            else:
                seg.syllable_budget = estimate_syllable_budget(
                    max(0.25, seg.end_sec - seg.start_sec), target_language
                )
                seg.status = "transcribed"

            emo = analyze_segment_emotion(
                audio_slice,
                16000,
                source_text=final_text,
                speaker_gender=spk_prior_gender,
                source_language=det_lang,
                target_language=target_language,
            )
            seg.gender = emo.gender
            seg.emotion = emo.emotion
            seg.intensity = emo.intensity
            seg.source_rms_db = emo.source_rms_db
            seg.speaking_rate = emo.speaking_rate
            seg.delivery_style = emo.delivery_style

            if not seg.skip_dub:
                lang_votes[det_lang] = lang_votes.get(det_lang, 0.0) + det_prob * max(
                    0.2, seg.end_sec - seg.start_sec
                )

            words_by_segment[seg.id] = seg_words
            seg_ctx_meta[seg.id] = {
                "orig_start_s": round(orig_s, 3),
                "orig_end_s": round(orig_e, 3),
                "refined_start_s": round(refined_start_s, 3),
                "refined_end_s": round(refined_end_s, 3),
                "whisper_text": final_text,
                "active_rms_db": seg_rms_db,
                "avg_logprob": round(avg_logprob, 4),
                "no_speech_prob": round(no_speech_prob, 4),
                "compression_ratio": round(comp_ratio, 3),
                "asr_backend": seg_backend,
                "hallucination_warning": hallucination_warn,
                "warning_reason": warning_reason,
                "audio_slice": audio_slice,
                "spk_prior_gender": spk_prior_gender,
            }

        backend_counts: dict[str, int] = {}
        for m in seg_ctx_meta.values():
            b = str(m.get("asr_backend") or "")
            if b:
                backend_counts[b] = backend_counts.get(b, 0) + 1
        if backend_counts:
            backend_name = max(backend_counts.items(), key=lambda kv: kv[1])[0]

        # Stage 4B: Optional Grounded Gemini Transcription-Only Refiner (also third rescue tier on active speech)
        gemini_lines: dict[str, _GeminiTranscriptOnlyLine] = {}
        runtime_cfg = load_runtime_settings(self.settings)
        refine_candidates = [s for s in dialogue_segs if not s.skip_dub]
        if asr_mode == "gemini_cinema" and runtime_cfg.has_api_key and refine_candidates:
            if progress_callback is not None:
                progress_callback(total_dlg, total_dlg, "Gemini Grounded Verbatim Refiner")
            gemini_lines = self.refine_chunk_transcripts_gemini(
                dialogue_wav_path=Path(chunk.dialogue_stem_path),
                segments=refine_candidates,
                source_language=source_language,
                target_language=target_language,
                api_key=runtime_cfg.gemini_api_key,
                gemini_model=runtime_cfg.gemini_model,
            )

        if gemini_lines:
            backend_name = f"{backend_name}+gemini_transcript_refiner:{runtime_cfg.gemini_model}"
            for seg in refine_candidates:
                g_line = gemini_lines.get(seg.id)
                meta = seg_ctx_meta.get(seg.id, {})
                if g_line is None:
                    continue
                if getattr(g_line, "is_singing", False):
                    seg.segment_type = "singing"
                    seg.skip_dub = True
                    seg.lock_reason = "singing_detected"
                    seg.speaker_label = "LOCKED"
                    seg.source_text = ""
                    seg.translated_text = ""
                    seg.syllable_budget = 0
                    seg.status = "locked"
                    words_by_segment[seg.id] = []
                    continue

                whisper_text = str(meta.get("whisper_text") or seg.source_text)
                g_txt = (g_line.source_text or "").strip()
                eff_lang = normalize_whisper_language(g_line.detected_lang or seg.detected_lang or concrete_src or "en")
                v_gem = validate_asr_segment(
                    g_txt,
                    source_language=concrete_src or eff_lang,
                    duration_sec=max(0.25, seg.end_sec - seg.start_sec),
                    active_rms_db=float(meta.get("active_rms_db", -20.0)),
                    no_speech_prob=float(meta.get("no_speech_prob", 0.0)),
                    compression_ratio=float(meta.get("compression_ratio", 1.0)),
                    whisper_draft_text=whisper_text,
                    target_language=target_language,
                )
                if not g_txt or not v_gem.is_valid:
                    # Hallucination / script-mismatch detected -> keep grounded non-Gemini verbatim text
                    if not v_gem.is_valid:
                        logger.warning(
                            "Stage 4 hallucination guard rejected Gemini text on %s (%s); kept grounded draft.",
                            seg.id,
                            v_gem.warning_reason,
                        )
                        meta["hallucination_warning"] = True
                        meta["warning_reason"] = v_gem.warning_reason
                    seg.source_text = whisper_text
                    seg.translated_text = ""
                    seg.status = "transcribed"
                else:
                    seg.source_text = g_txt
                    seg.translated_text = ""
                    seg.status = "transcribed"
                    meta["asr_backend"] = f"{meta.get('asr_backend', backend_name)}+gemini_refiner"
                    meta["hallucination_warning"] = False
                    meta["warning_reason"] = ""
                    if g_line.speaker_id:
                        seg.speaker_label = g_line.speaker_id.strip()
                    g_gender = g_line.gender.strip().lower() if g_line.gender else ""
                    emo = analyze_segment_emotion(
                        meta.get("audio_slice", np.zeros(1600, dtype=np.float32)),
                        16000,
                        source_text=seg.source_text,
                        hint_emotion=g_line.emotion,
                        hint_intensity=float(g_line.intensity),
                        hint_gender=g_gender if g_gender in ("male", "female") else None,
                        speaker_gender=None if g_gender in ("male", "female") else meta.get("spk_prior_gender", "unknown"),
                        source_language=seg.detected_lang or eff_lang,
                        target_language=target_language,
                    )
                    seg.gender = emo.gender
                    seg.emotion = emo.emotion
                    seg.intensity = emo.intensity
                    seg.source_rms_db = emo.source_rms_db
                    seg.speaking_rate = emo.speaking_rate
                    seg.delivery_style = emo.delivery_style

        # Re-enforce YAMNet singing locks before snapping the 1:1 Stage 2->4 map
        singing_wins = (chunk.metadata or {}).get("singing_windows", [])
        segments = enforce_singing_locks(
            segments,
            singing_windows=singing_wins,
            gemini_lines=gemini_lines if gemini_lines else None,
        )

        # Build structured per-segment ASR telemetry BEFORE merging segments (strict 1:1 Stage 2 -> Stage 4 map)
        for seg in dialogue_segs:
            if seg.skip_dub or seg.segment_type != "dialogue":
                continue
            meta = seg_ctx_meta.get(seg.id, {})
            seg_words = words_by_segment.get(seg.id, [])
            segment_metrics[seg.id] = {
                "id": seg.id,
                "start_s": float(meta.get("orig_start_s", seg.start_sec)),
                "end_s": float(meta.get("orig_end_s", seg.end_sec)),
                "refined_start_s": float(meta.get("refined_start_s", seg.start_sec)),
                "refined_end_s": float(meta.get("refined_end_s", seg.end_sec)),
                "language": seg.detected_lang or (concrete_src or "en"),
                "source_text": seg.source_text,
                "active_rms_db": float(meta.get("active_rms_db", -20.0)),
                "words": [
                    {
                        "word": w.get("word", ""),
                        "start_s": float(w.get("start_sec", 0.0)),
                        "end_s": float(w.get("end_sec", 0.0)),
                        "prob": float(w.get("probability", 0.0)),
                    }
                    for w in seg_words
                ],
                "asr_backend": str(meta.get("asr_backend", backend_name)),
                "avg_logprob": float(meta.get("avg_logprob", -0.35)),
                "no_speech_prob": float(meta.get("no_speech_prob", 0.0)),
                "hallucination_warning": bool(meta.get("hallucination_warning", False)),
                "warning_reason": str(meta.get("warning_reason", "")),
            }

        raw_segment_metrics = {k: dict(v) for k, v in segment_metrics.items()}

        segments = merge_contiguous_dialogue_segments(
            segments,
            target_language=target_language,
            max_gap_sec=0.35,
        )
        # Synchronize segment_metrics with merged/locked segments cleanly
        merged_metrics: dict[str, dict[str, Any]] = {}
        surviving_ids = {s.id for s in segments if not s.skip_dub and s.segment_type == "dialogue"}
        for s in segments:
            if s.skip_dub or s.segment_type != "dialogue":
                continue
            m = segment_metrics.get(s.id)
            if m is not None:
                m_copy = dict(m)
                m_copy["refined_end_s"] = max(float(m_copy["refined_end_s"]), float(s.end_sec))
                m_copy["source_text"] = s.source_text
                merged_metrics[s.id] = m_copy
        # Collect words/warnings absorbed from merged child segments into parent preceding metrics
        for orig_id, om in segment_metrics.items():
            if orig_id in surviving_ids:
                continue
            for pm in merged_metrics.values():
                if pm["start_s"] <= om["start_s"] <= pm["refined_end_s"] + 0.40:
                    pm["words"] = list(pm["words"]) + list(om["words"])
                    pm["hallucination_warning"] = bool(pm["hallucination_warning"] or om["hallucination_warning"])
                    if om["warning_reason"] and not pm["warning_reason"]:
                        pm["warning_reason"] = om["warning_reason"]
                    break
        segment_metrics = merged_metrics

        if speakers:
            segments, updated_speakers = partition_speakers_by_gender(
                segments, list(speakers), job_id
            )
            if len(updated_speakers) != len(speakers):
                db.replace_speakers(job_id, updated_speakers)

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
            transcribed_count=sum(1 for s in segments if not s.skip_dub and s.source_text),
            words_by_segment=words_by_segment,
            backend=backend_name,
            segment_metrics=segment_metrics,
            raw_segment_metrics=raw_segment_metrics,
        )
