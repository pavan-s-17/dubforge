"""Milestone 2: faster-whisper INT8 ASR strictly on unlocked dialogue segments."""

from __future__ import annotations

import io
import json
import logging
import shutil
import tempfile
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, Field

from engine.config import DubForgeSettings
from engine.core.emotion_analyzer import VALID_EMOTIONS, analyze_segment_emotion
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


def build_indic_codemixed_prompt(source_language: str | None) -> str:
    """Build Whisper initial_prompt encouraging accurate Indic + English loanword spelling."""
    code = normalize_whisper_language(source_language) if source_language not in ("", "auto", None) else ""
    label = LANGUAGE_LABELS.get(code, "Indic")
    return (
        f"Natural {label} cinema dialogue with common English code-mixed words: "
        "love letter, leave letter, madam, sir, problem, case, police, tension, sorry, thank you."
    )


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
        asr_mode: str = "whisper_large_v3",
        remote_worker_url: str | None = None,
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

        pcm, sr = read_wav_float32(Path(chunk.dialogue_stem_path))
        dlg_16k = resample_mono(to_mono(pcm), sr, 16000)

        concrete_src = (
            None
            if source_language in ("", "auto", None)
            else normalize_whisper_language(source_language)
        )
        lang_hint: str | None = concrete_src
        spk_gender_map = {s.speaker_label: s.gender for s in speakers}

        # Optional Gemini Cinema Audio Mode (single multimodal pass: transcript + idiom translation + emotion + gender)
        gemini_lines: dict[str, _GeminiCinemaLine] = {}
        runtime_cfg = load_runtime_settings(self.settings)
        if asr_mode == "gemini_cinema" and runtime_cfg.has_api_key:
            if progress_callback is not None:
                progress_callback(1, max(1, len(dialogue_segs)), "Gemini Cinema Audio")
            gemini_lines = self.analyze_chunk_cinema_gemini(
                dialogue_wav_path=Path(chunk.dialogue_stem_path),
                segments=dialogue_segs,
                source_language=source_language,
                target_language=target_language,
                api_key=runtime_cfg.gemini_api_key,
                gemini_model=runtime_cfg.gemini_model,
            )

        # Remote T4 client for Whisper Large-v3 CUDA FP16 offload when configured
        remote_client: RemoteWorkerClient | None = None
        if remote_worker_url and asr_mode == "whisper_large_v3":
            try:
                remote_client = RemoteWorkerClient(str(remote_worker_url))
            except Exception:
                remote_client = None

        model, backend_name = self._get_model(asr_mode)
        if gemini_lines:
            backend_name = f"gemini_cinema:{runtime_cfg.gemini_model}"

        codemix_prompt = build_indic_codemixed_prompt(concrete_src)
        beam_n = 5 if asr_mode == "whisper_large_v3" else 3
        lang_votes: dict[str, float] = {}
        words_by_segment: dict[str, list[dict[str, Any]]] = {}
        pad_samples = int(0.15 * 16000)  # 150ms silence pad prevents clipped first/last phonemes

        total_dlg = len(dialogue_segs)
        prev_context_text = codemix_prompt
        tmp_asr_dir = (
            (job_workspace / "asr" / "tmp_slices") if job_workspace is not None else None
        )
        if remote_client is not None and tmp_asr_dir is not None:
            tmp_asr_dir.mkdir(parents=True, exist_ok=True)

        for seg_pos, seg in enumerate(dialogue_segs):
            if progress_callback is not None:
                progress_callback(seg_pos + 1, total_dlg, seg.speaker_label)
            audio_slice = slice_audio(
                dlg_16k, 16000, seg.chunk_start_sec, seg.chunk_end_sec
            )
            if audio_slice.size < 1600:
                continue

            g_line = gemini_lines.get(seg.id)
            spk_prior_gender = spk_gender_map.get(seg.speaker_label, "unknown")

            if g_line is not None:
                if getattr(g_line, "is_singing", False):
                    seg.segment_type = "singing"
                    seg.skip_dub = True
                    seg.lock_reason = "singing_detected"
                    seg.speaker_label = "LOCKED"
                    seg.translated_text = ""
                    seg.syllable_budget = 0
                    seg.status = "locked"
                    words_by_segment[seg.id] = []
                    continue

                det_lang = normalize_whisper_language(g_line.detected_lang or concrete_src or "en")
                locked_secondary = bool(
                    concrete_src is not None
                    and dub_only_source_lang
                    and det_lang != concrete_src
                    and (seg.chunk_end_sec - seg.chunk_start_sec) >= 0.65
                )
                seg.detected_lang = det_lang
                seg.source_text = g_line.source_text.strip()
                if g_line.speaker_id:
                    seg.speaker_label = g_line.speaker_id.strip()
                g_gender = g_line.gender.strip().lower() if g_line.gender else ""
                seg_words = []
                emo = analyze_segment_emotion(
                    audio_slice,
                    16000,
                    source_text=seg.source_text,
                    hint_emotion=g_line.emotion,
                    hint_intensity=float(g_line.intensity),
                    hint_gender=g_gender if g_gender in ("male", "female") else None,
                    speaker_gender=None if g_gender in ("male", "female") else spk_prior_gender,
                    source_language=det_lang,
                    target_language=target_language,
                )
                seg.gender = emo.gender
                seg.emotion = emo.emotion
                seg.intensity = emo.intensity
                seg.source_rms_db = emo.source_rms_db
                seg.speaking_rate = emo.speaking_rate
                seg.delivery_style = emo.delivery_style
                lang_votes[det_lang] = lang_votes.get(det_lang, 0.0) + max(0.2, seg.end_sec - seg.start_sec)

                if locked_secondary:
                    seg.skip_dub = True
                    seg.lock_reason = "secondary_language_locked"
                    seg.status = "locked"
                    seg.syllable_budget = 0
                else:
                    seg.translated_text = g_line.translated_text.strip()
                    seg.syllable_budget = estimate_syllable_budget(
                        max(0.25, seg.end_sec - seg.start_sec), target_language
                    )
                    seg.status = "gemini_cinema_done" if seg.translated_text else "transcribed"
                words_by_segment[seg.id] = seg_words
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

            # Optional free T4 Large-v3 offload for code-mixed cinema speech
            used_remote_asr = False
            collected_texts: list[str] = []
            seg_words = []
            det_prob = 0.92
            info = None

            if remote_client is not None and tmp_asr_dir is not None and not locked_secondary:
                slice_wav = tmp_asr_dir / f"{seg.id}.wav"
                try:
                    slice_wav.write_bytes(_encode_pcm_wav_bytes(padded, 16000))
                    rem = remote_client.transcribe_audio(
                        audio_wav=slice_wav,
                        source_language=seg_transcribe_lang or "auto",
                        initial_prompt=prev_context_text,
                        beam_size=beam_n,
                    )
                    rem_txt = str(rem.get("text") or "").strip()
                    if rem_txt:
                        collected_texts = [rem_txt]
                        for rseg in rem.get("segments") or []:
                            for w in rseg.get("words") or []:
                                seg_words.append(
                                    {
                                        "word": w.get("word", ""),
                                        "start_sec": round(max(0.0, float(w.get("start_sec", 0.0)) - 0.15 + seg.start_sec), 3),
                                        "end_sec": round(max(0.0, float(w.get("end_sec", 0.0)) - 0.15 + seg.start_sec), 3),
                                        "probability": float(w.get("probability", 0.9)),
                                    }
                                )
                        det_lang_val = normalize_whisper_language(rem.get("language") or seg_transcribe_lang or "en")
                        seg.detected_lang = det_lang_val
                        det_prob = float(rem.get("language_probability", 0.95))
                        backend_name = str(rem.get("backend") or "t4:faster-whisper-large-v3")
                        used_remote_asr = True
                except Exception as exc:
                    logger.debug("Remote T4 ASR fallback to local Whisper: %s", exc)
                finally:
                    slice_wav.unlink(missing_ok=True)

            if not used_remote_asr:
                wh_segments, info = model.transcribe(
                    padded,
                    language=seg_transcribe_lang,
                    beam_size=2 if locked_secondary else beam_n,
                    vad_filter=False,  # Gate 3 Silero VAD + singing lock already filtered segments
                    word_timestamps=True,
                    condition_on_previous_text=not locked_secondary,
                    initial_prompt=prev_context_text if not locked_secondary else None,
                    without_timestamps=False,
                )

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
            if full_text and not locked_secondary:
                prev_context_text = f"{codemix_prompt} {full_text[-120:]}"

            det_lang = normalize_whisper_language(
                seg.detected_lang or (getattr(info, "language", None) if info else None) or (lang_hint or "en")
            )
            if info is not None:
                det_prob = float(getattr(info, "language_probability", 0.9))
            lang_votes[det_lang] = lang_votes.get(det_lang, 0.0) + det_prob * max(
                0.2, seg.end_sec - seg.start_sec
            )

            emo = analyze_segment_emotion(
                audio_slice,
                16000,
                source_text=full_text,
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

        # Re-enforce YAMNet singing locks, merge contiguous same-speaker/same-gender turns (<0.35s),
        # and partition speaker IDs strictly by verified gender so cross-gender clusters never occur
        singing_wins = (chunk.metadata or {}).get("singing_windows", [])
        segments = enforce_singing_locks(
            segments,
            singing_windows=singing_wins,
            gemini_lines=gemini_lines if gemini_lines else None,
        )
        segments = merge_contiguous_dialogue_segments(
            segments,
            target_language=target_language,
            max_gap_sec=0.35,
        )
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
            transcribed_count=sum(1 for s in dialogue_segs if s.source_text),
            words_by_segment=words_by_segment,
            backend=backend_name,
        )
