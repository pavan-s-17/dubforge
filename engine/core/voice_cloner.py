"""Milestone 2/3: Kokoro-82M ONNX / Qwen3-TTS voice cloning, atempo lock, sidechain ducking & MP4 mux."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from kokoro_onnx import Kokoro

from engine.config import DubForgeSettings
from engine.core.emotion_analyzer import (
    build_indic_parler_description,
    detect_scene_acoustics,
    map_emotion_to_edge_tts_prosody,
    map_emotion_to_synthesis_controls,
)
from engine.core.voice_casting import ActorVoiceBank
from engine.core.media_utils import (
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.core.remote_worker import RemoteWorkerClient
from engine.db.database import ChunkRecord, DatabaseManager, SegmentRecord, SpeakerRecord

logger = logging.getLogger(__name__)


class VoiceClonerEngine(str, Enum):
    """Zero-cost permissive-license local & T4 emotional TTS engines."""

    INDIC_F5 = "ai4bharat/IndicF5"
    CHATTERBOX_HI = "chatterbox-multilingual-hi"
    INDIC_PARLER = "indic-parler-tts"
    EDGE_TTS_NEURAL = "edge-tts-neural"
    KOKORO_82M_ONNX = "kokoro-82m-onnx"
    QWEN3_TTS_06B = "qwen3-tts-0.6b"


def compute_orig_mix_mask(
    segments: Sequence[SegmentRecord],
    total_samples: int,
    sample_rate: int,
) -> np.ndarray:
    """
    Build per-sample blend mask `orig_weight` [0.0 .. 1.0] for the untouched original audio mix:
    - Keeps 1.0 across verified `singing`, `sfx`, `music`, and `secondary_language_locked` (`skip_dub=True`) windows.
    - Forces strict 0.0 across every active dubbed dialogue cue expanded asymmetrically by
      `[max(0, start - 0.12s), end + 0.48s]`, clamped at least `0.05s` before any immediately following
      locked cue so trailing English/source syllables never bleed back in.
    - Applies smooth 25 ms crossfade ramps (`np.linspace`) on all masked/unmasked transitions.
    """
    if total_samples <= 0 or sample_rate <= 0:
        return np.zeros((0, 1), dtype=np.float32)

    raw_mask = np.zeros(total_samples, dtype=np.float32)
    locked_segs = [s for s in segments if getattr(s, "skip_dub", False)]
    dialogue_segs = [
        s
        for s in segments
        if (not getattr(s, "skip_dub", False))
        and (getattr(s, "segment_type", "dialogue") == "dialogue")
    ]

    for seg in locked_segs:
        s_i = max(0, int(round(seg.chunk_start_sec * sample_rate)))
        e_i = min(total_samples, int(round(seg.chunk_end_sec * sample_rate)))
        if e_i > s_i:
            raw_mask[s_i:e_i] = 1.0

    for seg in dialogue_segs:
        m_start = max(0.0, seg.chunk_start_sec - 0.12)
        m_end = seg.chunk_end_sec + 0.48
        # Clamp strictly 0.05s before any immediately following locked singing/SFX/secondary-lang cue
        following = [
            lk.chunk_start_sec
            for lk in locked_segs
            if lk.chunk_start_sec >= (seg.chunk_end_sec - 0.02)
        ]
        if following:
            earliest_next = min(following)
            m_end = min(m_end, max(seg.chunk_start_sec, earliest_next - 0.05))
        s_m = max(0, int(round(m_start * sample_rate)))
        e_m = min(total_samples, int(round(m_end * sample_rate)))
        if e_m > s_m:
            raw_mask[s_m:e_m] = 0.0

    orig_weight = raw_mask.copy()
    fade_n = max(1, int(round(0.025 * sample_rate)))
    active = raw_mask > 0.5
    padded = np.concatenate(([False], active, [False]))
    starts = np.where((~padded[:-1]) & padded[1:])[0]
    ends = np.where(padded[:-1] & (~padded[1:]))[0]

    for rs, re_idx in zip(starts, ends):
        span = int(re_idx - rs)
        if span <= 4:
            orig_weight[rs:re_idx] = 0.0
            continue
        f = min(fade_n, span // 3)
        if f > 0:
            orig_weight[rs : rs + f] = np.linspace(0.0, 1.0, f, dtype=np.float32)
            orig_weight[re_idx - f : re_idx] = np.linspace(1.0, 0.0, f, dtype=np.float32)

    return orig_weight.reshape(-1, 1)


INDIC_LANGUAGE_CODES: frozenset[str] = frozenset(
    {"hi", "te", "kn", "ta", "ml", "bn", "mr", "gu", "pa", "or", "ur"}
)

_EDGE_TTS_VOICE_POOLS: dict[str, dict[str, str]] = {
    "hi": {"male": "hi-IN-MadhurNeural", "female": "hi-IN-SwaraNeural"},
    "te": {"male": "te-IN-MohanNeural", "female": "te-IN-ShrutiNeural"},
    "kn": {"male": "kn-IN-GaganNeural", "female": "kn-IN-SapnaNeural"},
    "ta": {"male": "ta-IN-ValluvarNeural", "female": "ta-IN-PallaviNeural"},
    "ml": {"male": "ml-IN-MidhunNeural", "female": "ml-IN-SobhanaNeural"},
    "bn": {"male": "bn-IN-BashkarNeural", "female": "bn-IN-TanishaaNeural"},
    "mr": {"male": "mr-IN-ManoharNeural", "female": "mr-IN-AarohiNeural"},
    "gu": {"male": "gu-IN-NiranjanNeural", "female": "gu-IN-DhwaniNeural"},
    "pa": {"male": "pa-IN-OjasNeural", "female": "pa-IN-VaaniNeural"},
    "ur": {"male": "ur-IN-SalmanNeural", "female": "ur-IN-GulNeural"},
}

_INDIC_SCRIPT_RE = re.compile(r"[\u0900-\u0D7F]")
_ESPEAK_LANG_TAG_RE = re.compile(r"\([a-z]{2,3}(?:-[a-z]{2,4})?\)")


def _contains_indic_script(text: str) -> bool:
    return bool(_INDIC_SCRIPT_RE.search(text or ""))


def _is_indic_target(target_language: str, text: str = "") -> bool:
    short = (target_language or "").strip().lower()[:2]
    return short in INDIC_LANGUAGE_CODES or _contains_indic_script(text)


def sanitize_dubbing_tts_text(text: str, target_language: str) -> str:
    """
    Remove leaked speaker labels, bracket tags, or spurious leading 'In ' prefixes
    from dubbed Indic lines before TTS synthesis.
    """
    clean = re.sub(r"\[SPEAKER_\d+\]|\[LOCKED\]", " ", text or "", flags=re.IGNORECASE)
    clean = _ESPEAK_LANG_TAG_RE.sub(" ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    if _is_indic_target(target_language, clean):
        # Prevent synthetic eSpeak/merge leading 'In ' syllable injection before Hindi text
        clean = re.sub(r"^(?:In|in|IN)\s+(?=[\u0900-\u0D7F])", "", clean)
        clean = re.sub(r"^(?:In|in|IN):\s*", "", clean)
    return clean.strip()


@dataclass(slots=True)
class VoiceSynthesisResult:
    """Synthesized and time-fitted dialogue audio clip metadata."""

    segment_id: str
    speaker_label: str
    tts_wav_path: Path
    raw_duration_sec: float
    target_duration_sec: float
    atempo_factor: float
    voice_name: str
    engine: str


# Pitch-ordered Kokoro voice pools per target language
_KOKORO_VOICE_POOLS: dict[str, dict[str, list[str]]] = {
    "hi": {
        "female": ["hf_alpha", "hf_beta"],
        "male": ["hm_omega", "hm_psi"],
    },
    "en": {
        "female": ["af_sarah", "af_bella", "af_nova", "af_heart", "af_sky"],
        "male": ["am_adam", "am_michael", "am_echo", "am_onyx", "am_eric"],
    },
    "es": {
        "female": ["ef_dora"],
        "male": ["em_alex", "em_santa"],
    },
    "fr": {
        "female": ["ff_siwis"],
        "male": ["ff_siwis"],
    },
    "it": {
        "female": ["if_sara"],
        "male": ["im_nicola"],
    },
    "ja": {
        "female": ["jf_alpha", "jf_gongitsune"],
        "male": ["jm_kumo"],
    },
    "pt": {
        "female": ["pf_dora"],
        "male": ["pm_alex", "pm_santa"],
    },
    "zh": {
        "female": ["zf_xiaobei", "zf_xiaoxiao"],
        "male": ["zm_yunjian", "zm_yunxi"],
    },
}

_KOKORO_LANG_MAP: dict[str, str] = {
    "en": "en-us",
    "hi": "hi",
    "kn": "kn",
    "te": "te",
    "ta": "ta",
    "ml": "ml",
    "bn": "bn",
    "mr": "mr",
    "gu": "gu",
    "pa": "pa",
    "es": "es",
    "fr": "fr-fr",
    "it": "it",
    "ja": "ja",
    "pt": "pt-br",
    "zh": "cmn",
}


def compute_atempo_factor(
    actual_sec: float,
    target_sec: float,
    min_rate: float = 0.88,
    max_rate: float = 1.12,
) -> float:
    """Clamp FFmpeg atempo speed factor to preserve natural voice timbre (0.88x-1.12x)."""
    if actual_sec <= 0.05 or target_sec <= 0.05:
        return 1.0
    raw_ratio = actual_sec / target_sec
    return round(max(min_rate, min(max_rate, raw_ratio)), 4)


def build_atempo_filter_chain(factor: float) -> str:
    """Build valid FFmpeg audio filter expression for a speed ratio."""
    clamped = max(0.5, min(2.0, factor))
    return f"atempo={clamped:.4f}"


def measure_ebur128_stats(ffmpeg_bin: str, media_path: Path) -> tuple[float, float, float]:
    """
    Measure (integrated_lufs, lra_lu, true_peak_dbfs) using FFmpeg EBU R128 `ebur128` filter.
    Falls back cleanly to active RMS LUFS estimate if stream is <0.4s or silent.
    """
    if not media_path.exists():
        return -18.0, 5.0, -3.0
    try:
        res = run_media_cmd(
            [
                ffmpeg_bin,
                "-nostdin",
                "-i",
                str(media_path),
                "-af",
                "ebur128=framelog=quiet",
                "-f",
                "null",
                "-",
            ]
        )
        stderr = res.stderr or ""
        # Extract the final Summary block printed at EOF
        idx_sum = stderr.rfind("Summary:")
        tail = stderr[idx_sum:] if idx_sum >= 0 else stderr[-1200:]
        m_i = re.search(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", tail)
        m_lra = re.search(r"LRA:\s*(-?\d+(?:\.\d+)?)\s*LU", tail)
        m_tp = re.search(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", tail)
        if m_i and m_lra:
            return (
                float(m_i.group(1)),
                max(0.0, float(m_lra.group(1))),
                float(m_tp.group(1)) if m_tp else -1.5,
            )
    except Exception as exc:
        logger.debug("FFmpeg ebur128 fallback to PCM estimate (%s)", exc)

    try:
        pcm, _ = read_wav_float32(media_path)
        mono = to_mono(pcm)
        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        lufs = round(float(np.clip(20.0 * math.log10(max(rms, 1e-5)) - 0.6, -45.0, -5.0)), 2)
        return lufs, 4.0, -1.5
    except Exception:
        return -18.0, 5.0, -3.0


def _active_speech_rms(samples: np.ndarray, floor_db: float = -36.0) -> tuple[float, float]:
    """Compute gated 20ms-block speech RMS (linear) and peak amplitude over voiced frames."""
    arr = to_mono(np.asarray(samples, dtype=np.float32))
    if arr.size < 64:
        return 0.0, 0.0
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-5:
        return 0.0, 0.0
    block = min(1024, max(128, arr.size // 40))
    n_blk = arr.size // block
    if n_blk >= 4:
        blk_rms = np.sqrt(np.mean(arr[: n_blk * block].reshape(n_blk, block) ** 2, axis=1) + 1e-12)
        p95 = float(np.percentile(blk_rms, 95))
        floor_amp = float(10.0 ** (floor_db / 20.0))
        thr = max(p95 * 0.28, floor_amp * 0.5)
        active_blk = blk_rms[blk_rms >= thr]
        if active_blk.size > 0:
            return float(np.sqrt(np.mean(active_blk * active_blk) + 1e-12)), peak
    mask = np.abs(arr) >= (peak * 0.015)
    active = arr[mask] if np.any(mask) else arr
    return float(np.sqrt(np.mean(active * active) + 1e-12)), peak


def _measure_active_rms_db(samples: np.ndarray, floor_db: float = -36.0) -> float:
    """Measure active vocal RMS loudness (dBFS) over voiced frames without inter-word pause/BGM bias."""
    cur_rms, peak = _active_speech_rms(samples, floor_db=floor_db)
    if peak < 1e-5 or cur_rms <= 1e-6:
        return floor_db
    return round(float(np.clip(20.0 * math.log10(max(cur_rms, 1e-5)), -36.0, -4.0)), 2)


def _compute_bgm_duck_envelope(
    segments: Sequence[SegmentRecord],
    total_samples: int,
    sample_rate: int,
    duck_db: float = 3.25,
) -> np.ndarray:
    """
    Build smooth broadcast BGM ducking envelope (`-3.25 dB` = `3.0–3.5 dB` dip during active
    dialogue windows, smoothly ramped 55 ms attack / 220 ms release) without aggressive LRA pumping.
    """
    if total_samples <= 0 or sample_rate <= 0:
        return np.ones((0, 1), dtype=np.float32)

    duck_gain = float(10.0 ** (-abs(duck_db) / 20.0))
    raw_active = np.zeros(total_samples, dtype=np.float32)
    for seg in segments:
        if getattr(seg, "skip_dub", False) or getattr(seg, "segment_type", "dialogue") != "dialogue":
            continue
        s_i = max(0, int(round(seg.chunk_start_sec * sample_rate)))
        e_i = min(total_samples, int(round(seg.chunk_end_sec * sample_rate)))
        if e_i > s_i:
            raw_active[s_i:e_i] = 1.0

    if not np.any(raw_active):
        return np.ones((total_samples, 1), dtype=np.float32)

    # Smooth attack/release via linear box filter over active indicator (no sudden jumps)
    env_active = raw_active.copy()
    att_n = max(1, int(round(0.055 * sample_rate)))
    rel_n = max(1, int(round(0.220 * sample_rate)))
    padded = np.concatenate(([False], raw_active > 0.5, [False]))
    starts = np.where((~padded[:-1]) & padded[1:])[0]
    ends = np.where(padded[:-1] & (~padded[1:]))[0]

    for rs in starts:
        r0 = max(0, int(rs) - att_n)
        span = int(rs) - r0
        if span > 0:
            env_active[r0:rs] = np.maximum(
                env_active[r0:rs], np.linspace(0.0, 1.0, span, dtype=np.float32)
            )
    for re_idx in ends:
        r1 = min(total_samples, int(re_idx) + rel_n)
        span = r1 - int(re_idx)
        if span > 0:
            env_active[re_idx:r1] = np.maximum(
                env_active[re_idx:r1], np.linspace(1.0, 0.0, span, dtype=np.float32)
            )

    gain_curve = 1.0 - env_active * (1.0 - duck_gain)
    return gain_curve.astype(np.float32).reshape(-1, 1)


def build_sidechain_duck_command(
    ffmpeg_bin: str,
    dubbed_dialogue_wav: Path,
    music_stem_wav: Path,
    effects_stem_wav: Path,
    output_wav: Path,
    duck_threshold: float = 0.05,
    duck_ratio: float = 1.6,
    include_loudnorm: bool = True,
    target_i_lufs: float = -16.0,
    target_lra: float = 8.0,
) -> list[str]:
    """
    Construct a Windows-safe FFmpeg command that ducks music smoothly (-3.0 to -3.5 dB) under active
    dubbed speech, mixes untouched SFX, and matches broadcast EBU R128 loudness without inflating LRA.
    """
    safe_lra = max(1.0, min(20.0, float(target_lra)))
    post_filter = (
        f"[0:a][ducked_music][2:a]amix=inputs=3:duration=longest:normalize=0,"
        f"loudnorm=I={target_i_lufs:.2f}:TP=-1.0:LRA={safe_lra:.1f}:linear=true,alimiter=limit=0.95[mix]"
        if include_loudnorm
        else f"[0:a][ducked_music][2:a]amix=inputs=3:duration=longest:normalize=0,"
        f"alimiter=limit=0.95[mix]"
    )
    filter_complex = (
        f"[1:a][0:a]sidechaincompress=threshold={duck_threshold}:ratio={duck_ratio}:"
        f"attack=35:release=250[ducked_music];{post_filter}"
    )
    return [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(dubbed_dialogue_wav),
        "-i",
        str(music_stem_wav),
        "-i",
        str(effects_stem_wav),
        "-filter_complex",
        filter_complex,
        "-map",
        "[mix]",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        str(output_wav),
    ]


def _format_srt_timestamp(seconds: float) -> str:
    safe = max(0.0, seconds)
    hrs = int(safe // 3600)
    mins = int((safe % 3600) // 60)
    secs = int(safe % 60)
    ms = int(round((safe - int(safe)) * 1000)) % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_clean_subtitle_text(
    raw_text: str,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
) -> str:
    """
    Strip internal diarization debug tags (`[SPEAKER_00]`, `[LOCKED]`, etc.) and wrap
    viewer-ready dialogue cleanly to <= 42 chars/line, max 2 lines.
    """
    cleaned = re.sub(
        r"\[(?:SPEAKER_[A-Za-z0-9_]+|LOCKED)\]\s*",
        "",
        str(raw_text or ""),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars_per_line:
        return cleaned

    words = cleaned.split(" ")
    wrapped: list[str] = []
    cur = ""
    for w_idx, word in enumerate(words):
        cand = f"{cur} {word}".strip() if cur else word
        if len(cand) <= max_chars_per_line or len(wrapped) >= max_lines - 1:
            if len(wrapped) >= max_lines - 1 and len(cand) > max_chars_per_line and cur and len(words) - w_idx > 1:
                # Try balanced split cleanly on final allowed line
                cur = cand
            else:
                cur = cand
        else:
            wrapped.append(cur)
            cur = word
    if cur:
        wrapped.append(cur)

    # Re-balance a 2-line wrap at the nearest space to midpoint if line 2 ran long
    if len(wrapped) == 2 and (len(wrapped[1]) > max_chars_per_line or abs(len(wrapped[0]) - len(wrapped[1])) > 18):
        mid = len(cleaned) // 2
        best_split = None
        best_dist = 999
        for pos, ch in enumerate(cleaned):
            if ch == " ":
                l1 = pos
                l2 = len(cleaned) - pos - 1
                if l1 <= max_chars_per_line and l2 <= max_chars_per_line and abs(pos - mid) < best_dist:
                    best_dist = abs(pos - mid)
                    best_split = pos
        if best_split is not None:
            wrapped = [cleaned[:best_split].strip(), cleaned[best_split + 1 :].strip()]

    out_lines = wrapped[:max_lines]
    # Hard clamp line lengths cleanly on word boundaries if any line remains > max_chars_per_line
    clamped_lines: list[str] = []
    for ln in out_lines:
        if len(ln) <= max_chars_per_line:
            clamped_lines.append(ln)
        else:
            cut = ln.rfind(" ", 0, max_chars_per_line + 1)
            clamped_lines.append((ln[:cut] if cut > 0 else ln[:max_chars_per_line]).strip())
    return "\n".join(line for line in clamped_lines if line)


def _write_chunk_srt(segments: Sequence[SegmentRecord], srt_path: Path) -> Path:
    lines: list[str] = []
    idx = 1
    for seg in segments:
        if seg.skip_dub or not seg.translated_text.strip():
            continue
        clean_sub = format_clean_subtitle_text(seg.translated_text)
        if not clean_sub:
            continue
        lines.append(str(idx))
        lines.append(
            f"{_format_srt_timestamp(seg.chunk_start_sec)} --> "
            f"{_format_srt_timestamp(seg.chunk_end_sec)}"
        )
        lines.append(clean_sub)
        lines.append("")
        idx += 1
    if not lines:
        # Valid non-visible empty caption so FFmpeg mov_text mux never fails and zero debug text shows
        lines = [
            "1",
            "00:00:00,000 --> 00:00:00,100",
            " ",
            "",
        ]
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return srt_path


class VoiceCloner:
    """
    v2.0 Cinema Emotional Voice Cloning & Audio Mastering Engine:
    - chatterbox_hi (default): ResembleAI Chatterbox-Multilingual-hi (MIT) with per-line
      dynamic reference cloning & emotion exaggeration, via local GPU/CPU or free T4 worker.
    - indic_parler: ai4bharat/indic-parler-tts (Apache-2.0) caption-driven emotional synthesis
      across 23 Indian languages.
    - fast_cpu: Kokoro-82M INT8 ONNX using formant-verified speaker gender (fixing shouting males).
    Applies dynamic source RMS loudness matching, cinema stage EQ/reverb, atempo timing lock,
    sidechain ducking, and +180ms mute clearance around locked audio/music/SFX.
    """

    _MODEL_LOCK = threading.Lock()
    _KOKORO_CACHE: dict[tuple[str, str], Kokoro] = {}
    _CHATTERBOX_CACHE: dict[str, Any] = {}
    _PARLER_CACHE: dict[str, Any] = {}
    _INDIGF5_CACHE: dict[str, Any] = {}
    _MMS_TTS_CACHE: dict[str, Any] = {}

    def __init__(
        self,
        settings: DubForgeSettings,
        mode: str | None = None,
        remote_worker_url: str | None = None,
        casting_mode: str | None = None,
    ) -> None:
        self.settings = settings
        self.mode = mode or settings.default_voice_mode
        self.casting_mode = casting_mode or (
            "dubbing_artist_bank" if self.mode == "dubbing_artist_bank" else "actor_clone"
        )
        self.remote_worker_url = (remote_worker_url or settings.remote_worker_url or "").strip() or None
        self.actor_bank = ActorVoiceBank(settings)

    def _get_kokoro(self) -> Kokoro:
        onnx_path = self.settings.kokoro_onnx_path
        voices_path = self.settings.kokoro_voices_path
        if not onnx_path.exists() or not voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro ONNX assets missing in {onnx_path.parent}. "
                "Run: python scripts/download_models.py --preset minimal"
            )
        key = (str(onnx_path.resolve()), str(voices_path.resolve()))
        with self._MODEL_LOCK:
            if key not in self._KOKORO_CACHE:
                logger.info("Loading Kokoro INT8 ONNX from %s", onnx_path)
                self._KOKORO_CACHE[key] = Kokoro(str(onnx_path), str(voices_path))
            return self._KOKORO_CACHE[key]

    @classmethod
    def _get_chatterbox_local(cls) -> Any | None:
        try:
            import torch  # type: ignore
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
        except ImportError:
            return None
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        with cls._MODEL_LOCK:
            if dev not in cls._CHATTERBOX_CACHE:
                logger.info("Loading local ChatterboxMultilingualTTS on %s", dev)
                cls._CHATTERBOX_CACHE[dev] = ChatterboxMultilingualTTS.from_pretrained(device=dev)
            return cls._CHATTERBOX_CACHE[dev]

    @classmethod
    def _get_indic_parler_local(cls) -> tuple[Any, Any, Any, Any] | None:
        try:
            import torch  # type: ignore
            from parler_tts import ParlerTTSForConditionalGeneration  # type: ignore
            from transformers import AutoTokenizer  # type: ignore
        except ImportError:
            return None
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        model_id = "ai4bharat/indic-parler-tts"
        with cls._MODEL_LOCK:
            if dev not in cls._PARLER_CACHE:
                logger.info("Loading local ai4bharat/indic-parler-tts on %s", dev)
                model = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to(dev)
                tok = AutoTokenizer.from_pretrained(model_id)
                desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
                cls._PARLER_CACHE[dev] = (model, tok, desc_tok, torch, dev)
            return cls._PARLER_CACHE[dev]

    @staticmethod
    def select_kokoro_voice(
        speaker: SpeakerRecord | None,
        speaker_label: str,
        target_language: str,
        available_voices: Sequence[str] | None = None,
        segment_gender: str | None = None,
    ) -> tuple[str, str]:
        """Map verified formant/speaker gender cleanly to a matched Kokoro voice & lang code."""
        short_lang = (target_language or "en").lower()[:2]
        kokoro_lang = _KOKORO_LANG_MAP.get(short_lang, "hi" if short_lang in {"kn", "te", "ta", "ml", "bn", "mr", "gu", "pa"} else "en-us")
        pool_key = short_lang if short_lang in _KOKORO_VOICE_POOLS else ("hi" if kokoro_lang == "hi" else "en")
        pools = _KOKORO_VOICE_POOLS[pool_key]

        pitch = speaker.pitch_median_hz if speaker else 0.0
        try:
            spk_num = int(speaker_label.split("_")[-1])
        except ValueError:
            spk_num = 0

        if segment_gender in ("male", "female"):
            gender = segment_gender
        elif speaker and speaker.gender in ("male", "female"):
            gender = speaker.gender
        elif pitch > 0.0:
            gender = "female" if pitch >= 165.0 else "male"
        else:
            gender = "female" if spk_num % 2 == 1 else "male"

        candidates = pools.get(gender) or pools["male"]
        if available_voices:
            avail_set = set(available_voices)
            filtered = [v for v in candidates if v in avail_set]
            if filtered:
                candidates = filtered

        voice = candidates[spk_num % len(candidates)]
        return voice, kokoro_lang

    @staticmethod
    def _prepare_segment_reference_prompt(
        segment: SegmentRecord,
        speaker: SpeakerRecord | None,
        dialogue_wav_path: Path | None,
        output_dir: Path,
    ) -> Path | None:
        """
        Build a >=3s clean dynamic vocal reference WAV for this specific segment:
        uses the actor's own separated vocal slice when >=3s, else pads seamlessly
        with the speaker's cleanest 8s solo reference clip.
        """
        prompt_path = output_dir / f"{segment.id}_prompt.wav"
        target_sr = 24000
        min_samples = int(3.0 * target_sr)
        max_samples = int(8.0 * target_sr)

        chunks_24k: list[np.ndarray] = []
        if dialogue_wav_path is not None and dialogue_wav_path.exists():
            try:
                pcm, sr = read_wav_float32(dialogue_wav_path)
                sl = slice_audio(to_mono(pcm), sr, segment.chunk_start_sec, segment.chunk_end_sec)
                if len(sl) >= int(0.6 * sr):
                    sl_24k = resample_mono(sl, sr, target_sr)
                    chunks_24k.append(sl_24k[:max_samples])
            except Exception:
                pass

        cur_len = sum(len(x) for x in chunks_24k)
        if cur_len < min_samples and speaker and speaker.ref_wav_path:
            ref_p = Path(speaker.ref_wav_path)
            if ref_p.exists():
                try:
                    rpcm, rsr = read_wav_float32(ref_p)
                    r24 = resample_mono(to_mono(rpcm), rsr, target_sr)
                    need = min(len(r24), max_samples - cur_len)
                    if need > 0:
                        chunks_24k.append(r24[:need])
                except Exception:
                    pass

        if not chunks_24k:
            return Path(speaker.ref_wav_path) if speaker and speaker.ref_wav_path and Path(speaker.ref_wav_path).exists() else None

        combined = np.concatenate(chunks_24k).astype(np.float32)
        peak = float(np.max(np.abs(combined))) if combined.size else 0.0
        if peak > 1e-5:
            combined = combined * (0.707 / peak)
        write_wav_pcm16(prompt_path, combined, target_sr)
        return prompt_path

    @staticmethod
    def _apply_dynamic_rms_match(samples: np.ndarray, target_rms_db: float) -> np.ndarray:
        """
        Match synthesized speech active RMS to the original actor's loudness (dBFS)
        so shouting/angry scenes hit louder than soft romantic/intimate whispers.
        """
        arr = np.asarray(samples, dtype=np.float32)
        if arr.size < 64:
            return arr
        cur_rms, peak = _active_speech_rms(arr, floor_db=-36.0)
        if peak < 1e-5:
            return arr
        target_amp = 10.0 ** (float(np.clip(target_rms_db, -24.0, -5.5)) / 20.0)
        gain = float(np.clip(target_amp / max(cur_rms, 1e-5), 0.18, 4.5))
        scaled = arr * gain
        # Soft peak protection preserves perceived loudness contrast without hard digital clipping
        max_s = float(np.max(np.abs(scaled)))
        if max_s > 0.94:
            scaled = np.tanh(scaled * (0.94 / max_s) * 1.15) * 0.94
        return scaled.astype(np.float32)

    def synthesize_segment(
        self,
        segment: SegmentRecord,
        speaker: SpeakerRecord | None,
        target_language: str,
        output_dir: Path,
        dialogue_wav_path: Path | None = None,
        cinema_reverb: bool = False,
    ) -> VoiceSynthesisResult:
        """Synthesize one dialogue segment with emotion, dynamic loudness matching & FFmpeg atempo."""
        if segment.skip_dub:
            raise ValueError(
                f"Segment {segment.id} is locked (skip_dub=True, reason={segment.lock_reason})."
            )
        text = sanitize_dubbing_tts_text(
            (segment.translated_text or segment.source_text or "").strip(),
            target_language,
        )
        if not text:
            raise ValueError(f"Segment {segment.id} has empty text for synthesis.")
        is_indic = _is_indic_target(target_language, text)
        short_tgt = (target_language or "en").strip().lower()[:2]

        output_dir.mkdir(parents=True, exist_ok=True)
        raw_wav = output_dir / f"{segment.id}_raw.wav"
        fitted_wav = output_dir / f"{segment.id}.wav"

        eff_gender = (
            segment.gender
            if segment.gender in ("male", "female")
            else (speaker.gender if speaker and speaker.gender in ("male", "female") else "male")
        )
        controls = map_emotion_to_synthesis_controls(
            emotion=segment.emotion,
            intensity=segment.intensity,
            source_rms_db=segment.source_rms_db,
            source_language=segment.detected_lang,
            target_language=target_language,
        )
        exag = controls["chatterbox_exaggeration"]
        cfg_w = controls["chatterbox_cfg_weight"]
        target_rms_db = controls["target_rms_db"]
        # Broadcast calibration: match isolated original dialogue.wav active RMS + 0.5 dB clarity lift
        if dialogue_wav_path is not None and dialogue_wav_path.exists():
            try:
                dpcm_raw, dsr_raw = read_wav_float32(dialogue_wav_path)
                dlg_sl = slice_audio(to_mono(dpcm_raw), dsr_raw, segment.chunk_start_sec, segment.chunk_end_sec)
                if len(dlg_sl) >= int(0.18 * dsr_raw) and float(np.max(np.abs(dlg_sl))) > 1e-4:
                    orig_dlg_rms = _measure_active_rms_db(dlg_sl)
                    target_rms_db = float(np.clip(orig_dlg_rms + 0.5, -24.0, -5.0))
            except Exception:
                pass
        parler_desc = segment.delivery_style.strip() or build_indic_parler_description(
            gender=eff_gender,
            emotion=segment.emotion,
            intensity=segment.intensity,
            speaker_label=segment.speaker_label,
            speaking_rate=segment.speaking_rate,
        )

        # Resolve per-character locked casting reference WAV + ref_text
        bank_clip = None
        if (
            speaker is not None
            and speaker.casting_artist_id
            and speaker.casting_artist_id != "actor_clone"
            and (speaker.casting_mode == "dubbing_artist_bank" or self.mode == "dubbing_artist_bank" or self.casting_mode == "dubbing_artist_bank")
        ):
            bank_clip = self.actor_bank.select_emotional_clip(
                artist_id=speaker.casting_artist_id,
                emotion=segment.emotion,
                target_language=target_language,
                prefer_gender=eff_gender,
            )

        if bank_clip is not None:
            clip_wav = self.actor_bank.resolve_clip_path(bank_clip)
            prompt_wav = clip_wav if clip_wav.exists() else self._prepare_segment_reference_prompt(
                segment=segment,
                speaker=speaker,
                dialogue_wav_path=dialogue_wav_path,
                output_dir=output_dir,
            )
            ref_text = (bank_clip.ref_transcript or segment.source_text or "").strip()
        else:
            prompt_wav = self._prepare_segment_reference_prompt(
                segment=segment,
                speaker=speaker,
                dialogue_wav_path=dialogue_wav_path,
                output_dir=output_dir,
            )
            ref_text = (segment.source_text or "").strip()

        scene_acoustics = "indoor"
        if cinema_reverb and dialogue_wav_path is not None and dialogue_wav_path.exists():
            try:
                dpcm, dsr = read_wav_float32(dialogue_wav_path)
                sl = slice_audio(to_mono(dpcm), dsr, segment.chunk_start_sec, segment.chunk_end_sec)
                if len(sl) >= int(0.35 * dsr):
                    scene_acoustics = detect_scene_acoustics(resample_mono(sl, dsr, 16000), 16000)
            except Exception:
                scene_acoustics = "indoor"

        samples: np.ndarray | None = None
        sr = 24000
        engine_used = VoiceClonerEngine.KOKORO_82M_ONNX.value
        voice_name = f"{eff_gender}_dynamic"

        # Route 0: ai4bharat/IndicF5 / Dubbing Artist Bank zero-shot emotional cloning
        if self.mode in ("indicf5_actor_clone", "dubbing_artist_bank"):
            if self.remote_worker_url:
                try:
                    t4_wav = output_dir / f"{segment.id}_t4_indicf5.wav"
                    _, remote_backend = RemoteWorkerClient(self.remote_worker_url).synthesize_emotional(
                        text=text,
                        target_language=target_language,
                        output_wav=t4_wav,
                        voice_engine="indicf5",
                        emotion=segment.emotion,
                        intensity=segment.intensity,
                        exaggeration=exag,
                        cfg_weight=cfg_w,
                        description=parler_desc,
                        speaker_ref_wav=prompt_wav,
                        ref_text=ref_text,
                    )
                    pcm, t4_sr = read_wav_float32(t4_wav)
                    samples = to_mono(pcm)
                    sr = t4_sr
                    engine_used = remote_backend or VoiceClonerEngine.INDIC_F5.value
                    voice_name = f"indicf5:{bank_clip.artist_id if bank_clip else segment.speaker_label}"
                except Exception as exc:
                    logger.debug("Remote T4 IndicF5 unavailable (%s); trying Chatterbox/Indic fallbacks.", exc)

            if samples is None:
                cb_model = self._get_chatterbox_local()
                if cb_model is not None:
                    try:
                        kwargs: dict[str, Any] = {
                            "text": text,
                            "language_id": (target_language or "hi")[:2].lower(),
                            "exaggeration": exag,
                            "cfg_weight": cfg_w,
                        }
                        if prompt_wav and prompt_wav.exists():
                            kwargs["audio_prompt_path"] = str(prompt_wav)
                        wav_tensor = cb_model.generate(**kwargs)
                        samples = to_mono(wav_tensor.detach().cpu().numpy().squeeze())
                        sr = int(getattr(cb_model, "sr", 24000))
                        engine_used = VoiceClonerEngine.CHATTERBOX_HI.value
                    except Exception as exc:
                        logger.warning("Local Chatterbox fallback failed (%s).", exc)

            if samples is None and self.remote_worker_url:
                try:
                    t4_wav = output_dir / f"{segment.id}_t4.wav"
                    _, remote_backend = RemoteWorkerClient(self.remote_worker_url).synthesize_emotional(
                        text=text,
                        target_language=target_language,
                        output_wav=t4_wav,
                        voice_engine="chatterbox_hi",
                        emotion=segment.emotion,
                        intensity=segment.intensity,
                        exaggeration=exag,
                        cfg_weight=cfg_w,
                        description=parler_desc,
                        speaker_ref_wav=prompt_wav,
                        ref_text=ref_text,
                    )
                    pcm, t4_sr = read_wav_float32(t4_wav)
                    samples = to_mono(pcm)
                    sr = t4_sr
                    engine_used = remote_backend
                except Exception as exc:
                    logger.debug("Remote T4 Chatterbox unavailable (%s); trying Indic fallbacks.", exc)

        # Route 1: Chatterbox-Multilingual-hi (default cinema voice cloning)
        elif self.mode in ("chatterbox_hi", "cloned"):
            cb_model = self._get_chatterbox_local()
            if cb_model is not None:
                try:
                    kwargs: dict[str, Any] = {
                        "text": text,
                        "language_id": (target_language or "hi")[:2].lower(),
                        "exaggeration": exag,
                        "cfg_weight": cfg_w,
                    }
                    if prompt_wav and prompt_wav.exists():
                        kwargs["audio_prompt_path"] = str(prompt_wav)
                    wav_tensor = cb_model.generate(**kwargs)
                    samples = to_mono(wav_tensor.detach().cpu().numpy().squeeze())
                    sr = int(getattr(cb_model, "sr", 24000))
                    engine_used = VoiceClonerEngine.CHATTERBOX_HI.value
                except Exception as exc:
                    logger.warning("Local Chatterbox generation failed (%s); trying fallback.", exc)

            if samples is None and self.remote_worker_url:
                try:
                    t4_wav = output_dir / f"{segment.id}_t4.wav"
                    _, remote_backend = RemoteWorkerClient(self.remote_worker_url).synthesize_emotional(
                        text=text,
                        target_language=target_language,
                        output_wav=t4_wav,
                        voice_engine="chatterbox_hi",
                        emotion=segment.emotion,
                        intensity=segment.intensity,
                        exaggeration=exag,
                        cfg_weight=cfg_w,
                        description=parler_desc,
                        speaker_ref_wav=prompt_wav,
                        ref_text=ref_text,
                    )
                    pcm, t4_sr = read_wav_float32(t4_wav)
                    samples = to_mono(pcm)
                    sr = t4_sr
                    engine_used = remote_backend
                except Exception as exc:
                    logger.debug("Remote T4 Chatterbox unavailable (%s); falling back to CPU Kokoro.", exc)

        # Route 2: ai4bharat/indic-parler-tts (23 Indian Languages + Caption Emotion)
        elif self.mode == "indic_parler":
            parler_bundle = self._get_indic_parler_local()
            if parler_bundle is not None:
                try:
                    p_model, tok, desc_tok, torch_mod, dev = parler_bundle
                    inp_ids = tok(text, return_tensors="pt").input_ids.to(dev)
                    desc_ids = desc_tok(parler_desc, return_tensors="pt").input_ids.to(dev)
                    with torch_mod.no_grad():
                        gen = p_model.generate(input_ids=desc_ids, prompt_input_ids=inp_ids)
                    samples = to_mono(gen.cpu().numpy().squeeze())
                    sr = int(p_model.config.sampling_rate)
                    engine_used = VoiceClonerEngine.INDIC_PARLER.value
                    voice_name = f"indic_parler:{eff_gender}:{segment.emotion}"
                except Exception as exc:
                    logger.warning("Local Indic-Parler generation failed (%s); trying fallback.", exc)

            if samples is None and self.remote_worker_url:
                try:
                    t4_wav = output_dir / f"{segment.id}_t4.wav"
                    _, remote_backend = RemoteWorkerClient(self.remote_worker_url).synthesize_emotional(
                        text=text,
                        target_language=target_language,
                        output_wav=t4_wav,
                        voice_engine="indic_parler",
                        emotion=segment.emotion,
                        intensity=segment.intensity,
                        exaggeration=exag,
                        cfg_weight=cfg_w,
                        description=parler_desc,
                        speaker_ref_wav=prompt_wav,
                    )
                    pcm, t4_sr = read_wav_float32(t4_wav)
                    samples = to_mono(pcm)
                    sr = t4_sr
                    engine_used = remote_backend
                except Exception as exc:
                    logger.debug("Remote T4 Indic-Parler unavailable (%s); falling back to CPU Kokoro.", exc)

        # Tier 3: Native Neural Indic Fallback via edge-tts (3 retries) -> offline MMS-TTS Indic
        if (samples is None or len(samples) == 0) and is_indic:
            edge_res = self._synthesize_edge_tts_indic(
                text=text,
                target_language=short_tgt,
                gender=eff_gender,
                emotion=segment.emotion,
                intensity=segment.intensity,
                out_dir=output_dir,
                seg_id=segment.id,
            )
            if edge_res is not None:
                samples, sr, voice_name = edge_res
                engine_used = f"{VoiceClonerEngine.EDGE_TTS_NEURAL.value}:{voice_name}"
            else:
                mms_res = self._synthesize_mms_tts_indic(text=text, target_language=short_tgt)
                if mms_res is not None:
                    samples, sr, voice_name = mms_res
                    engine_used = f"mms-tts-indic:{voice_name}"

        # Non-Indic / air-gapped offline last-resort fallback ONLY (banned from routing Indic text to English voices)
        if samples is None or len(samples) == 0:
            kokoro = self._get_kokoro()
            available = kokoro.get_voices()
            voice_name, kokoro_lang = self.select_kokoro_voice(
                speaker=speaker,
                speaker_label=segment.speaker_label,
                target_language=target_language,
                available_voices=available,
                segment_gender=eff_gender,
            )
            samples, sr = self._run_kokoro_safe(kokoro, text, voice_name, kokoro_lang, target_language)
            if self.mode in ("indicf5_actor_clone", "dubbing_artist_bank", "chatterbox_hi", "cloned", "indic_parler"):
                engine_used = f"{self.mode}:kokoro-emotion-fallback"
            else:
                engine_used = VoiceClonerEngine.KOKORO_82M_ONNX.value

        # Dynamic per-line RMS loudness matching + cinema acoustic stage blending
        samples = self._apply_dynamic_rms_match(samples, target_rms_db=target_rms_db)
        write_wav_pcm16(raw_wav, samples, sr)

        raw_dur = len(samples) / float(sr)
        target_dur = max(0.25, segment.chunk_end_sec - segment.chunk_start_sec)
        # Allow up to +0.25s tail breathing room & smooth 0.85x-1.28x atempo so words never clip mid-syllable
        rate_bias = 1.04 if segment.emotion in ("shouting", "playful") else (0.96 if segment.emotion in ("romantic", "pleading") else 1.0)
        fit_budget_sec = max(target_dur, target_dur + min(0.25, max(0.0, raw_dur - target_dur)))
        atempo_factor = compute_atempo_factor(
            raw_dur,
            fit_budget_sec / rate_bias,
            min_rate=0.85,
            max_rate=1.28,
        )

        # Apply gender-safe pitch shift only within coherent gender octave (preventing male->female drift)
        pitch_filter = ""
        if self.mode in ("indicf5_actor_clone", "dubbing_artist_bank", "chatterbox_hi", "cloned") and "kokoro" in engine_used and speaker and speaker.pitch_median_hz > 60.0:
            base_voice_pitch = 122.0 if eff_gender == "male" else 208.0
            clamped_spk_pitch = min(168.0, speaker.pitch_median_hz) if eff_gender == "male" else max(172.0, speaker.pitch_median_hz)
            ratio = max(0.90, min(1.10, clamped_spk_pitch / base_voice_pitch))
            if abs(ratio - 1.0) > 0.04:
                inv_tempo = max(0.88, min(1.14, 1.0 / ratio))
                pitch_filter = f"asetrate={int(sr * ratio)},aresample={sr},atempo={inv_tempo:.4f},"

        cinema_eq = "highpass=f=80,lowpass=f=12000,"
        if not cinema_reverb:
            stage_reverb = ""
        elif scene_acoustics == "hall":
            stage_reverb = "aecho=0.8:0.86:24|48:0.16|0.09,"
        elif scene_acoustics == "open-air":
            stage_reverb = "aecho=0.85:0.88:12:0.04,"
        else:
            stage_reverb = "aecho=0.8:0.86:18|32:0.10|0.05,"
        af_parts = f"{cinema_eq}{stage_reverb}{pitch_filter}"
        if abs(atempo_factor - 1.0) > 0.015:
            af_parts += build_atempo_filter_chain(atempo_factor)
        else:
            af_parts = af_parts.rstrip(",")

        if af_parts:
            run_media_cmd(
                [
                    self.settings.ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(raw_wav),
                    "-af",
                    af_parts,
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    str(self.settings.stem_sample_rate),
                    "-ac",
                    "2",
                    str(fitted_wav),
                ]
            )
            # Re-verify target RMS contrast cleanly after FFmpeg filtering
            filt_pcm, filt_sr = read_wav_float32(fitted_wav)
            adj = self._apply_dynamic_rms_match(to_mono(filt_pcm), target_rms_db=target_rms_db)
            write_wav_pcm16(fitted_wav, np.stack([adj, adj], axis=1), filt_sr)
        else:
            stereo_44k = resample_mono(to_mono(samples), sr, self.settings.stem_sample_rate)
            write_wav_pcm16(fitted_wav, np.stack([stereo_44k, stereo_44k], axis=1), self.settings.stem_sample_rate)

        return VoiceSynthesisResult(
            segment_id=segment.id,
            speaker_label=segment.speaker_label,
            tts_wav_path=fitted_wav,
            raw_duration_sec=round(raw_dur, 3),
            target_duration_sec=round(target_dur, 3),
            atempo_factor=atempo_factor,
            voice_name=voice_name,
            engine=engine_used,
        )

    def _synthesize_edge_tts_indic(
        self,
        *,
        text: str,
        target_language: str,
        gender: str,
        emotion: str,
        intensity: float,
        out_dir: Path,
        seg_id: str,
    ) -> tuple[np.ndarray, int, str] | None:
        """
        Tier 3 Native Neural Indic Voice Synthesis via Microsoft Edge Neural TTS
        using genuine Indian scripts + dynamic emotion rate/pitch/volume.
        Returns None cleanly on air-gapped offline machines so callers handle fallback.
        """
        try:
            import edge_tts  # type: ignore
        except ImportError:
            return None

        short_lang = (target_language or "hi").lower()[:2]
        pool = _EDGE_TTS_VOICE_POOLS.get(short_lang, _EDGE_TTS_VOICE_POOLS["hi"])
        voice_name = pool["female"] if gender == "female" else pool["male"]
        prosody = map_emotion_to_edge_tts_prosody(emotion=emotion, intensity=intensity)

        mp3_path = out_dir / f"{seg_id}_edge.mp3"
        wav_path = out_dir / f"{seg_id}_edge.wav"

        async def _save_edge() -> None:
            comm = edge_tts.Communicate(
                text,
                voice_name,
                rate=prosody["rate"],
                pitch=prosody["pitch"],
                volume=prosody["volume"],
                connect_timeout=4,
                receive_timeout=10,
            )
            await comm.save(str(mp3_path))

        def _run_in_fresh_loop() -> None:
            asyncio.run(_save_edge())

        try:
            import time as _time
            last_exc: Exception | None = None
            for attempt_idx, backoff_s in enumerate((0.8, 1.6, 3.2)):
                mp3_path.unlink(missing_ok=True)
                try:
                    try:
                        asyncio.get_running_loop()
                        exc_box: list[BaseException] = []

                        def _thread_runner() -> None:
                            try:
                                _run_in_fresh_loop()
                            except BaseException as exc:  # pragma: no cover
                                exc_box.append(exc)

                        t = threading.Thread(target=_thread_runner, daemon=True)
                        t.start()
                        t.join(timeout=14.0)
                        if t.is_alive():
                            raise TimeoutError("edge-tts socket timed out")
                        if exc_box:
                            raise exc_box[0]
                    except RuntimeError:
                        _run_in_fresh_loop()

                    if mp3_path.exists() and mp3_path.stat().st_size >= 256:
                        last_exc = None
                        break
                    last_exc = RuntimeError(f"Empty edge-tts output on attempt {attempt_idx + 1}")
                except Exception as exc:
                    last_exc = exc
                if attempt_idx < 2:
                    _time.sleep(backoff_s)

            if last_exc is not None or not mp3_path.exists() or mp3_path.stat().st_size < 256:
                raise last_exc or RuntimeError("Edge-TTS failed after 3 attempts")

            run_media_cmd(
                [
                    self.settings.ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(mp3_path),
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    str(wav_path),
                ]
            )
            pcm, sr = read_wav_float32(wav_path)
            if len(pcm) < 64:
                return None
            return to_mono(pcm), int(sr), voice_name
        except Exception as exc:
            logger.warning("Edge-TTS (%s) unavailable after 3 attempts (%s); checking offline MMS-TTS Indic.", voice_name, exc)
            return None
        finally:
            mp3_path.unlink(missing_ok=True)
            wav_path.unlink(missing_ok=True)

    @classmethod
    def _synthesize_mms_tts_indic(
        cls,
        *,
        text: str,
        target_language: str,
    ) -> tuple[np.ndarray, int, str] | None:
        """Offline neural Indic VITS fallback (`facebook/mms-tts-*`) when cached locally."""
        iso_map = {
            "hi": "hin",
            "te": "tel",
            "kn": "kan",
            "ta": "tam",
            "ml": "mal",
            "mr": "mar",
            "bn": "ben",
            "gu": "guj",
            "pa": "pan",
            "or": "ory",
            "as": "asm",
        }
        iso3 = iso_map.get((target_language or "").lower()[:2])
        if not iso3:
            return None
        repo_id = f"facebook/mms-tts-{iso3}"
        try:
            import torch  # type: ignore
            from transformers import AutoTokenizer, VitsModel  # type: ignore
        except Exception:
            return None

        try:
            with cls._MODEL_LOCK:
                bundle = cls._MMS_TTS_CACHE.get(repo_id)
                if bundle is None:
                    tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
                    mdl = VitsModel.from_pretrained(repo_id, local_files_only=True)
                    bundle = (tok, mdl)
                    cls._MMS_TTS_CACHE[repo_id] = bundle
            tok, mdl = bundle
            inputs = tok(text, return_tensors="pt")
            with torch.no_grad():
                out = mdl(**inputs).waveform
            arr = to_mono(out.squeeze().cpu().numpy().astype(np.float32))
            if len(arr) < 64:
                return None
            return arr, int(getattr(mdl.config, "sampling_rate", 16000)), repo_id
        except Exception:
            return None

    @staticmethod
    def _run_kokoro_safe(
        kokoro: Kokoro,
        text: str,
        voice_name: str,
        kokoro_lang: str,
        target_language: str,
    ) -> tuple[np.ndarray, int]:
        """
        Run Kokoro synthesis safely.
        STRICT RULE: NEVER route Devanagari/Telugu/Kannada/Tamil scripts or Indic
        languages into an English (`en-us`) voice, and ALWAYS strip eSpeak language-switch
        tags like `(en)` / `(hi)` so Kokoro never speaks 'In ... hi'!
        """
        is_indic = _is_indic_target(target_language, text)
        safe_voice = voice_name
        safe_lang = kokoro_lang
        if is_indic:
            # Force native Kokoro Hindi pool if ever invoked offline on Indic text
            if not safe_voice.startswith(("hm_", "hf_")):
                safe_voice = "hf_alpha" if "_f" in safe_voice or safe_voice.startswith(("af_", "ef_", "ff_", "if_", "jf_", "pf_", "zf_")) else "hm_omega"
            safe_lang = "hi"

        # When Kokoro tokenizer is used on mixed scripts, clean IPA to strip (en)/(hi) spoken tags!
        try:
            tok = getattr(kokoro, "tokenizer", None)
            if tok is not None and hasattr(tok, "phonemize"):
                raw_ipa = tok.phonemize(text, lang=safe_lang)
                clean_ipa = _ESPEAK_LANG_TAG_RE.sub(" ", raw_ipa)
                clean_ipa = re.sub(r"\s+", " ", clean_ipa).strip()
                if clean_ipa:
                    samples, sr = kokoro.create(clean_ipa, voice=safe_voice, speed=1.0, is_phonemes=True)
                    if len(samples) > 0:
                        return np.asarray(samples, dtype=np.float32), int(sr)
        except Exception as exc:
            logger.debug("Kokoro pre-cleaned IPA failed (%s)", exc)

        try:
            samples, sr = kokoro.create(text, voice=safe_voice, speed=1.0, lang=safe_lang)
            if len(samples) > 0:
                return np.asarray(samples, dtype=np.float32), int(sr)
        except Exception as exc:
            logger.debug("Kokoro direct lang=%s fallback (%s)", safe_lang, exc)

        if is_indic:
            raise RuntimeError(
                f"Refusing to synthesize Indic text ({target_language}) via English Kokoro en-us fallback."
            )

        samples, sr = kokoro.create(text, voice=safe_voice, speed=1.0, lang="en-us")
        return np.asarray(samples, dtype=np.float32), int(sr)

    def synthesize_and_mux_chunk(
        self,
        job_id: str,
        chunk: ChunkRecord,
        segments: Sequence[SegmentRecord],
        speakers: Sequence[SpeakerRecord],
        target_language: str,
        job_workspace: Path,
        db: DatabaseManager,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> Path:
        """
        Synthesize all unlocked dialogue segments for a chunk, place at exact millisecond
        offsets, duck music while preserving untouched songs/BGM/fight SFX, and mux
        into chunk_XXXX_dubbed.mp4 with -c:v copy + soft .srt subtitles.
        """
        tts_dir = job_workspace / "tts" / f"chunk_{chunk.chunk_index:04d}"
        tts_dir.mkdir(parents=True, exist_ok=True)
        speaker_map = {s.speaker_label: s for s in speakers}

        eligible = [
            seg
            for seg in segments
            if not seg.skip_dub
            and seg.segment_type == "dialogue"
            and (seg.translated_text or seg.source_text).strip()
        ]
        total_lines = len(eligible)

        dialogue_wav_path = Path(chunk.dialogue_stem_path) if chunk.dialogue_stem_path else None
        for pos, seg in enumerate(eligible):
            if progress_callback is not None:
                progress_callback(pos + 1, total_lines, seg.speaker_label)
            spk = speaker_map.get(seg.speaker_label) or (speakers[0] if speakers else None)
            res = self.synthesize_segment(
                segment=seg,
                speaker=spk,
                target_language=target_language,
                output_dir=tts_dir,
                dialogue_wav_path=dialogue_wav_path,
                cinema_reverb=not chunk.bypass_stem_sep,
            )
            seg.tts_audio_path = str(res.tts_wav_path)
            seg.atempo_factor = res.atempo_factor
            seg.status = "synthesized"

        db.replace_chunk_segments(job_id, chunk.chunk_index, list(segments))

        rendered_mp4 = self.compose_and_mux_chunk(
            chunk=chunk,
            segments=segments,
            job_workspace=job_workspace,
        )
        chunk.rendered_video_path = str(rendered_mp4)
        chunk.checkpoint_stage = "completed"
        chunk.status = "completed"
        db.upsert_chunk(chunk)
        return rendered_mp4

    def compose_and_mux_chunk(
        self,
        chunk: ChunkRecord,
        segments: Sequence[SegmentRecord],
        job_workspace: Path,
    ) -> Path:
        """Assemble dubbed_dialogue timeline, mix stems with locked singing/SFX intact, and mux MP4."""
        sr = self.settings.stem_sample_rate
        n_total = max(int(round(chunk.duration_sec * sr)), sr)

        # Place every synthesized dialogue WAV at its exact offset without hard mid-word slicing
        ordered_segs = sorted(segments, key=lambda s: s.chunk_start_sec)
        dialogue_bus = np.zeros((n_total, 2), dtype=np.float32)
        for seg_idx_bus, seg in enumerate(ordered_segs):
            if seg.skip_dub or not seg.tts_audio_path:
                continue
            wav_path = Path(seg.tts_audio_path)
            if not wav_path.exists():
                continue
            clip, clip_sr = read_wav_float32(wav_path)
            mono = resample_mono(to_mono(clip), clip_sr, sr) if clip_sr != sr else to_mono(clip)
            stereo_clip = np.stack([mono, mono], axis=1)

            start_idx = max(0, int(round(seg.chunk_start_sec * sr)))
            # Allow up to +0.25s natural spillover into trailing silence before the next cue
            if seg_idx_bus + 1 < len(ordered_segs):
                next_start = max(seg.chunk_end_sec, ordered_segs[seg_idx_bus + 1].chunk_start_sec - 0.02)
            else:
                next_start = chunk.duration_sec
            allowed_end_sec = min(chunk.duration_sec, min(next_start, seg.chunk_end_sec + 0.25))
            allowed_end_sec = max(seg.chunk_end_sec, allowed_end_sec)
            max_end_idx = min(n_total, int(round(allowed_end_sec * sr)))
            avail = max(0, max_end_idx - start_idx)
            if avail <= 0 or stereo_clip.shape[0] == 0:
                continue

            # If synthesized audio still slightly exceeds spillover window, compress smoothly via FFmpeg atempo (<=1.30x)
            if stereo_clip.shape[0] > avail and avail > int(0.30 * sr):
                ratio = min(1.30, stereo_clip.shape[0] / float(avail))
                if ratio > 1.03:
                    tmp_fit_in = wav_path.parent / f"{seg.id}_pre_fit.wav"
                    tmp_fit_out = wav_path.parent / f"{seg.id}_post_fit.wav"
                    try:
                        write_wav_pcm16(tmp_fit_in, stereo_clip, sr)
                        run_media_cmd(
                            [
                                self.settings.ffmpeg_bin,
                                "-y",
                                "-nostdin",
                                "-v",
                                "error",
                                "-i",
                                str(tmp_fit_in),
                                "-af",
                                build_atempo_filter_chain(ratio),
                                "-acodec",
                                "pcm_s16le",
                                "-ar",
                                str(sr),
                                "-ac",
                                "2",
                                str(tmp_fit_out),
                            ]
                        )
                        fpcm, fsr = read_wav_float32(tmp_fit_out)
                        fmono = resample_mono(to_mono(fpcm), fsr, sr) if fsr != sr else to_mono(fpcm)
                        stereo_clip = np.stack([fmono, fmono], axis=1)
                    except Exception:
                        pass
                    finally:
                        tmp_fit_in.unlink(missing_ok=True)
                        tmp_fit_out.unlink(missing_ok=True)

            take = min(stereo_clip.shape[0], avail)
            placed = stereo_clip[:take].copy()
            fade_in = min(int(0.015 * sr), take // 4)
            fade_out = min(int(0.030 * sr), take // 3)
            if fade_in > 0:
                placed[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, np.newaxis]
            if fade_out > 0:
                placed[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, np.newaxis]
            dialogue_bus[start_idx : start_idx + take] += placed

        dialogue_bus = np.clip(dialogue_bus, -0.98, 0.98)

        mix_dir = job_workspace / "mix"
        mix_dir.mkdir(parents=True, exist_ok=True)
        dubbed_dlg_wav = mix_dir / f"chunk_{chunk.chunk_index:04d}_dubbed_dialogue.wav"
        write_wav_pcm16(dubbed_dlg_wav, dialogue_bus, sr)
        chunk.dubbed_audio_path = str(dubbed_dlg_wav)

        music_wav = (
            Path(chunk.music_stem_path)
            if chunk.music_stem_path and Path(chunk.music_stem_path).exists()
            else dubbed_dlg_wav
        )
        effects_wav = (
            Path(chunk.effects_stem_path)
            if chunk.effects_stem_path and Path(chunk.effects_stem_path).exists()
            else dubbed_dlg_wav
        )
        if not chunk.music_stem_path or not chunk.effects_stem_path:
            # Ensure valid silent stem placeholders if needed
            silent_wav = mix_dir / f"chunk_{chunk.chunk_index:04d}_silent.wav"
            write_wav_pcm16(silent_wav, np.zeros_like(dialogue_bus), sr)
            if not chunk.music_stem_path:
                music_wav = silent_wav
            if not chunk.effects_stem_path:
                effects_wav = silent_wav

        ducked_wav = mix_dir / f"chunk_{chunk.chunk_index:04d}_ducked.wav"
        has_real_stems = bool(chunk.music_stem_path and Path(chunk.music_stem_path).exists())
        if has_real_stems:
            # Smooth broadcast BGM ducking (-3.25 dB during active dialogue) without pumping LRA
            mus_raw, mus_sr = read_wav_float32(music_wav)
            if mus_sr != sr and mus_raw.size > 0:
                m0 = resample_mono(mus_raw[:, 0], mus_sr, sr)
                m1 = resample_mono(mus_raw[:, 1], mus_sr, sr) if mus_raw.shape[1] > 1 else m0
                mus_pcm = np.stack([m0, m1], axis=1)
            elif mus_raw.shape[1] == 1:
                mus_pcm = np.repeat(mus_raw, 2, axis=1)
            else:
                mus_pcm = mus_raw[:, :2]

            if chunk.effects_stem_path and Path(chunk.effects_stem_path).exists():
                sfx_raw, sfx_sr = read_wav_float32(effects_wav)
                if sfx_sr != sr and sfx_raw.size > 0:
                    s0 = resample_mono(sfx_raw[:, 0], sfx_sr, sr)
                    s1 = resample_mono(sfx_raw[:, 1], sfx_sr, sr) if sfx_raw.shape[1] > 1 else s0
                    sfx_pcm = np.stack([s0, s1], axis=1)
                elif sfx_raw.shape[1] == 1:
                    sfx_pcm = np.repeat(sfx_raw, 2, axis=1)
                else:
                    sfx_pcm = sfx_raw[:, :2]
            else:
                sfx_pcm = np.zeros_like(dialogue_bus)

            n_mix = max(dialogue_bus.shape[0], mus_pcm.shape[0], sfx_pcm.shape[0])
            d_pad = np.pad(dialogue_bus, ((0, max(0, n_mix - dialogue_bus.shape[0])), (0, 0)))[:n_mix]
            m_pad = np.pad(mus_pcm, ((0, max(0, n_mix - mus_pcm.shape[0])), (0, 0)))[:n_mix]
            s_pad = np.pad(sfx_pcm, ((0, max(0, n_mix - sfx_pcm.shape[0])), (0, 0)))[:n_mix]
            bgm_duck_env = _compute_bgm_duck_envelope(ordered_segs, n_mix, sr, duck_db=3.25)
            mixed_pcm = np.clip(d_pad + (bgm_duck_env * m_pad) + s_pad, -0.98, 0.98).astype(np.float32)
            mixed_sr = sr
            write_wav_pcm16(ducked_wav, mixed_pcm, mixed_sr)
        else:
            use_loudnorm = chunk.duration_sec >= 2.0
            cmd = build_sidechain_duck_command(
                ffmpeg_bin=self.settings.ffmpeg_bin,
                dubbed_dialogue_wav=dubbed_dlg_wav,
                music_stem_wav=music_wav,
                effects_stem_wav=effects_wav,
                output_wav=ducked_wav,
                include_loudnorm=use_loudnorm,
            )
            run_media_cmd(cmd)
            mixed_pcm, mixed_sr = read_wav_float32(ducked_wav)

        # Preserve original untouched audio verbatim across all locked singing/music/SFX intervals
        master_wav = mix_dir / f"chunk_{chunk.chunk_index:04d}_master.wav"
        if chunk.audio_path and Path(chunk.audio_path).exists():
            orig_pcm, orig_sr = read_wav_float32(Path(chunk.audio_path))
            if orig_sr != mixed_sr and orig_pcm.size > 0:
                ch0 = resample_mono(orig_pcm[:, 0], orig_sr, mixed_sr)
                ch1 = resample_mono(orig_pcm[:, 1], orig_sr, mixed_sr) if orig_pcm.shape[1] > 1 else ch0
                orig_pcm = np.stack([ch0, ch1], axis=1)
            elif orig_pcm.shape[1] == 1:
                orig_pcm = np.repeat(orig_pcm, 2, axis=1)
            if mixed_pcm.shape[1] == 1:
                mixed_pcm = np.repeat(mixed_pcm, 2, axis=1)
            n_common = min(mixed_pcm.shape[0], orig_pcm.shape[0])
            final_bus = mixed_pcm[:n_common].copy()
            orig_weight = compute_orig_mix_mask(segments, n_common, mixed_sr)
            final_bus = (
                orig_weight * orig_pcm[:n_common] + (1.0 - orig_weight) * final_bus
            )

            pre_master_wav = mix_dir / f"chunk_{chunk.chunk_index:04d}_premaster.wav"
            write_wav_pcm16(pre_master_wav, np.clip(final_bus, -0.98, 0.98), mixed_sr)

            # EBU R128 broadcast LUFS (+-0.8 LUFS) & LRA (<= +0.8 LU) parity calibration
            if chunk.duration_sec >= 1.5 and any(not s.skip_dub and s.segment_type == "dialogue" and s.tts_audio_path for s in ordered_segs):
                try:
                    orig_i, orig_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, Path(chunk.audio_path))
                    cur_i, cur_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, pre_master_wav)
                    work_bus = final_bus.copy()

                    # Tighten excessive dynamic range expansion before final integrated loudness match
                    if orig_lra >= 0.3 and cur_lra > (orig_lra + 0.55):
                        comp_wav = mix_dir / f"chunk_{chunk.chunk_index:04d}_comp.wav"
                        run_media_cmd(
                            [
                                self.settings.ffmpeg_bin,
                                "-y",
                                "-nostdin",
                                "-v",
                                "error",
                                "-i",
                                str(pre_master_wav),
                                "-af",
                                f"acompressor=threshold=-24dB:ratio=1.8:attack=25:release=250:makeup=1,alimiter=limit=0.95",
                                "-acodec",
                                "pcm_s16le",
                                "-ar",
                                str(mixed_sr),
                                "-ac",
                                "2",
                                str(comp_wav),
                            ]
                        )
                        work_pcm, _ = read_wav_float32(comp_wav)
                        work_bus = work_pcm[:, :2] if work_pcm.shape[1] >= 2 else np.repeat(work_pcm, 2, axis=1)
                        cur_i, cur_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, comp_wav)
                        comp_wav.unlink(missing_ok=True)

                    delta_db = float(np.clip(orig_i - cur_i, -9.0, 9.0))
                    if abs(delta_db) > 0.15:
                        gain_lin = float(10.0 ** (delta_db / 20.0))
                        # Keep locked songs/SFX untouched (orig_weight=1.0) while matching dubbed regions to source LUFS
                        n_g = min(work_bus.shape[0], orig_weight.shape[0])
                        seg_scale = orig_weight[:n_g] + (1.0 - orig_weight[:n_g]) * gain_lin
                        work_bus[:n_g] = work_bus[:n_g] * seg_scale
                        max_pk = float(np.max(np.abs(work_bus))) if work_bus.size else 0.0
                        if max_pk > 0.95:
                            work_bus = np.tanh(work_bus * (0.95 / max_pk) * 1.12) * 0.95

                    write_wav_pcm16(master_wav, np.clip(work_bus, -0.98, 0.98), mixed_sr)
                    # Second micro-verification pass if soft limiting shaved >0.35 LU
                    fin_i, _, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, master_wav)
                    rem_db = float(np.clip(orig_i - fin_i, -4.0, 4.0))
                    if abs(rem_db) > 0.35:
                        rem_gain = float(10.0 ** (rem_db / 20.0))
                        n_g = min(work_bus.shape[0], orig_weight.shape[0])
                        seg_scale2 = orig_weight[:n_g] + (1.0 - orig_weight[:n_g]) * rem_gain
                        work_bus[:n_g] = np.clip(work_bus[:n_g] * seg_scale2, -0.97, 0.97)
                        write_wav_pcm16(master_wav, work_bus, mixed_sr)
                except Exception as exc:
                    logger.debug("EBU R128 broadcast calibration skipped (%s)", exc)
                    write_wav_pcm16(master_wav, np.clip(final_bus, -0.98, 0.98), mixed_sr)
            else:
                write_wav_pcm16(master_wav, np.clip(final_bus, -0.98, 0.98), mixed_sr)
            pre_master_wav.unlink(missing_ok=True)
        else:
            write_wav_pcm16(master_wav, mixed_pcm, mixed_sr)

        # Write soft SRT subtitles and mux losslessly (-c:v copy)
        srt_path = _write_chunk_srt(segments, mix_dir / f"chunk_{chunk.chunk_index:04d}.srt")
        src_video = Path(chunk.video_path)
        ext = src_video.suffix.lower() if src_video.suffix.lower() in {".mp4", ".mkv"} else ".mp4"
        sub_codec = "srt" if ext == ".mkv" else "mov_text"

        rendered_dir = job_workspace / "rendered"
        rendered_dir.mkdir(parents=True, exist_ok=True)
        out_video = rendered_dir / f"chunk_{chunk.chunk_index:04d}_dubbed{ext}"

        mux_cmd = [
            self.settings.ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(src_video),
            "-i",
            str(master_wav),
            "-i",
            str(srt_path),
            "-map",
            "0:v:0?",
            "-map",
            "1:a:0",
            "-map",
            "2:s:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-c:s",
            sub_codec,
        ]
        if ext == ".mp4":
            mux_cmd.extend(["-movflags", "+faststart"])
        mux_cmd.append(str(out_video))
        run_media_cmd(mux_cmd)
        return out_video

    def regenerate_single_segment(
        self,
        job_id: str,
        segment: SegmentRecord,
        chunk: ChunkRecord,
        all_chunk_segments: Sequence[SegmentRecord],
        speakers: Sequence[SpeakerRecord],
        target_language: str,
        job_workspace: Path,
        db: DatabaseManager,
    ) -> tuple[SegmentRecord, Path]:
        """Fast <3s single-line regeneration: re-TTS only this segment & remux chunk MP4."""
        tts_dir = job_workspace / "tts" / f"chunk_{chunk.chunk_index:04d}"
        speaker_map = {s.speaker_label: s for s in speakers}
        spk = speaker_map.get(segment.speaker_label) or (speakers[0] if speakers else None)

        res = self.synthesize_segment(
            segment=segment,
            speaker=spk,
            target_language=target_language,
            output_dir=tts_dir,
            dialogue_wav_path=Path(chunk.dialogue_stem_path) if chunk.dialogue_stem_path else None,
            cinema_reverb=not chunk.bypass_stem_sep,
        )
        segment.tts_audio_path = str(res.tts_wav_path)
        segment.atempo_factor = res.atempo_factor
        segment.status = "regenerated"

        updated_segs: list[SegmentRecord] = []
        for s in all_chunk_segments:
            updated_segs.append(segment if s.id == segment.id else s)
        db.replace_chunk_segments(job_id, chunk.chunk_index, updated_segs)

        rendered_mp4 = self.compose_and_mux_chunk(
            chunk=chunk,
            segments=updated_segs,
            job_workspace=job_workspace,
        )
        chunk.rendered_video_path = str(rendered_mp4)
        chunk.status = "completed"
        chunk.checkpoint_stage = "completed"
        db.upsert_chunk(chunk)
        return segment, rendered_mp4

    def mix_chunk_stems(
        self,
        dialogue_track: Path,
        music_stem: Path,
        effects_stem: Path,
        locked_segments: Sequence[SegmentRecord],
        output_wav: Path,
    ) -> Path:
        """Mix dubbed dialogue with music and effects stems using FFmpeg sidechain ducking."""
        run_media_cmd(
            build_sidechain_duck_command(
                ffmpeg_bin=self.settings.ffmpeg_bin,
                dubbed_dialogue_wav=dialogue_track,
                music_stem_wav=music_stem,
                effects_stem_wav=effects_stem,
                output_wav=output_wav,
                include_loudnorm=True,
            )
        )
        return output_wav
