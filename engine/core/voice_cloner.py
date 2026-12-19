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

import time

import numpy as np
from kokoro_onnx import Kokoro

from engine.config import DubForgeSettings
from engine.core.emotion_analyzer import (
    build_indic_parler_description,
    detect_scene_acoustics,
    map_emotion_to_edge_tts_prosody,
    map_emotion_to_synthesis_controls,
)
from engine.core.indic_asr import INDIC_22_LANGS, normalize_indic_language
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
from engine.settings_store import load_runtime_settings

logger = logging.getLogger(__name__)


def detect_vocoder_buzz(samples: np.ndarray, sr: int) -> bool:
    """
    Detect stationary neural-vocoder buzz (e.g., 93.75 Hz Vocos hop-rate repetition)
    strictly inside the 150-4000 Hz active speech band with real stationary-buzz physics.
    """
    mono = to_mono(np.asarray(samples, dtype=np.float32)).reshape(-1)
    safe_sr = max(1, int(sr))
    dur = len(mono) / float(safe_sr)
    if mono.size < int(0.15 * safe_sr) or dur < 0.15:
        return False

    peak_val = float(np.max(np.abs(mono)))
    rms_val = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    if peak_val < 1e-5 or rms_val < 1e-6:
        return False

    # 1. Crest factor check: stationary buzz / square resonance has low crest factor (< 4.5 dB)
    peak_db = 20.0 * float(np.log10(peak_val + 1e-12))
    rms_db = 20.0 * float(np.log10(rms_val + 1e-12))
    crest_db = peak_db - rms_db
    if crest_db < 4.5:
        return True

    # 2. Short-frame RMS spread across 25 ms active windows
    spread_db: float | None = None
    frame_len = max(64, int(0.025 * safe_sr))
    n_frames = len(mono) // frame_len
    if n_frames >= 5:
        frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
        frm_rms = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12)
        act = frm_rms[frm_rms > -55.0]
        if act.size >= 4:
            p10, p90 = np.percentile(act, [10, 90])
            spread_db = float(p90 - p10)

    if spread_db is not None and spread_db < 1.5 and crest_db < 6.5:
        return True

    # Never flag healthy dynamic speech with crest_db >= 8.0 and spread_db >= 4.0
    if crest_db >= 8.0 and (spread_db is not None and spread_db >= 4.0):
        return False

    # 3. Speech-band (150-4000 Hz) first-half vs second-half mean-centered log-power correlation
    mid = len(mono) // 2
    h1 = mono[:mid].astype(np.float64)
    h2 = mono[mid : mid + len(h1)].astype(np.float64)
    if len(h1) >= 256 and spread_db is not None and spread_db < 2.5 and crest_db < 7.5:
        nfft = 2048
        freqs = np.fft.rfftfreq(nfft, d=1.0 / safe_sr)
        band_mask = (freqs >= 150.0) & (freqs <= 4000.0)
        if int(np.sum(band_mask)) >= 8:
            win_s = min(1024, len(h1))
            hop_s = max(128, win_s // 2)

            def _mean_log_spec(seg: np.ndarray) -> np.ndarray:
                win = np.hanning(win_s)
                acc = []
                for start in range(0, max(1, len(seg) - win_s + 1), hop_s):
                    chunk = seg[start : start + win_s]
                    if len(chunk) < win_s:
                        break
                    spec = np.log10(np.abs(np.fft.rfft(chunk * win, n=nfft)) ** 2 + 1e-12)
                    acc.append(spec[band_mask])
                if not acc:
                    w = np.hanning(len(seg))
                    spec = np.log10(np.abs(np.fft.rfft(seg * w, n=nfft)) ** 2 + 1e-12)
                    return spec[band_mask]
                return np.mean(acc, axis=0)

            ls1 = _mean_log_spec(h1)
            ls2 = _mean_log_spec(h2)
            c1 = ls1 - float(np.mean(ls1))
            c2 = ls2 - float(np.mean(ls2))
            denom = float(np.linalg.norm(c1) * np.linalg.norm(c2))
            if denom > 1e-9:
                speech_band_scorr = float(np.dot(c1, c2) / denom)
                if speech_band_scorr > 0.975:
                    return True

    return False


def inspect_remote_audio_clip(samples: np.ndarray, sr: int) -> dict[str, Any]:
    """Inspect a remote TTS waveform for hard clipping or collapsed dynamic range."""
    mono = to_mono(np.asarray(samples, dtype=np.float32))
    safe_sr = max(1, int(sr))
    dur = float(len(mono)) / float(safe_sr)
    if mono.size == 0:
        return {
            "duration_s": 0.0,
            "p10_db": -99.0,
            "p50_db": -99.0,
            "p90_db": -99.0,
            "spread_db": 0.0,
            "clip_ratio": 0.0,
            "is_hard_clipped": False,
        }
    clip_ratio = float(np.mean(np.abs(mono) >= 0.985))
    hop = max(1, int(0.05 * safe_sr))
    n_frames = len(mono) // hop
    if n_frames >= 1:
        frames = mono[: n_frames * hop].reshape(n_frames, hop).astype(np.float64)
        rms = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12)
        act = rms[rms > -50.0]
    else:
        rms_val = 20.0 * float(np.log10(np.sqrt(np.mean(mono.astype(np.float64) ** 2)) + 1e-12))
        act = np.array([rms_val], dtype=np.float64) if rms_val > -50.0 else np.empty(0, dtype=np.float64)

    if act.size > 0:
        p10, p50, p90 = [float(v) for v in np.percentile(act, [10, 50, 90])]
        spread = float(p90 - p10)
    else:
        p10 = p50 = p90 = -99.0
        spread = 0.0

    is_hard_clipped = bool(
        clip_ratio > 0.15 or (dur >= 0.5 and act.size > 0 and spread < 1.2 and p50 > -1.5)
    )
    is_buzz = detect_vocoder_buzz(mono, safe_sr)
    return {
        "duration_s": dur,
        "p10_db": p10,
        "p50_db": p50,
        "p90_db": p90,
        "spread_db": spread,
        "clip_ratio": clip_ratio,
        "is_hard_clipped": is_hard_clipped,
        "is_vocoder_buzz": is_buzz,
    }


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
    *,
    pre_mute_sec: float = 0.12,
    post_mute_sec: float = 0.48,
    lock_clamp_gap_sec: float = 0.05,
    preserve_unmasked_gaps: bool = False,
) -> np.ndarray:
    """
    Build per-sample blend mask `orig_weight` [0.0 .. 1.0] for the untouched original audio mix:
    - Keeps 1.0 across verified `singing`, `sfx`, `music`, and `secondary_language_locked` (`skip_dub=True`) windows
      (and across untouched BGM/SFX gaps when `preserve_unmasked_gaps=True`).
    - Forces strict 0.0 across every active dubbed dialogue cue expanded asymmetrically, clamped safely
      before any following locked cue so source syllables never bleed back in.
    - Applies smooth 25 ms crossfade ramps (`np.linspace`) on all masked/unmasked transitions.
    """
    if total_samples <= 0 or sample_rate <= 0:
        return np.zeros((0, 1), dtype=np.float32)

    raw_mask = np.ones(total_samples, dtype=np.float32) if preserve_unmasked_gaps else np.zeros(total_samples, dtype=np.float32)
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
        m_start = max(0.0, seg.chunk_start_sec - pre_mute_sec)
        m_end = seg.chunk_end_sec + post_mute_sec
        following = [
            lk.chunk_start_sec
            for lk in locked_segs
            if lk.chunk_start_sec >= (seg.chunk_end_sec - 0.02)
        ]
        if following:
            earliest_next = min(following)
            m_end = min(m_end, max(seg.chunk_start_sec, earliest_next - lock_clamp_gap_sec))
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
    {"hi", "te", "kn", "ta", "ml", "bn", "mr", "gu", "pa", "or", "as", "ur"}
)
INDICF5_SUPPORTED_LANGS: frozenset[str] = frozenset(
    {"as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}
)

_PARLER_CHAR_PERSONAS: dict[str, list[str]] = {
    "male": [
        "Rohit (bright young hero voice, agile expressive pitch)",
        "Aryan (deep mature baritone voice, heavy chest resonance)",
        "Karan (authoritative senior character voice, measured gravelly delivery)",
        "Vikram (warm dynamic mid-tone male voice)",
    ],
    "female": [
        "Divya (clear youthful female lead voice, expressive articulation)",
        "Meera (warm poised female voice, natural cinema inflection)",
        "Lakshmi (mature confident female voice, crisp phrasing)",
        "Ananya (lively bright female voice)",
    ],
}

_EDGE_TTS_CHAR_OFFSETS: list[tuple[int, int]] = [
    (0, 0),
    (2, 4),
    (-12, -4),
    (-8, -7),
    (4, 2),
    (-6, 0),
]

_LOANWORD_TRANSLIT_LEXICON: dict[str, tuple[tuple[str, str], ...]] = {
    "hi": (
        ("love letter", "लव लेटर"),
        ("leave letter", "लीव लेटर"),
        ("pan-india", "पैन इंडिया"),
        ("pan india", "पैन इंडिया"),
        ("thank you", "थैंक यू"),
        ("mister", "मिस्टर"),
        ("madam", "मैडम"),
        ("problem", "प्रॉब्लम"),
        ("breakup", "ब्रेकअप"),
        ("accept", "एक्सेप्ट"),
        ("follow", "फॉलो"),
        ("police", "पुलिस"),
        ("number", "नंबर"),
        ("justice", "जस्टिस"),
        ("please", "प्लीज़"),
        ("sorry", "सॉरी"),
        ("hello", "हेलो"),
        ("lover", "लवर"),
        ("court", "कोर्ट"),
        ("phone", "फोन"),
        ("case", "केस"),
        ("call", "कॉल"),
        ("hero", "हीरो"),
        ("boss", "बॉस"),
        ("okay", "ओके"),
        ("sir", "सर"),
        ("ok", "ओके"),
        ("mr", "मिस्टर"),
    ),
    "kn": (
        ("love letter", "ಲವ್ ಲೆಟರ್"),
        ("leave letter", "ಲೀವ್ ಲೆಟರ್"),
        ("pan-india", "ಪ್ಯಾನ್ ಇಂಡಿಯಾ"),
        ("pan india", "ಪ್ಯಾನ್ ಇಂಡಿಯಾ"),
        ("thank you", "ಥ್ಯಾಂಕ್ ಯು"),
        ("mister", "ಮಿಸ್ಟರ್"),
        ("madam", "ಮೇಡಮ್"),
        ("problem", "ಪ್ರಾಬ್ಲಮ್"),
        ("breakup", "ಬ್ರೇಕಪ್"),
        ("accept", "ಎಕ್ಸೆಪ್ಟ್"),
        ("follow", "ಫಾಲೋ"),
        ("police", "ಪೊಲೀಸ್"),
        ("number", "ನಂಬರ್"),
        ("justice", "ಜಸ್ಟಿಸ್"),
        ("please", "ಪ್ಲೀಸ್"),
        ("sorry", "ಸಾರಿ"),
        ("hello", "ಹಲೋ"),
        ("lover", "ಲವರ್"),
        ("court", "ಕೋರ್ಟ್"),
        ("phone", "ಫೋನ್"),
        ("case", "ಕೇಸ್"),
        ("call", "ಕಾಲ್"),
        ("hero", "ಹೀರೋ"),
        ("boss", "ಬಾಸ್"),
        ("okay", "ಓಕೆ"),
        ("sir", "ಸರ್"),
        ("ok", "ಓಕೆ"),
        ("mr", "ಮಿಸ್ಟರ್"),
    ),
}

_DEVA_CONSONANTS: dict[str, str] = {
    "ch": "च", "sh": "श", "th": "थ", "ph": "फ", "bh": "भ", "kh": "ख", "gh": "घ", "jh": "झ",
    "b": "ब", "c": "क", "d": "ड", "f": "फ", "g": "ग", "h": "ह", "j": "ज", "k": "क", "l": "ल",
    "m": "म", "n": "न", "p": "प", "q": "क", "r": "र", "s": "स", "t": "ट", "v": "व", "w": "व",
    "x": "क्स", "y": "य", "z": "ज़",
}
_DEVA_MATRAS: dict[str, str] = {"aa": "ा", "ee": "ी", "oo": "ू", "a": "ै", "e": "े", "i": "ि", "o": "ो", "u": "ु", "y": "ी"}
_DEVA_INDEP: dict[str, str] = {"aa": "आ", "ee": "ई", "oo": "ऊ", "a": "ए", "e": "ए", "i": "इ", "o": "ओ", "u": "उ"}
_KNDA_CONSONANTS: dict[str, str] = {
    "ch": "ಚ", "sh": "ಶ", "th": "ಥ", "ph": "ಫ", "bh": "ಭ", "kh": "ಖ", "gh": "ಘ", "jh": "ಝ",
    "b": "ಬ", "c": "ಕ", "d": "ಡ", "f": "ಫ", "g": "ಗ", "h": "ಹ", "j": "ಜ", "k": "ಕ", "l": "ಲ",
    "m": "ಮ", "n": "ನ", "p": "ಪ", "q": "ಕ", "r": "ರ", "s": "ಸ", "t": "ಟ", "v": "ವ", "w": "ವ",
    "x": "ಕ್ಸ್", "y": "ಯ", "z": "ಜ",
}
_KNDA_MATRAS: dict[str, str] = {"aa": "ಾ", "ee": "ೀ", "oo": "ೂ", "a": "್ಯಾ", "e": "ೆ", "i": "ಿ", "o": "ೋ", "u": "ು", "y": "ಿ"}
_KNDA_INDEP: dict[str, str] = {"aa": "ಆ", "ee": "ಈ", "oo": "ಊ", "a": "ಎ", "e": "ಎ", "i": "ಇ", "o": "ಒ", "u": "ಉ"}


def _phonetic_english_word_to_indic(word: str, short_lang: str) -> str:
    """Deterministic fallback transliterator for unseen embedded English words in Hindi/Kannada."""
    w = word.lower().strip()
    if not w:
        return word
    if short_lang == "kn":
        cons, mats, indep = _KNDA_CONSONANTS, _KNDA_MATRAS, _KNDA_INDEP
        virama = "್"
    elif short_lang in ("hi", "mr", "ne", "sa"):
        cons, mats, indep = _DEVA_CONSONANTS, _DEVA_MATRAS, _DEVA_INDEP
        virama = "्"
    else:
        return word

    out: list[str] = []
    i = 0
    prev_was_c = False
    while i < len(w):
        dig = w[i : i + 2]
        if dig in mats:
            if prev_was_c:
                out.append(mats[dig])
            else:
                out.append(indep[dig])
            prev_was_c = False
            i += 2
            continue
        if dig in cons:
            if prev_was_c:
                out.append(virama)
            out.append(cons[dig])
            prev_was_c = True
            i += 2
            continue
        ch = w[i]
        if ch in mats:
            if prev_was_c:
                if ch == "a" and i + 1 < len(w):
                    pass
                else:
                    out.append(mats[ch])
            else:
                out.append(indep.get(ch, ""))
            prev_was_c = False
        elif ch in cons:
            if prev_was_c:
                out.append(virama)
            out.append(cons[ch])
            prev_was_c = True
        else:
            prev_was_c = False
        i += 1
    if prev_was_c:
        out.append(virama)
    res = "".join(out)
    return res or word


def prepare_tts_text(text: str, target_lang: str, backend: str = "indic_f5") -> str:
    """
    Prepare TTS synthesis text per backend:
    - Strips leaked [SPEAKER_XX], stage directions, and synthetic 'In ' prefixes.
    - Transliterates stray Perso-Arabic characters for non-Urdu targets.
    - Keep clean cinema English loanwords intact for subtitles / Chatterbox / Edge-TTS.
    - Transliterate embedded Latin/English loanwords cleanly into target Indic script
      immediately before `indic_f5` / `indic_parler` inference.
    """
    clean = sanitize_dubbing_tts_text(text, target_lang)
    clean = re.sub(r"[\(\[]\s*(?:angry|shouting|sad|happy|surprised|pleading|sarcastic|tense|pause|sighs?)\s*[\)\]]", " ", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s+", " ", clean).strip()

    short_lang = (target_lang or "hi").strip().lower()[:2]
    if short_lang not in _NON_URDU_ARABIC_EXCLUDED and _PERSO_ARABIC_TTS_RE.search(clean):
        cleaned = _cleanup_target_script_for_tts("", clean, short_lang)
        if cleaned:
            clean = cleaned

    b_low = (backend or "").strip().lower()
    if b_low not in ("indic_f5", "indicf5", "indicf5_actor_clone", "dubbing_artist_bank", "artist_bank", "indic_parler"):
        return clean

    short_lang = (target_lang or "hi").strip().lower()[:2]
    lex = _LOANWORD_TRANSLIT_LEXICON.get(short_lang)
    if lex:
        for eng_phrase, nat_phrase in lex:
            clean = re.sub(rf"(?<![A-Za-z]){re.escape(eng_phrase)}(?![A-Za-z])", nat_phrase, clean, flags=re.IGNORECASE)

    if short_lang in ("hi", "kn", "mr"):
        clean = re.sub(
            r"\b[A-Za-z]{2,}\b",
            lambda m: _phonetic_english_word_to_indic(m.group(0), short_lang),
            clean,
        )
    return re.sub(r"\s+", " ", clean).strip()


def resolve_tts_engine(
    target_lang: str,
    requested_engine: str = "auto",
    worker_health: dict[str, Any] | None = None,
    commercial_safe_only: bool = False,
) -> dict[str, Any]:
    """
    Deterministic Auto Smart TTS Router for DubForge v2.6 Stage 6:
    - Indic target: T4 indic_f5 -> T4 indic_parler -> (hi ONLY: T4 chatterbox) -> CPU fallback.
      NEVER routes non-Hindi Indic (kn, te, ta, ml, etc.) to base Chatterbox.
    - Global target: T4 chatterbox -> CPU fallback.
    - Respects `commercial_safe_only=True`: strictly blocks `edge_tts` everywhere and
      reports actionable commercial-safe fallback guidance if no safe engine is available.
    """
    tgt_norm = normalize_indic_language(target_lang)
    short_tgt = (tgt_norm or target_lang or "en").strip().lower()[:2]
    is_indic = tgt_norm in INDIC_22_LANGS or short_tgt in INDIC_LANGUAGE_CODES

    req_raw = (requested_engine or "auto").strip().lower()
    req_alias = {
        "indicf5": "indic_f5",
        "indicf5_actor_clone": "indic_f5",
        "dubbing_artist_bank": "artist_bank",
        "chatterbox_hi": "chatterbox",
        "cloned": "chatterbox",
        "draft_cpu": "fast_cpu",
    }.get(req_raw, req_raw)

    wh = worker_health or {}
    t4_ok = bool(wh) and str(wh.get("status", "ok")).lower() == "ok"
    f5_loaded = t4_ok and bool(wh.get("indic_f5_loaded"))
    parler_loaded = t4_ok and bool(wh.get("indic_parler_loaded"))
    chatterbox_loaded = t4_ok and bool(wh.get("chatterbox_loaded"))

    blocked: list[str] = []

    def _local_cpu_fallback() -> dict[str, Any]:
        if commercial_safe_only:
            blocked.append("edge_tts:commercial_safe_only")
            if short_tgt in ("en", "es", "fr", "it", "ja", "pt", "zh", "hi") and not (is_indic and short_tgt != "hi"):
                # Hindi / English / global Kokoro ONNX is Apache-2.0 (commercial_safe=True)
                warn = (
                    "Commercial-Safe Mode blocked Edge-TTS; using Apache-2.0 Kokoro CPU voice "
                    "(connect T4 Worker IndicF5 / Indic-Parler for studio voice)."
                )
                return {
                    "requested_engine": req_raw,
                    "engine": "kokoro",
                    "worker_voice_engine": "",
                    "display_label": "Auto → Kokoro CPU (Safe)",
                    "uses_t4_worker": False,
                    "commercial_safe": True,
                    "draft_cpu_fallback_warning": warn,
                    "blocked_engines": blocked,
                }
            warn = (
                f"Commercial-Safe Only blocked Edge-TTS for '{short_tgt}'. "
                "Connect Kaggle T4 Worker (IndicF5 / Indic-Parler) or install local Indic-Parler / Piper."
            )
            return {
                "requested_engine": req_raw,
                "engine": "commercial_safe_action_required",
                "worker_voice_engine": "",
                "display_label": "Safe Mode: Connect T4 GPU",
                "uses_t4_worker": False,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": warn,
                "blocked_engines": blocked,
            }

        if not is_indic and short_tgt in ("en", "es", "fr", "it", "ja", "pt", "zh"):
            return {
                "requested_engine": req_raw,
                "engine": "kokoro",
                "worker_voice_engine": "",
                "display_label": "Auto → Kokoro CPU" if req_alias == "auto" else "Fast CPU (Kokoro)",
                "uses_t4_worker": False,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": "T4 GPU offline — using CPU draft voices",
                "blocked_engines": blocked,
            }
        return {
            "requested_engine": req_raw,
            "engine": "edge_tts",
            "worker_voice_engine": "",
            "display_label": "Auto → CPU Draft" if req_alias == "auto" else "Fast CPU Draft",
            "uses_t4_worker": False,
            "commercial_safe": False,
            "draft_cpu_fallback_warning": "T4 GPU offline — using CPU draft voices",
            "blocked_engines": blocked,
        }

    # Explicit overrides (while strictly enforcing non-Hindi Indic safety + commercial_safe_only)
    if req_alias == "fast_cpu":
        return _local_cpu_fallback()

    if req_alias == "artist_bank":
        if is_indic and f5_loaded and tgt_norm in INDICF5_SUPPORTED_LANGS:
            return {
                "requested_engine": req_raw,
                "engine": "indic_f5",
                "worker_voice_engine": "indicf5",
                "display_label": "Artist Bank → IndicF5 (T4)",
                "uses_t4_worker": True,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": None,
                "blocked_engines": blocked,
            }
        return {
            "requested_engine": req_raw,
            "engine": "artist_bank",
            "worker_voice_engine": "indicf5" if is_indic else "chatterbox_hi",
            "display_label": "Dubbing Artist Bank",
            "uses_t4_worker": bool(t4_ok),
            "commercial_safe": not commercial_safe_only or t4_ok,
            "draft_cpu_fallback_warning": None if t4_ok else "T4 GPU offline — using CPU draft voices",
            "blocked_engines": blocked + (["edge_tts:commercial_safe_only"] if commercial_safe_only else []),
        }

    if req_alias == "indic_f5":
        if is_indic and f5_loaded and tgt_norm in INDICF5_SUPPORTED_LANGS:
            return {
                "requested_engine": req_raw,
                "engine": "indic_f5",
                "worker_voice_engine": "indicf5",
                "display_label": "IndicF5 (T4)",
                "uses_t4_worker": True,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": None,
                "blocked_engines": blocked,
            }
        if parler_loaded and is_indic:
            return {
                "requested_engine": req_raw,
                "engine": "indic_parler",
                "worker_voice_engine": "indic_parler",
                "display_label": "Indic-Parler (T4 Fallback)",
                "uses_t4_worker": True,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": None,
                "blocked_engines": blocked,
            }
        return _local_cpu_fallback()

    if req_alias == "indic_parler":
        if parler_loaded:
            return {
                "requested_engine": req_raw,
                "engine": "indic_parler",
                "worker_voice_engine": "indic_parler",
                "display_label": "Indic-Parler (T4)",
                "uses_t4_worker": True,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": None,
                "blocked_engines": blocked,
            }
        return _local_cpu_fallback()

    if req_alias == "chatterbox":
        if is_indic and short_tgt != "hi":
            # NEVER route Kannada/Telugu/Tamil/Malayalam to base Chatterbox
            blocked.append(f"chatterbox:unsupported_indic_{short_tgt}")
        elif chatterbox_loaded:
            return {
                "requested_engine": req_raw,
                "engine": "chatterbox",
                "worker_voice_engine": "chatterbox",
                "display_label": "Chatterbox-HI (T4)" if short_tgt == "hi" else "Chatterbox (T4)",
                "uses_t4_worker": True,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": None,
                "blocked_engines": blocked,
            }

    # Auto Smart Router (or redirected Indic override):
    if is_indic:
        if f5_loaded and tgt_norm in INDICF5_SUPPORTED_LANGS:
            return {
                "requested_engine": req_raw,
                "engine": "indic_f5",
                "worker_voice_engine": "indicf5",
                "display_label": "Auto → IndicF5 (T4)",
                "uses_t4_worker": True,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": None,
                "blocked_engines": blocked,
            }
        if parler_loaded:
            return {
                "requested_engine": req_raw,
                "engine": "indic_parler",
                "worker_voice_engine": "indic_parler",
                "display_label": "Auto → Indic-Parler (T4)",
                "uses_t4_worker": True,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": None,
                "blocked_engines": blocked,
            }
        if short_tgt == "hi" and chatterbox_loaded:
            return {
                "requested_engine": req_raw,
                "engine": "chatterbox",
                "worker_voice_engine": "chatterbox",
                "display_label": "Auto → Chatterbox-HI (T4)",
                "uses_t4_worker": True,
                "commercial_safe": True,
                "draft_cpu_fallback_warning": None,
                "blocked_engines": blocked,
            }
        if short_tgt != "hi" and chatterbox_loaded and f"chatterbox:unsupported_indic_{short_tgt}" not in blocked:
            blocked.append(f"chatterbox:unsupported_indic_{short_tgt}")
        return _local_cpu_fallback()

    # Global non-Indic target
    if chatterbox_loaded:
        return {
            "requested_engine": req_raw,
            "engine": "chatterbox",
            "worker_voice_engine": "chatterbox",
            "display_label": "Auto → Chatterbox (T4)",
            "uses_t4_worker": True,
            "commercial_safe": True,
            "draft_cpu_fallback_warning": None,
            "blocked_engines": blocked,
        }
    return _local_cpu_fallback()


def measure_leading_silence_ms(
    samples: np.ndarray,
    sample_rate: int,
    threshold_db: float = -40.0,
) -> float:
    """Return leading sub-threshold silence duration in milliseconds."""
    arr = to_mono(np.asarray(samples, dtype=np.float32))
    if arr.size == 0 or sample_rate <= 0:
        return 0.0
    thr = float(10.0 ** (threshold_db / 20.0))
    active = np.flatnonzero(np.abs(arr) >= thr)
    if active.size == 0:
        return round((arr.size / float(sample_rate)) * 1000.0, 2)
    return round((int(active[0]) / float(sample_rate)) * 1000.0, 2)


def _trim_pcm_silence_fast(
    samples: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -40.0,
    word_count: int = 0,
) -> tuple[np.ndarray, float]:
    """
    Strictly outer-edge-only leading/trailing silence removal using 10 ms frame RMS,
    adaptive <= -38 dBFS floor (min(-40.0, peak_db - 32.0)), 25 ms leading pre-roll
    (clamped to 19 ms when needed to keep lead_sil < 20 ms), 50 ms trailing release,
    smooth 6 ms cosine fades, and an anti-chop trim-safety fallback.
    """
    mono = to_mono(np.asarray(samples, dtype=np.float32))
    if mono.size == 0 or sr <= 0:
        return mono, 0.0
    peak_val = float(np.max(np.abs(mono)))
    if peak_val < 1e-5:
        return mono, measure_leading_silence_ms(mono, sr, threshold_db=threshold_db)

    peak_db = 20.0 * float(np.log10(peak_val + 1e-12))
    eff_thr_db = min(float(threshold_db), -38.0, peak_db - 32.0)
    rms_thr = float(10.0 ** (eff_thr_db / 20.0))

    frame_len = max(1, int(0.010 * sr))
    n_frames = mono.size // frame_len
    if n_frames < 1:
        return mono, measure_leading_silence_ms(mono, sr, threshold_db=threshold_db)

    frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
    frm_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    active_frames = np.flatnonzero(frm_rms >= rms_thr)
    if active_frames.size == 0:
        return mono, measure_leading_silence_ms(mono, sr, threshold_db=threshold_db)

    first_frame = int(active_frames[0])
    last_frame = int(active_frames[-1])
    raw_start = max(0, first_frame * frame_len - int(0.025 * sr))

    # Clamp leading pre-roll to 19 ms only when needed to keep measure_leading_silence_ms < 20 ms
    sample_thr = float(10.0 ** (threshold_db / 20.0))
    search_end = min(mono.size, (first_frame + 2) * frame_len)
    above = np.flatnonzero(np.abs(mono[raw_start:search_end]) >= sample_thr)
    if above.size > 0 and int(above[0]) > int(0.019 * sr):
        start_samp = max(0, raw_start + int(above[0]) - int(0.019 * sr))
    else:
        start_samp = raw_start

    end_samp = min(mono.size, (last_frame + 1) * frame_len + int(0.050 * sr))
    trimmed = mono[start_samp:end_samp].copy()

    raw_dur = mono.size / float(sr)
    trimmed_dur = trimmed.size / float(sr)
    too_short_rel = (trimmed_dur < 0.55 * raw_dur) and (trimmed_dur < 0.85)
    too_short_words = (word_count >= 2) and (trimmed_dur < max(0.30, 0.14 * float(word_count)))
    if too_short_rel or too_short_words:
        msg = (
            f"[Stage 6] Trim guard: keeping conservative outer-trimmed WAV "
            f"(raw={raw_dur:.2f}s, candidate={trimmed_dur:.2f}s, words={word_count})"
        )
        logger.warning(msg)
        print(msg, flush=True)
        trimmed = mono.copy()

    fade_in = min(int(0.006 * sr), trimmed.size // 4)
    fade_out = min(int(0.006 * sr), trimmed.size // 4)
    if fade_in > 0:
        t_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_in, dtype=np.float32)))
        trimmed[:fade_in] *= t_in.astype(np.float32, copy=False)
    if fade_out > 0:
        t_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_out, dtype=np.float32)))
        trimmed[-fade_out:] *= t_out.astype(np.float32, copy=False)
    return trimmed, measure_leading_silence_ms(trimmed, sr, threshold_db=threshold_db)


def trim_reference_audio_window(
    samples: np.ndarray,
    sr: int,
    *,
    max_sec: float = 4.8,
) -> np.ndarray:
    """
    Trim silence and extract the cleanest highest-energy contiguous window <= max_sec
    so IndicF5 receives an unbloated <=4.8s reference clip.
    """
    mono = to_mono(np.asarray(samples, dtype=np.float32))
    if mono.size == 0 or sr <= 0:
        return mono
    trimmed, _ = _trim_pcm_silence_fast(mono, sr, threshold_db=-42.0)
    max_samples = max(int(0.5 * sr), int(max_sec * sr))
    if trimmed.size <= max_samples:
        out = trimmed.copy()
    else:
        hop = max(1, int(0.05 * sr))
        win_n = max_samples
        sq = trimmed.astype(np.float64) ** 2
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        best_start = 0
        best_energy = -1.0
        for start in range(0, max(1, trimmed.size - win_n + 1), hop):
            e = float(csum[start + win_n] - csum[start])
            if e > best_energy:
                best_energy = e
                best_start = start
        out = trimmed[best_start : best_start + win_n].copy()
        fade = min(int(0.005 * sr), out.size // 8)
        if fade > 0:
            out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1e-5:
        out = out * (0.707 / peak)
    return out.astype(np.float32, copy=False)


def _emotion_intensity_tier(emotion: str, intensity: float) -> str:
    em = (emotion or "neutral").strip().lower()
    if em in ("angry", "shouting", "authoritative", "intense") or float(intensity or 0.0) >= 0.68:
        return "intense"
    return "calm"


def select_same_actor_emotion_reference(
    *,
    speaker_id: str,
    current_turn: dict[str, Any],
    speaker_turns: Sequence[dict[str, Any]],
    dialogue_wav_path: Path | None,
    default_ref_wav: Path | None,
    default_ref_text: str,
    ref_cache_dir: Path,
    dialogue_audio: tuple[np.ndarray, int] | None = None,
    max_ref_sec: float = 4.8,
) -> dict[str, Any]:
    """
    Build/select a mood-matched <=4.8s reference clip strictly from the same speaker's
    isolated stage1_dialogue.wav turns (never swapping speaker identity).
    """
    ref_cache_dir.mkdir(parents=True, exist_ok=True)
    target_sr = 24000
    tid = str(current_turn.get("turn_id") or "turn")
    cur_em = str(current_turn.get("emotion") or "neutral")
    cur_int = float(current_turn.get("intensity") or 0.55)
    cur_tier = _emotion_intensity_tier(cur_em, cur_int)
    cur_dur = max(0.0, float(current_turn.get("end_s", 0.0)) - float(current_turn.get("start_s", 0.0)))
    cur_src = str(current_turn.get("source_text") or "").strip()

    dlg_mono: np.ndarray | None = None
    dlg_sr = 48000
    if dialogue_audio is not None:
        dlg_mono, dlg_sr = dialogue_audio
    elif dialogue_wav_path is not None and dialogue_wav_path.exists():
        try:
            pcm_raw, dlg_sr = read_wav_float32(dialogue_wav_path)
            dlg_mono = to_mono(pcm_raw)
        except Exception:
            dlg_mono = None

    def _slice_turn_audio(turn_obj: dict[str, Any]) -> tuple[np.ndarray | None, float]:
        if dlg_mono is None or dlg_mono.size == 0:
            return None, -99.0
        st_s = float(turn_obj.get("start_s", 0.0))
        en_s = float(turn_obj.get("end_s", 0.0))
        sl = slice_audio(dlg_mono, dlg_sr, st_s, en_s)
        if sl.size < int(0.4 * dlg_sr):
            return None, -99.0
        rms_db = _measure_active_rms_db(sl)
        return sl, rms_db

    # Same-speaker guarantee: filter strictly to speaker_id
    own_turns = [t for t in speaker_turns if str(t.get("speaker_id") or "") == speaker_id]

    chosen_samples: np.ndarray | None = None
    chosen_text = (default_ref_text or cur_src).strip()
    chosen_turn_id: str | None = None
    reason = "speaker_default_capped"

    # 1. Prefer the turn's own clean slice when 1.8s <= dur <= 5.0s (or >5.0s capped to <=4.8s)
    cur_sl, cur_rms = _slice_turn_audio(current_turn)
    if cur_dur >= 1.8 and cur_sl is not None and cur_rms > -34.0 and cur_src:
        chosen_samples = resample_mono(cur_sl, dlg_sr, target_sr)
        chosen_text = cur_src
        chosen_turn_id = tid
        reason = "current_turn_slice"
    # 2. If own slice is <1.8s (intense short turn) or failed RMS/text, search same-actor same-tier clean turns
    elif (cur_dur < 1.8 and cur_tier == "intense") or cur_dur >= 1.8:
        best_cand: tuple[float, dict[str, Any], np.ndarray, str] | None = None
        for cand in own_turns:
            cand_tid = str(cand.get("turn_id") or "")
            cand_dur = max(0.0, float(cand.get("end_s", 0.0)) - float(cand.get("start_s", 0.0)))
            cand_src = str(cand.get("source_text") or "").strip()
            if not cand_src or cand_dur < 1.8:
                continue
            cand_em = str(cand.get("emotion") or "neutral")
            cand_int = float(cand.get("intensity") or 0.55)
            if _emotion_intensity_tier(cand_em, cand_int) != cur_tier:
                continue
            cand_sl, cand_rms = _slice_turn_audio(cand)
            if cand_sl is None or cand_rms <= -34.0:
                continue
            score = abs(cand_int - cur_int) + (0.2 if cand_dur > 5.0 else 0.0)
            if best_cand is None or score < best_cand[0]:
                best_cand = (score, cand, cand_sl, cand_src)
        if best_cand is not None:
            _, best_t, best_sl, best_src = best_cand
            chosen_samples = resample_mono(best_sl, dlg_sr, target_sr)
            chosen_text = best_src
            chosen_turn_id = str(best_t.get("turn_id") or "")
            reason = "same_actor_tier_match"

    # 3. Fallback to speaker's default stage3_refs/SPEAKER_XX.wav (capped cleanly <= 4.8s)
    if chosen_samples is not None:
        capped = trim_reference_audio_window(chosen_samples, target_sr, max_sec=max_ref_sec)
        cache_name = f"{speaker_id}_{chosen_turn_id or tid}.wav"
        out_path = ref_cache_dir / cache_name
        write_wav_pcm16(out_path, capped, target_sr)
        return {
            "ref_wav_path": out_path,
            "ref_text": chosen_text,
            "ref_duration_s": round(len(capped) / float(target_sr), 3),
            "source_turn_id": chosen_turn_id,
            "tier": cur_tier,
            "selection_reason": reason,
        }

    if default_ref_wav is not None and default_ref_wav.exists():
        try:
            def_pcm, def_sr = read_wav_float32(default_ref_wav)
            def_24k = resample_mono(to_mono(def_pcm), def_sr, target_sr)
            capped_def = trim_reference_audio_window(def_24k, target_sr, max_sec=max_ref_sec)
            out_path = ref_cache_dir / f"{speaker_id}_default_4800ms.wav"
            write_wav_pcm16(out_path, capped_def, target_sr)
            return {
                "ref_wav_path": out_path,
                "ref_text": chosen_text,
                "ref_duration_s": round(len(capped_def) / float(target_sr), 3),
                "source_turn_id": None,
                "tier": cur_tier,
                "selection_reason": "speaker_default_capped",
            }
        except Exception:
            pass

    return {
        "ref_wav_path": default_ref_wav,
        "ref_text": chosen_text,
        "ref_duration_s": 0.0,
        "source_turn_id": None,
        "tier": cur_tier,
        "selection_reason": "speaker_default_raw",
    }


def strip_leading_trailing_silence(
    ffmpeg_bin: str,
    in_wav: Path,
    out_wav: Path,
    *,
    threshold_db: float = -40.0,
    word_count: int = 0,
) -> tuple[Path, float]:
    """
    Strictly outer-edge-only leading/trailing silence removal with 10 ms RMS threshold
    (min(-40, peak-32) capped <= -38 dBFS), 25/19 ms leading pre-roll, 50 ms trailing
    release, 6 ms cosine fades, and trim-safety fallback.
    """
    del ffmpeg_bin  # outer-edge NumPy trimmer prevents FFmpeg silenceremove word-edge clipping
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm, sr = read_wav_float32(in_wav)
    mono = to_mono(pcm)
    if mono.size == 0:
        write_wav_pcm16(out_wav, mono, sr)
        return out_wav, 0.0
    trimmed, lead_ms = _trim_pcm_silence_fast(
        mono, sr, threshold_db=threshold_db, word_count=word_count
    )
    write_wav_pcm16(out_wav, trimmed, sr)
    return out_wav, lead_ms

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
_PERSO_ARABIC_TTS_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_NON_URDU_ARABIC_EXCLUDED = frozenset({"ur", "ks", "sd", "ar", "fa", "ps"})
_ESPEAK_LANG_TAG_RE = re.compile(r"\([a-z]{2,3}(?:-[a-z]{2,4})?\)")


def _cleanup_target_script_for_tts(source_text: str, text: str, target_language: str) -> str:
    """Clean/transliterate stray non-target scripts (e.g. Perso-Arabic) before Indic TTS."""
    from engine.core.translator import fallback_transliterate_to_target_script

    return fallback_transliterate_to_target_script(source_text, text, target_language)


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
    leading_silence_ms: float = 0.0
    voice_lock: str = ""
    draft_cpu_fallback_warning: str | None = None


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
    min_rate: float = 0.97,
    max_rate: float = 1.12,
) -> float:
    """Clamp FFmpeg atempo speed factor to preserve natural voice timbre (0.97x-1.18x)."""
    if actual_sec <= 0.05 or target_sec <= 0.05:
        return 1.0
    raw_ratio = actual_sec / target_sec
    return round(max(min_rate, min(max_rate, raw_ratio)), 4)


def build_atempo_filter_chain(factor: float) -> str:
    """Build valid FFmpeg audio filter expression for a speed ratio."""
    clamped = max(0.5, min(2.0, factor))
    return f"atempo={clamped:.4f}"


_EBUR128_CACHE: dict[tuple[str, int, int], tuple[float, float, float]] = {}


def _parse_ebur128_stderr(stderr: str) -> tuple[float, float, float] | None:
    """Parse EBU R128 Summary (I LUFS, LRA LU, Peak dBFS) from FFmpeg stderr."""
    if not stderr:
        return None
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
    return None


def measure_ebur128_stats(ffmpeg_bin: str, media_path: Path) -> tuple[float, float, float]:
    """
    Measure (integrated_lufs, lra_lu, true_peak_dbfs) using FFmpeg EBU R128 `ebur128` filter.
    Falls back cleanly to active RMS LUFS estimate if stream is <0.4s or silent.
    """
    if not media_path.exists():
        return -18.0, 5.0, -3.0
    try:
        st = media_path.stat()
        cache_key = (str(media_path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        cache_key = None
    if cache_key is not None and cache_key in _EBUR128_CACHE:
        return _EBUR128_CACHE[cache_key]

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
        out_stats = _parse_ebur128_stderr(res.stderr or "")
        if out_stats is not None:
            if cache_key is not None:
                if len(_EBUR128_CACHE) >= 64:
                    _EBUR128_CACHE.clear()
                _EBUR128_CACHE[cache_key] = out_stats
            return out_stats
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
        commercial_safe_only: bool | None = None,
    ) -> None:
        self.settings = settings
        self.mode = mode or settings.default_voice_mode
        self.casting_mode = casting_mode or (
            "dubbing_artist_bank" if self.mode in ("dubbing_artist_bank", "artist_bank") else "actor_clone"
        )
        self.remote_worker_url = (remote_worker_url or settings.remote_worker_url or "").strip() or None
        self._explicit_commercial_safe_only = commercial_safe_only
        self.actor_bank = ActorVoiceBank(settings, commercial_safe_only=commercial_safe_only)
        self._worker_health_cache: dict[str, dict[str, Any]] = {}

    def _effective_commercial_safe_only(self) -> bool:
        if self._explicit_commercial_safe_only is not None:
            return bool(self._explicit_commercial_safe_only)
        try:
            return bool(load_runtime_settings(self.settings).commercial_safe_only)
        except Exception:
            return False

    def probe_worker_health(self, worker_health: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Probe remote T4 worker `/health` with per-URL caching so Studio & Stage 6 route deterministically."""
        if worker_health is not None:
            return worker_health
        if not self.remote_worker_url:
            return None
        if self.remote_worker_url in self._worker_health_cache:
            return self._worker_health_cache[self.remote_worker_url]
        try:
            wh = RemoteWorkerClient(self.remote_worker_url, timeout_sec=10.0).health_check()
        except Exception as exc:
            logger.debug("T4 worker health probe failed for %s (%s)", self.remote_worker_url, exc)
            wh = {}
        self._worker_health_cache[self.remote_worker_url] = wh
        return wh

    @staticmethod
    def _character_voice_identity(
        *,
        speaker_label: str,
        gender: str,
        age_band: str = "young_adult",
    ) -> tuple[str, int, int]:
        """Return deterministic `(parler_persona_prefix, edge_pitch_offset_hz, edge_rate_offset_pct)` per character."""
        m = re.search(r"(\d+)$", speaker_label or "")
        spk_idx = int(m.group(1)) if m else 0
        g = "female" if gender == "female" else "male"
        ab = (age_band or "young_adult").lower()
        pool = _PARLER_CHAR_PERSONAS[g]
        if g == "male":
            if ab == "senior":
                persona = pool[2]
            elif ab == "mature_adult":
                persona = pool[1]
            else:
                persona = pool[0] if spk_idx <= 1 else pool[spk_idx % len(pool)]
        else:
            if ab == "senior":
                persona = pool[2]
            elif ab == "mature_adult":
                persona = pool[1]
            else:
                persona = pool[0] if spk_idx == 0 else pool[spk_idx % len(pool)]

        p_off, r_off = _EDGE_TTS_CHAR_OFFSETS[spk_idx % len(_EDGE_TTS_CHAR_OFFSETS)]
        if g == "male" and ab == "senior":
            p_off, r_off = -8, -7
        elif g == "male" and ab == "mature_adult":
            p_off, r_off = -12, -4
        elif g == "female" and ab == "senior":
            p_off, r_off = -10, -5
        return persona, p_off, r_off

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
        min_samples = int(2.5 * target_sr)
        max_samples = int(4.8 * target_sr)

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
        target_amp = 10.0 ** (float(np.clip(target_rms_db, -24.5, -4.5)) / 20.0)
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
        *,
        worker_health: dict[str, Any] | None = None,
        commercial_safe_only: bool | None = None,
        allowed_overflow_end_sec: float | None = None,
        age_band: str = "young_adult",
        ref_wav_override: Path | None = None,
        ref_text_override: str | None = None,
        remote_read_timeout_sec: float | None = None,
    ) -> VoiceSynthesisResult:
        """Synthesize one dialogue segment with auto/explicit routing, loanword translit, zero-lag silence strip & FFmpeg atempo."""
        if segment.skip_dub:
            raise ValueError(
                f"Segment {segment.id} is locked (skip_dub=True, reason={segment.lock_reason})."
            )
        raw_text = (segment.translated_text or segment.source_text or "").strip()
        text = sanitize_dubbing_tts_text(raw_text, target_language)
        if not text:
            raise ValueError(f"Segment {segment.id} has empty text for synthesis.")
        is_indic = _is_indic_target(target_language, text)
        short_tgt = (target_language or "en").strip().lower()[:2]
        eff_comm_safe = (
            bool(commercial_safe_only)
            if commercial_safe_only is not None
            else self._effective_commercial_safe_only()
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        raw_wav = output_dir / f"{segment.id}_raw.wav"
        trimmed_wav = output_dir / f"{segment.id}_trimmed.wav"
        fitted_wav = output_dir / f"{segment.id}.wav"

        eff_gender = (
            segment.gender
            if segment.gender in ("male", "female")
            else (speaker.gender if speaker and speaker.gender in ("male", "female") else "male")
        )
        persona_prefix, edge_pitch_off, edge_rate_off = self._character_voice_identity(
            speaker_label=segment.speaker_label,
            gender=eff_gender,
            age_band=age_band,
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
        em_norm = (segment.emotion or "neutral").strip().lower()
        if em_norm in ("angry", "shouting") and float(segment.intensity or 0.0) >= 0.72:
            target_rms_db = float(np.clip(target_rms_db + 1.8, -24.5, -4.5))
        elif em_norm in ("pleading", "romantic", "tender"):
            target_rms_db = float(np.clip(target_rms_db - 0.6, -24.5, -5.5))

        emotion_caption = build_indic_parler_description(
            gender=eff_gender,
            emotion=segment.emotion,
            intensity=segment.intensity,
            speaker_label=segment.speaker_label,
            speaking_rate=segment.speaking_rate,
        )
        parler_desc = segment.delivery_style.strip() or f"{persona_prefix} — {emotion_caption}"

        # Resolve per-character locked casting reference WAV + ref_text
        bank_clip = None
        if (
            speaker is not None
            and speaker.casting_artist_id
            and speaker.casting_artist_id != "actor_clone"
            and (speaker.casting_mode == "dubbing_artist_bank" or self.mode in ("dubbing_artist_bank", "artist_bank") or self.casting_mode == "dubbing_artist_bank")
        ):
            bank_clip = self.actor_bank.select_emotional_clip(
                artist_id=speaker.casting_artist_id,
                emotion=segment.emotion,
                target_language=target_language,
                prefer_gender=eff_gender,
                commercial_safe_only=eff_comm_safe,
            )

        if bank_clip is not None:
            clip_wav = self.actor_bank.resolve_clip_path(bank_clip)
            prompt_wav = clip_wav if clip_wav.exists() else (
                ref_wav_override
                if (ref_wav_override is not None and ref_wav_override.exists())
                else self._prepare_segment_reference_prompt(
                    segment=segment,
                    speaker=speaker,
                    dialogue_wav_path=dialogue_wav_path,
                    output_dir=output_dir,
                )
            )
            ref_text = (bank_clip.ref_transcript or ref_text_override or segment.source_text or "").strip()
        elif ref_wav_override is not None and ref_wav_override.exists():
            prompt_wav = ref_wav_override
            ref_text = (ref_text_override or (speaker and getattr(speaker, "ref_text", "")) or segment.source_text or "").strip()
        else:
            prompt_wav = self._prepare_segment_reference_prompt(
                segment=segment,
                speaker=speaker,
                dialogue_wav_path=dialogue_wav_path,
                output_dir=output_dir,
            )
            ref_text = (ref_text_override or segment.source_text or "").strip()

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
        voice_lock = f"{segment.speaker_label}:{eff_gender}:{age_band}"
        draft_warning: str | None = None

        eff_mode = (self.mode or "auto").strip().lower()
        if eff_mode == "auto":
            wh = self.probe_worker_health(worker_health)
            decision = resolve_tts_engine(
                target_lang=target_language,
                requested_engine="auto",
                worker_health=wh,
                commercial_safe_only=eff_comm_safe,
            )
            eff_mode = decision["engine"]
            draft_warning = decision.get("draft_cpu_fallback_warning")
            if eff_mode == "commercial_safe_action_required":
                raise RuntimeError(str(draft_warning or "Commercial-Safe Only blocked non-commercial TTS."))

        # Strict guard: never route non-Hindi Indic (kn/te/ta/ml) to Chatterbox
        if eff_mode in ("chatterbox", "chatterbox_hi", "cloned") and is_indic and short_tgt != "hi":
            eff_mode = "indic_f5" if self.remote_worker_url else "edge_tts"

        # Route 0: ai4bharat/IndicF5 / Dubbing Artist Bank zero-shot emotional cloning
        if eff_mode in ("indic_f5", "indicf5_actor_clone", "dubbing_artist_bank", "artist_bank"):
            indic_text = prepare_tts_text(raw_text, target_language, "indic_f5")
            if self.remote_worker_url and is_indic:
                remote_res = self._call_remote_t4_tts(
                    segment_id=segment.id,
                    voice_engine="indicf5",
                    text=indic_text,
                    target_language=target_language,
                    output_wav=output_dir / f"{segment.id}_t4_indicf5.wav",
                    emotion=segment.emotion,
                    intensity=segment.intensity,
                    exaggeration=exag,
                    cfg_weight=cfg_w,
                    description=parler_desc,
                    speaker_ref_wav=prompt_wav,
                    ref_text=ref_text,
                    read_timeout_sec=remote_read_timeout_sec,
                )
                if remote_res is not None:
                    samples, sr, remote_backend = remote_res
                    engine_used = remote_backend or VoiceClonerEngine.INDIC_F5.value
                    voice_lock = f"indicf5:{bank_clip.artist_id if bank_clip else segment.speaker_label}"
                    voice_name = voice_lock

            if samples is None and (short_tgt == "hi" or not is_indic):
                cb_model = self._get_chatterbox_local()
                if cb_model is not None:
                    try:
                        kwargs: dict[str, Any] = {
                            "text": text,
                            "language_id": short_tgt,
                            "exaggeration": exag,
                            "cfg_weight": cfg_w,
                        }
                        if prompt_wav and prompt_wav.exists():
                            kwargs["audio_prompt_path"] = str(prompt_wav)
                        wav_tensor = cb_model.generate(**kwargs)
                        samples = to_mono(wav_tensor.detach().cpu().numpy().squeeze())
                        sr = int(getattr(cb_model, "sr", 24000))
                        engine_used = VoiceClonerEngine.CHATTERBOX_HI.value
                        voice_lock = f"chatterbox:{segment.speaker_label}"
                    except Exception as exc:
                        logger.warning("Local Chatterbox fallback failed (%s).", exc)

            if samples is None and self.remote_worker_url and (short_tgt == "hi" or not is_indic):
                remote_res = self._call_remote_t4_tts(
                    segment_id=segment.id,
                    voice_engine="chatterbox_hi",
                    text=text,
                    target_language=target_language,
                    output_wav=output_dir / f"{segment.id}_t4.wav",
                    emotion=segment.emotion,
                    intensity=segment.intensity,
                    exaggeration=exag,
                    cfg_weight=cfg_w,
                    description=parler_desc,
                    speaker_ref_wav=prompt_wav,
                    ref_text=ref_text,
                    read_timeout_sec=remote_read_timeout_sec,
                )
                if remote_res is not None:
                    samples, sr, engine_used = remote_res
                    voice_lock = f"chatterbox:{segment.speaker_label}"

        # Route 1: Chatterbox-Multilingual (hi & global languages ONLY)
        elif eff_mode in ("chatterbox", "chatterbox_hi", "cloned"):
            cb_model = self._get_chatterbox_local()
            if cb_model is not None:
                try:
                    kwargs: dict[str, Any] = {
                        "text": text,
                        "language_id": short_tgt,
                        "exaggeration": exag,
                        "cfg_weight": cfg_w,
                    }
                    if prompt_wav and prompt_wav.exists():
                        kwargs["audio_prompt_path"] = str(prompt_wav)
                    wav_tensor = cb_model.generate(**kwargs)
                    samples = to_mono(wav_tensor.detach().cpu().numpy().squeeze())
                    sr = int(getattr(cb_model, "sr", 24000))
                    engine_used = VoiceClonerEngine.CHATTERBOX_HI.value
                    voice_lock = f"chatterbox:{segment.speaker_label}"
                except Exception as exc:
                    logger.warning("Local Chatterbox generation failed (%s); trying fallback.", exc)

            if samples is None and self.remote_worker_url:
                remote_res = self._call_remote_t4_tts(
                    segment_id=segment.id,
                    voice_engine="chatterbox_hi",
                    text=text,
                    target_language=target_language,
                    output_wav=output_dir / f"{segment.id}_t4.wav",
                    emotion=segment.emotion,
                    intensity=segment.intensity,
                    exaggeration=exag,
                    cfg_weight=cfg_w,
                    description=parler_desc,
                    speaker_ref_wav=prompt_wav,
                    ref_text=ref_text,
                    read_timeout_sec=remote_read_timeout_sec,
                )
                if remote_res is not None:
                    samples, sr, engine_used = remote_res
                    voice_lock = f"chatterbox:{segment.speaker_label}"

        # Route 2: ai4bharat/indic-parler-tts (21 Indian Languages + Locked Character Persona)
        elif eff_mode == "indic_parler":
            parler_text = prepare_tts_text(raw_text, target_language, "indic_parler")
            parler_bundle = self._get_indic_parler_local()
            if parler_bundle is not None:
                try:
                    p_model, tok, desc_tok, torch_mod, dev = parler_bundle
                    inp_ids = tok(parler_text, return_tensors="pt").input_ids.to(dev)
                    desc_ids = desc_tok(parler_desc, return_tensors="pt").input_ids.to(dev)
                    with torch_mod.no_grad():
                        gen = p_model.generate(input_ids=desc_ids, prompt_input_ids=inp_ids)
                    samples = to_mono(gen.cpu().numpy().squeeze())
                    sr = int(p_model.config.sampling_rate)
                    engine_used = VoiceClonerEngine.INDIC_PARLER.value
                    voice_lock = f"parler:{segment.speaker_label}:{persona_prefix.split(' ', 1)[0]}"
                    voice_name = voice_lock
                except Exception as exc:
                    logger.warning("Local Indic-Parler generation failed (%s); trying fallback.", exc)

            if samples is None and self.remote_worker_url:
                remote_res = self._call_remote_t4_tts(
                    segment_id=segment.id,
                    voice_engine="indic_parler",
                    text=parler_text,
                    target_language=target_language,
                    output_wav=output_dir / f"{segment.id}_t4.wav",
                    emotion=segment.emotion,
                    intensity=segment.intensity,
                    exaggeration=exag,
                    cfg_weight=cfg_w,
                    description=parler_desc,
                    speaker_ref_wav=prompt_wav,
                    ref_text="",
                    read_timeout_sec=remote_read_timeout_sec,
                )
                if remote_res is not None:
                    samples, sr, engine_used = remote_res
                    voice_lock = f"parler:{segment.speaker_label}:{persona_prefix.split(' ', 1)[0]}"
                    voice_name = voice_lock

        # Tier 3: Native Neural Indic Fallback via edge-tts (strictly blocked under commercial_safe_only=True!)
        if (samples is None or len(samples) == 0) and is_indic:
            if not eff_comm_safe:
                edge_input = raw_text
                if short_tgt not in _NON_URDU_ARABIC_EXCLUDED and _PERSO_ARABIC_TTS_RE.search(edge_input):
                    cleaned_edge = _cleanup_target_script_for_tts(segment.source_text or "", edge_input, target_language)
                    if cleaned_edge:
                        edge_input = cleaned_edge
                edge_text = prepare_tts_text(edge_input, target_language, "edge_tts")
                edge_res = self._synthesize_edge_tts_indic(
                    text=edge_text,
                    target_language=short_tgt,
                    gender=eff_gender,
                    emotion=segment.emotion,
                    intensity=segment.intensity,
                    out_dir=output_dir,
                    seg_id=segment.id,
                    pitch_offset_hz=edge_pitch_off,
                    rate_offset_pct=edge_rate_off,
                )
                if edge_res is None:
                    # Target-script transliteration/cleanup retry BEFORE falling back to Kokoro (preserves 1-voice lock)
                    retry_seed = _cleanup_target_script_for_tts(segment.source_text or "", raw_text, target_language)
                    retry_text = prepare_tts_text(retry_seed or raw_text, target_language, "indic_f5")
                    if retry_text and retry_text != edge_text:
                        edge_res = self._synthesize_edge_tts_indic(
                            text=retry_text,
                            target_language=short_tgt,
                            gender=eff_gender,
                            emotion=segment.emotion,
                            intensity=segment.intensity,
                            out_dir=output_dir,
                            seg_id=segment.id,
                            pitch_offset_hz=edge_pitch_off,
                            rate_offset_pct=edge_rate_off,
                        )
                if edge_res is not None:
                    samples, sr, voice_name = edge_res
                    engine_used = f"{VoiceClonerEngine.EDGE_TTS_NEURAL.value}:{voice_name}"
                    voice_lock = f"edge:{voice_name}:{segment.speaker_label}:{edge_pitch_off:+d}Hz"
                    if not draft_warning:
                        draft_warning = "T4 GPU offline — using CPU draft voices"

            if (samples is None or len(samples) == 0) and not eff_comm_safe:
                mms_res = self._synthesize_mms_tts_indic(text=text, target_language=short_tgt)
                if mms_res is not None:
                    samples, sr, voice_name = mms_res
                    engine_used = f"mms-tts-indic:{voice_name}"
                    voice_lock = f"mms:{segment.speaker_label}"

        # Last-resort commercial-safe Kokoro fallback (Hindi & global languages only; never raw Dravidian)
        if samples is None or len(samples) == 0:
            if eff_comm_safe and is_indic and short_tgt != "hi":
                raise RuntimeError(
                    f"Edge-TTS blocked under Commercial-Safe Only for '{short_tgt}' and no commercial-safe neural TTS is active."
                )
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
            voice_lock = f"kokoro:{voice_name}:{segment.speaker_label}"
            if self.mode in ("indic_f5", "indicf5_actor_clone", "dubbing_artist_bank", "artist_bank", "chatterbox_hi", "chatterbox", "cloned", "indic_parler"):
                engine_used = f"{self.mode}:kokoro-emotion-fallback"
            else:
                engine_used = VoiceClonerEngine.KOKORO_82M_ONNX.value

        # Strip leading & trailing outer silence BEFORE duration measurement (< 20 ms leading lag!)
        word_count = len((text or "").split())
        samples = self._apply_dynamic_rms_match(samples, target_rms_db=target_rms_db)
        samples, lead_ms = _trim_pcm_silence_fast(samples, sr, threshold_db=-40.0, word_count=word_count)
        write_wav_pcm16(trimmed_wav, samples, sr)
        raw_dur = len(samples) / float(max(1, sr))

        target_dur = max(0.25, segment.chunk_end_sec - segment.chunk_start_sec)
        # Allow safe tail overflow up to min(next_turn - 0.08, locked_song - 0.08); never slow natural clips down to 0.88x
        if allowed_overflow_end_sec is not None and allowed_overflow_end_sec > segment.chunk_end_sec:
            max_slot_dur = allowed_overflow_end_sec - segment.chunk_start_sec
            fit_budget_sec = max(target_dur, min(max_slot_dur, max(target_dur, raw_dur)))
        else:
            fit_budget_sec = max(target_dur, target_dur + min(0.25, max(0.0, raw_dur - target_dur)))

        if raw_dur <= fit_budget_sec:
            atempo_factor = 1.0
        else:
            rate_bias = 1.03 if em_norm in ("shouting", "angry") else 1.0
            atempo_factor = compute_atempo_factor(
                raw_dur,
                fit_budget_sec / rate_bias,
                min_rate=0.97,
                max_rate=1.18,
            )

        # Apply gender-safe pitch shift only within coherent gender octave when Kokoro fallback runs
        pitch_filter = ""
        if self.mode in ("indic_f5", "indicf5_actor_clone", "dubbing_artist_bank", "artist_bank", "chatterbox_hi", "chatterbox", "cloned") and "kokoro" in engine_used and speaker and speaker.pitch_median_hz > 60.0:
            base_voice_pitch = 122.0 if eff_gender == "male" else 208.0
            clamped_spk_pitch = min(168.0, speaker.pitch_median_hz) if eff_gender == "male" else max(172.0, speaker.pitch_median_hz)
            ratio = max(0.90, min(1.10, clamped_spk_pitch / base_voice_pitch))
            if abs(ratio - 1.0) > 0.04:
                inv_tempo = max(0.88, min(1.14, 1.0 / ratio))
                pitch_filter = f"asetrate={int(sr * ratio)},aresample={sr},atempo={inv_tempo:.4f},"

        cinema_eq = "highpass=f=80,lowpass=f=12000,"
        emotion_eq = ""
        if em_norm in ("angry", "shouting") and float(segment.intensity or 0.0) >= 0.72:
            emotion_eq = "equalizer=f=2400:width_type=q:width=1.2:g=1.8,"
        if not cinema_reverb:
            stage_reverb = ""
        elif scene_acoustics == "hall":
            stage_reverb = "aecho=0.8:0.86:24|48:0.16|0.09,"
        elif scene_acoustics == "open-air":
            stage_reverb = "aecho=0.85:0.88:12:0.04,"
        else:
            stage_reverb = "aecho=0.8:0.86:18|32:0.10|0.05,"
        af_parts = f"{cinema_eq}{emotion_eq}{stage_reverb}{pitch_filter}"
        if abs(atempo_factor - 1.0) > 0.015:
            af_parts += build_atempo_filter_chain(atempo_factor)
        else:
            af_parts = af_parts.rstrip(",")

        if af_parts:
            fitted_pre_wav = output_dir / f"{segment.id}_prefit.wav"
            run_media_cmd(
                [
                    self.settings.ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(trimmed_wav),
                    "-af",
                    af_parts,
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    str(self.settings.stem_sample_rate),
                    "-ac",
                    "2",
                    str(fitted_pre_wav),
                ]
            )
            _, lead_ms = strip_leading_trailing_silence(
                self.settings.ffmpeg_bin, fitted_pre_wav, fitted_wav, threshold_db=-40.0, word_count=word_count
            )
            fitted_pre_wav.unlink(missing_ok=True)
            filt_pcm, filt_sr = read_wav_float32(fitted_wav)
            adj = self._apply_dynamic_rms_match(to_mono(filt_pcm), target_rms_db=target_rms_db)
            write_wav_pcm16(fitted_wav, np.stack([adj, adj], axis=1), filt_sr)
            lead_ms = measure_leading_silence_ms(adj, filt_sr, threshold_db=-40.0)
        else:
            stereo_44k = resample_mono(to_mono(samples), sr, self.settings.stem_sample_rate)
            write_wav_pcm16(fitted_wav, np.stack([stereo_44k, stereo_44k], axis=1), self.settings.stem_sample_rate)
            lead_ms = measure_leading_silence_ms(stereo_44k, self.settings.stem_sample_rate, threshold_db=-40.0)

        return VoiceSynthesisResult(
            segment_id=segment.id,
            speaker_label=segment.speaker_label,
            tts_wav_path=fitted_wav,
            raw_duration_sec=round(raw_dur, 3),
            target_duration_sec=round(target_dur, 3),
            atempo_factor=atempo_factor,
            voice_name=voice_name,
            engine=engine_used,
            leading_silence_ms=lead_ms,
            voice_lock=voice_lock,
            draft_cpu_fallback_warning=draft_warning,
        )

    def _get_remote_client(self) -> RemoteWorkerClient:
        cached: RemoteWorkerClient | None = getattr(self, "_remote_client_inst", None)
        if cached is not None and cached.worker_url == (self.remote_worker_url or "").strip().rstrip("/"):
            return cached
        client = RemoteWorkerClient(self.remote_worker_url or "")
        self._remote_client_inst = client
        return client

    def _call_remote_t4_tts(
        self,
        *,
        segment_id: str,
        voice_engine: str,
        text: str,
        target_language: str,
        output_wav: Path,
        emotion: str,
        intensity: float,
        exaggeration: float,
        cfg_weight: float,
        description: str,
        speaker_ref_wav: Path | None,
        ref_text: str,
        read_timeout_sec: float | None = None,
    ) -> tuple[np.ndarray, int, str] | None:
        """Execute resilient remote T4 TTS call with clear exception logging before fallback."""
        try:
            _, remote_backend = self._get_remote_client().synthesize_emotional(
                text=text,
                target_language=target_language,
                output_wav=output_wav,
                voice_engine=voice_engine,
                emotion=emotion,
                intensity=intensity,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                description=description,
                speaker_ref_wav=speaker_ref_wav,
                ref_text=ref_text,
                read_timeout_sec=read_timeout_sec,
            )
            pcm, t4_sr = read_wav_float32(output_wav)
            mono = to_mono(pcm)
            health = inspect_remote_audio_clip(mono, t4_sr)
            if health["is_hard_clipped"]:
                msg = (
                    f"[Stage 6] ERROR: Remote T4 WAV hard-clipped "
                    f"(clip={health['clip_ratio']:.2%}, p50={health['p50_db']:.1f}dBFS, "
                    f"spread={health['spread_db']:.1f}dB, seg={segment_id}, engine={voice_engine})"
                )
                logger.warning(msg)
                print(msg, flush=True)
            elif health.get("is_vocoder_buzz"):
                logger.warning(
                    "[Stage 6] Remote T4 WAV stationary buzz signature detected (seg=%s, engine=%s, dur=%.2fs)",
                    segment_id,
                    voice_engine,
                    health.get("duration_s", 0.0),
                )
            return mono, t4_sr, remote_backend
        except Exception as exc:
            logger.warning("Remote T4 %s failed on %s: %s", voice_engine, segment_id, exc)
            print(f"[Stage 6] {segment_id} ({voice_engine}) remote error: {exc}", flush=True)
            return None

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
        pitch_offset_hz: int = 0,
        rate_offset_pct: int = 0,
    ) -> tuple[np.ndarray, int, str] | None:
        """
        Tier 3 Native Neural Indic Voice Synthesis via Microsoft Edge Neural TTS
        using genuine Indian scripts + dynamic emotion + character pitch/rate lock.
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
        base_rate = int(prosody["rate"].replace("%", "").replace("+", ""))
        base_pitch = int(prosody["pitch"].replace("Hz", "").replace("+", ""))
        eff_rate = f"{max(-25, min(30, base_rate + rate_offset_pct)):+d}%"
        eff_pitch = f"{max(-20, min(16, base_pitch + pitch_offset_hz)):+d}Hz"

        mp3_path = out_dir / f"{seg_id}_edge.mp3"
        wav_path = out_dir / f"{seg_id}_edge.wav"

        async def _save_edge() -> None:
            comm = edge_tts.Communicate(
                text,
                voice_name,
                rate=eff_rate,
                pitch=eff_pitch,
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
                    msg_l = str(exc).lower()
                    if "getaddrinfo" in msg_l or "name or service not known" in msg_l:
                        break
                if attempt_idx < 2:
                    _time.sleep(backoff_s)

            if last_exc is not None or not mp3_path.exists() or mp3_path.stat().st_size < 256:
                raise last_exc or RuntimeError("Edge-TTS failed after 3 attempts")

            try:
                import soundfile as sf  # type: ignore

                pcm, sr = sf.read(str(mp3_path), dtype="float32")
                if len(pcm) >= 64:
                    return to_mono(pcm), int(sr), voice_name
            except Exception:
                pass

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
            if not (chunk.audio_path and Path(chunk.audio_path).exists()):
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

                    # Tighten excessive dynamic range expansion + measure post-comp EBU R128 in one FFmpeg pass
                    if orig_lra >= 0.3 and cur_lra > (orig_lra + 0.55):
                        comp_wav = mix_dir / f"chunk_{chunk.chunk_index:04d}_comp.wav"
                        comp_res = run_media_cmd(
                            [
                                self.settings.ffmpeg_bin,
                                "-y",
                                "-nostdin",
                                "-i",
                                str(pre_master_wav),
                                "-af",
                                "acompressor=threshold=-24dB:ratio=1.8:attack=25:release=250:makeup=1,alimiter=limit=0.95,ebur128=framelog=quiet",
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
                        parsed_stats = _parse_ebur128_stderr(comp_res.stderr or "")
                        if parsed_stats is not None:
                            cur_i, cur_lra, _ = parsed_stats
                        else:
                            cur_i, cur_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, comp_wav)
                        comp_wav.unlink(missing_ok=True)

                    soft_clipped = False
                    delta_db = float(np.clip(orig_i - cur_i, -9.0, 9.0))
                    if abs(delta_db) > 0.15:
                        gain_lin = float(10.0 ** (delta_db / 20.0))
                        # Keep locked songs/SFX untouched (orig_weight=1.0) while matching dubbed regions to source LUFS
                        n_g = min(work_bus.shape[0], orig_weight.shape[0])
                        seg_scale = orig_weight[:n_g] + (1.0 - orig_weight[:n_g]) * gain_lin
                        work_bus[:n_g] = work_bus[:n_g] * seg_scale
                        max_pk = float(np.max(np.abs(work_bus))) if work_bus.size else 0.0
                        if max_pk > 0.95:
                            soft_clipped = True
                            work_bus = np.tanh(work_bus * (0.95 / max_pk) * 1.12) * 0.95

                    write_wav_pcm16(master_wav, np.clip(work_bus, -0.98, 0.98), mixed_sr)
                    # Second micro-verification pass only needed if soft limiting compressed dynamic headroom
                    if soft_clipped:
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

        ordered = sorted(all_chunk_segments, key=lambda s: s.chunk_start_sec)
        allowed_end: float | None = None
        for idx, s in enumerate(ordered):
            if s.id == segment.id:
                next_s = ordered[idx + 1].chunk_start_sec - 0.08 if idx + 1 < len(ordered) else (chunk.duration_sec or s.chunk_end_sec + 0.25)
                allowed_end = max(s.chunk_end_sec, min(next_s, s.chunk_end_sec + 0.25))
                break

        res = self.synthesize_segment(
            segment=segment,
            speaker=spk,
            target_language=target_language,
            output_dir=tts_dir,
            dialogue_wav_path=Path(chunk.dialogue_stem_path) if chunk.dialogue_stem_path else None,
            cinema_reverb=not chunk.bypass_stem_sep,
            allowed_overflow_end_sec=allowed_end,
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

    def _calibrate_ebur128_bus(
        self,
        *,
        orig_audio_path: Path,
        final_bus: np.ndarray,
        orig_weight: np.ndarray,
        sample_rate: int,
        work_dir: Path,
        master_wav: Path,
        orig_pcm: np.ndarray | None = None,
    ) -> tuple[float, float, float, float]:
        """
        Calibrate `final_bus` to match `orig_audio_path` integrated LUFS within +-0.8 LUFS and
        LRA drift <= +0.8 LU while keeping `orig_weight == 1.0` windows 100% untouched.
        Returns `(orig_i, orig_lra, dub_i, dub_lra)`.
        """
        pre_wav = work_dir / f"{master_wav.stem}_precal.wav"
        comp_wav = work_dir / f"{master_wav.stem}_comp.wav"
        orig_i, orig_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, orig_audio_path)

        if orig_pcm is None and orig_audio_path.exists():
            raw_o, sr_o = read_wav_float32(orig_audio_path)
            if sr_o != sample_rate and raw_o.size > 0:
                o0 = resample_mono(raw_o[:, 0], sr_o, sample_rate)
                o1 = resample_mono(raw_o[:, 1], sr_o, sample_rate) if raw_o.shape[1] > 1 else o0
                orig_pcm = np.stack([o0, o1], axis=1)
            elif raw_o.ndim == 1 or raw_o.shape[1] == 1:
                m_o = to_mono(raw_o)
                orig_pcm = np.stack([m_o, m_o], axis=1)
            else:
                orig_pcm = raw_o[:, :2]

        n_g = min(final_bus.shape[0], orig_weight.shape[0])
        if orig_pcm is not None:
            n_g = min(n_g, orig_pcm.shape[0])

        def _restore_locked(bus: np.ndarray) -> np.ndarray:
            if orig_pcm is None or n_g <= 0:
                return bus
            out = bus.copy()
            w = orig_weight[:n_g]
            out[:n_g] = w * orig_pcm[:n_g] + (1.0 - w) * out[:n_g]
            return out

        def _scale_dubbed_only(bus: np.ndarray, gain_lin: float) -> np.ndarray:
            out = bus.copy()
            if n_g > 0:
                w = orig_weight[:n_g]
                scale = w + (1.0 - w) * gain_lin
                out[:n_g] = out[:n_g] * scale
            return _restore_locked(out)

        work_bus = _restore_locked(final_bus)
        write_wav_pcm16(pre_wav, np.clip(work_bus, -0.98, 0.98), sample_rate)
        cur_i, cur_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, pre_wav)

        try:
            # First gain-match dubbed windows cleanly toward orig_i BEFORE deciding whether LRA needs tightening
            delta_db = float(np.clip(orig_i - cur_i, -9.0, 9.0))
            if abs(delta_db) > 0.15:
                work_bus = _scale_dubbed_only(work_bus, float(10.0 ** (delta_db / 20.0)))
                write_wav_pcm16(pre_wav, np.clip(work_bus, -0.98, 0.98), sample_rate)
                cur_i, cur_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, pre_wav)

            if orig_lra >= 0.3 and cur_lra > (orig_lra + 0.55):
                run_media_cmd(
                    [
                        self.settings.ffmpeg_bin,
                        "-y",
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        str(pre_wav),
                        "-af",
                        "acompressor=threshold=-26dB:ratio=1.5:attack=20:release=220:makeup=1,alimiter=limit=0.95",
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        str(sample_rate),
                        "-ac",
                        "2",
                        str(comp_wav),
                    ]
                )
                work_pcm, _ = read_wav_float32(comp_wav)
                comp_bus = work_pcm[:, :2] if work_pcm.shape[1] >= 2 else np.repeat(work_pcm, 2, axis=1)
                comp_bus = _restore_locked(comp_bus)
                write_wav_pcm16(comp_wav, np.clip(comp_bus, -0.98, 0.98), sample_rate)
                comp_i, comp_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, comp_wav)
                if comp_lra <= cur_lra:
                    work_bus = comp_bus
                    cur_i, cur_lra = comp_i, comp_lra

            # Final gain refinement strictly on non-locked dubbed windows
            rem_db = float(np.clip(orig_i - cur_i, -6.0, 6.0))
            if abs(rem_db) > 0.20:
                work_bus = _scale_dubbed_only(work_bus, float(10.0 ** (rem_db / 20.0)))

            # Soft-limit only dubbed regions while keeping locked windows untouched
            if n_g > 0:
                w = orig_weight[:n_g]
                dub_mask = w < 0.999
                dub_part = work_bus[:n_g]
                max_dub = float(np.max(np.abs(dub_part[dub_mask[:, 0]]))) if np.any(dub_mask) else 0.0
                if max_dub > 0.95:
                    limited = np.tanh(dub_part * (0.95 / max_dub) * 1.12) * 0.95
                    work_bus[:n_g] = w * (orig_pcm[:n_g] if orig_pcm is not None else dub_part) + (1.0 - w) * limited

            work_bus = _restore_locked(work_bus)
            write_wav_pcm16(master_wav, np.clip(work_bus, -0.98, 0.98), sample_rate)
            fin_i, fin_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, master_wav)
            rem2 = float(np.clip(orig_i - fin_i, -3.5, 3.5))
            if abs(rem2) > 0.35:
                work_bus = _scale_dubbed_only(work_bus, float(10.0 ** (rem2 / 20.0)))
                write_wav_pcm16(master_wav, np.clip(work_bus, -0.98, 0.98), sample_rate)
                fin_i, fin_lra, _ = measure_ebur128_stats(self.settings.ffmpeg_bin, master_wav)
            return orig_i, orig_lra, fin_i, fin_lra
        finally:
            pre_wav.unlink(missing_ok=True)
            comp_wav.unlink(missing_ok=True)

    def synthesize_stage6_turns(
        self,
        *,
        stage1_stems: dict[str, Any],
        stage2_timeline: dict[str, Any],
        stage3_cast: dict[str, Any],
        stage5_payload: dict[str, Any],
        ckpt_dir: Path,
        target_language: str,
        requested_engine: str = "auto",
        commercial_safe_only: bool | None = None,
        worker_health: dict[str, Any] | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """
        DubForge v2.6 Stage 6:
        - Auto Smart TTS Router (or explicit backend) respecting `commercial_safe_only`.
        - Strict 1-character = 1-voice lock via `stage3_refs/<SPEAKER_XX>.wav` + `age_band`.
        - Loanword transliteration for IndicF5 / Indic-Parler.
        - Zero-lag leading silence removal (< 20 ms) + [0.88, 1.18] atempo + tail overflow allowance.
        """
        tgt = (target_language or "hi").strip().lower()[:2]
        clips_dir = ckpt_dir / f"stage6_clips_{tgt}"
        clips_dir.mkdir(parents=True, exist_ok=True)
        eff_comm_safe = (
            bool(commercial_safe_only)
            if commercial_safe_only is not None
            else self._effective_commercial_safe_only()
        )
        wh = self.probe_worker_health(worker_health) if worker_health is None and requested_engine == "auto" else worker_health
        if worker_health is None and requested_engine != "auto" and self.remote_worker_url:
            wh = self.probe_worker_health(None)
        route = resolve_tts_engine(
            target_lang=tgt,
            requested_engine=requested_engine,
            worker_health=wh,
            commercial_safe_only=eff_comm_safe,
        )
        if route["engine"] == "commercial_safe_action_required":
            raise RuntimeError(str(route["draft_cpu_fallback_warning"]))

        dlg_wav = Path(str(stage1_stems["stage1_dialogue_wav"]))
        total_dur = float(stage1_stems.get("duration_sec") or 0.0)
        sing_zones = sorted(stage2_timeline.get("locked_singing_zones") or [], key=lambda z: float(z["start_s"]))
        turns = sorted(stage5_payload.get("turns") or [], key=lambda t: (float(t["start_s"]), float(t["end_s"])))

        char_by_id: dict[str, dict[str, Any]] = {
            str(c["speaker_id"]): c for c in (stage3_cast.get("characters") or [])
        }
        spk_records: dict[str, SpeakerRecord] = {}
        for sid, ch in char_by_id.items():
            spk_records[sid] = SpeakerRecord(
                job_id=f"ckpt_{stage1_stems.get('video_hash', 'v26')}",
                speaker_label=sid,
                display_name=sid,
                ref_wav_path=str(ch.get("ref_wav_path") or ""),
                ref_start_sec=0.0,
                ref_end_sec=float(ch.get("ref_duration_s") or 4.0),
                snr_db=float(ch.get("ref_snr_db") or 20.0),
                total_speaking_sec=float(ch.get("total_speech_s") or 2.0),
                pitch_median_hz=float(ch.get("median_f0_hz") or 140.0),
                gender=str(ch.get("gender") or "male"),
                timbre_profile=str(ch.get("timbre_profile") or "young_lead"),
                casting_mode="dubbing_artist_bank" if (route["requested_engine"] in ("dubbing_artist_bank", "artist_bank") and ch.get("locked_artist_id")) else "actor_clone",
                casting_artist_id=ch.get("locked_artist_id"),
                casting_artist_name=str(ch.get("locked_artist_name") or "On-Screen Actor Clone"),
                age_band=str(ch.get("age_band") or "young_adult"),
                commercial_safe=bool(ch.get("locked_artist_commercial_safe", True)),
            )

        self.mode = route["engine"]
        synth_clips: list[dict[str, Any]] = []
        voice_locks_by_speaker: dict[str, set[str]] = {}
        draft_warnings: set[str] = set()
        if route.get("draft_cpu_fallback_warning"):
            draft_warnings.add(str(route["draft_cpu_fallback_warning"]))

        n_turns = len(turns)
        turns_by_speaker: dict[str, list[dict[str, Any]]] = {}
        for tr in turns:
            turns_by_speaker.setdefault(str(tr.get("speaker_id") or "SPEAKER_00"), []).append(tr)
        dlg_audio_cache: tuple[np.ndarray, int] | None = None
        if dlg_wav.exists():
            try:
                _dpcm, _dsr = read_wav_float32(dlg_wav)
                dlg_audio_cache = (to_mono(_dpcm), _dsr)
            except Exception:
                dlg_audio_cache = None
        actor_refs_dir = clips_dir / "actor_refs"

        is_remote_route = bool(
            self.remote_worker_url
            and route["engine"] in ("indic_f5", "indicf5_actor_clone", "dubbing_artist_bank", "artist_bank", "indic_parler", "chatterbox", "chatterbox_hi", "cloned")
        )
        remote_call_idx = 0
        for idx, t in enumerate(turns):
            tid = str(t.get("turn_id") or f"turn_{idx + 1:03d}")
            sid = str(t.get("speaker_id") or "SPEAKER_00")
            if progress_callback is not None:
                progress_callback(idx + 1, max(n_turns, 1), sid)

            ts = float(t.get("start_s", 0.0))
            te = float(t.get("end_s", ts + 0.5))
            txt = str(t.get("target_text") or t.get("source_text") or "").strip()
            if not txt:
                continue

            next_turn_s = float(turns[idx + 1]["start_s"]) if idx + 1 < n_turns else (total_dur or te + 2.0)
            song_limits = [float(z["start_s"]) for z in sing_zones if float(z["start_s"]) >= ts - 0.02]
            next_song_s = min(song_limits) if song_limits else (total_dur or te + 2.0)
            max_overflow = min(next_turn_s - 0.08, next_song_s - 0.08)
            allowed_end = max(te, max_overflow) if max_overflow > te else te

            ch = char_by_id.get(sid) or {}
            ref_wav_p = Path(str(ch["ref_wav_path"])) if ch.get("ref_wav_path") else None
            ref_txt = str(ch.get("ref_text") or t.get("source_text") or "").strip()
            ref_sel = select_same_actor_emotion_reference(
                speaker_id=sid,
                current_turn=t,
                speaker_turns=turns_by_speaker.get(sid, []),
                dialogue_wav_path=dlg_wav if dlg_wav.exists() else None,
                default_ref_wav=ref_wav_p,
                default_ref_text=ref_txt,
                ref_cache_dir=actor_refs_dir,
                dialogue_audio=dlg_audio_cache,
                max_ref_sec=4.8,
            )
            eff_ref_wav_p = ref_sel["ref_wav_path"] if (ref_sel.get("ref_wav_path") is not None and Path(ref_sel["ref_wav_path"]).exists()) else ref_wav_p
            eff_ref_txt = str(ref_sel.get("ref_text") or ref_txt).strip()
            gender = str(t.get("gender") or ch.get("gender") or "male")
            age_band = str(t.get("age_band") or ch.get("age_band") or "young_adult")

            seg_rec = SegmentRecord(
                id=tid,
                job_id=f"ckpt_{stage1_stems.get('video_hash', 'v26')}",
                chunk_index=0,
                segment_index=idx,
                speaker_label=sid,
                start_sec=ts,
                end_sec=te,
                chunk_start_sec=ts,
                chunk_end_sec=te,
                segment_type="dialogue",
                skip_dub=False,
                detected_lang=str(t.get("language") or tgt),
                source_text=str(t.get("source_text") or ""),
                translated_text=txt,
                emotion=str(t.get("emotion") or "neutral"),
                intensity=float(t.get("intensity") or 0.55),
                source_rms_db=float(t.get("rms_db") or -18.0),
                gender=gender,
            )

            eff_read_timeout: float | None = None
            if is_remote_route:
                eff_read_timeout = 120.0 if remote_call_idx == 0 else 90.0
                remote_call_idx += 1
                print(
                    f"[Stage 6] {tid}/{n_turns} ({sid}, {route['engine']}) sending...",
                    flush=True,
                )
            t_seg0 = time.perf_counter()

            res = self.synthesize_segment(
                segment=seg_rec,
                speaker=spk_records.get(sid),
                target_language=tgt,
                output_dir=clips_dir,
                dialogue_wav_path=dlg_wav if dlg_wav.exists() else None,
                cinema_reverb=not bool(stage1_stems.get("bypassed_separation", False)),
                worker_health=wh,
                commercial_safe_only=eff_comm_safe,
                allowed_overflow_end_sec=allowed_end,
                age_band=age_band,
                ref_wav_override=eff_ref_wav_p,
                ref_text_override=eff_ref_txt,
                remote_read_timeout_sec=eff_read_timeout,
            )
            clip_pcm, clip_sr = read_wav_float32(res.tts_wav_path)
            clip_dur = round(len(to_mono(clip_pcm)) / float(max(1, clip_sr)), 3)
            if is_remote_route:
                print(
                    f"[Stage 6] {tid}/{n_turns} ({sid}, {res.engine}) done in {time.perf_counter() - t_seg0:.1f}s (clip={clip_dur:.2f}s)",
                    flush=True,
                )
            vlock = res.voice_lock or f"{res.engine}:{sid}"
            voice_locks_by_speaker.setdefault(sid, set()).add(vlock)
            if res.draft_cpu_fallback_warning:
                draft_warnings.add(res.draft_cpu_fallback_warning)

            synth_clips.append(
                {
                    "turn_id": tid,
                    "speaker_id": sid,
                    "gender": gender,
                    "age_band": age_band,
                    "start_s": ts,
                    "end_s": te,
                    "target_text": txt,
                    "tts_text_used": prepare_tts_text(txt, tgt, route["engine"]),
                    "wav_path": str(res.tts_wav_path),
                    "clip_duration_s": clip_dur,
                    "atempo_factor": res.atempo_factor,
                    "leading_silence_ms": res.leading_silence_ms,
                    "voice_lock": vlock,
                    "voice_name": res.voice_name,
                    "engine": res.engine,
                    "ref_wav_used": str(eff_ref_wav_p) if eff_ref_wav_p else "",
                    "ref_duration_s": float(ref_sel.get("ref_duration_s") or 0.0),
                    "ref_source_turn_id": ref_sel.get("source_turn_id"),
                    "ref_selection_reason": str(ref_sel.get("selection_reason") or "speaker_default"),
                }
            )

        return {
            "video_hash": stage1_stems.get("video_hash"),
            "target_language": tgt,
            "requested_engine": route["requested_engine"],
            "resolved_route": route,
            "commercial_safe_only": eff_comm_safe,
            "draft_cpu_fallback_warning": sorted(draft_warnings)[0] if draft_warnings else None,
            "voice_locks_by_speaker": {k: sorted(v) for k, v in voice_locks_by_speaker.items()},
            "clips": synth_clips,
            "cache_hit": False,
        }

    def compose_stage7_broadcast_mix(
        self,
        *,
        stage1_stems: dict[str, Any],
        stage2_timeline: dict[str, Any],
        stage5_payload: dict[str, Any],
        stage6_payload: dict[str, Any],
        ckpt_dir: Path,
        video_path: Path,
        target_language: str,
    ) -> dict[str, Any]:
        """
        DubForge v2.6 Stage 7:
        - Places zero-lag Stage 6 clips with -40 ms psychoacoustic lead compensation.
        - Enforces 0 dubbed overlap against LOCKED_SONG zones and preserves orig_48k.wav
          across locked songs and untouched BGM/SFX montages.
        - Applies -35 ms pre-onset / +75 ms post-tail asymmetric vocal mutes + -3.25 dB BGM ducking.
        - Calibrates EBU R128 broadcast loudness (|dLUFS| <= 0.8, dLRA <= +0.8) & muxes
          bit-exact -c:v copy video + clean UTF-8 mov_text/srt subtitles (0 [SPEAKER_*] leaks).
        """
        import subprocess

        tgt = (target_language or "hi").strip().lower()[:2]
        mix_dir = ckpt_dir / f"stage7_mix_{tgt}"
        mix_dir.mkdir(parents=True, exist_ok=True)
        sr = self.settings.stem_sample_rate

        orig_wav = Path(str(stage1_stems["orig_48k_wav"]))
        mus_wav = Path(str(stage1_stems["stage1_music_wav"]))
        sfx_wav = Path(str(stage1_stems.get("stage1_effects_wav") or stage1_stems["stage1_music_wav"]))
        orig_raw, orig_sr = read_wav_float32(orig_wav)
        if orig_sr != sr:
            o0 = resample_mono(orig_raw[:, 0], orig_sr, sr)
            o1 = resample_mono(orig_raw[:, 1], orig_sr, sr) if orig_raw.shape[1] > 1 else o0
            orig_pcm = np.stack([o0, o1], axis=1)
        elif orig_raw.shape[1] == 1:
            orig_pcm = np.repeat(orig_raw, 2, axis=1)
        else:
            orig_pcm = orig_raw[:, :2]

        n_total = orig_pcm.shape[0]
        total_dur = max(float(stage1_stems.get("duration_sec") or 0.0), n_total / float(sr))

        sing_zones = sorted(stage2_timeline.get("locked_singing_zones") or [], key=lambda z: float(z["start_s"]))
        clips = sorted(stage6_payload.get("clips") or [], key=lambda c: (float(c["start_s"]), float(c["end_s"])))

        # Verify zero overlap against LOCKED_SONG windows & apply -40ms psychoacoustic lead
        dialogue_bus = np.zeros((n_total, 2), dtype=np.float32)
        seg_records: list[SegmentRecord] = []
        placed_turns: list[dict[str, Any]] = []
        prev_placed_end = 0.0
        song_overlaps = 0

        for idx, clip_info in enumerate(clips):
            ts = float(clip_info["start_s"])
            te = float(clip_info["end_s"])
            wav_p = Path(str(clip_info["wav_path"]))
            if not wav_p.exists():
                continue

            # Hard guard against overlapping any LOCKED_SONG zone
            overlapping_song = False
            for z in sing_zones:
                zs, ze = float(z["start_s"]), float(z["end_s"])
                ov = min(te, ze) - max(ts, zs)
                dur_t = max(0.2, te - ts)
                if ov > 0.0 and (ov / dur_t) >= 0.45:
                    overlapping_song = True
                    song_overlaps += 1
                    break
            if overlapping_song:
                continue

            c_pcm, c_sr = read_wav_float32(wav_p)
            c_mono = resample_mono(to_mono(c_pcm), c_sr, sr) if c_sr != sr else to_mono(c_pcm)
            c_stereo = np.stack([c_mono, c_mono], axis=1)

            # -40 ms psychoacoustic lead compensation, clamped strictly after previous turn
            place_start = max(0.0, ts - 0.040)
            if idx > 0 and place_start < prev_placed_end + 0.015:
                place_start = max(ts, prev_placed_end + 0.015)

            # Strictly clamp placement end before next turn - 0.06s and before any LOCKED_SONG - 0.02s
            next_turn_lim = float(clips[idx + 1]["start_s"]) - 0.06 if idx + 1 < len(clips) else total_dur
            song_limits = [float(z["start_s"]) - 0.02 for z in sing_zones if float(z["start_s"]) >= place_start - 0.02]
            next_song_lim = min(song_limits) if song_limits else total_dur
            max_end_s = min(total_dur, max(te, min(next_turn_lim, next_song_lim)))
            if next_song_lim < max_end_s:
                max_end_s = next_song_lim

            s_idx = min(n_total, max(0, int(round(place_start * sr))))
            e_lim_idx = min(n_total, max(s_idx, int(round(max_end_s * sr))))
            avail = max(0, e_lim_idx - s_idx)
            if avail <= 0 or c_stereo.shape[0] == 0:
                continue

            take = min(c_stereo.shape[0], avail)
            placed = c_stereo[:take].copy()
            fade_in = min(int(0.010 * sr), take // 6)
            fade_out = min(int(0.025 * sr), take // 4)
            if fade_in > 0:
                placed[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, np.newaxis]
            if fade_out > 0:
                placed[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, np.newaxis]
            dialogue_bus[s_idx : s_idx + take] += placed

            placed_end = (s_idx + take) / float(sr)
            prev_placed_end = max(prev_placed_end, placed_end)

            seg_records.append(
                SegmentRecord(
                    id=str(clip_info["turn_id"]),
                    job_id="stage7",
                    chunk_index=0,
                    segment_index=idx,
                    speaker_label=str(clip_info["speaker_id"]),
                    start_sec=ts,
                    end_sec=te,
                    chunk_start_sec=ts,
                    chunk_end_sec=te,
                    segment_type="dialogue",
                    skip_dub=False,
                    translated_text=str(clip_info.get("target_text") or ""),
                    tts_audio_path=str(wav_p),
                    gender=str(clip_info.get("gender") or "male"),
                )
            )
            placed_turns.append(
                {
                    "turn_id": str(clip_info["turn_id"]),
                    "speaker_id": str(clip_info["speaker_id"]),
                    "orig_start_s": ts,
                    "placed_start_s": round(s_idx / float(sr), 3),
                    "placed_end_s": round(placed_end, 3),
                    "lead_comp_ms": round((s_idx / float(sr) - ts) * 1000.0, 1),
                    "voice_lock": str(clip_info.get("voice_lock") or ""),
                }
            )

        # Register locked singing zones explicitly so mix mask protects 100% of original songs
        for s_idx_z, z in enumerate(sing_zones):
            seg_records.append(
                SegmentRecord(
                    id=f"song_lock_{s_idx_z}",
                    job_id="stage7",
                    chunk_index=0,
                    segment_index=1000 + s_idx_z,
                    speaker_label="LOCKED",
                    start_sec=float(z["start_s"]),
                    end_sec=float(z["end_s"]),
                    chunk_start_sec=float(z["start_s"]),
                    chunk_end_sec=float(z["end_s"]),
                    segment_type="singing",
                    skip_dub=True,
                    lock_reason=str(z.get("reason") or "LOCKED_SONG"),
                    translated_text="",
                )
            )

        dialogue_bus = np.clip(dialogue_bus, -0.98, 0.98)
        dubbed_dlg_wav = mix_dir / f"stage7_dubbed_dialogue_{tgt}.wav"
        write_wav_pcm16(dubbed_dlg_wav, dialogue_bus, sr)

        # Mix stems (music ducked -3.25 dB during dialogue + untouched effects)
        mus_raw, mus_sr = read_wav_float32(mus_wav)
        if mus_sr != sr:
            m0 = resample_mono(mus_raw[:, 0], mus_sr, sr)
            m1 = resample_mono(mus_raw[:, 1], mus_sr, sr) if mus_raw.shape[1] > 1 else m0
            mus_pcm = np.stack([m0, m1], axis=1)
        elif mus_raw.shape[1] == 1:
            mus_pcm = np.repeat(mus_raw, 2, axis=1)
        else:
            mus_pcm = mus_raw[:, :2]

        sfx_raw, sfx_sr = read_wav_float32(sfx_wav)
        if sfx_sr != sr:
            s0 = resample_mono(sfx_raw[:, 0], sfx_sr, sr)
            s1 = resample_mono(sfx_raw[:, 1], sfx_sr, sr) if sfx_raw.shape[1] > 1 else s0
            sfx_pcm = np.stack([s0, s1], axis=1)
        elif sfx_raw.shape[1] == 1:
            sfx_pcm = np.repeat(sfx_raw, 2, axis=1)
        else:
            sfx_pcm = sfx_raw[:, :2]

        def _fit_len(arr: np.ndarray) -> np.ndarray:
            if arr.shape[0] >= n_total:
                return arr[:n_total]
            return np.pad(arr, ((0, n_total - arr.shape[0]), (0, 0)))

        m_pad = _fit_len(mus_pcm)
        s_pad = _fit_len(sfx_pcm)
        bgm_duck_env = _compute_bgm_duck_envelope(seg_records, n_total, sr, duck_db=3.25)
        stems_mix = np.clip(dialogue_bus + (bgm_duck_env * m_pad) + s_pad, -0.98, 0.98).astype(np.float32)

        # Asymmetric [-35ms .. +75ms] mute windows on orig_48k; preserve 100% orig across LOCKED_SONG + montages
        orig_weight = compute_orig_mix_mask(
            seg_records,
            n_total,
            sr,
            pre_mute_sec=0.035,
            post_mute_sec=0.075,
            lock_clamp_gap_sec=0.02,
            preserve_unmasked_gaps=True,
        )
        blended_bus = (orig_weight * orig_pcm + (1.0 - orig_weight) * stems_mix).astype(np.float32)
        master_wav = ckpt_dir / f"stage7_audio_master_{tgt}.wav"
        orig_i, orig_lra, dub_i, dub_lra = self._calibrate_ebur128_bus(
            orig_audio_path=orig_wav,
            final_bus=blended_bus,
            orig_weight=orig_weight,
            sample_rate=sr,
            work_dir=mix_dir,
            master_wav=master_wav,
            orig_pcm=orig_pcm,
        )

        # Verify song lock preservation numerically inside locked singing zones
        master_pcm, _ = read_wav_float32(master_wav)
        song_deltas: list[float] = []
        song_dub_rms: list[float] = []
        for z in sing_zones:
            zs, ze = float(z["start_s"]), float(z["end_s"])
            o_sl = slice_audio(to_mono(orig_pcm), sr, zs + 0.05, max(zs + 0.06, ze - 0.05))
            m_sl = slice_audio(to_mono(master_pcm), sr, zs + 0.05, max(zs + 0.06, ze - 0.05))
            d_sl = slice_audio(to_mono(dialogue_bus), sr, zs + 0.05, max(zs + 0.06, ze - 0.05))
            if o_sl.size > 64 and m_sl.size > 64:
                song_deltas.append(round(abs(_measure_active_rms_db(m_sl) - _measure_active_rms_db(o_sl)), 3))
            if d_sl.size > 64:
                song_dub_rms.append(float(np.max(np.abs(d_sl))))
        song_lock_preserved = bool(
            all(d < 0.5 for d in song_deltas)
            and all(pk < 1e-4 for pk in song_dub_rms)
        )

        # Clean UTF-8 SRT subtitles (zero [SPEAKER_*] or stage bracket leaks)
        srt_path = mix_dir / f"stage7_subtitles_{tgt}.srt"
        _write_chunk_srt([s for s in seg_records if not s.skip_dub], srt_path)

        ext = video_path.suffix.lower() if video_path.suffix.lower() in {".mp4", ".mkv"} else ".mp4"
        sub_codec = "srt" if ext == ".mkv" else "mov_text"
        master_mp4 = ckpt_dir / f"stage7_audio_master_{tgt}{ext}"

        mux_cmd = [
            self.settings.ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video_path),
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
        mux_cmd.append(str(master_mp4))
        run_media_cmd(mux_cmd)

        # Extract muxed subtitles cleanly to verify 0 [SPEAKER_*] leaks
        leaks = 0
        try:
            sub_probe = subprocess.run(
                [self.settings.ffmpeg_bin, "-v", "error", "-i", str(master_mp4), "-map", "0:s:0", "-f", "srt", "-"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            leaks = len(re.findall(r"\[SPEAKER_|\[LOCKED\]", sub_probe.stdout or "", flags=re.IGNORECASE))
        except Exception:
            leaks = len(re.findall(r"\[SPEAKER_|\[LOCKED\]", srt_path.read_text(encoding="utf-8"), flags=re.IGNORECASE))

        return {
            "video_hash": stage1_stems.get("video_hash"),
            "target_language": tgt,
            "master_mp4_path": str(master_mp4),
            "master_wav_path": str(master_wav),
            "dubbed_dialogue_wav_path": str(dubbed_dlg_wav),
            "srt_path": str(srt_path),
            "orig_lufs": round(orig_i, 2),
            "dub_lufs": round(dub_i, 2),
            "lufs_delta": round(abs(dub_i - orig_i), 2),
            "orig_lra": round(orig_lra, 2),
            "dub_lra": round(dub_lra, 2),
            "lra_delta": round(dub_lra - orig_lra, 2),
            "song_lock_windows": len(sing_zones),
            "song_lock_overlaps": song_overlaps,
            "song_lock_rms_deltas_db": song_deltas,
            "song_lock_preserved": song_lock_preserved,
            "subtitle_tag_leaks": leaks,
            "turns_mixed": placed_turns,
            "cache_hit": False,
        }
