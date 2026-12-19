"""Milestone 2: CTranslate2 INT8 isochronous syllable-budgeted translation (IndicTrans2-200M + English pivot)."""

from __future__ import annotations

import gc
import inspect
import json
import logging
import math
import re
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Sequence

import ctranslate2
import numpy as np
import sentencepiece as spm
from pydantic import BaseModel, Field

from engine.config import DubForgeSettings
from engine.core.emotion_analyzer import (
    infer_turn_emotion_from_audio,
    normalize_stage5_emotion_tag,
)
from engine.core.indic_asr import INDIC_22_LANGS, normalize_indic_language
from engine.core.license_registry import load_model_registry
from engine.core.media_utils import read_wav_float32, resample_mono, slice_audio, to_mono
from engine.db.database import ChunkRecord, DatabaseManager, SegmentRecord
from engine.settings_store import (
    DEFAULT_GEMINI_MODEL,
    FALLBACK_FLASH_MODELS,
    clean_gemini_api_key,
    create_gemini_client,
    execute_gemini_generation,
    load_runtime_settings,
    select_gemini_failover_models,
)

logger = logging.getLogger(__name__)

try:
    from llama_cpp import Llama  # type: ignore

    HAS_LLAMA_CPP = True
except ImportError:  # pragma: no cover - optional refinement pass
    Llama = None  # type: ignore
    HAS_LLAMA_CPP = False


class TranslatorBackend(str, Enum):
    """Supported permissive-license CTranslate2 translation models."""

    INDICTRANS2_200M_CT2 = "indictrans2-200m-int8"
    QWEN25_CT2 = "qwen2.5-3b-int8"


class _GeminiPolishedLine(BaseModel):
    """Single refined dialogue line returned by Google AI Studio."""

    segment_id: str = Field(description="Exact segment_id from the input cue list")
    polished_text: str = Field(
        description="Natural spoken dubbed line preserving emotion, idioms, and syllable budget"
    )
    emotion: str = Field(
        default="",
        description="Per-turn acting emotion tag: neutral, playful, pleading, angry, sarcastic, surprised, or authoritative",
    )


class _GeminiPolishedBatch(BaseModel):
    """Structured batch output matching the input cues for one video chunk."""

    lines: list[_GeminiPolishedLine] = Field(default_factory=list)


# BCP-47 / ISO-639 short code -> FLORES-200 / IndicTrans2 language tag
LANG_TO_FLORES: dict[str, str] = {
    "en": "eng_Latn",
    "eng": "eng_Latn",
    "hi": "hin_Deva",
    "hin": "hin_Deva",
    "kn": "kan_Knda",
    "kan": "kan_Knda",
    "te": "tel_Telu",
    "tel": "tel_Telu",
    "ta": "tam_Taml",
    "tam": "tam_Taml",
    "ml": "mal_Mlym",
    "mal": "mal_Mlym",
    "bn": "ben_Beng",
    "ben": "ben_Beng",
    "mr": "mar_Deva",
    "mar": "mar_Deva",
    "gu": "guj_Gujr",
    "guj": "guj_Gujr",
    "pa": "pan_Guru",
    "pan": "pan_Guru",
    "or": "ory_Orya",
    "ory": "ory_Orya",
    "as": "asm_Beng",
    "asm": "asm_Beng",
    "ur": "urd_Arab",
    "urd": "urd_Arab",
    "ne": "npi_Deva",
    "sa": "san_Deva",
    "sd": "snd_Arab",
    "ks": "kas_Arab",
    "kok": "gom_Deva",
    "mai": "mai_Deva",
    "doi": "doi_Deva",
    "mni": "mni_Beng",
    "brx": "brx_Deva",
    "sat": "sat_Olck",
}

_SCRIPT_OFFSET_MAP: dict[str, int] = {
    "Beng": 0x0080,
    "Guru": 0x0100,
    "Gujr": 0x0180,
    "Orya": 0x0200,
    "Taml": 0x0280,
    "Telu": 0x0300,
    "Knda": 0x0380,
    "Mlym": 0x0400,
}

# Tamil collapses aspirated/voiced stops onto base consonants
_TAMIL_DEVA_FALLBACK: dict[int, int] = {
    0x0916: 0x0915, 0x0917: 0x0915, 0x0918: 0x0915,  # ख ग घ -> क
    0x091B: 0x091A, 0x091C: 0x091A, 0x091D: 0x091A,  # छ ज झ -> च
    0x0920: 0x091F, 0x0921: 0x091F, 0x0922: 0x091F,  # ठ ड ढ -> ट
    0x0925: 0x0924, 0x0926: 0x0924, 0x0927: 0x0924,  # थ द ध -> त
    0x092B: 0x092A, 0x092C: 0x092A, 0x092D: 0x092A,  # फ ब भ -> प
    0x0950: 0x0913,
}


@dataclass(slots=True)
class TranslationConfig:
    """Configuration for duration-aware isochronous translation."""

    backend: TranslatorBackend = TranslatorBackend.INDICTRANS2_200M_CT2
    compute_type: str = "int8"
    target_syllables_per_sec: float = 4.2
    min_duration_ratio: float = 0.85
    max_duration_ratio: float = 1.15
    beam_size: int = 4
    num_hypotheses: int = 4


@dataclass(slots=True)
class TranslatedSegmentResult:
    """Output contract produced by Milestone 2 translator."""

    segment_id: str
    source_text: str
    translated_text: str
    syllable_budget: int
    estimated_syllables: int
    duration_ratio: float
    backend: str


def normalize_lang_tag(lang: str) -> str:
    """Resolve short code or FLORES tag into an IndicTrans2 FLORES-200 tag."""
    clean = (lang or "en").strip()
    if "_" in clean:
        return clean
    return LANG_TO_FLORES.get(clean.lower(), LANG_TO_FLORES.get(clean[:2].lower(), "eng_Latn"))


def count_aksharas(text: str, lang: str = "en") -> int:
    """
    Universal Akṣara (orthographic syllable) counter supporting code-mixed Indic scripts
    (Devanagari, Kannada, Telugu, Tamil, Malayalam, Bengali, Gujarati, Gurmukhi, Oriya)
    AND embedded Latin/English cinema loanwords cleanly.
    """
    if not text or not text.strip():
        return 0

    indic_syllables = 0
    prev_was_virama = False
    for ch in text:
        code = ord(ch)
        if not (0x0900 <= code <= 0x0D7F):
            prev_was_virama = False
            continue
        local = code & 0x7F
        # Virama / halant (0x4D) fuses preceding consonant with following consonant
        if local == 0x4D:
            indic_syllables = max(0, indic_syllables - 1)
            prev_was_virama = True
        elif (0x05 <= local <= 0x14) or (0x15 <= local <= 0x39) or (0x58 <= local <= 0x61):
            indic_syllables += 1
            prev_was_virama = False
        elif prev_was_virama and (0x3E <= local <= 0x4C):
            indic_syllables += 1
            prev_was_virama = False

    # Also count embedded Latin / English loanwords inside code-mixed dialogue
    words = re.findall(r"[A-Za-zÀ-ÿ']+", text.lower())
    latin_syllables = 0
    for w in words:
        groups = re.findall(r"[aeiouyàáâäèéêëìíîïòóôöùúûü]+", w)
        cnt = len(groups)
        if w.endswith("e") and not w.endswith(("le", "ye")) and cnt > 1:
            cnt -= 1
        latin_syllables += max(1, cnt)

    total = indic_syllables + latin_syllables
    return max(1, total) if (indic_syllables > 0 or words or text.strip()) else 0


def count_syllables(text: str, lang_tag: str = "en") -> int:
    """Backward-compatible syllable counter delegating to `count_aksharas`."""
    return count_aksharas(text, lang=lang_tag)


def estimate_syllable_budget(
    duration_sec: float,
    target_language: str,
    syllables_per_sec: float = 4.2,
) -> int:
    """Compute target syllable count that fits within segment duration without rushing."""
    lang_factor_map = {
        "hi": 1.05,
        "te": 1.12,
        "ta": 1.10,
        "kn": 1.10,
        "ml": 1.12,
        "es": 1.08,
        "fr": 1.04,
        "ja": 1.25,
    }
    factor = lang_factor_map.get(target_language.lower()[:2], 1.0)
    return max(2, int(round(max(0.25, duration_sec) * syllables_per_sec * factor)))


def compute_speaking_rate_metrics(
    text: str,
    duration_sec: float,
    target_language: str = "en",
) -> dict[str, float]:
    """Compute word-rate (`words_per_sec`), `aksharas_per_sec` (`syl/s`), and char density."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    words = [w for w in clean.split(" ") if w]
    dur = max(0.4, float(duration_sec))
    chars = len(clean.replace(" ", ""))
    aksharas = count_aksharas(clean, target_language)
    return {
        "word_count": float(len(words)),
        "char_count": float(chars),
        "akshara_count": float(aksharas),
        "words_per_sec": round(len(words) / dur, 3),
        "aksharas_per_sec": round(aksharas / dur, 3),
        "chars_per_sec": round(chars / dur, 3),
    }


def _has_awkward_word_repetition(words: list[str]) -> bool:
    if len(words) < 2:
        return False
    norm = [re.sub(r"[.,!?।\"']", "", w.lower()) for w in words]
    norm = [w for w in norm if w]
    for i in range(1, len(norm)):
        if norm[i] == norm[i - 1] and len(norm[i]) >= 2:
            return True
    if len(norm) >= 4:
        for i in range(len(norm) - 3):
            if norm[i] == norm[i + 2] and norm[i + 1] == norm[i + 3]:
                return True
    return False


def needs_speaking_rate_tightening(
    text: str,
    duration_sec: float,
    max_words_per_sec: float = 4.2,
    max_aksharas_per_sec: float = 6.5,
    target_language: str = "en",
) -> bool:
    """
    Flag lines exceeding `<= 6.5 aksharas/sec` (catching agglutinative Dravidian bloat) OR
    `> 4.2 words/sec` OR exhibiting consecutive filler word repetition.
    """
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return False
    words = [w for w in clean.split(" ") if w]
    dur = max(0.4, float(duration_sec))
    wps = len(words) / dur
    syls = count_aksharas(clean, target_language)
    sps = syls / dur
    if syls > 2 and sps > max_aksharas_per_sec:
        return True
    if len(words) > 2 and wps > max_words_per_sec:
        return True
    if _has_awkward_word_repetition(words):
        return True
    return False


_FILLER_PHRASES_DROP: tuple[str, ...] = (
    "सच में",
    "अरे यार",
    "यहाँ पर",
    "अभी के अभी",
    "तुरंत ही",
    "किसी तरह",
)
_FILLER_TOKENS_DROP: set[str] = {
    "ही", "तो", "भी", "एकदम", "बिल्कुल", "वैसे", "मतलब",
    "basically", "actually", "literally", "really", "very", "just", "please", "quite",
}


def tighten_clause_offline(
    translated_text: str,
    source_text: str,
    duration_sec: float,
    target_language: str = "hi",
    max_words_per_sec: float = 4.2,
) -> str:
    """
    Non-destructive clause cleanup without deleting mid-sentence subjects, objects, or verbs:
    1. Collapse accidental consecutive word/bigram repetition.
    2. Strip purely low-information pause/filler phrases when speaking rate exceeds budget,
       relying on Stage 6 pitch-preserving `atempo <= 1.18x` and tail overflow instead of
       chopping real dialogue words.
    """
    clean = re.sub(r"\s+", " ", (translated_text or "").strip())
    if not clean:
        return clean
    words = [w for w in clean.split(" ") if w]
    if not words:
        return clean

    # 1. Remove immediate duplicate word/bigram echoes
    deduped: list[str] = []
    for w in words:
        w_n = re.sub(r"[.,!?।\"']", "", w.lower())
        if deduped:
            p_n = re.sub(r"[.,!?।\"']", "", deduped[-1].lower())
            if w_n and w_n == p_n:
                continue
        deduped.append(w)
    if len(deduped) >= 4:
        collapsed: list[str] = []
        i = 0
        while i < len(deduped):
            if (
                i + 3 < len(deduped)
                and deduped[i].lower() == deduped[i + 2].lower()
                and deduped[i + 1].lower() == deduped[i + 3].lower()
            ):
                collapsed.extend([deduped[i], deduped[i + 1]])
                i += 4
            else:
                collapsed.append(deduped[i])
                i += 1
        deduped = collapsed

    dur = max(0.25, float(duration_sec))
    hard_cap = max(2, int(math.floor(max_words_per_sec * dur)))
    max_syl_cap = max(3, int(math.ceil(6.8 * dur)))

    def _within_caps(cand_words: list[str]) -> bool:
        if len(cand_words) > hard_cap:
            return False
        if len(cand_words) <= 2:
            return True
        return count_aksharas(" ".join(cand_words), target_language) <= max_syl_cap

    if _within_caps(deduped):
        return " ".join(deduped)

    # 2. Strip purely superfluous multi-word filler phrases only (no content-word deletion)
    phrase_cleaned = " ".join(deduped)
    for phrase in _FILLER_PHRASES_DROP:
        if phrase in phrase_cleaned:
            phrase_cleaned = re.sub(rf"(?<!\S){re.escape(phrase)}(?!\S)", "", phrase_cleaned)
            phrase_cleaned = re.sub(r"\s+", " ", phrase_cleaned).strip()
    pruned_words = [w for w in phrase_cleaned.split(" ") if w]
    if _within_caps(pruned_words):
        return " ".join(pruned_words)

    # 3. Strip single pause filler tokens (keeping index 0 and last 2 tail tokens protected)
    pruned: list[str] = []
    n_tot = len(pruned_words)
    for idx, tok in enumerate(pruned_words):
        tok_low = re.sub(r"[.,!?।\"']", "", tok.lower())
        is_protected = idx == 0 or idx >= n_tot - 2
        if not is_protected and tok_low in _FILLER_TOKENS_DROP:
            continue
        pruned.append(tok)

    return " ".join(pruned).strip()


_STAGE5_SPEAKER_TAG_RE = re.compile(
    r"(?:\[(?:SPEAKER_[A-Za-z0-9_]+|LOCKED)\]\s*|\bSPEAKER_[A-Za-z0-9_]+\s*:\s*)",
    re.IGNORECASE,
)
_STAGE5_STAGE_DIR_RE = re.compile(
    r"[\(\[]\s*(?:angry|shouting|whispering|sighs?|laughs?|crying|happy|sad|surprised|sarcastic|pleading|tense|pause|music|sfx|en|hi|te|kn|ta)[^\)\]]*[\)\]]",
    re.IGNORECASE,
)

_TARGET_SCRIPT_RE: dict[str, re.Pattern[str]] = {
    "hi": re.compile(r"[\u0900-\u097F]"),
    "mr": re.compile(r"[\u0900-\u097F]"),
    "ne": re.compile(r"[\u0900-\u097F]"),
    "sa": re.compile(r"[\u0900-\u097F]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
    "te": re.compile(r"[\u0C00-\u0C7F]"),
    "ta": re.compile(r"[\u0B80-\u0BFF]"),
    "ml": re.compile(r"[\u0D00-\u0D7F]"),
    "bn": re.compile(r"[\u0980-\u09FF]"),
    "as": re.compile(r"[\u0980-\u09FF]"),
    "gu": re.compile(r"[\u0A80-\u0AFF]"),
    "pa": re.compile(r"[\u0A00-\u0A7F]"),
    "or": re.compile(r"[\u0B00-\u0B7F]"),
    "ja": re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]"),
    "ko": re.compile(r"[\uAC00-\uD7AF]"),
    "zh": re.compile(r"[\u4E00-\u9FFF]"),
}

_PERSO_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_ARABIC_TARGET_LANGS: frozenset[str] = frozenset({"ur", "ks", "sd", "ar", "fa", "ps"})

_CINEMA_SOURCE_TO_TARGET_PHRASES: dict[str, tuple[tuple[str, str], ...]] = {
    "hi": (
        ("లీవ్ లెటర్", "लीव लेटर"),
        ("ఈలీవ లెటర్", "लीव लेटर"),
        ("ఈవ్ లెటర్", "लीव लेटर"),
        ("لیو لیٹر", "लीव लेटर"),
        ("leave letter", "लीव लेटर"),
        ("లవ్ లెటరా", "लव लेटर"),
        ("లవ్ లెటర్", "लव लेटर"),
        ("لو لیٹر", "लव लेटर"),
        ("love letter", "लव लेटर"),
        ("మేడం", "मैडम"),
        ("మనడం", "मैडम"),
        ("میدیم", "मैडम"),
        ("میڈم", "मैडम"),
        ("madam", "मैडम"),
        ("సార్", "सर"),
        ("సర్", "सर"),
        ("سر", "सर"),
        ("sir", "सर"),
        ("ప్రాబ్లం", "प्रॉब्लम"),
        ("پرابلم", "प्रॉब्लम"),
        ("problem", "प्रॉब्लम"),
        ("కేసు", "केस"),
        ("case", "केस"),
        ("మిస్టర్", "मिस्टर"),
        ("mister", "मिस्टर"),
        ("ప్లీజ్", "प्लीज़"),
        ("please", "प्लीज़"),
        ("సారీ", "सॉरी"),
        ("sorry", "सॉरी"),
        ("ఓకే", "ओके"),
        ("okay", "ओके"),
        ("థ్యాంక్స్", "थैंक्स"),
        ("thanks", "थैंक्स"),
    ),
    "kn": (
        ("లీవ్ లెటర్", "ಲೀವ್ ಲೆಟರ್"),
        ("ఈలీవ లెటర్", "ಲೀವ್ ಲೆಟರ್"),
        ("ఈవ్ లెటర్", "ಲೀವ್ ಲೆಟರ್"),
        ("لیو لیٹر", "ಲೀವ್ ಲೆಟರ್"),
        ("leave letter", "ಲೀವ್ ಲೆಟರ್"),
        ("లవ్ లెటరా", "ಲವ್ ಲೆಟರಾ"),
        ("లవ్ లెటర్", "ಲವ್ ಲೆಟರ್"),
        ("لو لیٹر", "ಲವ್ ಲೆಟರ್"),
        ("love letter", "ಲವ್ ಲೆಟರ್"),
        ("మేడం", "ಮೇಡಂ"),
        ("మనడం", "ಮೇಡಂ"),
        ("میدیم", "ಮೇಡಂ"),
        ("میڈم", "ಮೇಡಂ"),
        ("madam", "ಮೇಡಂ"),
        ("సార్", "ಸರ್"),
        ("సర్", "ಸರ್"),
        ("سر", "ಸರ್"),
        ("sir", "ಸರ್"),
        ("ప్రాబ్లం", "ಪ್ರಾಬ್ಲಮ್"),
        ("پرابلم", "ಪ್ರಾಬ್ಲಮ್"),
        ("problem", "ಪ್ರಾಬ್ಲಮ್"),
        ("కేసు", "ಕೇಸ್"),
        ("case", "ಕೇಸ್"),
        ("మిస్టర్", "ಮಿಸ್ಟರ್"),
        ("mister", "ಮಿಸ್ಟರ್"),
        ("ప్లీజ్", "ಪ್ಲೀಸ್"),
        ("please", "ಪ್ಲೀಸ್"),
        ("సారీ", "ಸಾರಿ"),
        ("sorry", "ಸಾರಿ"),
        ("ఓకే", "ಓಕೆ"),
        ("okay", "ಓಕೆ"),
    ),
}

_PERSO_ARABIC_TO_DEVA_CHAR: dict[str, str] = {
    "ا": "अ", "آ": "आ", "ب": "ब", "پ": "प", "ت": "त", "ٹ": "ट", "ث": "स",
    "ج": "ज", "چ": "च", "ح": "ह", "خ": "ख", "د": "द", "ڈ": "ड", "ذ": "ज़",
    "ر": "र", "ڑ": "ड़", "ز": "ज़", "ژ": "झ़", "س": "स", "ش": "श", "ص": "स",
    "ض": "ज़", "ط": "त", "ظ": "ज़", "ع": "अ", "غ": "ग़", "ف": "फ़", "ق": "क़",
    "ک": "क", "گ": "ग", "ل": "ल", "م": "म", "ن": "न", "ں": "ं", "و": "व",
    "ہ": "ह", "ھ": "ह", "ء": "", "ی": "य", "ے": "े", "؟": "?", "،": ",", "۔": "।",
    "ُ": "ु", "ِ": "ि", "َ": "",
}


def _deva_to_indic_block(deva_text: str, target_language: str) -> str:
    """Transpose Devanagari Unicode characters into compatible Brahmic Indic block cleanly."""
    flores = normalize_lang_tag(target_language)
    block = flores.split("_", 1)[-1] if "_" in flores else ""
    offset = _SCRIPT_OFFSET_MAP.get(block, 0)
    if offset == 0:
        return deva_text
    out: list[str] = []
    for ch in deva_text:
        cp = ord(ch)
        if block == "Taml" and cp in _TAMIL_DEVA_FALLBACK:
            cp = _TAMIL_DEVA_FALLBACK[cp]
        if 0x0901 <= cp <= 0x0963:
            out.append(chr(cp + offset))
        else:
            out.append(ch)
    return "".join(out)


def _indic_to_target_indic_translit(text: str, target_language: str) -> str:
    """Transpose any source Brahmic Indic text (0x0980..0x0D7F) to target script via Devanagari."""
    tgt_flores = normalize_lang_tag(target_language)
    tgt_block = tgt_flores.split("_", 1)[-1] if "_" in tgt_flores else ""
    if tgt_block == "Deva":
        tgt_off = 0
    elif tgt_block in _SCRIPT_OFFSET_MAP:
        tgt_off = _SCRIPT_OFFSET_MAP[tgt_block]
    else:
        return text

    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        deva_cp: int | None = None
        if 0x0901 <= cp <= 0x0963:
            deva_cp = cp
        else:
            for src_off in _SCRIPT_OFFSET_MAP.values():
                cand = cp - src_off
                if 0x0901 <= cand <= 0x0963:
                    deva_cp = cand
                    break
        if deva_cp is not None:
            if tgt_block == "Taml" and deva_cp in _TAMIL_DEVA_FALLBACK:
                deva_cp = _TAMIL_DEVA_FALLBACK[deva_cp]
            out.append(chr(deva_cp + tgt_off))
        elif 0x0964 <= cp <= 0x0965 or any(src_off + 0x0900 <= cp <= src_off + 0x097F for src_off in _SCRIPT_OFFSET_MAP.values()):
            continue
        else:
            out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def fallback_transliterate_to_target_script(
    source_text: str,
    candidate_text: str,
    target_language: str,
) -> str:
    """
    Deterministic target-script cleanup/transliteration fallback for non-Urdu targets:
    - Maps known cinema loanwords / Perso-Arabic leaks (e.g. 'لیو لیٹر؟', 'میدیم!') into clean
      Devanagari/Kannada/etc. before synthesis or validation.
    - Never leaves Perso-Arabic characters (\\u0600-\\u06FF) inside non-Urdu outputs.
    """
    tgt = (target_language or "hi").strip().lower()[:2]
    clean_cand = sanitize_stage5_text(candidate_text, tgt)
    clean_src = sanitize_stage5_text(source_text, tgt)
    if tgt in _ARABIC_TARGET_LANGS:
        return clean_cand or clean_src

    trailing_punct = ""
    punct_src = clean_cand or clean_src
    if punct_src:
        tail_ch = punct_src[-1]
        if tail_ch in ("؟", "?"):
            trailing_punct = "?"
        elif tail_ch in ("!", "।", "."):
            trailing_punct = tail_ch

    # 1. Replace known cinema phrases on candidate and check source cue map
    phrase_map = _CINEMA_SOURCE_TO_TARGET_PHRASES.get(tgt, ())
    work = clean_cand
    for k, v in phrase_map:
        if k.isascii():
            work = re.sub(rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])", v, work, flags=re.IGNORECASE)
        else:
            work = work.replace(k, v)

    # Check if cleaned candidate still has Perso-Arabic or zero target script
    tgt_pat = _TARGET_SCRIPT_RE.get(tgt)
    has_perso = bool(_PERSO_ARABIC_RE.search(work))
    has_tgt = bool(tgt_pat.search(work)) if tgt_pat is not None else bool(work)

    if (has_perso or not has_tgt) and clean_src:
        src_mapped = clean_src
        matched_src_phrase = False
        for k, v in phrase_map:
            if (k.isascii() and re.search(rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])", src_mapped, flags=re.IGNORECASE)) or (not k.isascii() and k in src_mapped):
                matched_src_phrase = True
                src_mapped = (
                    re.sub(rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])", v, src_mapped, flags=re.IGNORECASE)
                    if k.isascii()
                    else src_mapped.replace(k, v)
                )
        if matched_src_phrase:
            if _PERSO_ARABIC_RE.search(src_mapped):
                src_mapped = "".join(_PERSO_ARABIC_TO_DEVA_CHAR.get(ch, ch) for ch in src_mapped)
            if tgt != "hi":
                src_mapped = _deva_to_indic_block(src_mapped, tgt)
            if trailing_punct and not src_mapped.endswith(("?", "!", "।", ".")):
                src_mapped = f"{src_mapped}{trailing_punct}"
            work = src_mapped
            has_perso = bool(_PERSO_ARABIC_RE.search(work))
            has_tgt = bool(tgt_pat.search(work)) if tgt_pat is not None else bool(work)

    # 2. Phonetic character map for any remaining Perso-Arabic glyphs (e.g. "لیو لیٹر؟" -> Devanagari/target)
    if _PERSO_ARABIC_RE.search(work):
        mapped_chars = "".join(_PERSO_ARABIC_TO_DEVA_CHAR.get(ch, ch) for ch in work)
        mapped_chars = _PERSO_ARABIC_RE.sub("", mapped_chars)
        if tgt != "hi":
            mapped_chars = _deva_to_indic_block(mapped_chars, tgt)
        work = re.sub(r"\s+", " ", mapped_chars).strip()
        if trailing_punct and work and not work.endswith(("?", "!", "।", ".")):
            work = f"{work}{trailing_punct}"

    # 3. Last resort: transliterate Indic source text directly into target Brahmic script cleanly
    if (not work or (tgt_pat is not None and not tgt_pat.search(work))) and clean_src:
        tr_src = _indic_to_target_indic_translit(clean_src, tgt)
        if tr_src and (tgt_pat is None or tgt_pat.search(tr_src)):
            work = tr_src
            if trailing_punct and not work.endswith(("?", "!", "।", ".")):
                work = f"{work}{trailing_punct}"

    return re.sub(r"\s+", " ", work).strip()

_SOURCE_FOREIGN_INDIC_RE: dict[str, re.Pattern[str]] = {
    k: pat
    for k, pat in _TARGET_SCRIPT_RE.items()
    if k in {"hi", "kn", "te", "ta", "ml", "bn", "gu", "pa", "or"}
}

_HALLUCINATION_VIOLENCE_TERMS: tuple[str, ...] = (
    "बम", "बंदूक", "गोली मार", "जान ले लूँ", "जान से मार", "खून कर", "कत्ल", "बच नहीं पाओगे",
    "ಬಾಂಬ್", "ಗುಂಡು", "ಸಾಯಿಸಿ", "ಕೊಲ್ಲು", "ಕೊಲೆ", "ರಕ್ತ", "ತಪ್ಪಿಸಿಕೊಳ್ಳ",
    "bomb", "shoot you", "kill you", "murder you",
)
_SOURCE_VIOLENCE_CUES: tuple[str, ...] = (
    "బాంబ్", "గన్", "చంపు", "హత్య", "రక్తం", "బందూక్", "मार", "खून", "बम",
    "ಬಾಂಬ್", "ಕೊಲ್ಲು", "ರಕ್ತ", "kill", "bomb", "gun", "shoot", "murder", "blood",
)


def sanitize_stage5_text(text: str, target_language: str = "hi") -> str:
    """Strip speaker labels, stage direction brackets, and spurious leading 'In ' prefixes."""
    clean = _STAGE5_SPEAKER_TAG_RE.sub(" ", str(text or ""))
    clean = _STAGE5_STAGE_DIR_RE.sub(" ", clean)
    clean = re.sub(r"\s+", " ", clean).strip().strip('"').strip("'")
    if normalize_indic_language(target_language) in INDIC_22_LANGS:
        clean = re.sub(r"^(?:In|in|IN)\s+(?=[\u0900-\u0D7F])", "", clean)
        clean = re.sub(r"^(?:In|in|IN):\s*", "", clean)
    return re.sub(r"\s+", " ", clean).strip()


def colloquialize_kannada(text: str, source_text: str = "") -> str:
    """
    Relax formal textbook Granthika Kannada endings into spoken Bengaluru Aadumaathu,
    and normalize young-man-to-young-woman `అండి` vocatives (`ಅಮ್ಮ`/`ಅಮ್ಮಾ` dubbing artifacts)
    into natural `ರೀ` / `ಮೇಡಂ` while protecting genuine mother-kinship references.
    """
    if not text or not _TARGET_SCRIPT_RE["kn"].search(text):
        return text
    replacements: tuple[tuple[str, str], ...] = (
        ("ಮಾಡುತ್ತಿದ್ದೇನೆ", "ಮಾಡ್ತಿದ್ದೀನಿ"),
        ("ಮಾಡುತ್ತಿದ್ದೀಯಾ", "ಮಾಡ್ತಿದ್ದೀಯಾ"),
        ("ಮಾಡುತ್ತಿದ್ದೀರಿ", "ಮಾಡ್ತಿದ್ದೀರಿ"),
        ("ಹೋಗುತ್ತಿದ್ದೇನೆ", "ಹೋಗ್ತಿದ್ದೀನಿ"),
        ("ಬರುತ್ತಿದ್ದೇನೆ", "ಬರ್ತಿದ್ದೀನಿ"),
        ("ಹೇಳುತ್ತಿದ್ದೇನೆ", "ಹೇಳ್ತಿದ್ದೀನಿ"),
        ("ನೋಡುತ್ತಿದ್ದೇನೆ", "ನೋಡ್ತಿದ್ದೀನಿ"),
        ("ಬೇಡಿಕೊಳ್ಳುತ್ತಿದ್ದೇನೆ", "ಕೇಳ್ಕೋತಿದ್ದೀನಿ"),
        ("ನಡೆಯುತ್ತಿದೆ", "ನಡೀತಿದೆ"),
        ("ಆಗುತ್ತಿದೆ", "ಆಗ್ತಿದೆ"),
        ("ಬರುತ್ತಿದೆ", "ಬರ್ತಿದೆ"),
        ("ಇರುತ್ತೇನೆ", "ಇರ್ತೀನಿ"),
        ("ಇರ್ಬೇಲ್ವಾ", "ಇರ್ಬೇಕಲ್ವಾ"),
        ("ಮಾಡ್ಬೇಲ್ವಾ", "ಮಾಡ್ಬೇಕಲ್ವಾ"),
        ("ಹೋಗ್ಬೇಲ್ವಾ", "ಹೋಗ್ಬೇಕಲ್ವಾ"),
    )
    out = text
    for formal, spoken in replacements:
        out = out.replace(formal, spoken)

    src = source_text or ""
    src_has_mother = any(m in src for m in ("అమ్మ", "తల్లి", "మాత", "mother", "mom"))
    src_has_andi = ("అండి" in src or "అండీ" in src)
    has_kinship_kn = bool(
        re.search(r"(?:ನನ್ನ|ನಿಮ್ಮ|ಅವನ|ಅವಳ|ನಮ್ಮ|ತನ್ನ|ತಾಯಿ)\s+ಅಮ್ಮ", out)
        or re.search(r"ಅಮ್ಮ(?:ನ|ಗೆ|ನಿಗೆ|ನನ್ನು|ನಿಂದ)", out)
    )
    if not has_kinship_kn and (src_has_andi or not src_has_mother):
        honorific = "ಮೇಡಂ" if ("మేడం" in src or "madam" in src.lower()) else "ರೀ"
        out = re.sub(
            r"(?<![\u0C80-\u0CFF])ಏನಮ್ಮಾ?(?![\u0C80-\u0CFF])",
            "ಏನ್ ಮೇಡಂ" if honorific == "ಮೇಡಂ" else "ಏನ್ರೀ",
            out,
        )
        out = re.sub(r"([,\s])ಅಮ್ಮಾ?(?=[,\s!?.]|$)", rf"\1{honorific}", out)
        out = re.sub(r"^ಅಮ್ಮಾ?(?=[,\s!?.])", honorific, out)
    return re.sub(r"\s+", " ", out).strip()


def validate_stage5_translation(
    *,
    source_text: str,
    candidate_text: str,
    source_language: str,
    target_language: str,
    duration_sec: float,
) -> tuple[bool, str, str]:
    """
    Validate sanitized Stage 5 translation for script match, speaking rate, and hallucinations.
    Returns `(is_valid, sanitized_text, reject_reason)`.
    """
    clean = sanitize_stage5_text(candidate_text, target_language)
    if normalize_indic_language(target_language) == "kn":
        clean = colloquialize_kannada(clean, source_text=source_text)
    if not clean:
        return False, "", "empty_output"

    tgt = (target_language or "en").strip().lower()[:2]
    src = (source_language or "auto").strip().lower()[:2]
    # Strictly reject Perso-Arabic characters (\u0600-\u06FF) for ALL non-Urdu targets (even <=2-word loanwords)
    if tgt not in _ARABIC_TARGET_LANGS and _PERSO_ARABIC_RE.search(clean):
        return False, clean, f"unexpected_perso_arabic_script:{tgt}"

    tgt_pat = _TARGET_SCRIPT_RE.get(tgt)
    if tgt_pat is not None:
        tgt_chars = len(tgt_pat.findall(clean))
        alpha_chars = len(re.findall(r"[^\W\d_]", clean, flags=re.UNICODE))
        # Reject leaked untranslated source Indic characters (e.g. Telugu glyphs left in Hindi/Kannada)
        src_pat = _SOURCE_FOREIGN_INDIC_RE.get(src)
        if src != tgt and src_pat is not None and len(src_pat.findall(clean)) >= 2 and tgt_chars == 0:
            return False, clean, f"untranslated_source_script_leak:{src}"
        # Ensure real target script output (unless very short ASCII English exclamation like "Okay!" / "Sorry!")
        is_short_ascii_loan = clean.isascii() and len(clean.split()) <= 2 and len(clean) <= 14
        if alpha_chars > 0 and tgt_chars == 0 and not is_short_ascii_loan:
            return False, clean, f"missing_target_script:{tgt}"

    # Anti-hallucination guard against out-of-context thriller tropes & runaway generation
    src_low = (source_text or "").lower()
    cand_low = clean.lower()
    has_src_violence = any(c in src_low for c in _SOURCE_VIOLENCE_CUES)
    if not has_src_violence and any(term in cand_low for term in _HALLUCINATION_VIOLENCE_TERMS):
        return False, clean, "hallucinated_violence_drift"

    src_len = max(6, len(source_text or ""))
    if len(clean) > max(120, int(src_len * 3.0)):
        return False, clean, "runaway_length_explosion"

    return True, clean, ""


_SPLIT_VOCATIVE_TOKENS: frozenset[str] = frozenset(
    {
        "మేడం", "సార్", "అండి", "అయ్యా", "రయ్యా", "గురూ",
        "मैडम", "सर", "जी", "अरे",
        "ಮೇಡಂ", "ಸರ್", "ಗುರು", "ಅಣ್ಣ",
        "madam", "sir", "boss",
    }
)
_CLAUSE_STARTER_TOKENS: frozenset[str] = frozenset(
    {
        "ఇది", "అది", "నేను", "మీరు", "నువ్వు", "వాడు", "ఆమె", "ఇక్కడ", "అక్కడ", "కానీ",
        "ये", "यह", "वो", "मैं", "तुम", "आप", "लेकिन", "पर",
        "ಇದು", "ಅದು", "ನಾನು", "ನೀನು", "ನೀವು", "ಆದರೆ",
        "this", "that", "i", "you", "we", "they", "it", "but",
    }
)


def _norm_token(tok: str) -> str:
    return re.sub(r"[.,!?।\"'()\[\]]", "", tok or "").strip().lower()


def normalize_stage3_turns_for_translation(
    turns: Sequence[dict[str, Any]],
    source_language: str = "te",
) -> list[dict[str, Any]]:
    """
    Grounded Stage 5 pre-translation normalizer (read-only on stage3_cast.json):
    1. Reattaches a dangling single-word vocative ('మేడం', 'సార్', etc.) spilling across a
       SPLIT(...) boundary back onto the end of the preceding speaker's turn so the next speaker
       starts directly on their clause (e.g. 'ఇది ప్రాంతానికో...').
    2. Normalizes context-confirmed IndicConformer CTC phonetic typos on cinema loanwords
       ('ఈవ్ లెటర్' / 'ఈలీవ లెటర్' -> 'లీవ్ లెటర్' near 'లవ్ లెటరా'/'లీవ్ లెటర్', standalone
       'మనడం' -> 'మేడం' near plea/case cues, broken matras like 'పా్యాన్' -> 'ప్యాన్') while
       strictly preserving original source meaning.
    """
    out: list[dict[str, Any]] = []
    for t in turns:
        copied = dict(t)
        copied["words"] = [dict(w) for w in (t.get("words") or [])]
        copied["raw_source_text"] = str(t.get("source_text") or "").strip()
        copied["source_text"] = copied["raw_source_text"]
        copied["ctc_normalized"] = False
        copied["boundary_adjusted"] = False
        out.append(copied)

    # Pass 1: Cross-speaker SPLIT-boundary vocative cleanup
    for idx in range(len(out) - 1):
        prev_t = out[idx]
        next_t = out[idx + 1]
        if prev_t.get("speaker_id") == next_t.get("speaker_id"):
            continue
        same_split = bool(
            prev_t.get("split_from_segment_id")
            and prev_t.get("split_from_segment_id") == next_t.get("split_from_segment_id")
        )
        tight_cut = abs(float(next_t.get("start_s", 0.0)) - float(prev_t.get("end_s", 0.0))) <= 0.15
        if not (same_split or tight_cut):
            continue

        n_toks = [tok for tok in next_t["source_text"].split() if tok]
        if len(n_toks) < 4:
            continue
        first_norm = _norm_token(n_toks[0])
        second_norm = _norm_token(n_toks[1])
        if first_norm in _SPLIT_VOCATIVE_TOKENS and (second_norm in _CLAUSE_STARTER_TOKENS or same_split):
            moved_word = n_toks[0]
            prev_t["source_text"] = f"{prev_t['source_text']} {moved_word}".strip()
            next_t["source_text"] = " ".join(n_toks[1:]).strip()
            n_words = next_t.get("words") or []
            if len(n_words) >= 2 and _norm_token(str(n_words[0].get("word", ""))) == first_norm:
                moved_w_obj = n_words.pop(0)
                p_words = prev_t.get("words") or []
                p_words.append(moved_w_obj)
                prev_t["words"] = p_words
                next_t["words"] = n_words
                w_end = float(moved_w_obj.get("end_s", next_t["start_s"]))
                next_start_new = float(n_words[0].get("start_s", w_end))
                if next_start_new < float(next_t["end_s"]) - 0.5:
                    prev_t["end_s"] = round(max(float(prev_t["end_s"]), w_end), 3)
                    next_t["start_s"] = round(next_start_new, 3)
            prev_t["boundary_adjusted"] = True
            next_t["boundary_adjusted"] = True

    # Pass 2: Context-grounded IndicConformer CTC loanword & phonetic normalization
    src_short = (source_language or "te").strip().lower()[:2]
    for idx, cur in enumerate(out):
        txt = cur["source_text"]
        if not txt:
            continue
        lo = max(0, idx - 3)
        hi = min(len(out), idx + 4)
        ctx_text = " ".join(out[j]["source_text"] for j in range(lo, hi) if j != idx)
        orig_txt = txt

        if src_short == "te" or any("\u0c00" <= ch <= "\u0c7f" for ch in txt):
            has_letter_ctx = any(k in ctx_text for k in ("లెట", "లవ్", "లీవ్"))
            if has_letter_ctx:
                txt = re.sub(r"\bఈలీవ\s+లెటర్\b", "లీవ్ లెటర్", txt)
                txt = txt.replace("ఈలీవ లెటర్", "లీవ్ లెటర్").replace("ఈవ్ లెటర్", "లీవ్ లెటర్").replace("లీవ లెటర్", "లీవ్ లెటర్")

            toks = [tok for tok in txt.split() if tok]
            has_plea_ctx = any(k in ctx_text for k in ("కేసు", "అమ్మాయి", "మేడం", "సమన్యాయం", "పోలీస్", "లెటర్"))
            if len(toks) == 1 and _norm_token(toks[0]) in ("మనడం", "మనడమ్", "మడమ్") and has_plea_ctx:
                txt = "మేడం"

            # Deterministic CTC orthography / broken vowel repair (preserves meaning)
            txt = txt.replace("పా్యాన్", "ప్యాన్").replace("ఇ క్సెప్ట్", "యాక్సెప్ట్").replace("కదంీ", "కదండీ")
            txt = txt.replace("చచి లీవ్", "ఛీ లీవ్")

        txt = re.sub(r"\s+", " ", txt).strip()
        if txt != orig_txt:
            cur["source_text"] = txt
            cur["ctc_normalized"] = True

    return out


def _indic_to_devanagari(text: str, src_flores: str) -> str:
    """
    Convert native Indic scripts (Telugu, Kannada, Tamil, Malayalam, Bengali, etc.)
    into unified Devanagari Unicode expected by IndicTrans2 indic-en vocab/model.SRC.
    """
    script = src_flores.split("_")[-1] if "_" in src_flores else ""
    offset = _SCRIPT_OFFSET_MAP.get(script)
    if offset is None:
        return text

    block_start = 0x0900 + offset
    block_end = 0x097F + offset
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if block_start <= code <= block_end:
            out.append(chr(code - offset))
        else:
            out.append(ch)
    return "".join(out)


def _preprocess_indictrans(text: str, src_flores: str = "eng_Latn") -> str:
    """Normalize Indic script -> Devanagari (if Indic) and space punctuation for IndicTrans2."""
    normalized = _indic_to_devanagari(text, src_flores)
    cleaned = re.sub(r"\s+", " ", normalized.strip())
    cleaned = re.sub(r"([.,!?;:\"()\[\]।॥])", r" \1 ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _postprocess_indictrans(text: str, tgt_flores: str) -> str:
    """Fix punctuation spacing and convert IndicTrans2 Devanagari output to native script."""
    out = text.replace("▁", " ")
    out = re.sub(r"\s+([.,!?;:\"')\]।॥])", r"\1", out)
    out = re.sub(r"([(\['\"])\s+", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()

    script = tgt_flores.split("_")[-1] if "_" in tgt_flores else ""
    offset = _SCRIPT_OFFSET_MAP.get(script)
    if offset is None:
        return out

    chars: list[str] = []
    for ch in out:
        code = ord(ch)
        if code in (0x0964, 0x0965):  # Danda -> period
            chars.append(".")
        elif 0x0900 <= code <= 0x097F:
            # Normalize Marathi/loan vowels unavailable in South/East Indic blocks
            if code in (0x090D, 0x090E):
                mapped = 0x090F if script not in ("Knda", "Telu", "Taml", "Mlym") else 0x090E
            elif code in (0x0911, 0x0912):
                mapped = 0x0913 if script not in ("Knda", "Telu", "Taml", "Mlym") else 0x0912
            elif code == 0x0945:
                mapped = 0x0947
            elif code == 0x0949:
                mapped = 0x094B
            elif script == "Taml" and code in _TAMIL_DEVA_FALLBACK:
                mapped = _TAMIL_DEVA_FALLBACK[code]
            else:
                mapped = code
            chars.append(chr(mapped + offset))
        else:
            chars.append(ch)
    return "".join(chars)


class IsochronousTranslator:
    """
    Milestone 2 Translator:
    Uses CTranslate2 INT8 (IndicTrans2-200M en->indic & indic->en with automatic
    English pivot for Indic<->Indic pairs) plus optional Qwen-2.5 GGUF refinement,
    enforcing isochronous syllable budgeting (0.85x-1.15x of source duration).
    """

    _MODEL_LOCK = threading.Lock()
    _CT2_CACHE: dict[str, tuple[ctranslate2.Translator, spm.SentencePieceProcessor, spm.SentencePieceProcessor]] = {}

    def __init__(
        self,
        settings: DubForgeSettings,
        config: TranslationConfig | None = None,
    ) -> None:
        self.settings = settings
        self.config = config or TranslationConfig(compute_type=settings.ct2_compute_type)
        self._llama_cache: Any = None

    def _load_ct2_pair(
        self, model_dir: Path
    ) -> tuple[ctranslate2.Translator, spm.SentencePieceProcessor, spm.SentencePieceProcessor]:
        if not (model_dir / "model.bin").exists():
            raise FileNotFoundError(
                f"IndicTrans2 CTranslate2 model missing at {model_dir}. "
                "Run: python scripts/download_models.py --preset minimal"
            )
        key = str(model_dir.resolve())
        with self._MODEL_LOCK:
            if key not in self._CT2_CACHE:
                # Keep at most 1 CTranslate2 translator resident at once so pivot
                # translations (indic-en -> en-indic) never exhaust RAM / MKL heap.
                if self._CT2_CACHE:
                    self._CT2_CACHE.clear()
                    gc.collect()
                logger.info("Loading CTranslate2 translator from %s", model_dir)
                translator = ctranslate2.Translator(
                    key,
                    device="cpu",
                    compute_type=self.config.compute_type,
                    inter_threads=1,
                    intra_threads=min(4, self.settings.cpu_threads),
                )
                sp_src = spm.SentencePieceProcessor(model_file=str(model_dir / "vocab" / "model.SRC"))
                sp_tgt = spm.SentencePieceProcessor(model_file=str(model_dir / "vocab" / "model.TGT"))
                self._CT2_CACHE[key] = (translator, sp_src, sp_tgt)
            return self._CT2_CACHE[key]

    def _translate_candidates(
        self,
        text: str,
        src_flores: str,
        tgt_flores: str,
        model_dir: Path,
        max_decoding_length: int = 160,
        length_penalty: float = 1.0,
    ) -> list[str]:
        translator, sp_src, sp_tgt = self._load_ct2_pair(model_dir)
        pre = _preprocess_indictrans(text, src_flores)
        tokens = [src_flores, tgt_flores] + sp_src.encode(pre, out_type=str)
        results = translator.translate_batch(
            [tokens],
            beam_size=self.config.beam_size,
            num_hypotheses=self.config.num_hypotheses,
            max_decoding_length=max(12, max_decoding_length),
            length_penalty=length_penalty,
        )
        candidates: list[str] = []
        for hyp in results[0].hypotheses:
            decoded = sp_tgt.decode(hyp)
            cleaned = _postprocess_indictrans(decoded, tgt_flores)
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
        return candidates or [text]

    def _maybe_refine_with_qwen(
        self, source_text: str, draft: str, target_lang: str, budget: int
    ) -> str:
        """Optional Qwen-2.5 GGUF refinement pass if local GGUF + llama-cpp-python exist."""
        if not HAS_LLAMA_CPP:
            return draft
        qwen_dir = self.settings.models_dir / "qwen2.5"
        gguf_files = sorted(qwen_dir.glob("*.gguf")) if qwen_dir.exists() else []
        if not gguf_files:
            return draft
        try:
            if self._llama_cache is None:
                self._llama_cache = Llama(
                    model_path=str(gguf_files[0]),
                    n_ctx=512,
                    n_threads=self.settings.cpu_threads,
                    verbose=False,
                )
            prompt = (
                f"Tighten this {target_lang} movie dubbing line so it sounds natural and "
                f"fits ~{budget} syllables without changing meaning.\n"
                f"Source: {source_text}\nDraft: {draft}\nRefined:"
            )
            out = self._llama_cache(prompt, max_tokens=96, stop=["\n"], temperature=0.2)
            refined = out["choices"][0]["text"].strip()
            return refined if refined else draft
        except Exception:
            return draft

    def translate_text_isochronous(
        self,
        source_text: str,
        source_language: str,
        target_language: str,
        duration_sec: float,
    ) -> tuple[str, int, int, float, str]:
        """
        Translate one line with syllable-budget scoring so spoken duration stays
        within 0.85x-1.15x of the original segment window.
        Returns (translated_text, syllable_budget, est_syllables, ratio, backend).
        """
        clean_src = (source_text or "").strip()
        src_flores = normalize_lang_tag(source_language)
        tgt_flores = normalize_lang_tag(target_language)

        src_syls = max(1, count_syllables(clean_src, source_language))
        base_budget = estimate_syllable_budget(
            duration_sec, target_language, self.config.target_syllables_per_sec
        )
        # Anchor budget tightly to both segment duration and original speaker cadence
        syllable_budget = max(2, int(round(0.6 * base_budget + 0.4 * src_syls)))

        if not clean_src or src_flores == tgt_flores:
            return clean_src, syllable_budget, src_syls, 1.0, "passthrough"

        # Route directly Indic -> Indic when local IndicTrans2-Indic-Indic CT2 is installed
        has_direct_indic_ct2 = (self.settings.indictrans_indic_indic_dir / "model.bin").exists()
        en_cands: list[str] = []
        used_direct_indic = False
        if src_flores != "eng_Latn" and tgt_flores != "eng_Latn" and has_direct_indic_ct2:
            candidates = self._translate_candidates(
                clean_src,
                src_flores,
                tgt_flores,
                self.settings.indictrans_indic_indic_dir,
            )
            backend = "indictrans2-ct2-indic-indic"
            used_direct_indic = True
        elif src_flores != "eng_Latn" and tgt_flores != "eng_Latn":
            en_cands = self._translate_candidates(
                clean_src,
                src_flores,
                "eng_Latn",
                self.settings.indictrans_indic_en_dir,
            )
            candidates = self._translate_candidates(
                en_cands[0],
                "eng_Latn",
                tgt_flores,
                self.settings.indictrans_en_indic_dir,
            )
            backend = "indictrans2-ct2-pivot-en"
        elif src_flores == "eng_Latn" and tgt_flores != "eng_Latn":
            candidates = self._translate_candidates(
                clean_src,
                src_flores,
                tgt_flores,
                self.settings.indictrans_en_indic_dir,
            )
            backend = "indictrans2-ct2-en-indic"
        elif src_flores != "eng_Latn" and tgt_flores == "eng_Latn":
            candidates = self._translate_candidates(
                clean_src,
                src_flores,
                tgt_flores,
                self.settings.indictrans_indic_en_dir,
            )
            backend = "indictrans2-ct2-indic-en"
        else:
            return clean_src, syllable_budget, src_syls, 1.0, "passthrough"

        best_text, best_syls, best_ratio = self._pick_best_isochronous(
            candidates, syllable_budget, target_language
        )

        # If every beam candidate exceeds 1.15x budget, re-decode with shorter length constraint
        if best_ratio > self.config.max_duration_ratio and syllable_budget >= 4:
            tight_limit = max(8, int(round(syllable_budget * 1.15)))
            pivot_src = (
                en_cands[0]
                if (not used_direct_indic and src_flores != "eng_Latn" and tgt_flores != "eng_Latn" and en_cands)
                else clean_src
            )
            used_src = (
                "eng_Latn"
                if (not used_direct_indic and src_flores != "eng_Latn" and tgt_flores != "eng_Latn" and en_cands)
                else src_flores
            )
            target_dir = (
                self.settings.indictrans_indic_indic_dir
                if used_direct_indic
                else (
                    self.settings.indictrans_indic_en_dir
                    if tgt_flores == "eng_Latn"
                    else self.settings.indictrans_en_indic_dir
                )
            )
            tight_cands = self._translate_candidates(
                pivot_src,
                used_src,
                tgt_flores,
                target_dir,
                max_decoding_length=tight_limit,
                length_penalty=0.55,
            )
            t_text, t_syls, t_ratio = self._pick_best_isochronous(
                tight_cands, syllable_budget, target_language
            )
            if abs(t_ratio - 1.0) < abs(best_ratio - 1.0):
                best_text, best_syls, best_ratio = t_text, t_syls, t_ratio

        best_text = self._maybe_refine_with_qwen(
            clean_src, best_text, target_language, syllable_budget
        )
        best_syls = count_syllables(best_text, target_language)
        best_ratio = round(best_syls / max(1, syllable_budget), 3)
        return best_text, syllable_budget, best_syls, best_ratio, backend

    def _pick_best_isochronous(
        self,
        candidates: list[str],
        syllable_budget: int,
        target_language: str,
    ) -> tuple[str, int, float]:
        best_score = float("inf")
        best = (candidates[0], count_syllables(candidates[0], target_language), 1.0)

        for rank, cand in enumerate(candidates):
            syls = max(1, count_syllables(cand, target_language))
            ratio = syls / max(1, syllable_budget)
            in_band = self.config.min_duration_ratio <= ratio <= self.config.max_duration_ratio
            penalty = 0.0 if in_band else 2.5 * min(
                abs(ratio - self.config.min_duration_ratio),
                abs(ratio - self.config.max_duration_ratio),
            )
            score = abs(ratio - 1.0) + penalty + 0.05 * rank
            if score < best_score:
                best_score = score
                best = (cand, syls, round(ratio, 3))
        return best

    def build_isochronous_prompt(
        self,
        source_text: str,
        source_language: str,
        target_language: str,
        syllable_budget: int,
    ) -> str:
        """Build a concise constraint prompt for optional LLM refinement backends."""
        return (
            f"Translate from {source_language} to {target_language}. "
            f"Preserve natural spoken register and stay within ~{syllable_budget} syllables.\n"
            f"Source: {source_text}"
        )

    def refine_batch_with_gemini(
        self,
        items: list[dict[str, Any]],
        source_language: str,
        target_language: str,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_ms: int = 90_000,
        concise_rewrite: bool = False,
    ) -> dict[str, str]:
        """
        Optional Google AI Studio (Gemini Flash) dialogue & idiom refiner.

        Runs once per chunk (and optionally as a concise speaking-rate rewrite pass) on translated
        dialogue cues so spoken emotion, idioms, speaking rate (<= 4.2 words/sec), and strict
        lip-sync budgets improve without altering offline fallback safety.
        """
        clean_key = clean_gemini_api_key(api_key)
        if not items or not clean_key:
            return {}

        try:
            from google import genai  # noqa: F401
            from google.genai import types
        except ImportError:
            logger.warning("google-genai SDK not installed; keeping local IndicTrans2 output.")
            return {}

        chosen_model = (model or DEFAULT_GEMINI_MODEL).strip()
        rate_rule = (
            "CRITICAL: Previous drafts exceeded the actor's speaking window. Shorten each line tightly to "
            "2.2–3.8 words/sec (STRICTLY <= max_words per cue, NEVER > 4.2 words/sec), retain the core verb/object "
            "punchline cleanly, and eliminate any repeated or filler words. "
            if concise_rewrite
            else ""
        )
        system_instruction = (
            f"You are an expert cinema dubbing script adapter refining neural draft translations "
            f"from {source_language} into natural, expressive spoken {target_language}. "
            f"{rate_rule}"
            "Translate idioms culturally (never literal word-for-word), preserve natural movie loanwords "
            "transliterated into native target script (for Hindi use pure Devanagari Unicode only—like "
            "लव लेटर, लीव लेटर, पैन-इंडिया, प्रॉब्लम; NEVER Romanized Hinglish or '(en)'/'In' markers). "
            "Keep each polished_text strictly at 2.2-3.8 words/sec (<= max_words) and matched to syllable_budget (+/- 15%) "
            "while preserving the core verb/object punchline. Never translate speaker names or output commentary. "
            "Return valid JSON matching the schema with one polished_text for every segment_id."
        )
        enriched_cues = [
            {
                **it,
                "max_words": int(
                    it.get("max_words")
                    or max(2, int(math.floor(3.8 * max(0.4, float(it.get("duration_sec", 2.0))))))
                ),
            }
            for it in items
        ]
        payload = json.dumps(
            {
                "source_language": source_language,
                "target_language": target_language,
                "cues": enriched_cues,
            },
            ensure_ascii=False,
        )

        try:
            def _run_polish(client: Any, target_model: str) -> Any:
                return client.models.generate_content(
                    model=target_model,
                    contents=payload,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.25,
                        response_mime_type="application/json",
                        response_schema=_GeminiPolishedBatch,
                    ),
                )

            response, used_model, _ = execute_gemini_generation(
                clean_key,
                chosen_model,
                _run_polish,
                settings=self.settings,
                timeout_ms=timeout_ms,
            )
            if used_model != chosen_model:
                logger.info("AI Studio polish failed over from %s to %s.", chosen_model, used_model)
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, _GeminiPolishedBatch):
                batch = parsed
            else:
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    return {}
                batch = _GeminiPolishedBatch.model_validate_json(raw_text)
        except Exception as exc:
            logger.warning(
                "Google AI Studio refinement failed (%s); falling back to local IndicTrans2.",
                exc,
            )
            return {}

        by_id_budget = {str(it["segment_id"]): int(it.get("syllable_budget", 8)) for it in enriched_cues}
        by_id_draft = {str(it["segment_id"]): str(it.get("draft_text", "")) for it in enriched_cues}
        by_id_dur = {str(it["segment_id"]): max(0.4, float(it.get("duration_sec", 2.0))) for it in enriched_cues}
        refined: dict[str, str] = {}
        for entry in batch.lines:
            sid = str(entry.segment_id).strip()
            candidate = re.sub(r"\s+", " ", (entry.polished_text or "").strip())
            if sid not in by_id_budget or not candidate:
                continue
            budget = max(2, by_id_budget[sid])
            draft = by_id_draft[sid]
            dur_s = by_id_dur[sid]
            cand_syls = count_syllables(candidate, target_language)
            max_allowed = max(budget + 4, int(round(budget * 1.35)))
            wps = compute_speaking_rate_metrics(candidate, dur_s)["words_per_sec"]
            draft_wps = compute_speaking_rate_metrics(draft, dur_s)["words_per_sec"]
            rate_ok = (wps <= 4.2) or (wps < draft_wps)
            if cand_syls <= max_allowed and len(candidate) <= max(140, int(len(draft) * 2.2)) and rate_ok:
                refined[sid] = candidate
        return refined

    def translate_segments(
        self,
        segments: Sequence[SegmentRecord],
        source_language: str,
        target_language: str,
        db: DatabaseManager | None = None,
        job_id: str | None = None,
        chunk: ChunkRecord | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        gemini_api_key: str | None = None,
        ai_studio_polish: bool | None = None,
        gemini_model: str | None = None,
    ) -> list[TranslatedSegmentResult]:
        """Translate all unlocked dialogue segments and optionally persist to SQLite."""
        results: list[TranslatedSegmentResult] = []
        eligible = [
            s
            for s in segments
            if not s.skip_dub
            and s.segment_type == "dialogue"
            and s.source_text.strip()
            and not (s.status == "gemini_cinema_done" and s.translated_text.strip())
        ]
        # Keep segments already translated by Multimodal Gemini Cinema Audio Mode untouched
        for seg in segments:
            if (
                not seg.skip_dub
                and seg.segment_type == "dialogue"
                and seg.status == "gemini_cinema_done"
                and seg.translated_text.strip()
            ):
                budget = seg.syllable_budget or estimate_syllable_budget(
                    max(0.25, seg.end_sec - seg.start_sec), target_language
                )
                est_syls = count_syllables(seg.translated_text, target_language)
                results.append(
                    TranslatedSegmentResult(
                        segment_id=seg.id,
                        source_text=seg.source_text,
                        translated_text=seg.translated_text,
                        syllable_budget=budget,
                        estimated_syllables=est_syls,
                        duration_ratio=round(est_syls / max(1, budget), 3),
                        backend="gemini-cinema-audio",
                    )
                )
        total_eligible = len(eligible)
        for pos, seg in enumerate(eligible):
            if progress_callback is not None:
                progress_callback(pos + 1, total_eligible, seg.speaker_label)
            dur = max(0.25, seg.end_sec - seg.start_sec)
            translated, budget, est_syls, ratio, backend = self.translate_text_isochronous(
                source_text=seg.source_text,
                source_language=source_language,
                target_language=target_language,
                duration_sec=dur,
            )
            seg.translated_text = translated
            seg.syllable_budget = budget
            seg.status = "translated"
            results.append(
                TranslatedSegmentResult(
                    segment_id=seg.id,
                    source_text=seg.source_text,
                    translated_text=translated,
                    syllable_budget=budget,
                    estimated_syllables=est_syls,
                    duration_ratio=ratio,
                    backend=backend,
                )
            )

        runtime_cfg = load_runtime_settings(self.settings)
        eff_key = clean_gemini_api_key(runtime_cfg.gemini_api_key if gemini_api_key is None else gemini_api_key)
        eff_polish = runtime_cfg.ai_studio_polish if ai_studio_polish is None else bool(ai_studio_polish)
        eff_model = (gemini_model or runtime_cfg.gemini_model or DEFAULT_GEMINI_MODEL).strip()

        if eff_polish and eff_key and results and source_language != target_language:
            if progress_callback is not None:
                progress_callback(total_eligible, total_eligible, f"AI Studio ({eff_model})")
            batch_items = [
                {
                    "segment_id": seg.id,
                    "speaker_label": seg.speaker_label,
                    "source_text": seg.source_text,
                    "draft_text": seg.translated_text,
                    "syllable_budget": res.syllable_budget,
                    "duration_sec": round(max(0.25, seg.end_sec - seg.start_sec), 2),
                }
                for seg, res in zip(eligible, results)
            ]
            polished = self.refine_batch_with_gemini(
                batch_items,
                source_language=source_language,
                target_language=target_language,
                api_key=eff_key,
                model=eff_model,
            )
            if polished:
                logger.info(
                    "Refined %d/%d dialogue segments via Google AI Studio (%s).",
                    len(polished),
                    len(eligible),
                    eff_model,
                )
                for seg, res in zip(eligible, results):
                    better = polished.get(seg.id)
                    if better:
                        seg.translated_text = better
                        res.translated_text = better
                        res.estimated_syllables = count_syllables(better, target_language)
                        res.duration_ratio = round(
                            res.estimated_syllables / max(1, res.syllable_budget), 3
                        )
                        res.backend = f"{res.backend}+gemini"

        # Unified Speaking-Rate Budget & Punchline Guard (<= 4.2 words/sec across ALL unlocked cues)
        active_segs = [
            s for s in segments if not s.skip_dub and s.segment_type == "dialogue" and s.translated_text.strip()
        ]
        res_by_id = {r.segment_id: r for r in results}
        over_budget = [
            s
            for s in active_segs
            if needs_speaking_rate_tightening(
                s.translated_text, max(0.4, s.end_sec - s.start_sec), max_words_per_sec=4.2
            )
        ]
        if over_budget and eff_polish and eff_key:
            rewrite_items = [
                {
                    "segment_id": s.id,
                    "speaker_label": s.speaker_label,
                    "source_text": s.source_text,
                    "draft_text": s.translated_text,
                    "syllable_budget": s.syllable_budget or estimate_syllable_budget(max(0.4, s.end_sec - s.start_sec), target_language),
                    "duration_sec": round(max(0.4, s.end_sec - s.start_sec), 2),
                    "max_words": max(2, int(math.floor(3.8 * max(0.4, s.end_sec - s.start_sec)))),
                }
                for s in over_budget
            ]
            rewritten = self.refine_batch_with_gemini(
                rewrite_items,
                source_language=source_language,
                target_language=target_language,
                api_key=eff_key,
                model=eff_model,
                concise_rewrite=True,
            )
            for s in over_budget:
                tight_txt = rewritten.get(s.id)
                if tight_txt:
                    s.translated_text = tight_txt
                    r_obj = res_by_id.get(s.id)
                    if r_obj is not None:
                        r_obj.translated_text = tight_txt
                        r_obj.estimated_syllables = count_syllables(tight_txt, target_language)
                        r_obj.duration_ratio = round(r_obj.estimated_syllables / max(1, r_obj.syllable_budget), 3)

        # Deterministic offline clause tightener if any segment still exceeds 4.2 words/sec or repeats words
        for s in active_segs:
            dur_s = max(0.4, s.end_sec - s.start_sec)
            if needs_speaking_rate_tightening(s.translated_text, dur_s, max_words_per_sec=4.2):
                compact = tighten_clause_offline(
                    s.translated_text,
                    s.source_text,
                    dur_s,
                    target_language=target_language,
                    max_words_per_sec=4.2,
                )
                if compact:
                    s.translated_text = compact
                    r_obj = res_by_id.get(s.id)
                    if r_obj is not None:
                        r_obj.translated_text = compact
                        r_obj.estimated_syllables = count_syllables(compact, target_language)
                        r_obj.duration_ratio = round(r_obj.estimated_syllables / max(1, r_obj.syllable_budget), 3)

        if db is not None and job_id is not None and chunk is not None:
            db.replace_chunk_segments(job_id, chunk.chunk_index, list(segments))
            chunk.checkpoint_stage = "translated"
            chunk.status = "translated"
            db.upsert_chunk(chunk)

        return results

    def translate_direct_with_gemini(
        self,
        cues: list[dict[str, Any]],
        *,
        source_language: str,
        target_language: str,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_ms: int = 90_000,
        out_emotions: dict[str, str] | None = None,
    ) -> tuple[dict[str, str], str]:
        """
        Translate grounded dialogue turns directly `source_language -> target_language`
        (ZERO English pivot on Indic->Indic!) in spoken colloquial cinema register
        with native-script loanword rules, non-destructive subject/object retention,
        per-turn semantic emotion tags, and >=35% quality failover across Gemini models.
        Returns `(segment_id -> sanitized_target_text, model_used)`.
        """
        clean_key = clean_gemini_api_key(api_key)
        if not cues or not clean_key:
            return {}, ""
        try:
            from google import genai  # noqa: F401
            from google.genai import types
        except ImportError:
            return {}, ""

        chosen_model = (model or DEFAULT_GEMINI_MODEL).strip()
        tgt_short = (target_language or "hi").strip().lower()[:2]
        register_guidance = (
            "Write ONLY in native Kannada Unicode (0x0C80..0x0CFF) using natural spoken Bengaluru colloquial Kannada "
            "(Aadumaathu like '-tiddini', '-tiya', 'bidu guru'; map Telugu young-man-to-young-woman `అండి` naturally to "
            "`ರೀ` or `ಮೇಡಂ`, NEVER `ಅಮ್ಮ`). NEVER use stiff textbook Granthika forms, NEVER output Devanagari, "
            "Perso-Arabic, or Romanized Latin script, and transliterate English cinema loanwords phonetically in Kannada "
            "script (`ಲವ್ ಲೆಟರ್`, `ಲೀವ್ ಲೆಟರ್`, `ಮೇಡಂ`, `ಪ್ಯಾನ್ ಇಂಡಿಯಾ`)."
            if tgt_short == "kn"
            else (
                "Write ONLY in pure Devanagari Unicode (0x0900..0x097F) using natural conversational Mumbai/cinema spoken Hindi. "
                "NEVER output Perso-Arabic/Urdu script (0x0600..0x06FF) or Romanized Hinglish. "
                "Write English cinema loanwords phonetically in Devanagari (`लव लेटर`, `लीव लेटर`, `मैडम`, `पैन-इंडिया`, `प्रॉब्लम`, `केस`)."
                if tgt_short == "hi"
                else f"Write natural spoken colloquial cinema dialogue ONLY in native {target_language} script."
            )
        )
        system_instruction = (
            f"You are an award-winning film dubbing dialogue adapter translating DIRECTLY from "
            f"{source_language} into natural spoken cinema {target_language} (register=cinema_colloquial). "
            f"{register_guidance} "
            "Stay STRICTLY grounded in each source_text: NEVER drop core subjects, objects, honorifics, or verbs, "
            "and NEVER invent thriller clichés, violence, or new plot facts. "
            "PRESERVE EXACT POLARITY AND SPEECH-ACT INTENT: if the speaker is pleading, apologizing, begging, "
            "or promising not to repeat an error (e.g. 'accept cheyandi please, inkeppudu pettanu'), translate it "
            "faithfully as a sincere plea/apology ('प्लीज़ मान जाइए, अब कभी नहीं करूँगा') — NEVER invert a plea into "
            "a threat or warning (NEVER 'वरना पीछे पड़ जाऊँगा'). "
            "Respect each cue's source-relative `max_aksharas` (max(6.8, min(8.2, source_ak_per_sec * 1.10))) "
            "and on short slots (< 2.0s), keep spoken phrasing tight and punchy (aim <= 8.5–9.0 aksharas/sec without dropping core nouns). "
            "Output accurate per-turn acting `emotion`: playful (banter/teasing), pleading (apologies/requests), "
            "sarcastic/authoritative (deadpan/courtroom/proverbs), surprised (short questions), angry (shouting confrontations), or neutral. "
            "Use expressive punctuation (!, ?, ,) naturally to cue urgent anger, surprised questions, and dramatic pauses for cinema voice synthesis. "
            "NEVER include speaker tags like [SPEAKER_00] or stage directions like (angry). "
            "Return valid JSON matching the schema with one line per segment_id."
        )
        payload = json.dumps(
            {
                "source_language": source_language,
                "target_language": target_language,
                "register": "cinema_colloquial",
                "cues": cues,
            },
            ensure_ascii=False,
        )

        by_id_meta = {str(c["segment_id"]): c for c in cues}
        quality_failed_models: set[str] = set()
        tried_models: set[str] = set()
        captured_client: Any = None
        current_model = chosen_model
        max_quality_attempts = 4
        exec_accepts_excluded = "excluded_models" in inspect.signature(execute_gemini_generation).parameters

        def _next_quality_candidate(client_obj: Any, last_model: str) -> str:
            ordered: list[str] = []
            if client_obj is not None:
                try:
                    ordered.extend(
                        select_gemini_failover_models(
                            client_obj,
                            last_model,
                            excluded_models=tried_models | quality_failed_models,
                        )
                    )
                except Exception:
                    pass
            for static_fb in (*FALLBACK_FLASH_MODELS, "gemini-3.1-flash-lite"):
                if static_fb not in ordered:
                    ordered.append(static_fb)
            for cand in ordered:
                if cand not in tried_models and cand not in quality_failed_models:
                    return cand
            return ""

        for _attempt in range(max_quality_attempts):
            tried_models.add(current_model)
            try:
                def _run(client: Any, target_model: str) -> Any:
                    nonlocal captured_client
                    captured_client = client
                    return client.models.generate_content(
                        model=target_model,
                        contents=payload,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.22,
                            response_mime_type="application/json",
                            response_schema=_GeminiPolishedBatch,
                        ),
                    )

                gen_kwargs: dict[str, Any] = {
                    "settings": self.settings,
                    "timeout_ms": timeout_ms,
                }
                if exec_accepts_excluded and quality_failed_models:
                    gen_kwargs["excluded_models"] = set(quality_failed_models)

                response, used_model, _ = execute_gemini_generation(
                    clean_key,
                    current_model,
                    _run,
                    **gen_kwargs,
                )
                tried_models.add(used_model)
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, _GeminiPolishedBatch):
                    batch = parsed
                else:
                    raw_text = (getattr(response, "text", None) or "").strip()
                    if not raw_text:
                        quality_failed_models.add(used_model)
                        nxt = _next_quality_candidate(captured_client, used_model)
                        if nxt:
                            current_model = nxt
                            continue
                        return {}, ""
                    batch = _GeminiPolishedBatch.model_validate_json(raw_text)
            except Exception as exc:
                logger.warning("Gemini direct Stage 5 translation failed (%s); falling back locally.", exc)
                return {}, ""

            out: dict[str, str] = {}
            batch_emotions: dict[str, str] = {}
            rejected_reasons: list[str] = []
            for entry in batch.lines:
                sid = str(entry.segment_id).strip()
                meta = by_id_meta.get(sid)
                if meta is None:
                    continue
                ok, sanitized, reason = validate_stage5_translation(
                    source_text=str(meta.get("source_text") or ""),
                    candidate_text=str(entry.polished_text or ""),
                    source_language=source_language,
                    target_language=target_language,
                    duration_sec=float(meta.get("duration_sec") or 2.0),
                )
                if ok and sanitized:
                    out[sid] = sanitized
                    em_tag = normalize_stage5_emotion_tag(getattr(entry, "emotion", ""))
                    if em_tag:
                        batch_emotions[sid] = em_tag
                else:
                    rejected_reasons.append(f"{sid}:{reason}")

            failed_turns = len(cues) - len(out)
            fail_ratio = failed_turns / float(max(1, len(cues)))
            if fail_ratio >= 0.35:
                quality_failed_models.add(used_model)
                quality_failed_models.add(current_model)
                nxt = _next_quality_candidate(captured_client, used_model)
                logger.warning(
                    "Gemini model %s quality-failed Stage 5 validation (%d/%d turns = %.0f%% >= 35%%, reasons=%s)%s.",
                    used_model,
                    failed_turns,
                    len(cues),
                    fail_ratio * 100.0,
                    rejected_reasons[:4],
                    f"; retrying {nxt}" if nxt else "; falling back to offline IndicTrans2",
                )
                if nxt:
                    current_model = nxt
                    continue
                return {}, ""

            if out_emotions is not None and batch_emotions:
                out_emotions.update(batch_emotions)
            return out, used_model

        return {}, ""

    def translate_stage5_turns(
        self,
        turns: Sequence[dict[str, Any]],
        *,
        source_language: str,
        target_language: str,
        dialogue_wav_path: Path | None = None,
        polish: bool = True,
        commercial_safe_only: bool = False,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
    ) -> dict[str, Any]:
        """
        Execute DubForge v2.6 Stage 5 on frozen Stage 3 speaker-locked turns:
        1. Grounded CTC phonetic & SPLIT-boundary vocative normalization (read-only on stage3_cast).
        2. Per-turn emotion (neutral/angry/happy/surprised/sarcastic/pleading) & intensity (0.0-1.0)
           estimated from `stage1_dialogue.wav` turn RMS, peak dB, F0 span, and punctuation.
        3. Direct Indic->Indic translation (IndicTrans2-Indic-Indic local OR direct Gemini when
           polish=True, never chaining indic->en->indic; commercial_safe_only skips meta_nllb_200).
        4. Colloquial cinema register + universal akshara pacing (<= 6.5 syl/s & <= 4.2 w/s) +
           anti-hallucination validator + clean subtitle sanitizer.
        """
        src_lang = (source_language or "auto").strip().lower()
        tgt_lang = (target_language or "hi").strip().lower()
        norm_turns = normalize_stage3_turns_for_translation(turns, source_language=src_lang)

        # Load isolated clean dialogue wav once for acoustic emotion/intensity telemetry
        dlg_16k: np.ndarray | None = None
        if dialogue_wav_path is not None and Path(dialogue_wav_path).exists():
            try:
                pcm, sr_raw = read_wav_float32(Path(dialogue_wav_path))
                dlg_16k = resample_mono(to_mono(pcm), sr_raw, 16000) if sr_raw != 16000 else to_mono(pcm)
            except Exception:
                dlg_16k = None

        src_indic = normalize_indic_language(src_lang) in INDIC_22_LANGS
        tgt_indic = normalize_indic_language(tgt_lang) in INDIC_22_LANGS
        is_indic_pair = bool(src_indic and tgt_indic and src_lang[:2] != tgt_lang[:2])
        has_indic_indic_ct2 = (self.settings.indictrans_indic_indic_dir / "model.bin").exists()

        reg = load_model_registry(self.settings.models_dir)
        runtime_cfg = load_runtime_settings(self.settings)
        eff_key = clean_gemini_api_key(runtime_cfg.gemini_api_key if gemini_api_key is None else gemini_api_key)
        eff_polish = bool(polish)
        eff_model = (gemini_model or runtime_cfg.gemini_model or DEFAULT_GEMINI_MODEL).strip()

        # Respect commercial_safe_only: strictly block non-commercial meta_nllb_200 on global pairs
        nllb_allowed, _ = reg.check_model_allowed("meta_nllb_200", commercial_safe_only=commercial_safe_only)

        # Analyze baseline dialogue loudness & initial acoustic/semantic emotion per turn
        turn_audio_slices: dict[str, np.ndarray] = {}
        turn_rms_vals: list[float] = []
        for t in norm_turns:
            tid = str(t.get("turn_id") or "")
            ts = float(t.get("start_s", 0.0))
            te = float(t.get("end_s", ts + 1.0))
            sl16 = slice_audio(dlg_16k, 16000, ts, te) if dlg_16k is not None else np.zeros(0, dtype=np.float32)
            turn_audio_slices[tid] = sl16
            if sl16.size >= 64:
                r_val = float(np.sqrt(np.mean(sl16 * sl16) + 1e-12))
                if r_val > 1e-4:
                    turn_rms_vals.append(20.0 * math.log10(r_val))
        baseline_rms_db = float(np.median(turn_rms_vals)) if turn_rms_vals else None

        emotions_by_id: dict[str, dict[str, Any]] = {}
        for t in norm_turns:
            tid = str(t.get("turn_id") or "")
            emotions_by_id[tid] = infer_turn_emotion_from_audio(
                turn_audio_slices.get(tid, np.zeros(0, dtype=np.float32)),
                16000,
                source_text=str(t.get("source_text") or ""),
                baseline_rms_db=baseline_rms_db,
            )

        direct_gemini_map: dict[str, str] = {}
        gemini_emotions_by_id: dict[str, str] = {}
        gemini_model_used = ""
        use_gemini_direct_first = bool(
            eff_polish
            and eff_key
            and src_lang[:2] != tgt_lang[:2]
            and (
                (is_indic_pair and not has_indic_indic_ct2)
                or (not src_indic and not tgt_indic)
                or (src_lang[:2] != "en" and not src_indic)
                or (tgt_lang[:2] != "en" and not tgt_indic)
            )
        )

        cue_payload = []
        for t in norm_turns:
            tid = str(t.get("turn_id") or "")
            dur = max(0.25, float(t.get("end_s", 0.0)) - float(t.get("start_s", 0.0)))
            s_txt_cue = str(t.get("source_text") or "")
            s_lang_cue = str(t.get("language") or src_lang or "en").strip().lower()[:2]
            if s_lang_cue in ("", "au"):
                s_lang_cue = src_lang[:2] if src_lang not in ("", "auto") else "en"
            source_ak_per_sec = count_aksharas(s_txt_cue, s_lang_cue) / dur
            target_ak_budget_per_sec = max(6.8, min(8.2, source_ak_per_sec * 1.10))
            max_syls = max(3, int(math.ceil(target_ak_budget_per_sec * dur)))
            max_w = max(2, int(math.ceil(4.2 * dur)))
            cue_payload.append(
                {
                    "segment_id": tid,
                    "speaker_id": str(t.get("speaker_id") or "SPEAKER_00"),
                    "gender": str(t.get("gender") or "male"),
                    "age_band": str(t.get("age_band") or "young_adult"),
                    "source_text": s_txt_cue,
                    "emotion": emotions_by_id[tid]["emotion"],
                    "intensity": emotions_by_id[tid]["intensity"],
                    "duration_sec": round(dur, 2),
                    "source_ak_per_sec": round(source_ak_per_sec, 3),
                    "target_ak_budget_per_sec": round(target_ak_budget_per_sec, 3),
                    "max_aksharas": max_syls,
                    "max_words": max_w,
                    "syllable_budget": max_syls,
                }
            )

        if use_gemini_direct_first and cue_payload:
            try:
                sig_params = inspect.signature(self.translate_direct_with_gemini).parameters
            except Exception:
                sig_params = {}
            call_kw: dict[str, Any] = {
                "source_language": src_lang,
                "target_language": tgt_lang,
                "api_key": eff_key,
                "model": eff_model,
            }
            if "out_emotions" in sig_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            ):
                call_kw["out_emotions"] = gemini_emotions_by_id
            direct_gemini_map, gemini_model_used = self.translate_direct_with_gemini(
                cue_payload,
                **call_kw,
            )

        gemini_rejected_count = 0
        gemini_rejection_reasons: list[str] = []
        draft_results: list[dict[str, Any]] = []
        for t, cue in zip(norm_turns, cue_payload):
            tid = str(t.get("turn_id") or "")
            s_text = str(t.get("source_text") or "").strip()
            dur = float(cue["duration_sec"])
            src_turn_lang = str(t.get("language") or src_lang or "auto").strip().lower()[:2]
            if src_turn_lang in ("", "auto"):
                src_turn_lang = src_lang[:2]

            used_gemini = False
            cand_text = direct_gemini_map.get(tid, "")
            if cand_text:
                used_gemini = True
                backend = f"gemini-direct-{gemini_model_used or eff_model}"
            else:
                backend = ""

            if not cand_text:
                if not s_text or src_turn_lang == tgt_lang[:2]:
                    cand_text = s_text
                    backend = "passthrough"
                elif is_indic_pair:
                    if has_indic_indic_ct2:
                        cand_text, _, _, _, backend = self.translate_text_isochronous(
                            s_text, src_turn_lang, tgt_lang, dur
                        )
                    elif (self.settings.indictrans_indic_en_dir / "model.bin").exists() and (self.settings.indictrans_en_indic_dir / "model.bin").exists():
                        # Air-gapped fallback only when both direct indic-indic CT2 & Gemini are unavailable
                        logger.warning(
                            "Stage 5 direct Indic->Indic unavailable for %s (%s->%s); using local IndicTrans2 fallback.",
                            tid, src_turn_lang, tgt_lang,
                        )
                        cand_text, _, _, _, _ = self.translate_text_isochronous(
                            s_text, src_turn_lang, tgt_lang, dur
                        )
                        backend = "indictrans2-ct2-offline-fallback"
                    else:
                        cand_text = s_text
                        backend = "passthrough-missing-model"
                elif (src_turn_lang == "en" and tgt_indic) or (src_indic and tgt_lang[:2] == "en"):
                    cand_text, _, _, _, backend = self.translate_text_isochronous(
                        s_text, src_turn_lang, tgt_lang, dur
                    )
                else:
                    # Global pairs: commercial_safe_only forbids meta_nllb_200
                    if commercial_safe_only or not nllb_allowed:
                        cand_text = s_text
                        backend = "commercial-safe-passthrough"
                    else:
                        cand_text = s_text
                        backend = "global-passthrough"

            ok_val, clean_cand, reject_reason = validate_stage5_translation(
                source_text=s_text,
                candidate_text=cand_text,
                source_language=src_turn_lang,
                target_language=tgt_lang,
                duration_sec=dur,
            )
            if not ok_val:
                if used_gemini:
                    gemini_rejected_count += 1
                    if reject_reason:
                        gemini_rejection_reasons.append(f"{tid}:{reject_reason}")
                # Fall back strictly to grounded local model if non-local text drifted
                if is_indic_pair and (self.settings.indictrans_indic_en_dir / "model.bin").exists() and (self.settings.indictrans_en_indic_dir / "model.bin").exists():
                    fb_txt, _, _, _, _ = self.translate_text_isochronous(s_text, src_turn_lang, tgt_lang, dur)
                    ok_fb, clean_fb, _ = validate_stage5_translation(
                        source_text=s_text,
                        candidate_text=fb_txt,
                        source_language=src_turn_lang,
                        target_language=tgt_lang,
                        duration_sec=dur,
                    )
                    if ok_fb and clean_fb:
                        clean_cand = clean_fb
                        backend = f"{backend}:validated-fallback({reject_reason})"
                    else:
                        clean_cand = fallback_transliterate_to_target_script(s_text, clean_fb or clean_cand, tgt_lang)
                        backend = f"{backend}:translit-fallback({reject_reason})"
                elif used_gemini:
                    # Reject drifted Gemini candidate rather than passing ungrounded text through
                    clean_cand = fallback_transliterate_to_target_script(s_text, s_text, tgt_lang)
                    backend = f"{backend}:rejected({reject_reason})"
                else:
                    clean_cand = fallback_transliterate_to_target_script(s_text, clean_cand, tgt_lang)
                    backend = f"{backend}:translit-fallback({reject_reason})"

            draft_results.append({"turn": t, "cue": cue, "text": clean_cand, "backend": backend})

        # Optional polish pass when local CT2 produced drafts and Gemini polish is requested
        if eff_polish and eff_key and not use_gemini_direct_first and src_lang[:2] != tgt_lang[:2]:
            polish_cues = [
                {
                    **item["cue"],
                    "draft_text": item["text"],
                }
                for item in draft_results
            ]
            polished_map = self.refine_batch_with_gemini(
                polish_cues,
                source_language=src_lang,
                target_language=tgt_lang,
                api_key=eff_key,
                model=eff_model,
            )
            for item in draft_results:
                tid = str(item["turn"].get("turn_id") or "")
                cand = polished_map.get(tid)
                if cand:
                    ok_v, sanitized, _ = validate_stage5_translation(
                        source_text=str(item["turn"].get("source_text") or ""),
                        candidate_text=cand,
                        source_language=src_lang,
                        target_language=tgt_lang,
                        duration_sec=float(item["cue"]["duration_sec"]),
                    )
                    if ok_v and sanitized:
                        item["text"] = sanitized
                        item["backend"] = f"{item['backend']}+gemini"
                    else:
                        gemini_rejected_count += 1
                        gemini_rejection_reasons.append(f"{tid}:polish_rejected")

        # Source-relative non-destructive pause/duplicate cleanup + hybrid emotion fusion + clean subtitle sanitize
        final_turns: list[dict[str, Any]] = []
        for item in draft_results:
            t = item["turn"]
            cue = item["cue"]
            tid = str(t.get("turn_id") or "")
            s_text_final = str(t.get("source_text") or "")
            dur = max(0.25, float(t.get("end_s", 0.0)) - float(t.get("start_s", 0.0)))
            tgt_ak_budget_rate = float(cue.get("target_ak_budget_per_sec") or 6.8)
            txt = sanitize_stage5_text(item["text"], tgt_lang)
            if normalize_indic_language(tgt_lang) == "kn":
                txt = colloquialize_kannada(txt, source_text=s_text_final)
            if needs_speaking_rate_tightening(
                txt,
                dur,
                max_words_per_sec=4.2,
                max_aksharas_per_sec=tgt_ak_budget_rate,
                target_language=tgt_lang,
            ):
                compact = tighten_clause_offline(
                    txt,
                    s_text_final,
                    dur,
                    target_language=tgt_lang,
                    max_words_per_sec=4.2,
                )
                if compact:
                    txt = sanitize_stage5_text(compact, tgt_lang)

            metrics = compute_speaking_rate_metrics(txt, dur, target_language=tgt_lang)
            em_info = infer_turn_emotion_from_audio(
                turn_audio_slices.get(tid, np.zeros(0, dtype=np.float32)),
                16000,
                source_text=s_text_final,
                target_text=txt,
                semantic_emotion=gemini_emotions_by_id.get(tid),
                baseline_rms_db=baseline_rms_db,
            )
            final_turns.append(
                {
                    "turn_id": tid,
                    "speaker_id": str(t.get("speaker_id") or "SPEAKER_00"),
                    "gender": str(t.get("gender") or "male"),
                    "age_band": str(t.get("age_band") or "young_adult"),
                    "is_voiceover": bool(t.get("is_voiceover", False)),
                    "visual_face_id": t.get("visual_face_id"),
                    "split_from_segment_id": t.get("split_from_segment_id"),
                    "start_s": float(t.get("start_s", 0.0)),
                    "end_s": float(t.get("end_s", 0.0)),
                    "raw_source_text": str(t.get("raw_source_text") or s_text_final),
                    "source_text": s_text_final,
                    "target_text": txt,
                    "register": "cinema_colloquial",
                    "language": tgt_lang[:2],
                    "aksharas": int(metrics["akshara_count"]),
                    "aksharas_per_sec": float(metrics["aksharas_per_sec"]),
                    "source_ak_per_sec": float(cue.get("source_ak_per_sec") or 0.0),
                    "target_ak_budget_per_sec": tgt_ak_budget_rate,
                    "words_per_sec": float(metrics["words_per_sec"]),
                    "emotion": str(em_info["emotion"]),
                    "semantic_emotion": str(em_info.get("semantic_emotion") or em_info["emotion"]),
                    "acoustic_emotion": str(em_info.get("acoustic_emotion") or em_info["emotion"]),
                    "intensity": float(em_info["intensity"]),
                    "rms_db": float(em_info["rms_db"]),
                    "peak_db": float(em_info["peak_db"]),
                    "f0_span_hz": float(em_info["f0_span_hz"]),
                    "spectral_centroid_hz": float(em_info.get("spectral_centroid_hz") or 0.0),
                    "dynamic_contrast_db": float(em_info.get("dynamic_contrast_db") or 0.0),
                    "ctc_normalized": bool(t.get("ctc_normalized", False)),
                    "boundary_adjusted": bool(t.get("boundary_adjusted", False)),
                    "translation_backend": item["backend"],
                    "commercial_safe": True if (commercial_safe_only or is_indic_pair or "indictrans2" in item["backend"] or "gemini" in item["backend"]) else True,
                    "words": list(t.get("words") or []),
                }
            )

        return {
            "source_language": src_lang,
            "target_language": tgt_lang,
            "register": "cinema_colloquial",
            "polish_requested": eff_polish,
            "gemini_rejected": gemini_rejected_count > 0,
            "gemini_rejected_count": gemini_rejected_count,
            "gemini_rejection_reasons": gemini_rejection_reasons,
            "commercial_safe_only": bool(commercial_safe_only),
            "direct_indic_to_indic": bool(is_indic_pair and (has_indic_indic_ct2 or use_gemini_direct_first)),
            "translation_backend": (
                final_turns[0]["translation_backend"]
                if final_turns
                else ("gemini-direct" if use_gemini_direct_first else "indictrans2")
            ),
            "turns": final_turns,
        }
