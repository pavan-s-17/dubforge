"""Milestone 2: CTranslate2 INT8 isochronous syllable-budgeted translation (IndicTrans2-200M + English pivot)."""

from __future__ import annotations

import gc
import json
import logging
import re
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Sequence

import ctranslate2
import sentencepiece as spm
from pydantic import BaseModel, Field

from engine.config import DubForgeSettings
from engine.db.database import ChunkRecord, DatabaseManager, SegmentRecord
from engine.settings_store import (
    DEFAULT_GEMINI_MODEL,
    clean_gemini_api_key,
    create_gemini_client,
    execute_gemini_generation,
    load_runtime_settings,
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


def count_syllables(text: str, lang_tag: str = "en") -> int:
    """
    Estimate spoken syllable count across Latin and Indic scripts.
    For Indic scripts (Brahmic abugidas), counts consonant-vowel akshara nuclei
    (independent vowels + consonants not killed by virama/halant).
    """
    if not text or not text.strip():
        return 0
    # Check if text contains Indic Unicode characters (0x0900..0x0D7F)
    indic_chars = [ch for ch in text if 0x0900 <= ord(ch) <= 0x0D7F]
    if len(indic_chars) >= max(2, len(text) // 5):
        syllables = 0
        prev_was_virama = False
        for ch in text:
            code = ord(ch)
            if not (0x0900 <= code <= 0x0D7F):
                prev_was_virama = False
                continue
            local = code & 0x7F
            # Virama / halant is offset 0x4D across Indic Unicode blocks
            if local == 0x4D:
                syllables = max(0, syllables - 1)
                prev_was_virama = True
            elif (0x05 <= local <= 0x14) or (0x15 <= local <= 0x39):
                # Independent vowel or consonant adds 1 syllable unless preceding virama killed it
                syllables += 1
                prev_was_virama = False
            elif prev_was_virama and (0x3E <= local <= 0x4C):
                syllables += 1
                prev_was_virama = False
        return max(1, syllables)

    # English / Latin heuristic: vowel cluster count per word
    words = re.findall(r"[A-Za-zÀ-ÿ']+", text.lower())
    total = 0
    for w in words:
        groups = re.findall(r"[aeiouyàáâäèéêëìíîïòóôöùúûü]+", w)
        cnt = len(groups)
        if w.endswith("e") and not w.endswith(("le", "ye")) and cnt > 1:
            cnt -= 1
        total += max(1, cnt)
    return max(1, total) if words else max(1, len(text.split()))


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

        # Route via English pivot when translating between two non-English Indic languages
        if src_flores != "eng_Latn" and tgt_flores != "eng_Latn":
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
                if (src_flores != "eng_Latn" and tgt_flores != "eng_Latn")
                else clean_src
            )
            used_src = (
                "eng_Latn"
                if (src_flores != "eng_Latn" and tgt_flores != "eng_Latn")
                else src_flores
            )
            target_dir = (
                self.settings.indictrans_indic_en_dir
                if tgt_flores == "eng_Latn"
                else self.settings.indictrans_en_indic_dir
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
    ) -> dict[str, str]:
        """
        Optional Google AI Studio (Gemini Flash) dialogue & idiom refiner.

        Runs once per chunk on translated dialogue cues so spoken emotion, idioms,
        cultural honorifics, and strict lip-sync syllable budgets improve without
        altering offline fallback safety: any network/quota/SDK failure returns {}.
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
        system_instruction = (
            f"You are an expert cinema dubbing script adapter refining neural draft translations "
            f"from {source_language} into natural, expressive spoken {target_language}. "
            "Write strictly in native target script (for Hindi use pure Devanagari Unicode only—transliterate "
            "English words like लव लेटर, मिस्टर, प्रॉब्लम into Devanagari, NEVER Romanized Hinglish or '(en)'/'In' markers). "
            "Preserve dramatic subtext, idioms, character register, and cultural honorifics while keeping each "
            "polished_text tightly matched to its syllable_budget (+/- 15%) for frame-accurate lip sync. "
            "Never translate speaker names or output markdown commentary. "
            "Return valid JSON matching the schema with one polished_text for every segment_id."
        )
        payload = json.dumps(
            {
                "source_language": source_language,
                "target_language": target_language,
                "cues": items,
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

        by_id_budget = {str(it["segment_id"]): int(it.get("syllable_budget", 8)) for it in items}
        by_id_draft = {str(it["segment_id"]): str(it.get("draft_text", "")) for it in items}
        refined: dict[str, str] = {}
        for entry in batch.lines:
            sid = str(entry.segment_id).strip()
            candidate = re.sub(r"\s+", " ", (entry.polished_text or "").strip())
            if sid not in by_id_budget or not candidate:
                continue
            budget = max(2, by_id_budget[sid])
            draft = by_id_draft[sid]
            cand_syls = count_syllables(candidate, target_language)
            max_allowed = max(budget + 4, int(round(budget * 1.35)))
            if cand_syls <= max_allowed and len(candidate) <= max(140, int(len(draft) * 2.2)):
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

        if db is not None and job_id is not None and chunk is not None:
            db.replace_chunk_segments(job_id, chunk.chunk_index, list(segments))
            chunk.checkpoint_stage = "translated"
            chunk.status = "translated"
            db.upsert_chunk(chunk)

        return results
