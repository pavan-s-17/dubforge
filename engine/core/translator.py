"""Milestone 2 interface: CTranslate2 int8 isochronous syllable-budgeted translation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from engine.config import DubForgeSettings
from engine.db.database import SegmentRecord


class TranslatorBackend(str, Enum):
    """Supported permissive-license CTranslate2 translation models."""

    INDICTRANS2_200M_CT2 = "indictrans2-200m-int8"
    QWEN25_CT2 = "qwen2.5-3b-int8"


@dataclass(slots=True)
class TranslationConfig:
    """Configuration for duration-aware isochronous translation."""

    backend: TranslatorBackend = TranslatorBackend.INDICTRANS2_200M_CT2
    compute_type: str = "int8"
    target_syllables_per_sec: float = 4.2
    tolerance_ratio: float = 0.12
    beam_size: int = 2


@dataclass(slots=True)
class TranslatedSegmentResult:
    """Output contract produced by Milestone 2 translator."""

    segment_id: str
    source_text: str
    translated_text: str
    syllable_budget: int
    estimated_syllables: int
    backend: str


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
    raw = max(1, int(round(max(0.25, duration_sec) * syllables_per_sec * factor)))
    return raw


class IsochronousTranslator:
    """
    Interface for Milestone 2:
    Runs faster-whisper int8 ASR + CTranslate2 int8 (IndicTrans2-200M / Qwen-2.5)
    with syllable-budget constraints so dubbed lines match original pacing.
    """

    def __init__(
        self,
        settings: DubForgeSettings,
        config: TranslationConfig | None = None,
    ) -> None:
        self.settings = settings
        self.config = config or TranslationConfig()

    def build_isochronous_prompt(
        self,
        source_text: str,
        source_language: str,
        target_language: str,
        syllable_budget: int,
    ) -> str:
        """Build a concise constraint prompt for LLM/CTranslate2 translation backends."""
        return (
            f"Translate from {source_language} to {target_language}. "
            f"Preserve natural spoken register and stay within ~{syllable_budget} syllables.\n"
            f"Source: {source_text}"
        )

    def translate_segments(
        self,
        segments: Sequence[SegmentRecord],
        source_language: str,
        target_language: str,
    ) -> list[TranslatedSegmentResult]:
        """Translate non-locked dialogue segments (implemented in Milestone 2)."""
        raise NotImplementedError(
            "IsochronousTranslator.translate_segments is scheduled for Milestone 2 "
            "(faster-whisper int8 + CTranslate2 IndicTrans2-200M/Qwen-2.5)."
        )
