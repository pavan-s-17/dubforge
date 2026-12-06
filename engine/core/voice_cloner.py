"""Milestone 3 interface: Qwen3-TTS-0.6B / Kokoro-82M ONNX cloning & stem ducking."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

from engine.config import DubForgeSettings
from engine.db.database import SegmentRecord, SpeakerRecord


class VoiceClonerEngine(str, Enum):
    """Zero-cost permissive-license local TTS engines."""

    QWEN3_TTS_06B = "qwen3-tts-0.6b"
    KOKORO_82M_ONNX = "kokoro-82m-onnx"


@dataclass(slots=True)
class VoiceSynthesisResult:
    """Synthesized and time-fitted dialogue audio clip metadata."""

    segment_id: str
    speaker_label: str
    tts_wav_path: Path
    raw_duration_sec: float
    target_duration_sec: float
    atempo_factor: float
    engine: str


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


def build_sidechain_duck_command(
    ffmpeg_bin: str,
    dubbed_dialogue_wav: Path,
    music_stem_wav: Path,
    effects_stem_wav: Path,
    output_wav: Path,
    duck_threshold: float = 0.04,
    duck_ratio: float = 4.0,
) -> list[str]:
    """
    Construct a Windows-safe FFmpeg command that ducks music under active dubbed speech
    while keeping locked singing/BGM and fight SFX untouched outside dialogue windows.
    """
    filter_complex = (
        f"[1:a][0:a]sidechaincompress=threshold={duck_threshold}:ratio={duck_ratio}:"
        f"attack=25:release=220[ducked_music];"
        f"[0:a][ducked_music][2:a]amix=inputs=3:duration=longest:normalize=0[mix]"
    )
    return [
        ffmpeg_bin,
        "-y",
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


class VoiceCloner:
    """
    Interface for Milestone 3:
    Synthesizes speaker-locked dubbed lines from ref_SPEAKER_XX.wav using
    Qwen3-TTS-0.6B or Kokoro-82M ONNX, time-stretches via FFmpeg atempo (0.88x-1.12x),
    and mixes with untouched singing/music/effects stems.
    """

    def __init__(
        self,
        settings: DubForgeSettings,
        engine: VoiceClonerEngine = VoiceClonerEngine.KOKORO_82M_ONNX,
    ) -> None:
        self.settings = settings
        self.engine = engine

    def synthesize_segment(
        self,
        segment: SegmentRecord,
        speaker: SpeakerRecord,
        output_dir: Path,
    ) -> VoiceSynthesisResult:
        """Synthesize one dialogue segment using speaker.ref_wav_path (Milestone 3)."""
        if segment.skip_dub:
            raise ValueError(
                f"Segment {segment.id} is locked (skip_dub=True, reason={segment.lock_reason})."
            )
        raise NotImplementedError(
            "VoiceCloner.synthesize_segment is scheduled for Milestone 3 "
            "(Qwen3-TTS-0.6B / Kokoro-82M ONNX + FFmpeg atempo)."
        )

    def mix_chunk_stems(
        self,
        dialogue_track: Path,
        music_stem: Path,
        effects_stem: Path,
        locked_segments: Sequence[SegmentRecord],
        output_wav: Path,
    ) -> Path:
        """Composite dubbed dialogue with untouched music, singing, and SFX stems (Milestone 3)."""
        raise NotImplementedError(
            "VoiceCloner.mix_chunk_stems is scheduled for Milestone 3."
        )
