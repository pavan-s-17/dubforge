"""Lossless scene-aware video chunker using FFmpeg, PySceneDetect, and Silero/DSP VAD."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from engine.config import DubForgeSettings
from engine.core.media_utils import (
    MediaInfo,
    VadInterval,
    detect_vad_intervals,
    extract_wav,
    probe_media,
    read_wav_float32,
    run_media_cmd,
    to_mono,
)
from engine.db.database import ChunkRecord, DatabaseManager

logger = logging.getLogger(__name__)

try:
    from scenedetect import SceneManager, open_video  # type: ignore
    from scenedetect.detectors import ContentDetector  # type: ignore

    HAS_SCENEDETECT = True
except ImportError:  # pragma: no cover - optional runtime dep
    HAS_SCENEDETECT = False


_SHOWINFO_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


@dataclass(slots=True)
class ChunkPlan:
    """Planned split boundary for a video chunk."""

    chunk_index: int
    start_sec: float
    end_sec: float
    reason: str


class SceneAwareChunker:
    """Splits long videos losslessly (-c:v copy) at keyframe + scene + silence points."""

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings

    def probe_keyframes(self, source_path: Path) -> list[float]:
        """Return sorted keyframe (I-frame) timestamps in seconds via ffprobe."""
        res = run_media_cmd(
            [
                self.settings.ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-skip_frame",
                "nokey",
                "-show_entries",
                "frame=pts_time",
                "-of",
                "csv=p=0",
                str(source_path),
            ]
        )
        keyframes: list[float] = []
        for raw_line in res.stdout.splitlines():
            token = raw_line.strip().rstrip(",")
            if not token or token == "N/A":
                continue
            try:
                val = float(token)
                if val >= 0.0:
                    keyframes.append(round(val, 4))
            except ValueError:
                continue
        unique_sorted = sorted(set(keyframes))
        if not unique_sorted or unique_sorted[0] > 0.05:
            unique_sorted.insert(0, 0.0)
        return unique_sorted

    def detect_scene_cuts(
        self, source_path: Path, threshold: float | None = None
    ) -> tuple[list[float], str]:
        """Detect visual scene transitions using PySceneDetect or FFmpeg scene filter."""
        thresh = threshold if threshold is not None else self.settings.scene_threshold

        if HAS_SCENEDETECT:
            try:
                video = open_video(str(source_path))
                scene_manager = SceneManager()
                scene_manager.add_detector(ContentDetector(threshold=thresh))
                scene_manager.detect_scenes(video=video)
                scene_list = scene_manager.get_scene_list()
                cuts = [
                    round(float(start_time.get_seconds()), 3)
                    for start_time, _ in scene_list[1:]
                ]
                return sorted(set(cuts)), "pyscenedetect"
            except Exception as exc:
                logger.warning("PySceneDetect failed, falling back to FFmpeg: %s", exc)

        # FFmpeg scene filter fallback (score normalized 0..1, default ~0.30)
        ffmpeg_scene_thresh = max(0.15, min(0.65, thresh / 100.0))
        res = run_media_cmd(
            [
                self.settings.ffmpeg_bin,
                "-hide_banner",
                "-v",
                "info",
                "-i",
                str(source_path),
                "-vf",
                f"select='gt(scene,{ffmpeg_scene_thresh:.2f})',showinfo",
                "-an",
                "-f",
                "null",
                "-",
            ]
        )
        cuts: list[float] = []
        for line in res.stderr.splitlines():
            if "Parsed_showinfo" in line:
                match = _SHOWINFO_PTS_RE.search(line)
                if match:
                    cuts.append(round(float(match.group(1)), 3))
        return sorted(set(cuts)), "ffmpeg_scene_filter"

    def detect_silence_gaps(
        self,
        source_path: Path,
        work_dir: Path,
        duration_sec: float,
        has_audio: bool,
    ) -> tuple[list[tuple[float, float]], list[VadInterval], str]:
        """Extract 16kHz mono audio and compute VAD speech & silence gaps."""
        if not has_audio or duration_sec <= 0.0:
            return [(0.0, duration_sec)], [], "no_audio"

        analysis_wav = work_dir / "source_16k.wav"
        if not analysis_wav.exists() or analysis_wav.stat().st_size == 0:
            extract_wav(
                source_path,
                analysis_wav,
                sample_rate=self.settings.analysis_sample_rate,
                channels=1,
                ffmpeg_bin=self.settings.ffmpeg_bin,
            )

        pcm, sr = read_wav_float32(analysis_wav)
        mono = to_mono(pcm)
        vad_intervals, backend = detect_vad_intervals(
            mono,
            sample_rate=sr,
            silero_onnx_path=self.settings.model_path("silero_vad.onnx"),
            min_speech_sec=0.25,
            min_silence_sec=self.settings.silence_min_duration_sec,
        )

        gaps: list[tuple[float, float]] = []
        cursor = 0.0
        for iv in vad_intervals:
            if iv.start_sec - cursor >= self.settings.silence_min_duration_sec:
                gaps.append((round(cursor, 3), round(iv.start_sec, 3)))
            cursor = max(cursor, iv.end_sec)
        if duration_sec - cursor >= self.settings.silence_min_duration_sec:
            gaps.append((round(cursor, 3), round(duration_sec, 3)))

        return gaps, vad_intervals, backend

    def plan_chunks(
        self,
        duration_sec: float,
        keyframes: list[float],
        scene_cuts: list[float],
        silence_gaps: list[tuple[float, float]],
        min_chunk_sec: float | None = None,
        max_chunk_sec: float | None = None,
    ) -> list[ChunkPlan]:
        """Compute keyframe-snapped chunk boundaries favoring silence + scene transitions."""
        min_len = min_chunk_sec if min_chunk_sec is not None else self.settings.target_chunk_min_sec
        max_len = max_chunk_sec if max_chunk_sec is not None else self.settings.target_chunk_max_sec
        if max_len <= min_len:
            max_len = min_len + 30.0

        if duration_sec <= max_len * 1.05:
            return [ChunkPlan(0, 0.0, round(duration_sec, 3), "single_chunk")]

        plans: list[ChunkPlan] = []
        current_start = 0.0
        chunk_idx = 0

        while duration_sec - current_start > max_chunk_sec * 1.05:
            win_start = current_start + min_len
            win_end = min(duration_sec - min_len * 0.45, current_start + max_len)
            if win_end <= win_start:
                win_end = min(duration_sec - 1.0, current_start + max_len)

            candidates = [kf for kf in keyframes if win_start <= kf <= win_end]
            if not candidates:
                # Expand to any keyframe past current_start + 1.0s up to max_len
                candidates = [
                    kf
                    for kf in keyframes
                    if current_start + max(1.0, min_len * 0.5) <= kf <= current_start + max_len
                ]

            if candidates:
                best_kf, reason = self._select_best_split(
                    candidates, win_start, win_end, scene_cuts, silence_gaps
                )
            else:
                # No intermediate keyframes inside window: pick earliest keyframe after win_start or midpoint
                later = [kf for kf in keyframes if kf > win_start and kf < duration_sec - 1.0]
                if later:
                    best_kf = later[0]
                    reason = "next_available_keyframe"
                else:
                    best_kf = round(0.5 * (win_start + win_end), 3)
                    reason = "time_fallback"

            if best_kf <= current_start + 0.5 or best_kf >= duration_sec - 0.5:
                break

            plans.append(
                ChunkPlan(
                    chunk_index=chunk_idx,
                    start_sec=round(current_start, 3),
                    end_sec=round(best_kf, 3),
                    reason=reason,
                )
            )
            current_start = best_kf
            chunk_idx += 1

        plans.append(
            ChunkPlan(
                chunk_index=chunk_idx,
                start_sec=round(current_start, 3),
                end_sec=round(duration_sec, 3),
                reason="final_tail",
            )
        )
        return plans

    @staticmethod
    def _select_best_split(
        candidates: list[float],
        win_start: float,
        win_end: float,
        scene_cuts: list[float],
        silence_gaps: list[tuple[float, float]],
    ) -> tuple[float, str]:
        target_mid = win_start + 0.55 * max(0.1, win_end - win_start)
        half_span = max(0.5, 0.5 * (win_end - win_start))

        best_score = -1.0
        best_kf = candidates[0]
        best_reason = "keyframe_target"

        for kf in candidates:
            in_silence = any(
                (gap_s - 0.15) <= kf <= (gap_e + 0.15) for gap_s, gap_e in silence_gaps
            )
            near_scene = any(abs(kf - sc) <= 0.75 for sc in scene_cuts)
            closeness = max(0.0, 1.0 - abs(kf - target_mid) / (half_span * 2.0))

            score = closeness
            if in_silence:
                score += 3.0
            if near_scene:
                score += 2.0

            if score > best_score:
                best_score = score
                best_kf = kf
                if in_silence and near_scene:
                    best_reason = "keyframe_scene_and_silence"
                elif in_silence:
                    best_reason = "keyframe_silence"
                elif near_scene:
                    best_reason = "keyframe_scene_cut"
                else:
                    best_reason = "keyframe_target"

        return best_kf, best_reason

    def chunk_video(
        self,
        job_id: str,
        source_path: Path,
        job_workspace: Path,
        db: DatabaseManager,
        min_chunk_sec: float | None = None,
        max_chunk_sec: float | None = None,
    ) -> tuple[MediaInfo, list[ChunkRecord]]:
        """
        Inspect source_path, split losslessly into chunks with -c:v copy,
        extract per-chunk PCM WAV audio, and persist chunk checkpoints to SQLite.
        """
        chunks_dir = job_workspace / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        media = probe_media(source_path, self.settings.ffprobe_bin)
        db.update_job_media_info(
            job_id=job_id,
            duration_sec=media.duration_sec,
            width=media.width,
            height=media.height,
            fps=media.fps,
            audio_sample_rate=media.audio_sample_rate,
            has_video=media.has_video,
        )

        # Crash-proof resume check: return already-split chunks if intact on disk
        existing = db.get_chunks(job_id)
        if existing and all(
            Path(c.video_path).exists()
            and Path(c.video_path).stat().st_size > 0
            and (not media.has_audio or (c.audio_path and Path(c.audio_path).exists()))
            for c in existing
        ):
            logger.info("Resuming job %s with %d existing chunks.", job_id, len(existing))
            return media, existing

        keyframes = self.probe_keyframes(source_path) if media.has_video else [0.0]
        scene_cuts, scene_backend = (
            self.detect_scene_cuts(source_path) if media.has_video else ([], "audio_only")
        )
        silence_gaps, _vad_ivs, vad_backend = self.detect_silence_gaps(
            source_path, job_workspace, media.duration_sec, media.has_audio
        )

        plans = self.plan_chunks(
            duration_sec=media.duration_sec,
            keyframes=keyframes,
            scene_cuts=scene_cuts,
            silence_gaps=silence_gaps,
            min_chunk_sec=min_chunk_sec,
            max_chunk_sec=max_chunk_sec,
        )

        suffix = source_path.suffix.lower() or ".mp4"
        if suffix not in {".mp4", ".mkv", ".mov", ".webm"}:
            suffix = ".mp4"

        split_points = [p.end_sec for p in plans[:-1]]
        output_pattern = chunks_dir / f"chunk_%04d{suffix}"

        if len(plans) == 1:
            single_video = chunks_dir / f"chunk_0000{suffix}"
            run_media_cmd(
                [
                    self.settings.ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(source_path),
                    "-map",
                    "0:v:0?",
                    "-map",
                    "0:a:0?",
                    "-c",
                    "copy",
                    str(single_video),
                ]
            )
            produced_files = [single_video]
        else:
            # Subtract 15ms so segment muxer triggers cleanly on the selected keyframe PTS
            seg_times_arg = ",".join(f"{max(0.05, t - 0.015):.3f}" for t in split_points)
            run_media_cmd(
                [
                    self.settings.ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(source_path),
                    "-map",
                    "0:v:0?",
                    "-map",
                    "0:a:0?",
                    "-c",
                    "copy",
                    "-f",
                    "segment",
                    "-segment_times",
                    seg_times_arg,
                    "-reset_timestamps",
                    "1",
                    str(output_pattern),
                ]
            )
            produced_files = sorted(chunks_dir.glob(f"chunk_*{suffix}"))

        if not produced_files:
            raise RuntimeError(f"FFmpeg chunk splitting produced zero files in {chunks_dir}")

        records: list[ChunkRecord] = []
        cursor_sec = 0.0
        for idx, chunk_file in enumerate(produced_files):
            chunk_info = probe_media(chunk_file, self.settings.ffprobe_bin)
            actual_dur = chunk_info.duration_sec
            start_sec = round(cursor_sec, 3)
            end_sec = round(cursor_sec + actual_dur, 3)
            cursor_sec += actual_dur

            chunk_wav: Path | None = None
            if media.has_audio:
                chunk_wav = chunks_dir / f"chunk_{idx:04d}_audio.wav"
                extract_wav(
                    chunk_file,
                    chunk_wav,
                    sample_rate=self.settings.stem_sample_rate,
                    channels=2,
                    ffmpeg_bin=self.settings.ffmpeg_bin,
                )

            plan_reason = plans[idx].reason if idx < len(plans) else "segment_overflow"
            record = ChunkRecord(
                job_id=job_id,
                chunk_index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_sec=round(actual_dur, 3),
                video_path=str(chunk_file),
                audio_path=str(chunk_wav) if chunk_wav else None,
                status="chunked",
                checkpoint_stage="chunked",
                metadata={
                    "split_reason": plan_reason,
                    "scene_backend": scene_backend,
                    "vad_backend": vad_backend,
                    "video_codec": chunk_info.video_codec,
                    "audio_codec": chunk_info.audio_codec,
                },
            )
            records.append(db.upsert_chunk(record))

        return media, records

    def concatenate_chunks(
        self,
        chunk_paths: list[Path],
        output_path: Path,
        video_copy: bool = True,
    ) -> Path:
        """Concatenate processed chunks seamlessly via FFmpeg concat demuxer."""
        if not chunk_paths:
            raise ValueError("Cannot concatenate an empty list of chunk paths.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path = output_path.parent / f"{output_path.stem}_concat.txt"

        lines = []
        for path in chunk_paths:
            if not path.exists():
                raise FileNotFoundError(f"Missing chunk for concatenation: {path}")
            escaped = path.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            self.settings.ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(manifest_path),
            "-map",
            "0",
        ]
        if video_copy:
            cmd.extend(["-c", "copy"])
        else:
            cmd.extend(["-c:v", "copy", "-c:a", "aac", "-ac", "2", "-b:a", "192k"])
        if output_path.suffix.lower() == ".mp4":
            cmd.extend(["-movflags", "+faststart"])
        cmd.append(str(output_path))

        run_media_cmd(cmd)
        return output_path
