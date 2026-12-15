"""SQLite (WAL mode) persistence layer for DubForge jobs, chunks, speakers, and segments."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

CHUNK_STAGE_ORDER: dict[str, int] = {
    "init": 0,
    "chunked": 1,
    "separated": 2,
    "diarized": 3,
    "transcribed": 4,
    "translated": 5,
    "cloned": 6,
    "composited": 7,
    "completed": 8,
}


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class JobRecord:
    """Persistent state for a top-level dubbing job."""

    id: str
    source_path: str
    source_language: str
    target_language: str
    status: str
    progress: float
    duration_sec: float
    width: int
    height: int
    fps: float
    audio_sample_rate: int
    has_video: bool
    output_path: str | None
    workspace_dir: str
    config: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChunkRecord:
    """Persistent state for a single lossless video chunk (2-5 minutes)."""

    job_id: str
    chunk_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    video_path: str
    audio_path: str | None = None
    dialogue_stem_path: str | None = None
    music_stem_path: str | None = None
    effects_stem_path: str | None = None
    dubbed_audio_path: str | None = None
    rendered_video_path: str | None = None
    status: str = "pending"
    bypass_stem_sep: bool = False
    speech_ratio: float = 0.0
    music_ratio: float = 0.0
    singing_locked_sec: float = 0.0
    checkpoint_stage: str = "init"
    metadata: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None
    updated_at: str = field(default_factory=utc_now_iso)
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SpeakerRecord:
    """Global speaker profile and cleanest 8-second solo reference clip."""

    job_id: str
    speaker_label: str
    display_name: str
    ref_wav_path: str
    ref_start_sec: float
    ref_end_sec: float
    snr_db: float
    total_speaking_sec: float
    pitch_median_hz: float
    gender: str = "unknown"
    timbre_profile: str = "young_lead"
    age_band: str = "young_adult"
    casting_mode: str = "actor_clone"
    casting_artist_id: str | None = None
    casting_artist_name: str = ""
    commercial_safe: bool = True
    embedding: list[float] = field(default_factory=list)
    voice_override_path: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SegmentRecord:
    """Acoustic/speech timeline segment inside a chunk with lock & translation state."""

    id: str
    job_id: str
    chunk_index: int
    segment_index: int
    speaker_label: str
    start_sec: float
    end_sec: float
    chunk_start_sec: float
    chunk_end_sec: float
    segment_type: str  # dialogue | singing | music | sfx | silence
    skip_dub: bool
    lock_reason: str | None = None
    confidence: float = 0.0
    source_text: str = ""
    translated_text: str = ""
    syllable_budget: int = 0
    atempo_factor: float = 1.0
    tts_audio_path: str | None = None
    has_visible_face: bool = False
    lipsync_applied: bool = False
    detected_lang: str = ""
    emotion: str = "neutral"
    intensity: float = 0.55
    source_rms_db: float = -18.0
    speaking_rate: float = 1.0
    gender: str = "male"
    delivery_style: str = ""
    status: str = "detected"
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DatabaseManager:
    """Thread-safe SQLite manager configured in WAL mode for crash-proof resume."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=30.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                conn.execute("PRAGMA busy_timeout=5000;")
                yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    source_language TEXT NOT NULL DEFAULT 'auto',
                    target_language TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    fps REAL NOT NULL DEFAULT 0.0,
                    audio_sample_rate INTEGER NOT NULL DEFAULT 48000,
                    has_video INTEGER NOT NULL DEFAULT 1,
                    output_path TEXT,
                    workspace_dir TEXT NOT NULL,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    duration_sec REAL NOT NULL,
                    video_path TEXT NOT NULL,
                    audio_path TEXT,
                    dialogue_stem_path TEXT,
                    music_stem_path TEXT,
                    effects_stem_path TEXT,
                    dubbed_audio_path TEXT,
                    rendered_video_path TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    bypass_stem_sep INTEGER NOT NULL DEFAULT 0,
                    speech_ratio REAL NOT NULL DEFAULT 0.0,
                    music_ratio REAL NOT NULL DEFAULT 0.0,
                    singing_locked_sec REAL NOT NULL DEFAULT 0.0,
                    checkpoint_stage TEXT NOT NULL DEFAULT 'init',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT,
                    updated_at TEXT NOT NULL,
                    UNIQUE(job_id, chunk_index)
                );

                CREATE TABLE IF NOT EXISTS speakers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    speaker_label TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    ref_wav_path TEXT NOT NULL,
                    ref_start_sec REAL NOT NULL,
                    ref_end_sec REAL NOT NULL,
                    snr_db REAL NOT NULL DEFAULT 0.0,
                    total_speaking_sec REAL NOT NULL DEFAULT 0.0,
                    pitch_median_hz REAL NOT NULL DEFAULT 0.0,
                    gender TEXT NOT NULL DEFAULT 'unknown',
                    timbre_profile TEXT NOT NULL DEFAULT 'young_lead',
                    age_band TEXT NOT NULL DEFAULT 'young_adult',
                    casting_mode TEXT NOT NULL DEFAULT 'actor_clone',
                    casting_artist_id TEXT,
                    casting_artist_name TEXT NOT NULL DEFAULT '',
                    commercial_safe INTEGER NOT NULL DEFAULT 1,
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    voice_override_path TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(job_id, speaker_label)
                );

                CREATE TABLE IF NOT EXISTS segments (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    segment_index INTEGER NOT NULL,
                    speaker_label TEXT NOT NULL DEFAULT 'SPEAKER_00',
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    chunk_start_sec REAL NOT NULL,
                    chunk_end_sec REAL NOT NULL,
                    segment_type TEXT NOT NULL,
                    skip_dub INTEGER NOT NULL DEFAULT 0,
                    lock_reason TEXT,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    source_text TEXT NOT NULL DEFAULT '',
                    translated_text TEXT NOT NULL DEFAULT '',
                    syllable_budget INTEGER NOT NULL DEFAULT 0,
                    atempo_factor REAL NOT NULL DEFAULT 1.0,
                    tts_audio_path TEXT,
                    has_visible_face INTEGER NOT NULL DEFAULT 0,
                    lipsync_applied INTEGER NOT NULL DEFAULT 0,
                    detected_lang TEXT NOT NULL DEFAULT '',
                    emotion TEXT NOT NULL DEFAULT 'neutral',
                    intensity REAL NOT NULL DEFAULT 0.55,
                    source_rms_db REAL NOT NULL DEFAULT -18.0,
                    speaking_rate REAL NOT NULL DEFAULT 1.0,
                    gender TEXT NOT NULL DEFAULT 'male',
                    delivery_style TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'detected',
                    updated_at TEXT NOT NULL,
                    UNIQUE(job_id, chunk_index, segment_index)
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_job_idx
                    ON chunks(job_id, chunk_index);
                CREATE INDEX IF NOT EXISTS idx_speakers_job
                    ON speakers(job_id, speaker_label);
                CREATE INDEX IF NOT EXISTS idx_segments_job_chunk
                    ON segments(job_id, chunk_index, segment_index);
                CREATE INDEX IF NOT EXISTS idx_segments_type
                    ON segments(job_id, segment_type, skip_dub);
                """
            )
            seg_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(segments);").fetchall()
            }
            for col_name, ddl_def in (
                ("detected_lang", "TEXT NOT NULL DEFAULT ''"),
                ("emotion", "TEXT NOT NULL DEFAULT 'neutral'"),
                ("intensity", "REAL NOT NULL DEFAULT 0.55"),
                ("source_rms_db", "REAL NOT NULL DEFAULT -18.0"),
                ("speaking_rate", "REAL NOT NULL DEFAULT 1.0"),
                ("gender", "TEXT NOT NULL DEFAULT 'male'"),
                ("delivery_style", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col_name not in seg_cols:
                    conn.execute(
                        f"ALTER TABLE segments ADD COLUMN {col_name} {ddl_def};"
                    )
            spk_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(speakers);").fetchall()
            }
            for col_name, ddl_def in (
                ("gender", "TEXT NOT NULL DEFAULT 'unknown'"),
                ("timbre_profile", "TEXT NOT NULL DEFAULT 'young_lead'"),
                ("age_band", "TEXT NOT NULL DEFAULT 'young_adult'"),
                ("casting_mode", "TEXT NOT NULL DEFAULT 'actor_clone'"),
                ("casting_artist_id", "TEXT"),
                ("casting_artist_name", "TEXT NOT NULL DEFAULT ''"),
                ("commercial_safe", "INTEGER NOT NULL DEFAULT 1"),
            ):
                if col_name not in spk_cols:
                    conn.execute(
                        f"ALTER TABLE speakers ADD COLUMN {col_name} {ddl_def};"
                    )

    def get_journal_mode(self) -> str:
        """Return active SQLite journal mode (expected: 'wal')."""
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------
    def create_job(self, job: JobRecord) -> JobRecord:
        now = utc_now_iso()
        job.created_at = job.created_at or now
        job.updated_at = now
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, source_path, source_language, target_language, status,
                    progress, duration_sec, width, height, fps, audio_sample_rate,
                    has_video, output_path, workspace_dir, config_json,
                    error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.source_path,
                    job.source_language,
                    job.target_language,
                    job.status,
                    job.progress,
                    job.duration_sec,
                    job.width,
                    job.height,
                    job.fps,
                    job.audio_sample_rate,
                    int(job.has_video),
                    job.output_path,
                    job.workspace_dir,
                    json.dumps(job.config),
                    job.error_message,
                    job.created_at,
                    job.updated_at,
                ),
            )
        return job

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_job(row) for row in rows]

    def update_job_media_info(
        self,
        job_id: str,
        duration_sec: float,
        width: int,
        height: int,
        fps: float,
        audio_sample_rate: int,
        has_video: bool,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET duration_sec = ?, width = ?, height = ?, fps = ?,
                    audio_sample_rate = ?, has_video = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    duration_sec,
                    width,
                    height,
                    fps,
                    audio_sample_rate,
                    int(has_video),
                    utc_now_iso(),
                    job_id,
                ),
            )

    def update_job_status(
        self,
        job_id: str,
        status: str,
        progress: float | None = None,
        output_path: str | None = None,
        error_message: str | None = None,
        status_message: str | None = None,
    ) -> None:
        fields = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, utc_now_iso()]
        if progress is not None:
            fields.append("progress = ?")
            params.append(max(0.0, min(100.0, progress)))
        if output_path is not None:
            fields.append("output_path = ?")
            params.append(output_path)
        if error_message is not None:
            fields.append("error_message = ?")
            params.append(error_message)
        elif status != "failed":
            fields.append("error_message = NULL")

        with self._connect() as conn:
            if status_message is not None:
                row = conn.execute(
                    "SELECT config_json FROM jobs WHERE id = ?", (job_id,)
                ).fetchone()
                cfg = json.loads(row["config_json"] or "{}") if row else {}
                cfg["status_message"] = status_message
                fields.append("config_json = ?")
                params.append(json.dumps(cfg))

            params.append(job_id)
            conn.execute(
                f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?",
                tuple(params),
            )

    def update_job_source_language(self, job_id: str, source_language: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET source_language = ?, updated_at = ? WHERE id = ?",
                (source_language, utc_now_iso(), job_id),
            )

    def recover_interrupted_jobs(self) -> list[JobRecord]:
        """
        Mark any jobs left in an active/running state from a previous interrupted
        session as 'paused' so the UI displays a one-click Resume Job button.
        """
        terminal_or_idle = ("completed", "failed", "paused", "ready_for_dub")
        placeholders = ",".join("?" for _ in terminal_or_idle)
        now = utc_now_iso()
        recovered: list[JobRecord] = []
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM jobs WHERE status NOT IN ({placeholders})",
                terminal_or_idle,
            ).fetchall()
            for row in rows:
                cfg = json.loads(row["config_json"] or "{}")
                cfg["status_message"] = (
                    f"Interrupted during '{row['status']}' — click Resume Job to continue."
                )
                conn.execute(
                    "UPDATE jobs SET status = 'paused', config_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(cfg), now, row["id"]),
                )
                updated_row = conn.execute(
                    "SELECT * FROM jobs WHERE id = ?", (row["id"],)
                ).fetchone()
                if updated_row:
                    recovered.append(self._row_to_job(updated_row))
        return recovered

    def delete_job(self, job_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Chunks
    # ------------------------------------------------------------------
    def upsert_chunk(self, chunk: ChunkRecord) -> ChunkRecord:
        chunk.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    job_id, chunk_index, start_sec, end_sec, duration_sec,
                    video_path, audio_path, dialogue_stem_path, music_stem_path,
                    effects_stem_path, dubbed_audio_path, rendered_video_path,
                    status, bypass_stem_sep, speech_ratio, music_ratio,
                    singing_locked_sec, checkpoint_stage, metadata_json,
                    error_message, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, chunk_index) DO UPDATE SET
                    start_sec = excluded.start_sec,
                    end_sec = excluded.end_sec,
                    duration_sec = excluded.duration_sec,
                    video_path = excluded.video_path,
                    audio_path = COALESCE(excluded.audio_path, chunks.audio_path),
                    dialogue_stem_path = COALESCE(excluded.dialogue_stem_path, chunks.dialogue_stem_path),
                    music_stem_path = COALESCE(excluded.music_stem_path, chunks.music_stem_path),
                    effects_stem_path = COALESCE(excluded.effects_stem_path, chunks.effects_stem_path),
                    dubbed_audio_path = COALESCE(excluded.dubbed_audio_path, chunks.dubbed_audio_path),
                    rendered_video_path = COALESCE(excluded.rendered_video_path, chunks.rendered_video_path),
                    status = excluded.status,
                    bypass_stem_sep = excluded.bypass_stem_sep,
                    speech_ratio = excluded.speech_ratio,
                    music_ratio = excluded.music_ratio,
                    singing_locked_sec = excluded.singing_locked_sec,
                    checkpoint_stage = excluded.checkpoint_stage,
                    metadata_json = excluded.metadata_json,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    chunk.job_id,
                    chunk.chunk_index,
                    chunk.start_sec,
                    chunk.end_sec,
                    chunk.duration_sec,
                    chunk.video_path,
                    chunk.audio_path,
                    chunk.dialogue_stem_path,
                    chunk.music_stem_path,
                    chunk.effects_stem_path,
                    chunk.dubbed_audio_path,
                    chunk.rendered_video_path,
                    chunk.status,
                    int(chunk.bypass_stem_sep),
                    chunk.speech_ratio,
                    chunk.music_ratio,
                    chunk.singing_locked_sec,
                    chunk.checkpoint_stage,
                    json.dumps(chunk.metadata),
                    chunk.error_message,
                    chunk.updated_at,
                ),
            )
            row = conn.execute(
                "SELECT id FROM chunks WHERE job_id = ? AND chunk_index = ?",
                (chunk.job_id, chunk.chunk_index),
            ).fetchone()
            if row:
                chunk.id = int(row["id"])
        return chunk

    def get_chunks(self, job_id: str) -> list[ChunkRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE job_id = ? ORDER BY chunk_index ASC",
                (job_id,),
            ).fetchall()
            return [self._row_to_chunk(row) for row in rows]

    def get_chunk(self, job_id: str, chunk_index: int) -> ChunkRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chunks WHERE job_id = ? AND chunk_index = ?",
                (job_id, chunk_index),
            ).fetchone()
            return self._row_to_chunk(row) if row else None

    def get_resumable_chunks(
        self, job_id: str, target_stage: str
    ) -> list[ChunkRecord]:
        """Return chunks that have not yet reached target_stage or previously failed."""
        target_rank = CHUNK_STAGE_ORDER.get(target_stage, 0)
        chunks = self.get_chunks(job_id)
        return [
            chunk
            for chunk in chunks
            if chunk.status == "failed"
            or CHUNK_STAGE_ORDER.get(chunk.checkpoint_stage, 0) < target_rank
        ]

    # ------------------------------------------------------------------
    # Speakers
    # ------------------------------------------------------------------
    def replace_speakers(
        self, job_id: str, speakers: list[SpeakerRecord]
    ) -> list[SpeakerRecord]:
        with self._connect() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute("DELETE FROM speakers WHERE job_id = ?", (job_id,))
                for spk in speakers:
                    spk.created_at = spk.created_at or utc_now_iso()
                    cursor = conn.execute(
                        """
                        INSERT INTO speakers (
                            job_id, speaker_label, display_name, ref_wav_path,
                            ref_start_sec, ref_end_sec, snr_db, total_speaking_sec,
                            pitch_median_hz, gender, timbre_profile, age_band, casting_mode,
                            casting_artist_id, casting_artist_name, commercial_safe, embedding_json,
                            voice_override_path, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            spk.job_id,
                            spk.speaker_label,
                            spk.display_name,
                            spk.ref_wav_path,
                            spk.ref_start_sec,
                            spk.ref_end_sec,
                            spk.snr_db,
                            spk.total_speaking_sec,
                            spk.pitch_median_hz,
                            spk.gender,
                            spk.timbre_profile,
                            spk.age_band,
                            spk.casting_mode,
                            spk.casting_artist_id,
                            spk.casting_artist_name,
                            int(bool(spk.commercial_safe)),
                            json.dumps(spk.embedding),
                            spk.voice_override_path,
                            spk.created_at,
                        ),
                    )
                    spk.id = cursor.lastrowid
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return speakers

    def update_speaker_casting(
        self,
        job_id: str,
        speaker_label: str,
        casting_mode: str,
        casting_artist_id: str | None,
        casting_artist_name: str,
        commercial_safe: bool | None = None,
    ) -> SpeakerRecord | None:
        with self._connect() as conn:
            if commercial_safe is None:
                conn.execute(
                    """
                    UPDATE speakers
                    SET casting_mode = ?, casting_artist_id = ?, casting_artist_name = ?
                    WHERE job_id = ? AND speaker_label = ?
                    """,
                    (casting_mode, casting_artist_id, casting_artist_name, job_id, speaker_label),
                )
            else:
                conn.execute(
                    """
                    UPDATE speakers
                    SET casting_mode = ?, casting_artist_id = ?, casting_artist_name = ?, commercial_safe = ?
                    WHERE job_id = ? AND speaker_label = ?
                    """,
                    (
                        casting_mode,
                        casting_artist_id,
                        casting_artist_name,
                        int(bool(commercial_safe)),
                        job_id,
                        speaker_label,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM speakers WHERE job_id = ? AND speaker_label = ?",
                (job_id, speaker_label),
            ).fetchone()
            conn.commit()
            return self._row_to_speaker(row) if row is not None else None

    def get_speakers(self, job_id: str) -> list[SpeakerRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM speakers WHERE job_id = ? ORDER BY speaker_label ASC",
                (job_id,),
            ).fetchall()
            return [self._row_to_speaker(row) for row in rows]

    # ------------------------------------------------------------------
    # Segments
    # ------------------------------------------------------------------
    def replace_chunk_segments(
        self, job_id: str, chunk_index: int, segments: list[SegmentRecord]
    ) -> list[SegmentRecord]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute(
                    "DELETE FROM segments WHERE job_id = ? AND chunk_index = ?",
                    (job_id, chunk_index),
                )
                for seg in segments:
                    seg.updated_at = now
                    conn.execute(
                        """
                        INSERT INTO segments (
                            id, job_id, chunk_index, segment_index, speaker_label,
                            start_sec, end_sec, chunk_start_sec, chunk_end_sec,
                            segment_type, skip_dub, lock_reason, confidence,
                            source_text, translated_text, syllable_budget,
                            atempo_factor, tts_audio_path, has_visible_face,
                            lipsync_applied, detected_lang, emotion, intensity,
                            source_rms_db, speaking_rate, gender, delivery_style,
                            status, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            seg.id,
                            seg.job_id,
                            seg.chunk_index,
                            seg.segment_index,
                            seg.speaker_label,
                            seg.start_sec,
                            seg.end_sec,
                            seg.chunk_start_sec,
                            seg.chunk_end_sec,
                            seg.segment_type,
                            int(seg.skip_dub),
                            seg.lock_reason,
                            seg.confidence,
                            seg.source_text,
                            seg.translated_text,
                            seg.syllable_budget,
                            seg.atempo_factor,
                            seg.tts_audio_path,
                            int(seg.has_visible_face),
                            int(seg.lipsync_applied),
                            seg.detected_lang,
                            seg.emotion,
                            float(seg.intensity),
                            float(seg.source_rms_db),
                            float(seg.speaking_rate),
                            seg.gender,
                            seg.delivery_style,
                            seg.status,
                            seg.updated_at,
                        ),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return segments

    def update_segment_speaker(self, segment_id: str, speaker_label: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE segments SET speaker_label = ?, updated_at = ? WHERE id = ?",
                (speaker_label, utc_now_iso(), segment_id),
            )

    def bulk_update_segment_speakers(
        self, updates: list[tuple[str, str]]
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN")
            try:
                conn.executemany(
                    "UPDATE segments SET speaker_label = ?, updated_at = ? WHERE id = ?",
                    [(speaker, now, seg_id) for seg_id, speaker in updates],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_segments(
        self,
        job_id: str,
        chunk_index: int | None = None,
        segment_type: str | None = None,
    ) -> list[SegmentRecord]:
        clauses = ["job_id = ?"]
        params: list[Any] = [job_id]
        if chunk_index is not None:
            clauses.append("chunk_index = ?")
            params.append(chunk_index)
        if segment_type is not None:
            clauses.append("segment_type = ?")
            params.append(segment_type)
        where_sql = " AND ".join(clauses)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM segments
                WHERE {where_sql}
                ORDER BY chunk_index ASC, segment_index ASC
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_segment(row) for row in rows]

    def get_segment(self, segment_id: str) -> SegmentRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM segments WHERE id = ?", (segment_id,)
            ).fetchone()
            return self._row_to_segment(row) if row else None

    def update_segment_edit(
        self,
        segment_id: str,
        translated_text: str | None = None,
        speaker_label: str | None = None,
        atempo_factor: float | None = None,
        emotion: str | None = None,
        intensity: float | None = None,
        gender: str | None = None,
        delivery_style: str | None = None,
        status: str = "edited",
    ) -> SegmentRecord | None:
        fields = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, utc_now_iso()]
        if translated_text is not None:
            fields.append("translated_text = ?")
            params.append(translated_text)
        if speaker_label is not None:
            fields.append("speaker_label = ?")
            params.append(speaker_label)
        if atempo_factor is not None:
            fields.append("atempo_factor = ?")
            params.append(atempo_factor)
        if emotion is not None:
            fields.append("emotion = ?")
            params.append(emotion)
        if intensity is not None:
            fields.append("intensity = ?")
            params.append(float(intensity))
        if gender is not None:
            fields.append("gender = ?")
            params.append(gender)
        if delivery_style is not None:
            fields.append("delivery_style = ?")
            params.append(delivery_style)
        params.append(segment_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE segments SET {', '.join(fields)} WHERE id = ?",
                tuple(params),
            )
        return self.get_segment(segment_id)

    # ------------------------------------------------------------------
    # Row mappers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            id=row["id"],
            source_path=row["source_path"],
            source_language=row["source_language"],
            target_language=row["target_language"],
            status=row["status"],
            progress=float(row["progress"]),
            duration_sec=float(row["duration_sec"]),
            width=int(row["width"]),
            height=int(row["height"]),
            fps=float(row["fps"]),
            audio_sample_rate=int(row["audio_sample_rate"]),
            has_video=bool(row["has_video"]),
            output_path=row["output_path"],
            workspace_dir=row["workspace_dir"],
            config=json.loads(row["config_json"] or "{}"),
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            id=int(row["id"]),
            job_id=row["job_id"],
            chunk_index=int(row["chunk_index"]),
            start_sec=float(row["start_sec"]),
            end_sec=float(row["end_sec"]),
            duration_sec=float(row["duration_sec"]),
            video_path=row["video_path"],
            audio_path=row["audio_path"],
            dialogue_stem_path=row["dialogue_stem_path"],
            music_stem_path=row["music_stem_path"],
            effects_stem_path=row["effects_stem_path"],
            dubbed_audio_path=row["dubbed_audio_path"],
            rendered_video_path=row["rendered_video_path"],
            status=row["status"],
            bypass_stem_sep=bool(row["bypass_stem_sep"]),
            speech_ratio=float(row["speech_ratio"]),
            music_ratio=float(row["music_ratio"]),
            singing_locked_sec=float(row["singing_locked_sec"]),
            checkpoint_stage=row["checkpoint_stage"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            error_message=row["error_message"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_speaker(row: sqlite3.Row) -> SpeakerRecord:
        return SpeakerRecord(
            id=int(row["id"]),
            job_id=row["job_id"],
            speaker_label=row["speaker_label"],
            display_name=row["display_name"],
            ref_wav_path=row["ref_wav_path"],
            ref_start_sec=float(row["ref_start_sec"]),
            ref_end_sec=float(row["ref_end_sec"]),
            snr_db=float(row["snr_db"]),
            total_speaking_sec=float(row["total_speaking_sec"]),
            pitch_median_hz=float(row["pitch_median_hz"]),
            gender=(
                str(row["gender"])
                if "gender" in row.keys() and row["gender"]
                else "unknown"
            ),
            timbre_profile=(
                str(row["timbre_profile"])
                if "timbre_profile" in row.keys() and row["timbre_profile"]
                else "young_lead"
            ),
            age_band=(
                str(row["age_band"])
                if "age_band" in row.keys() and row["age_band"]
                else "young_adult"
            ),
            casting_mode=(
                str(row["casting_mode"])
                if "casting_mode" in row.keys() and row["casting_mode"]
                else "actor_clone"
            ),
            casting_artist_id=(
                row["casting_artist_id"]
                if "casting_artist_id" in row.keys()
                else None
            ),
            casting_artist_name=(
                str(row["casting_artist_name"])
                if "casting_artist_name" in row.keys() and row["casting_artist_name"]
                else ""
            ),
            commercial_safe=(
                bool(row["commercial_safe"])
                if "commercial_safe" in row.keys() and row["commercial_safe"] is not None
                else True
            ),
            embedding=json.loads(row["embedding_json"] or "[]"),
            voice_override_path=row["voice_override_path"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_segment(row: sqlite3.Row) -> SegmentRecord:
        return SegmentRecord(
            id=row["id"],
            job_id=row["job_id"],
            chunk_index=int(row["chunk_index"]),
            segment_index=int(row["segment_index"]),
            speaker_label=row["speaker_label"],
            start_sec=float(row["start_sec"]),
            end_sec=float(row["end_sec"]),
            chunk_start_sec=float(row["chunk_start_sec"]),
            chunk_end_sec=float(row["chunk_end_sec"]),
            segment_type=row["segment_type"],
            skip_dub=bool(row["skip_dub"]),
            lock_reason=row["lock_reason"],
            confidence=float(row["confidence"]),
            source_text=row["source_text"],
            translated_text=row["translated_text"],
            syllable_budget=int(row["syllable_budget"]),
            atempo_factor=float(row["atempo_factor"]),
            tts_audio_path=row["tts_audio_path"],
            has_visible_face=bool(row["has_visible_face"]),
            lipsync_applied=bool(row["lipsync_applied"]),
            detected_lang=(
                str(row["detected_lang"])
                if "detected_lang" in row.keys() and row["detected_lang"]
                else ""
            ),
            emotion=(
                str(row["emotion"])
                if "emotion" in row.keys() and row["emotion"]
                else "neutral"
            ),
            intensity=(
                float(row["intensity"])
                if "intensity" in row.keys() and row["intensity"] is not None
                else 0.55
            ),
            source_rms_db=(
                float(row["source_rms_db"])
                if "source_rms_db" in row.keys() and row["source_rms_db"] is not None
                else -18.0
            ),
            speaking_rate=(
                float(row["speaking_rate"])
                if "speaking_rate" in row.keys() and row["speaking_rate"] is not None
                else 1.0
            ),
            gender=(
                str(row["gender"])
                if "gender" in row.keys() and row["gender"]
                else "male"
            ),
            delivery_style=(
                str(row["delivery_style"])
                if "delivery_style" in row.keys() and row["delivery_style"]
                else ""
            ),
            status=row["status"],
            updated_at=row["updated_at"],
        )
