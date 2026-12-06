"""Automated Milestone 1 end-to-end verification script (Windows PowerShell compatible).

Generates a synthetic 45-second video (spoken dialogue + stereo BGM + action SFX +
simulated singing section), runs SceneAwareChunker, ThreeGateStemSeparator,
SpeakerBankBuilder, SQLite WAL persistence/resume checks, lossless concatenation,
and FastAPI endpoint contract tests.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

# Ensure repository root is importable when run as `python scripts/verify_milestone1.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.chunker import SceneAwareChunker  # noqa: E402
from engine.core.media_utils import probe_media, run_media_cmd, write_wav_pcm16  # noqa: E402
from engine.core.speaker_bank import SpeakerBankBuilder  # noqa: E402
from engine.core.stem_separator import ThreeGateStemSeparator  # noqa: E402
from engine.db.database import DatabaseManager, JobRecord  # noqa: E402
from engine.main import create_app  # noqa: E402


def _synthesize_speech_phrase(
    duration_sec: float,
    sr: int,
    base_f0_hz: float,
    rng: np.random.Generator,
    formant_shift: float = 1.0,
) -> np.ndarray:
    """Synthesize realistic center-panned syllabic spoken dialogue with formants and pauses."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Rapid speech intonation glide + micro-jitter
    f0 = (
        base_f0_hz
        + 22.0 * np.sin(2.0 * np.pi * 1.1 * t)
        + 14.0 * np.sin(2.0 * np.pi * 2.7 * t)
    )
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    glottal = (
        0.55 * np.sin(phase)
        + 0.35 * np.sin(2.0 * phase)
        + 0.22 * np.sin(3.0 * phase)
        + 0.14 * np.sin(4.0 * phase)
        + 0.08 * np.sin(5.0 * phase)
    )

    # Syllabic cadence (~4.5 syllables/sec) with periodic inter-word pauses
    syllable_env = np.maximum(0.0, np.sin(2.0 * np.pi * 2.25 * t)) ** 0.7
    word_gate = ((np.sin(2.0 * np.pi * 0.45 * t) + 0.35) > 0.0).astype(np.float32)
    env = syllable_env * word_gate

    # Add light unvoiced consonant bursts at syllable attacks
    consonants = rng.normal(0.0, 0.05, size=n).astype(np.float32) * (
        (syllable_env > 0.05) & (syllable_env < 0.35)
    )

    raw = (glottal * env + consonants).astype(np.float32)

    # Vocal tract formants shifted per speaker timbre
    f1_lo, f1_hi = 340.0 * formant_shift, 780.0 * formant_shift
    f2_lo, f2_hi = 1100.0 * formant_shift, 2050.0 * formant_shift
    sos_f1 = signal.butter(2, [f1_lo, f1_hi], btype="bandpass", fs=sr, output="sos")
    sos_f2 = signal.butter(2, [f2_lo, f2_hi], btype="bandpass", fs=sr, output="sos")
    formant = 0.65 * signal.sosfilt(sos_f1, raw) + 0.45 * signal.sosfilt(sos_f2, raw)
    peak = float(np.max(np.abs(formant))) + 1e-9
    return (0.58 * formant / peak).astype(np.float32)


def _synthesize_singing_phrase(duration_sec: float, sr: int) -> np.ndarray:
    """Synthesize sustained melodic singing with vibrato and legato sustain."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Held notes (~1.8s-2.2s per note) with 5.5 Hz pitch vibrato
    notes = [329.63, 392.00, 440.00, 392.00]  # E4, G4, A4, G4
    note_len = max(1, n // len(notes))
    f0 = np.zeros(n, dtype=np.float32)
    env = np.ones(n, dtype=np.float32)
    for idx, freq in enumerate(notes):
        s = idx * note_len
        e = n if idx == len(notes) - 1 else (idx + 1) * note_len
        seg_t = t[s:e] - t[s]
        f0[s:e] = freq + 6.5 * np.sin(2.0 * np.pi * 5.5 * seg_t)
        # Smooth legato crossfade at note boundaries only
        ramp = min(int(0.06 * sr), (e - s) // 4)
        if ramp > 0:
            env[s : s + ramp] = np.linspace(0.75, 1.0, ramp)
            env[e - ramp : e] = np.linspace(1.0, 0.75, ramp)

    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    singing = (
        0.52 * np.sin(phase)
        + 0.34 * np.sin(2.0 * phase)
        + 0.22 * np.sin(3.0 * phase)
        + 0.12 * np.sin(4.0 * phase)
    ) * env
    return (0.48 * singing / (np.max(np.abs(singing)) + 1e-9)).astype(np.float32)


def _generate_synthetic_45s_media(
    work_dir: Path, ffmpeg_bin: str
) -> tuple[Path, Path]:
    """Create synthetic 45s multi-scene MP4 + clean 10s podcast WAV."""
    sr = 44100
    total_sec = 45.0
    n_total = int(total_sec * sr)
    t = np.arange(n_total, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(42)

    # Stereo background music bed (sub-bass + wide stereo chords)
    bass = 0.08 * np.sin(2.0 * np.pi * 73.42 * t)
    pad_l = 0.07 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * np.sin(2.0 * np.pi * 329.63 * t)
    pad_r = 0.07 * np.sin(2.0 * np.pi * 261.63 * t + 0.8) + 0.05 * np.sin(2.0 * np.pi * 392.0 * t + 1.2)
    stereo = np.stack([bass + pad_l, bass + pad_r], axis=1).astype(np.float32)

    # Boost music in pure music intro (0-2s), singing section (17-26s), and outro (41-45s)
    music_gain = np.ones(n_total, dtype=np.float32) * 0.65
    music_gain[: int(2.0 * sr)] = 2.4
    music_gain[int(17.0 * sr) : int(26.0 * sr)] = 1.9
    music_gain[int(26.0 * sr) : int(29.0 * sr)] = 0.30
    music_gain[int(41.0 * sr) :] = 2.4
    stereo *= music_gain[:, np.newaxis]

    # Spoken Dialogue A (2.0s - 13.8s, Speaker 0 pitch ~125 Hz)
    s_a = int(2.0 * sr)
    dlg_a = _synthesize_speech_phrase(11.8, sr, base_f0_hz=125.0, rng=rng)
    stereo[s_a : s_a + len(dlg_a), 0] += dlg_a
    stereo[s_a : s_a + len(dlg_a), 1] += dlg_a

    # Action / Fight SFX bursts (14.2s - 16.8s)
    for hit_sec in (14.3, 15.0, 15.8, 16.4):
        idx = int(hit_sec * sr)
        hit_len = int(0.32 * sr)
        ht = np.arange(hit_len, dtype=np.float32) / float(sr)
        impact = (
            rng.normal(0.0, 0.55, size=hit_len) * np.exp(-16.0 * ht)
            + 0.45 * np.sin(2.0 * np.pi * 65.0 * ht) * np.exp(-10.0 * ht)
        ).astype(np.float32)
        stereo[idx : idx + hit_len, 0] += impact
        stereo[idx : idx + hit_len, 1] += 0.85 * impact

    # Simulated Singing Section (17.2s - 25.8s)
    s_sing = int(17.2 * sr)
    sing = _synthesize_singing_phrase(8.6, sr)
    stereo[s_sing : s_sing + len(sing), 0] += sing
    stereo[s_sing : s_sing + len(sing), 1] += sing

    # Spoken Dialogue B (29.2s - 40.8s, Speaker 1 pitch ~220 Hz, shifted formants)
    s_b = int(29.2 * sr)
    dlg_b = _synthesize_speech_phrase(11.6, sr, base_f0_hz=220.0, rng=rng, formant_shift=1.35)
    stereo[s_b : s_b + len(dlg_b), 0] += dlg_b
    stereo[s_b : s_b + len(dlg_b), 1] += dlg_b

    stereo = np.clip(stereo, -0.95, 0.95)
    mix_wav = work_dir / "synthetic_45s_audio.wav"
    write_wav_pcm16(mix_wav, stereo, sr)

    # Clean 10s speech podcast WAV (for Gate 1 clean-speech bypass check)
    clean_speech = _synthesize_speech_phrase(10.0, sr, base_f0_hz=138.0, rng=rng)
    clean_wav = work_dir / "clean_podcast.wav"
    write_wav_pcm16(clean_wav, np.stack([clean_speech, clean_speech], axis=1), sr)

    # Render 45s MP4 with 3 distinct visual scenes (cuts at 15s and 30s) & 1s keyframes
    video_out = work_dir / "synthetic_45s.mp4"
    filter_complex = (
        "color=c=#1e3a8a:s=640x360:d=15:r=24[v0];"
        "color=c=#b45309:s=640x360:d=15:r=24[v1];"
        "color=c=#065f46:s=640x360:d=15:r=24[v2];"
        "[v0][v1][v2]concat=n=3:v=1:a=0,format=yuv420p[v]"
    )
    run_media_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(mix_wav),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "0:a",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "24",
            "-keyint_min",
            "24",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(video_out),
        ]
    )
    return video_out, clean_wav


def main() -> int:
    print("=== DubForge Milestone 1 End-to-End Verification ===")
    with tempfile.TemporaryDirectory(prefix="dubforge_m1_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        workspace_dir = tmp_dir / "workspace"
        db_path = workspace_dir / "dubforge_verify.sqlite"

        settings = DubForgeSettings(
            workspace_dir=workspace_dir,
            models_dir=REPO_ROOT / "models",
            db_path=db_path,
            target_chunk_min_sec=12.0,
            target_chunk_max_sec=20.0,
        )
        settings.ensure_directories()

        # 1. Generate synthetic 45s test video & clean podcast WAV
        print("[1/7] Generating synthetic 45s test video (Dialogue + BGM + SFX + Singing)...")
        test_video, clean_wav = _generate_synthetic_45s_media(tmp_dir, settings.ffmpeg_bin)
        info = probe_media(test_video, settings.ffprobe_bin)
        assert 44.0 <= info.duration_sec <= 46.0, f"Unexpected duration: {info.duration_sec}"
        print(f"      Generated {test_video.name} ({info.width}x{info.height}, {info.duration_sec:.2f}s)")

        # 2. Initialize SQLite WAL database & create job
        print("[2/7] Verifying SQLite WAL mode & job persistence...")
        db = DatabaseManager(db_path)
        journal_mode = db.get_journal_mode()
        assert journal_mode == "wal", f"Expected SQLite WAL mode, got '{journal_mode}'"

        job_id = "m1_verify_job"
        job_ws = workspace_dir / job_id
        job_ws.mkdir(parents=True, exist_ok=True)
        db.create_job(
            JobRecord(
                id=job_id,
                source_path=str(test_video),
                source_language="en",
                target_language="hi",
                status="queued",
                progress=0.0,
                duration_sec=info.duration_sec,
                width=info.width,
                height=info.height,
                fps=info.fps,
                audio_sample_rate=info.audio_sample_rate,
                has_video=True,
                output_path=str(job_ws / "dubbed_output.mp4"),
                workspace_dir=str(job_ws),
            )
        )

        # 3. Run lossless scene-aware chunker
        print("[3/7] Running SceneAwareChunker (-c:v copy lossless splitting)...")
        chunker = SceneAwareChunker(settings)
        _, chunks = chunker.chunk_video(
            job_id=job_id,
            source_path=test_video,
            job_workspace=job_ws,
            db=db,
            min_chunk_sec=12.0,
            max_chunk_sec=20.0,
        )
        assert len(chunks) >= 2, f"Expected >=2 chunks for 45s test, got {len(chunks)}"
        total_chunk_dur = sum(c.duration_sec for c in chunks)
        assert abs(total_chunk_dur - info.duration_sec) <= 0.5, (
            f"Chunk duration drift: sum={total_chunk_dur:.2f} vs src={info.duration_sec:.2f}"
        )
        for c in chunks:
            assert Path(c.video_path).exists(), f"Missing chunk file: {c.video_path}"
            assert c.checkpoint_stage == "chunked"
            print(
                f"      Chunk {c.chunk_index}: {c.start_sec:.2f}s -> {c.end_sec:.2f}s "
                f"({c.duration_sec:.2f}s, reason={c.metadata.get('split_reason')})"
            )

        # 4. Verify Gate 1 Clean-Speech Auto-Bypass + Gate 2 & 3 on every chunk
        print("[4/7] Running ThreeGateStemSeparator (Gate 1 bypass, Gate 2 stems, Gate 3 lock)...")
        separator = ThreeGateStemSeparator(settings)

        from engine.core.media_utils import read_wav_float32  # local check

        clean_pcm, clean_sr = read_wav_float32(clean_wav)
        clean_report = separator.detect_clean_speech(clean_pcm, clean_sr)
        assert clean_report.is_clean_speech, (
            f"Gate 1 should bypass clean speech podcast, got: {clean_report}"
        )
        print(
            f"      Gate 1 Clean-Speech Check: bypassed={clean_report.is_clean_speech} "
            f"(conf={clean_report.confidence}, pause_floor={clean_report.pause_floor_db}dB)"
        )

        for chunk in chunks:
            res = separator.process_chunk(job_id, chunk, job_ws, db)
            assert not res.bypassed_separation, (
                f"Chunk {chunk.chunk_index} contains BGM/music and must NOT bypass Gate 2"
            )
            assert res.dialogue_stem_path.exists()
            assert res.music_stem_path.exists()
            assert res.effects_stem_path.exists()
            print(
                f"      Chunk {chunk.chunk_index} separated ({res.separation_backend}): "
                f"speech_ratio={res.speech_ratio:.2f}, music_ratio={res.music_ratio:.2f}, "
                f"singing_locked={res.singing_locked_sec:.2f}s, segments={len(res.segments)}"
            )

        # Verify dialogue timestamps vs locked music/singing/SFX timestamps
        all_segments = db.get_segments(job_id)
        dialogue_segs = [s for s in all_segments if not s.skip_dub]
        locked_segs = [s for s in all_segments if s.skip_dub]
        assert len(dialogue_segs) >= 2, f"Expected >=2 dialogue segments, got {len(dialogue_segs)}"
        assert len(locked_segs) >= 2, f"Expected >=2 locked non-dialogue segments, got {len(locked_segs)}"

        # Check spoken dialogue coverage (~2-14s and ~29-41s)
        dlg_over_speech_a = sum(
            max(0.0, min(s.end_sec, 13.8) - max(s.start_sec, 2.0)) for s in dialogue_segs
        )
        dlg_over_speech_b = sum(
            max(0.0, min(s.end_sec, 40.8) - max(s.start_sec, 29.2)) for s in dialogue_segs
        )
        assert dlg_over_speech_a >= 5.0, f"Dialogue A isolation too low: {dlg_over_speech_a:.2f}s"
        assert dlg_over_speech_b >= 5.0, f"Dialogue B isolation too low: {dlg_over_speech_b:.2f}s"

        # Check singing/music section (17.2s - 25.8s) is locked and NOT mistakenly flagged for dubbing
        dubbed_over_singing = sum(
            max(0.0, min(s.end_sec, 25.8) - max(s.start_sec, 17.2)) for s in dialogue_segs
        )
        locked_over_singing = sum(
            max(0.0, min(s.end_sec, 25.8) - max(s.start_sec, 17.2)) for s in locked_segs
        )
        assert locked_over_singing >= 5.5, (
            f"Expected singing section (17.2-25.8s) locked, locked={locked_over_singing:.2f}s"
        )
        assert dubbed_over_singing <= 2.0, (
            f"Singing section leaked into dialogue dubs: {dubbed_over_singing:.2f}s"
        )
        print(
            f"      Gate 3 Isolation Verified: DialogueA={dlg_over_speech_a:.2f}s, "
            f"DialogueB={dlg_over_speech_b:.2f}s, SingingLocked={locked_over_singing:.2f}s "
            f"(leak={dubbed_over_singing:.2f}s)"
        )

        # 5. Global Speaker Bank scan
        print("[5/7] Running SpeakerBankBuilder (global clustering + <=8s ref WAV)...")
        speaker_builder = SpeakerBankBuilder(settings)
        updated_chunks = db.get_chunks(job_id)
        speakers, speakers_json_path = speaker_builder.build_speaker_bank(
            job_id=job_id,
            chunks=updated_chunks,
            job_workspace=job_ws,
            db=db,
        )
        assert speakers_json_path.exists()
        speakers_data = json.loads(speakers_json_path.read_text(encoding="utf-8"))
        assert len(speakers) >= 1 and len(speakers_data["speakers"]) == len(speakers)
        for spk in speakers:
            assert Path(spk.ref_wav_path).exists(), f"Missing speaker ref WAV: {spk.ref_wav_path}"
            print(
                f"      {spk.speaker_label}: speaking={spk.total_speaking_sec:.2f}s, "
                f"pitch={spk.pitch_median_hz:.1f}Hz, snr={spk.snr_db:.1f}dB, "
                f"ref={Path(spk.ref_wav_path).name}"
            )

        # 6. Crash-proof SQLite resume + lossless chunk concatenation check
        print("[6/7] Verifying SQLite checkpoint resume & lossless chunk concatenation...")
        resumable = db.get_resumable_chunks(job_id, "separated")
        assert len(resumable) == 0, f"Expected 0 resumable chunks after separation, got {len(resumable)}"
        _, resumed_chunks = chunker.chunk_video(job_id, test_video, job_ws, db, 12.0, 20.0)
        assert len(resumed_chunks) == len(chunks)

        reassembled = job_ws / "reassembled_45s.mp4"
        chunker.concatenate_chunks([Path(c.video_path) for c in resumed_chunks], reassembled)
        re_info = probe_media(reassembled, settings.ffprobe_bin)
        assert abs(re_info.duration_sec - info.duration_sec) <= 0.5
        print(f"      Lossless reassembly OK ({re_info.duration_sec:.2f}s)")

        # 7. FastAPI REST API + lock protection verification
        print("[7/7] Verifying FastAPI endpoints & locked-segment protection...")
        app = create_app(settings)
        with TestClient(app) as client:
            r_health = client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["sqlite_journal_mode"] == "wal"

            r_status = client.get(f"/jobs/{job_id}/status")
            assert r_status.status_code == 200
            status_body = r_status.json()
            assert len(status_body["chunks"]) == len(chunks)
            assert len(status_body["speakers"]) == len(speakers)
            assert len(status_body["segments"]) == len(all_segments)

            r_preview = client.get(f"/jobs/{job_id}/chunks/0/preview")
            assert r_preview.status_code == 200
            assert len(r_preview.content) > 1000

            locked_id = locked_segs[0].id
            r_locked = client.post(
                f"/segments/{locked_id}/regenerate",
                json={"translated_text": "Should be rejected"},
            )
            assert r_locked.status_code == 409, (
                f"Expected 409 Conflict when regenerating locked segment, got {r_locked.status_code}"
            )

            dlg_id = dialogue_segs[0].id
            r_edit = client.post(
                f"/segments/{dlg_id}/regenerate",
                json={"translated_text": "नमस्ते दुनिया", "atempo_factor": 1.02},
            )
            assert r_edit.status_code == 200
            assert r_edit.json()["segment"]["translated_text"] == "नमस्ते दुनिया"

    print("=== ALL MILESTONE 1 VERIFICATION CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
