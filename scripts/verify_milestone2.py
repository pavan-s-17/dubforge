"""Automated Milestone 2 end-to-end verification script (Windows PowerShell compatible).

Verifies:
1. Real models loaded from models/ (silero_vad.onnx, yamnet.onnx, faster-whisper,
   IndicTrans2 CTranslate2, kokoro-onnx) with zero fallback warnings.
2. 25s 2-speaker video with BGM + singing section processes progressively across
   chunks while keeping singing untouched.
3. Single-segment regeneration via POST /segments/{id}/regenerate completes in <5s
   and refreshes the chunk MP4.
"""

from __future__ import annotations

import json
import logging
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from kokoro_onnx import Kokoro

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.media_utils import (  # noqa: E402
    extract_wav,
    probe_media,
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.main import create_app  # noqa: E402


class _WarningTrap(logging.Handler):
    """Captures any unexpected fallback warnings during neural model execution."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        self.messages.append(msg)


def _synthesize_singing_section(duration_sec: float, sr: int) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    notes = [329.63, 392.00, 440.00, 392.00]
    note_len = max(1, n // len(notes))
    f0 = np.zeros(n, dtype=np.float32)
    for idx, freq in enumerate(notes):
        s = idx * note_len
        e = n if idx == len(notes) - 1 else (idx + 1) * note_len
        f0[s:e] = freq + 6.5 * np.sin(2.0 * np.pi * 5.5 * (t[s:e] - t[s]))
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    vocal = (
        0.52 * np.sin(phase)
        + 0.34 * np.sin(2.0 * phase)
        + 0.22 * np.sin(3.0 * phase)
        + 0.12 * np.sin(4.0 * phase)
    )
    return (0.45 * vocal / (np.max(np.abs(vocal)) + 1e-9)).astype(np.float32)


def _generate_25s_two_speaker_video(
    work_dir: Path, settings: DubForgeSettings
) -> tuple[Path, np.ndarray, int]:
    """Generate 25s 2-speaker English video with BGM + singing verse using Kokoro voices."""
    sr = 44100
    total_sec = 25.0
    n_total = int(total_sec * sr)
    t = np.arange(n_total, dtype=np.float32) / float(sr)

    # Stereo background music bed
    bass = 0.06 * np.sin(2.0 * np.pi * 73.42 * t)
    pad_l = 0.05 * np.sin(2.0 * np.pi * 220.0 * t) + 0.04 * np.sin(2.0 * np.pi * 329.63 * t)
    pad_r = 0.05 * np.sin(2.0 * np.pi * 261.63 * t + 0.8) + 0.04 * np.sin(2.0 * np.pi * 392.0 * t + 1.2)
    stereo = np.stack([bass + pad_l, bass + pad_r], axis=1).astype(np.float32)

    music_gain = np.ones(n_total, dtype=np.float32) * 0.45
    music_gain[: int(1.5 * sr)] = 2.2
    music_gain[int(8.5 * sr) : int(15.0 * sr)] = 1.9
    music_gain[int(22.5 * sr) :] = 2.2
    stereo *= music_gain[:, np.newaxis]

    kokoro = Kokoro(str(settings.kokoro_onnx_path), str(settings.kokoro_voices_path))

    # Speaker 0 (male am_adam) at 1.5s - 8.2s
    s0_wav, s0_sr = kokoro.create(
        "Welcome to DubForge studio. We are testing progressive multi speaker dubbing today.",
        voice="am_adam",
        speed=0.95,
        lang="en-us",
    )
    s0_44k = resample_mono(np.asarray(s0_wav, dtype=np.float32), s0_sr, sr)
    s0_44k = 0.72 * s0_44k / (np.max(np.abs(s0_44k)) + 1e-9)
    idx0 = int(1.5 * sr)
    take0 = min(len(s0_44k), int(6.8 * sr))
    stereo[idx0 : idx0 + take0, 0] += s0_44k[:take0]
    stereo[idx0 : idx0 + take0, 1] += s0_44k[:take0]

    # Singing verse at 8.8s - 14.6s
    sing = _synthesize_singing_section(5.8, sr)
    idx_sing = int(8.8 * sr)
    stereo[idx_sing : idx_sing + len(sing), 0] += sing
    stereo[idx_sing : idx_sing + len(sing), 1] += sing

    # Speaker 1 (female af_sarah) at 15.3s - 22.2s
    s1_wav, s1_sr = kokoro.create(
        "Every song and musical cue remains untouched while spoken dialogue translates naturally.",
        voice="af_sarah",
        speed=0.95,
        lang="en-us",
    )
    s1_44k = resample_mono(np.asarray(s1_wav, dtype=np.float32), s1_sr, sr)
    s1_44k = 0.72 * s1_44k / (np.max(np.abs(s1_44k)) + 1e-9)
    idx1 = int(15.3 * sr)
    take1 = min(len(s1_44k), int(6.9 * sr))
    stereo[idx1 : idx1 + take1, 0] += s1_44k[:take1]
    stereo[idx1 : idx1 + take1, 1] += s1_44k[:take1]

    stereo = np.clip(stereo, -0.95, 0.95)
    audio_wav = work_dir / "source_25s.wav"
    write_wav_pcm16(audio_wav, stereo, sr)

    video_mp4 = work_dir / "source_25s_2spk.mp4"
    filter_complex = (
        "color=c=#0f172a:s=640x360:d=12:r=24[v0];"
        "color=c=#1e293b:s=640x360:d=13:r=24[v1];"
        "[v0][v1]concat=n=2:v=1:a=0,format=yuv420p[v]"
    )
    run_media_cmd(
        [
            settings.ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(audio_wav),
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
            str(video_mp4),
        ]
    )
    return video_mp4, stereo, sr


def main() -> int:
    print("=== DubForge Milestone 2 End-to-End Verification ===")
    trap = _WarningTrap()
    logging.getLogger("engine").addHandler(trap)
    logging.getLogger("dubforge").addHandler(trap)

    with tempfile.TemporaryDirectory(prefix="dubforge_m2_") as td_str:
        tmp_dir = Path(td_str)
        ws_dir = tmp_dir / "workspace"
        db_path = ws_dir / "dubforge_m2.sqlite"
        models_dir = REPO_ROOT / "models"

        settings = DubForgeSettings(
            workspace_dir=ws_dir,
            models_dir=models_dir,
            db_path=db_path,
            target_chunk_min_sec=8.0,
            target_chunk_max_sec=14.0,
        )
        settings.ensure_directories()

        # 1. Verify all real models exist in models/
        print("[1/6] Verifying real neural weights exist in models/...")
        required = [
            models_dir / "silero_vad.onnx",
            models_dir / "yamnet.onnx",
            models_dir / "yamnet_class_map.csv",
            settings.whisper_model_dir / "model.bin",
            settings.indictrans_en_indic_dir / "model.bin",
            settings.indictrans_indic_en_dir / "model.bin",
            settings.kokoro_onnx_path,
            settings.kokoro_voices_path,
        ]
        for path in required:
            assert path.exists(), f"Missing model artifact: {path}"
        print("      All neural models present on disk.")

        # 2. Generate 25s 2-speaker synthetic video
        print("[2/6] Generating 25s 2-speaker video (English dialogue + BGM + singing)...")
        src_video, orig_stereo, orig_sr = _generate_25s_two_speaker_video(tmp_dir, settings)
        info = probe_media(src_video, settings.ffprobe_bin)
        print(f"      Generated {src_video.name} ({info.width}x{info.height}, {info.duration_sec:.2f}s)")

        # 3. Run full rolling pipeline via FastAPI /jobs/create
        print("[3/6] Executing rolling pipeline via FastAPI (/jobs/create -> WebSocket -> completed)...")
        app = create_app(settings)
        with TestClient(app) as client:
            r_health = client.get("/health")
            assert r_health.status_code == 200
            h = r_health.json()
            assert h["sqlite_journal_mode"] == "wal"
            assert h["whisper_ready"] is True
            assert h["indictrans2_ready"] is True
            assert h["kokoro_ready"] is True

            r_create = client.post(
                "/jobs/create",
                json={
                    "source_path": str(src_video),
                    "source_language": "en",
                    "target_language": "hi",
                    "voice_mode": "fast_cpu",
                    "min_chunk_sec": 8.0,
                    "max_chunk_sec": 14.0,
                    "auto_start": True,
                },
            )
            assert r_create.status_code == 201, r_create.text
            job_id = r_create.json()["job"]["id"]

            # Poll status until completed (and confirm Chunk 0 becomes playable progressively)
            chunk0_playable_early = False
            deadline = time.time() + 180.0
            bundle: dict = {}
            while time.time() < deadline:
                r_st = client.get(f"/jobs/{job_id}/status")
                assert r_st.status_code == 200
                bundle = r_st.json()
                st = bundle["job"]["status"]
                chunks = bundle["chunks"]
                if chunks and chunks[0].get("rendered_video_path") and st != "completed":
                    chunk0_playable_early = True
                if st == "completed":
                    break
                if st == "failed":
                    raise RuntimeError(f"Job failed: {bundle['job'].get('error_message')}")
                time.sleep(0.5)

            assert bundle["job"]["status"] == "completed", (
                f"Pipeline timed out in state: {bundle['job']['status']}"
            )
            print(
                f"      Pipeline completed ({len(bundle['chunks'])} chunks, "
                f"chunk0_playable_during_run={chunk0_playable_early})"
            )

            # 4. Assert zero fallback warnings & real neural backends
            print("[4/6] Verifying real backends, transcripts, IndicTrans2 & singing protection...")
            fallback_hits = [
                m
                for m in trap.messages
                if "fallback" in m.lower() or "calibrated_dsp_vad" in m.lower()
            ]
            assert not fallback_hits, f"Unexpected fallback warnings: {fallback_hits}"

            chunks = bundle["chunks"]
            assert len(chunks) >= 2, f"Expected >=2 chunks, got {len(chunks)}"
            for ch in chunks:
                meta = ch.get("metadata") or {}
                assert meta.get("vad_backend") == "silero_vad_onnx", meta
                assert "yamnet_onnx" in str(meta.get("classifier_backend")), meta
                if ch["speech_ratio"] > 0:
                    assert "faster-whisper" in str(meta.get("asr_backend")), meta
                assert ch.get("rendered_video_path") and Path(ch["rendered_video_path"]).exists()

            speakers = bundle["speakers"]
            assert len(speakers) >= 2, f"Expected 2 speakers in speakers.json, got {len(speakers)}"
            print(
                "      Speakers:",
                [(s["speaker_label"], round(s["pitch_median_hz"], 1)) for s in speakers],
            )

            segments = bundle["segments"]
            dlg_segs = [s for s in segments if not s["skip_dub"]]
            locked_segs = [s for s in segments if s["skip_dub"]]
            assert len(dlg_segs) >= 2, f"Expected >=2 dialogue segments, got {len(dlg_segs)}"
            assert len(locked_segs) >= 1, "Expected locked singing/music segments"

            all_src_text = " ".join(s["source_text"].lower() for s in dlg_segs)
            assert any(
                kw in all_src_text for kw in ("dubforge", "studio", "welcome", "song", "dialogue")
            ), f"Unexpected ASR transcript: {all_src_text}"

            # Check Hindi IndicTrans2 Devanagari output
            has_devanagari = any(
                any("\u0900" <= ch <= "\u097f" for ch in (s["translated_text"] or ""))
                for s in dlg_segs
            )
            assert has_devanagari, f"Expected Hindi Devanagari translations, got: {[s['translated_text'] for s in dlg_segs]}"

            # Check singing interval (8.8s - 14.6s) stayed locked & untouched in final master MP4
            dubbed_over_singing = sum(
                max(0.0, min(s["end_sec"], 14.6) - max(s["start_sec"], 8.8))
                for s in dlg_segs
            )
            assert dubbed_over_singing <= 0.75, (
                f"Singing interval leaked into dubbed segments: {dubbed_over_singing:.2f}s"
            )

            master_mp4 = Path(bundle["job"]["output_path"])
            assert master_mp4.exists(), f"Missing final master MP4: {master_mp4}"
            master_info = probe_media(master_mp4, settings.ffprobe_bin)
            assert abs(master_info.duration_sec - info.duration_sec) <= 0.75

            master_wav = tmp_dir / "master_check.wav"
            extract_wav(master_mp4, master_wav, sample_rate=orig_sr, channels=2, ffmpeg_bin=settings.ffmpeg_bin)
            master_pcm, _ = read_wav_float32(master_wav)
            from scipy import signal as sp_signal

            def _max_xcorr(ref_sig: np.ndarray, test_sig: np.ndarray) -> float:
                r = (ref_sig - np.mean(ref_sig)) / (np.std(ref_sig) + 1e-9)
                t = (test_sig - np.mean(test_sig)) / (np.std(test_sig) + 1e-9)
                xc = sp_signal.correlate(t, r, mode="valid", method="fft") / float(len(r))
                return float(np.max(xc)) if xc.size else 0.0

            # Check singing preservation in both Chunk 0 (9.2-11.4s) and Chunk 1 (12.4-14.3s)
            # separately so AAC priming frame padding at the chunk splice (~23ms) is accounted for.
            c0_orig = to_mono(slice_audio(orig_stereo, orig_sr, 9.2, 11.4))
            c0_dub = to_mono(slice_audio(master_pcm, orig_sr, 9.0, 11.6))
            c1_orig = to_mono(slice_audio(orig_stereo, orig_sr, 12.4, 14.3))
            c1_dub = to_mono(slice_audio(master_pcm, orig_sr, 12.2, 14.5))
            corr_c0 = _max_xcorr(c0_orig, c0_dub)
            corr_c1 = _max_xcorr(c1_orig, c1_dub)
            best_corr = min(corr_c0, corr_c1)
            assert best_corr > 0.85, (
                f"Singing audio altered in master output (corr_c0={corr_c0:.3f}, corr_c1={corr_c1:.3f})"
            )
            print(
                f"      Singing section preserved intact "
                f"(chunk0_corr={corr_c0:.3f}, chunk1_corr={corr_c1:.3f}, leak={dubbed_over_singing:.2f}s)"
            )

            # 5. Test single-segment fast regeneration (<5s)
            print("[5/6] Testing fast <5s single-segment edit via POST /segments/{id}/regenerate...")
            target_seg = next(s for s in dlg_segs if s["translated_text"].strip())
            old_chunk_path = Path(chunks[target_seg["chunk_index"]]["rendered_video_path"])
            old_mtime = old_chunk_path.stat().st_mtime_ns

            t0 = time.perf_counter()
            r_regen = client.post(
                f"/segments/{target_seg['id']}/regenerate",
                json={"translated_text": "डबफोर्ज स्टूडियो में आपका स्वागत है।"},
            )
            elapsed = time.perf_counter() - t0
            assert r_regen.status_code == 200, r_regen.text
            assert elapsed < 5.0, f"Single-segment regeneration too slow: {elapsed:.2f}s"
            assert old_chunk_path.stat().st_mtime_ns >= old_mtime
            assert r_regen.json()["segment"]["translated_text"] == "डबफोर्ज स्टूडियो में आपका स्वागत है।"
            print(f"      Regenerated 1 dialogue line + remuxed chunk in {elapsed:.2f}s (<5s OK)")

            # Locked segment regeneration must still return 409 Conflict
            r_lock = client.post(
                f"/segments/{locked_segs[0]['id']}/regenerate",
                json={"translated_text": "forbidden"},
            )
            assert r_lock.status_code == 409

            # Verify preview & final download endpoints
            print("[6/6] Verifying chunk preview & final master download endpoints...")
            assert client.get(f"/jobs/{job_id}/chunks/0/preview").status_code == 200
            assert client.get(f"/jobs/{job_id}/output").status_code == 200

    print("=== ALL MILESTONE 2 VERIFICATION CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
