"""Automated Milestone 4 verification script (Windows PowerShell compatible).

Verifies:
1. Interrupted-session recovery: jobs left in 'running' status on startup flip to
   'paused' and resume to 'completed' via POST /jobs/{id}/resume.
2. Granular sub-stage WebSocket progress events (10% -> 25% -> 45% -> 52-65% ->
   68-78% -> 80-92% -> 95% -> 100%) with live 'Transcribing dialogue' &
   'Synthesizing line' status messages.
3. Indian source-language auto-detection + Indic->Indic pivot translation
   (Telugu/Hindi -> Kannada/English) and fast_cpu Kokoro Indic synthesis.
4. Interactive waveform endpoint (/jobs/{id}/chunks/0/waveforms) & /jobs/{id}/output.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from kokoro_onnx import Kokoro

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.media_utils import probe_media, resample_mono, run_media_cmd, write_wav_pcm16  # noqa: E402
from engine.core.translator import IsochronousTranslator  # noqa: E402
from engine.db.database import DatabaseManager, JobRecord  # noqa: E402
from engine.main import create_app  # noqa: E402


def _generate_14s_hindi_multi_line_video(
    work_dir: Path, settings: DubForgeSettings
) -> Path:
    """Create a 14s video with 3 distinct spoken Hindi dialogue lines + soft stereo BGM."""
    sr = 44100
    total_sec = 14.0
    n_total = int(total_sec * sr)
    t = np.arange(n_total, dtype=np.float32) / float(sr)

    # Gentle stereo ambient music pad
    pad_l = 0.025 * np.sin(2.0 * np.pi * 220.0 * t)
    pad_r = 0.025 * np.sin(2.0 * np.pi * 277.18 * t + 0.5)
    stereo = np.stack([pad_l, pad_r], axis=1).astype(np.float32)

    kokoro = Kokoro(str(settings.kokoro_onnx_path), str(settings.kokoro_voices_path))
    lines = [
        (0.6, "नमस्ते, आज मौसम बहुत अच्छा है।", "hf_alpha"),
        (5.0, "हम स्थानीय वीडियो अनुवाद प्रणाली का परीक्षण कर रहे हैं।", "hm_omega"),
        (9.8, "अब यह सभी भारतीय भाषाओं में काम करता है।", "hf_alpha"),
    ]
    for start_s, text, voice in lines:
        wav, wsr = kokoro.create(text, voice=voice, speed=1.0, lang="hi")
        w44 = resample_mono(np.asarray(wav, dtype=np.float32), wsr, sr)
        w44 = 0.78 * w44 / (np.max(np.abs(w44)) + 1e-9)
        idx = int(start_s * sr)
        take = min(len(w44), n_total - idx - int(0.4 * sr))
        if take > 0:
            stereo[idx : idx + take, 0] += w44[:take]
            stereo[idx : idx + take, 1] += w44[:take]
    del kokoro
    import gc
    gc.collect()

    stereo = np.clip(stereo, -0.95, 0.95)
    wav_out = work_dir / "hindi_14s.wav"
    write_wav_pcm16(wav_out, stereo, sr)

    vid_out = work_dir / "hindi_14s.mp4"
    run_media_cmd(
        [
            settings.ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#0f172a:s=640x360:d=14:r=24",
            "-i",
            str(wav_out),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(vid_out),
        ]
    )
    return vid_out


def main() -> int:
    print("=== DubForge Milestone 4 End-to-End Verification ===")

    with tempfile.TemporaryDirectory(prefix="dubforge_m4_") as td_str:
        tmp_dir = Path(td_str)
        ws_dir = tmp_dir / "workspace"
        db_path = ws_dir / "dubforge_m4.sqlite"

        settings = DubForgeSettings(
            workspace_dir=ws_dir,
            models_dir=REPO_ROOT / "models",
            db_path=db_path,
            target_chunk_min_sec=120.0,
            target_chunk_max_sec=300.0,
        )
        settings.ensure_directories()

        print("[1/5] Generating 14s multi-line Hindi video for Indian auto-detect & sub-stage tests...")
        src_vid = _generate_14s_hindi_multi_line_video(tmp_dir, settings)
        info = probe_media(src_vid, settings.ffprobe_bin)
        assert 13.5 <= info.duration_sec <= 14.5

        print("[2/5] Testing Indic->Indic pivot & Devanagari normalization (Telugu -> Kannada)...")
        translator = IsochronousTranslator(settings)
        kn_out, budget, est_s, ratio, backend = translator.translate_text_isochronous(
            source_text="నమస్కారం, మీరు ఎలా ఉన్నారు?",
            source_language="te",
            target_language="kn",
            duration_sec=3.0,
        )
        assert backend == "indictrans2-ct2-pivot-en", backend
        assert any("\u0c80" <= ch <= "\u0cff" for ch in kn_out), f"Expected Kannada script, got: {kn_out}"
        print(f"      Telugu->Kannada pivot OK: {kn_out} (ratio={ratio}, budget={budget})")

        print("[3/5] Pre-seeding an interrupted 'running' job & verifying startup recovery -> resume...")
        db = DatabaseManager(db_path)
        interrupted_id = "interrupted_m4"
        interrupted_ws = ws_dir / interrupted_id
        interrupted_ws.mkdir(parents=True, exist_ok=True)
        db.create_job(
            JobRecord(
                id=interrupted_id,
                source_path=str(src_vid),
                source_language="hi",
                target_language="en",
                status="running",
                progress=45.0,
                duration_sec=info.duration_sec,
                width=info.width,
                height=info.height,
                fps=info.fps,
                audio_sample_rate=info.audio_sample_rate,
                has_video=True,
                output_path=str(interrupted_ws / "final_master_dubbed.mp4"),
                workspace_dir=str(interrupted_ws),
            )
        )

        app = create_app(settings)
        with TestClient(app) as client:
            # Verify startup lifespan marked 'running' job as 'paused'
            st_recovered = client.get(f"/jobs/{interrupted_id}/status").json()
            assert st_recovered["job"]["status"] == "paused", (
                f"Expected interrupted job to recover as 'paused', got {st_recovered['job']['status']}"
            )
            assert "Resume Job" in st_recovered["status_message"]

            # Resume interrupted job -> wait for completion
            r_res = client.post(f"/jobs/{interrupted_id}/resume")
            assert r_res.status_code == 200
            deadline = time.time() + 120.0
            while time.time() < deadline:
                cur = client.get(f"/jobs/{interrupted_id}/status").json()
                if cur["job"]["status"] == "completed":
                    break
                if cur["job"]["status"] == "failed":
                    raise RuntimeError(f"Resumed job failed: {cur['job'].get('error_message')}")
                time.sleep(0.4)
            assert cur["job"]["status"] == "completed"
            print("      Interrupted job recovery ('running' -> 'paused' -> 'completed') OK")

            print("[4/5] Running fresh auto-detect Hindi -> Kannada job with live WebSocket capture...")
            r_create = client.post(
                "/jobs/create",
                json={
                    "source_path": str(src_vid),
                    "source_language": "auto",
                    "target_language": "kn",
                    "voice_mode": "fast_cpu",
                    "lipsync_mode": "off",
                    "auto_start": False,
                },
            )
            assert r_create.status_code == 201
            job_id = r_create.json()["job"]["id"]

            events: list[dict] = []
            stop_ws = threading.Event()

            def ws_reader() -> None:
                with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
                    while not stop_ws.is_set():
                        try:
                            msg = ws.receive_json()
                            events.append(msg)
                            if msg.get("event") in ("job_completed", "job_failed"):
                                break
                        except Exception:
                            break

            ws_thread = threading.Thread(target=ws_reader, daemon=True)
            ws_thread.start()
            time.sleep(0.25)

            assert client.post(f"/jobs/{job_id}/resume").status_code == 200
            ws_thread.join(timeout=120.0)
            stop_ws.set()

            pcts = [
                float(e["data"]["progress"])
                for e in events
                if isinstance(e.get("data"), dict) and "progress" in e["data"]
            ]
            msgs = [
                str(e["data"].get("message", ""))
                for e in events
                if isinstance(e.get("data"), dict) and e["data"].get("message")
            ]
            print(f"      Captured {len(events)} WebSocket events; progress milestones={pcts}")

            assert any(p == 10.0 for p in pcts), f"Missing 10% chunking milestone: {pcts}"
            assert any(p == 25.0 for p in pcts), f"Missing 25% speaker scan milestone: {pcts}"
            assert any(p == 45.0 for p in pcts), f"Missing 45% stem separation milestone: {pcts}"
            assert any(52.0 <= p <= 65.0 for p in pcts), f"Missing 52-65% ASR milestones: {pcts}"
            assert any(68.0 <= p <= 78.0 for p in pcts), f"Missing 68-78% translation milestones: {pcts}"
            assert any(80.0 <= p <= 92.0 for p in pcts), f"Missing 80-92% synthesis milestones: {pcts}"
            assert any(p == 95.0 for p in pcts), f"Missing 95% mastering milestone: {pcts}"
            assert any(p == 100.0 for p in pcts), f"Missing 100% completion milestone: {pcts}"
            assert any("Transcribing dialogue" in m for m in msgs), msgs
            assert any("Synthesizing line" in m for m in msgs), msgs

            final_bundle = client.get(f"/jobs/{job_id}/status").json()
            assert final_bundle["job"]["status"] == "completed"
            assert final_bundle["job"]["source_language"] in ("hi", "ur"), (
                f"Expected detected Hindi/Indic source language, got {final_bundle['job']['source_language']}"
            )
            dlg_segs = [s for s in final_bundle["segments"] if not s["skip_dub"]]
            assert any(
                any("\u0c80" <= ch <= "\u0cff" for ch in (s["translated_text"] or ""))
                for s in dlg_segs
            ), f"Expected Kannada output in segments: {[s['translated_text'] for s in dlg_segs]}"

            print("[5/5] Verifying interactive waveforms endpoint & /jobs/{id}/output master export...")
            r_wf = client.get(f"/jobs/{job_id}/chunks/0/waveforms?bins=120")
            assert r_wf.status_code == 200
            wf = r_wf.json()
            assert wf["bins"] == 120
            for track in ("original", "dialogue", "music", "effects"):
                assert len(wf["tracks"][track]) == 120

            r_out = client.get(f"/jobs/{job_id}/output")
            assert r_out.status_code == 200
            assert len(r_out.content) > 10_000
            print("      Waveforms & final_master_dubbed.mp4 export verified OK")

    print("=== ALL MILESTONE 4 VERIFICATION CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
