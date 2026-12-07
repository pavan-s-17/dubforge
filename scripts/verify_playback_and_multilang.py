"""Automated end-to-end verification for real MP4 playback, Export Master, and selective major-language dubbing.

Verifies:
1. Pre-dub Silero VAD + Whisper language scanner (`POST /jobs/analyze-languages`) reports
   major & secondary spoken language shares accurately.
2. Selective major-language dubbing (`dub_only_source_lang=True`, `source_language="en"`):
   - Major-language (English) segments are translated and dubbed into Hindi (`hi`).
   - Secondary-language (Spanish) segment is locked (`skip_dub=True`, `lock_reason="secondary_language_locked"`)
     and preserved untouched in the final audio track.
   - Music / BGM window remains locked and preserved.
3. Exported `final_master_dubbed.mp4` contains valid H.264 video + stereo AAC audio + `mov_text` subtitles,
   and decoding the output MP4 audio confirms Hindi speech (`hi`) during dubbed cues and preserved Spanish (`es`)
   during secondary-language cues via `faster-whisper`.
4. Byte-range streaming (`200` and `206 Partial Content`) works on `/jobs/{id}/output`,
   `/jobs/{id}/source`, and `/jobs/{id}/chunks/0/preview`.
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.media_utils import (  # noqa: E402
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.main import create_app  # noqa: E402


def _generate_multilang_test_video(work_dir: Path, settings: DubForgeSettings) -> Path:
    """Create a 19s stereo MP4 with English speech, Spanish secondary speech, and a BGM chord block."""
    sr = 44100
    total_sec = 19.0
    n_total = int(total_sec * sr)
    t = np.arange(n_total, dtype=np.float32) / float(sr)

    # Subtle continuous ambient pad
    pad_l = 0.015 * np.sin(2.0 * np.pi * 196.0 * t)
    pad_r = 0.015 * np.sin(2.0 * np.pi * 246.94 * t + 0.4)
    stereo = np.stack([pad_l, pad_r], axis=1).astype(np.float32)

    # Dedicated harmonic music block during 12.2s - 16.8s (must remain locked/preserved)
    m0 = int(12.2 * sr)
    m1 = int(16.8 * sr)
    tm = t[m0:m1] - 12.2
    vibrato = 1.0 + 0.012 * np.sin(2.0 * np.pi * 5.2 * tm)
    chord_l = (
        0.16 * np.sin(2.0 * np.pi * 261.63 * vibrato * tm)
        + 0.12 * np.sin(2.0 * np.pi * 392.00 * vibrato * tm)
    )
    chord_r = (
        0.16 * np.sin(2.0 * np.pi * 329.63 * vibrato * tm)
        + 0.12 * np.sin(2.0 * np.pi * 523.25 * vibrato * tm)
    )
    stereo[m0:m1, 0] += chord_l.astype(np.float32)
    stereo[m0:m1, 1] += chord_r.astype(np.float32)

    kokoro = Kokoro(str(settings.kokoro_onnx_path), str(settings.kokoro_voices_path))
    cues = [
        # Two English cues (major language)
        (0.5, "Welcome back to the editing bay, hold steady on the ridge.", "af_sarah", "en-us"),
        (3.8, "Everything is ready to transfer before midnight arrives.", "am_adam", "en-us"),
        # One Spanish cue (secondary language to be preserved untouched)
        (7.8, "Hola amigos, esta escena original se queda en español para siempre.", "ef_dora", "es"),
    ]
    for start_s, text, voice, lang in cues:
        wav, wsr = kokoro.create(text, voice=voice, speed=1.0, lang=lang)
        w44 = resample_mono(np.asarray(wav, dtype=np.float32), wsr, sr)
        w44 = 0.78 * w44 / (np.max(np.abs(w44)) + 1e-9)
        idx = int(start_s * sr)
        take = min(len(w44), n_total - idx - int(0.4 * sr))
        if take > 0:
            stereo[idx : idx + take, 0] += w44[:take]
            stereo[idx : idx + take, 1] += w44[:take]
    del kokoro
    gc.collect()

    stereo = np.clip(stereo, -0.95, 0.95)
    wav_out = work_dir / "multilang_19s.wav"
    write_wav_pcm16(wav_out, stereo, sr)

    vid_out = work_dir / "multilang_19s.mp4"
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
            "color=c=#0b0d10:s=640x360:d=19:r=24",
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
            "-ac",
            "2",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(vid_out),
        ]
    )
    return vid_out


def _ffprobe_streams(ffprobe_bin: str, media_path: Path) -> list[dict]:
    res = run_media_cmd(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(media_path),
        ]
    )
    return json.loads(res.stdout or "{}").get("streams", [])


def main() -> None:
    print("=== DubForge Playback & Selective Multi-Language Verification ===")
    tmp_root = Path(tempfile.mkdtemp(prefix="dubforge_play_multilang_"))
    try:
        settings = DubForgeSettings(
            workspace_dir=tmp_root / "workspace",
            db_path=tmp_root / "workspace" / "dubforge.sqlite",
            models_dir=REPO_ROOT / "models",
        )
        print("[1/5] Generating 19s multi-language MP4 (English + Spanish + Music)...")
        vid_path = _generate_multilang_test_video(tmp_root, settings)
        assert vid_path.exists() and vid_path.stat().st_size > 10_000

        app = create_app(settings)
        with TestClient(app) as client:
            print("[2/5] Running pre-dub language scanner (POST /jobs/analyze-languages)...")
            scan_res = client.post(
                "/jobs/analyze-languages",
                json={"source_path": str(vid_path), "max_samples": 8},
            )
            assert scan_res.status_code == 200, scan_res.text
            scan_data = scan_res.json()
            lang_codes = [item["lang"] for item in scan_data["languages"]]
            print(f"      Detected shares: {scan_data['languages']} (major={scan_data['recommended_major_lang']})")
            assert "en" in lang_codes and "es" in lang_codes, f"Expected both en & es in {lang_codes}"
            assert scan_data["recommended_major_lang"] == "en", scan_data

            print("[3/5] Running full pipeline en -> hi with dub_only_source_lang=True...")
            create_res = client.post(
                "/jobs/create",
                json={
                    "source_path": str(vid_path),
                    "source_language": "en",
                    "target_language": "hi",
                    "dub_only_source_lang": True,
                    "voice_mode": "fast_cpu",
                    "lipsync_mode": "off",
                    "min_chunk_sec": 30.0,
                    "max_chunk_sec": 60.0,
                },
            )
            assert create_res.status_code == 201, create_res.text
            job_id = create_res.json()["job"]["id"]

            bundle = None
            deadline = time.time() + 180.0
            while time.time() < deadline:
                st = client.get(f"/jobs/{job_id}/status").json()
                status = st["job"]["status"]
                if status == "completed":
                    bundle = st
                    break
                if status == "failed":
                    raise AssertionError(f"Job failed: {st['job'].get('error_message')}")
                time.sleep(0.5)

            assert bundle is not None, "Timed out waiting for multi-language job"
            assert bundle["final_master_ready"] is True
            segs = bundle["segments"]
            print(f"      Job completed with {len(segs)} segment(s):")
            for s in segs:
                print(
                    f"        - {s['start_sec']:.2f}s..{s['end_sec']:.2f}s | type={s['segment_type']} "
                    f"| det={s.get('detected_lang')} | skip={s['skip_dub']} | reason={s.get('lock_reason')} "
                    f"| tr={s['translated_text'][:40]!r}"
                )

            en_dubbed = [s for s in segs if not s["skip_dub"] and s.get("detected_lang") == "en"]
            es_locked = [
                s
                for s in segs
                if s["skip_dub"]
                and s.get("lock_reason") == "secondary_language_locked"
                and s.get("detected_lang") == "es"
            ]
            assert len(en_dubbed) >= 1, f"Expected dubbed English segments, got {segs}"
            assert all(s["translated_text"].strip() for s in en_dubbed)
            assert len(es_locked) >= 1, f"Expected secondary-language locked Spanish segment, got {segs}"

            print("[4/5] Verifying HTTP 200 & 206 byte-range video streaming + Export Master...")
            for route in [
                f"/jobs/{job_id}/output",
                f"/jobs/{job_id}/source",
                f"/jobs/{job_id}/chunks/0/preview",
                f"/jobs/{job_id}/chunks/0/preview?variant=original",
            ]:
                r200 = client.get(route)
                assert r200.status_code == 200, f"{route} returned {r200.status_code}"
                assert len(r200.content) > 10_000
                r206 = client.get(route, headers={"Range": "bytes=0-1023"})
                assert r206.status_code == 206, f"{route} range returned {r206.status_code}"
                assert r206.headers.get("accept-ranges") == "bytes"
                assert len(r206.content) == 1024

            dl_res = client.get(f"/jobs/{job_id}/output?download=1")
            assert dl_res.status_code == 200
            assert "attachment" in (dl_res.headers.get("content-disposition") or "").lower()

            master_mp4 = Path(bundle["job"]["output_path"])
            assert master_mp4.exists()

            print("[5/5] Inspecting final_master_dubbed.mp4 codecs & decoding output speech with Whisper...")
            streams = _ffprobe_streams(settings.ffprobe_bin, master_mp4)
            codecs_by_type = {s.get("codec_type"): s for s in streams}
            assert codecs_by_type.get("video", {}).get("codec_name") == "h264", codecs_by_type
            assert codecs_by_type.get("audio", {}).get("codec_name") == "aac", codecs_by_type
            assert int(codecs_by_type.get("audio", {}).get("channels") or 0) == 2, codecs_by_type
            assert codecs_by_type.get("subtitle", {}).get("codec_name") == "mov_text", codecs_by_type

            decoded_wav = tmp_root / "final_master_16k.wav"
            run_media_cmd(
                [
                    settings.ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(master_mp4),
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(decoded_wav),
                ]
            )
            pcm, sr_out = read_wav_float32(decoded_wav)
            mono = to_mono(pcm)
            assert sr_out == 16000

            whisper = WhisperModel(
                str(settings.whisper_model_dir),
                device="cpu",
                compute_type=settings.whisper_compute_type,
                local_files_only=True,
            )

            # Verify dubbed English segment now speaks Hindi ('hi') in output MP4 audio
            first_en = en_dubbed[0]
            dub_slice = slice_audio(mono, 16000, first_en["start_sec"], first_en["end_sec"])
            dub_rms = float(np.sqrt(np.mean(np.square(dub_slice)))) if dub_slice.size else 0.0
            assert dub_rms > 0.015, f"Dubbed audio RMS too low: {dub_rms}"
            dub_lang, dub_prob, _ = whisper.detect_language(audio=np.pad(dub_slice, (2400, 2400)).astype(np.float32))
            print(f"      Output MP4 dubbed slice ({first_en['start_sec']:.2f}s..{first_en['end_sec']:.2f}s): rms={dub_rms:.4f}, detected={dub_lang} ({dub_prob:.3f})")
            assert dub_lang == "hi", f"Expected dubbed slice to speak 'hi', got {dub_lang} ({dub_prob:.3f})"

            # Verify locked Spanish segment preserved untouched ('es') in output MP4 audio
            locked_es = es_locked[0]
            es_slice = slice_audio(mono, 16000, locked_es["start_sec"], locked_es["end_sec"])
            es_rms = float(np.sqrt(np.mean(np.square(es_slice)))) if es_slice.size else 0.0
            assert es_rms > 0.015, f"Preserved Spanish slice RMS too low: {es_rms}"
            es_lang, es_prob, _ = whisper.detect_language(audio=np.pad(es_slice, (2400, 2400)).astype(np.float32))
            print(f"      Output MP4 locked slice ({locked_es['start_sec']:.2f}s..{locked_es['end_sec']:.2f}s): rms={es_rms:.4f}, detected={es_lang} ({es_prob:.3f})")
            assert es_lang == "es", f"Expected locked secondary slice to remain 'es', got {es_lang} ({es_prob:.3f})"

            # Verify dedicated BGM block stays preserved with audible energy
            music_slice = slice_audio(mono, 16000, 12.5, 16.0)
            music_rms = float(np.sqrt(np.mean(np.square(music_slice)))) if music_slice.size else 0.0
            print(f"      Output MP4 music/BGM block (12.5s..16.0s): rms={music_rms:.4f}")
            assert music_rms > 0.02, f"BGM block RMS unexpectedly dropped: {music_rms}"

        print("=== ALL PLAYBACK & MULTI-LANGUAGE VERIFICATION CHECKS PASSED ===")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
