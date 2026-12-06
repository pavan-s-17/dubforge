"""Automated Milestone 3 verification script (Windows PowerShell compatible).

Tests:
1. Quoted Windows path sanitization + 400 Bad Request on invalid path.
2. Streaming POST /jobs/upload endpoint + CORS headers for localhost:5173.
3. Active-speaker face-crop gating (pass_through_ratio > 0.4) and caching.
4. Brahma jawline masking + 2-band Laplacian high-pass blend (eyes/grain intact).
5. RemoteWorkerClient round-trip (512x512 active crop upload -> synced strip -> local blend).
6. Valid Jupyter notebook schema for notebooks/dubforge_t4_worker.ipynb.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from kokoro_onnx import Kokoro

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.lipsync_compositor import (  # noqa: E402
    LipSyncCompositor,
    LipSyncMode,
    RemoteWorkerConfig,
    build_jawline_mask,
    laplacian_blend_and_color_match,
)
from engine.core.media_utils import probe_media, resample_mono, run_media_cmd, write_wav_pcm16  # noqa: E402
from engine.core.remote_worker import RemoteWorkerClient  # noqa: E402
from engine.db.database import ChunkRecord, SegmentRecord  # noqa: E402
from engine.main import create_app  # noqa: E402


def _draw_shaded_portrait(frame: np.ndarray, mouth_open: float) -> None:
    """Draw a realistic-contrast frontal portrait detectable by Haar/FaceLandmarker."""
    cv2.ellipse(frame, (320, 170), (72, 92), 0, 0, 360, (135, 165, 205), -1)
    cv2.ellipse(frame, (320, 130), (54, 34), 0, 0, 360, (150, 180, 220), -1)
    cv2.ellipse(frame, (292, 150), (16, 9), 0, 0, 360, (65, 75, 95), -1)
    cv2.ellipse(frame, (348, 150), (16, 9), 0, 0, 360, (65, 75, 95), -1)
    cv2.circle(frame, (292, 150), 5, (30, 30, 35), -1)
    cv2.circle(frame, (348, 150), 5, (30, 30, 35), -1)
    cv2.line(frame, (274, 132), (308, 134), (40, 40, 45), 5)
    cv2.line(frame, (332, 134), (366, 132), (40, 40, 45), 5)
    cv2.line(frame, (320, 152), (320, 186), (168, 198, 232), 6)
    cv2.ellipse(frame, (320, 190), (14, 6), 0, 0, 360, (95, 115, 145), -1)
    # Animated lips + inner mouth opening
    ry_outer = int(8 + 6 * mouth_open)
    ry_inner = int(3 + 6 * mouth_open)
    cv2.ellipse(frame, (320, 218), (24, ry_outer), 0, 0, 360, (90, 95, 165), -1)
    cv2.ellipse(frame, (320, 218), (18, ry_inner), 0, 0, 360, (25, 18, 28), -1)


def _generate_12s_face_and_cutaway_video(
    work_dir: Path, settings: DubForgeSettings
) -> tuple[Path, Path]:
    """
    Create 12s test video:
      0.0-5.0s: Active talking frontal face + Kokoro speech (lipsync active)
      5.0-8.5s: Off-screen cutaway scenery (no face -> pass-through)
      8.5-12.0s: Face present during locked singing verse (skip_dub=True -> pass-through)
    """
    sr = 44100
    fps = 24.0
    total_sec = 12.0
    n_frames = int(total_sec * fps)

    kokoro = Kokoro(str(settings.kokoro_onnx_path), str(settings.kokoro_voices_path))
    wav_raw, wav_sr = kokoro.create(
        "Testing active speaker jawline lip sync and four K pass through blending.",
        voice="af_sarah",
        speed=1.0,
        lang="en-us",
    )
    speech_44k = resample_mono(np.asarray(wav_raw, dtype=np.float32), wav_sr, sr)
    audio_bus = np.zeros((int(total_sec * sr), 2), dtype=np.float32)
    take = min(len(speech_44k), int(4.8 * sr))
    audio_bus[int(0.1 * sr) : int(0.1 * sr) + take, 0] = speech_44k[:take]
    audio_bus[int(0.1 * sr) : int(0.1 * sr) + take, 1] = speech_44k[:take]
    audio_wav = work_dir / "dubbed_dialogue.wav"
    write_wav_pcm16(audio_wav, audio_bus, sr)

    raw_vid = work_dir / "raw_12s.mp4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for i in range(n_frames):
        t = i / fps
        frame = np.full((360, 640, 3), 42, dtype=np.uint8)
        if t < 5.0 or t >= 8.5:
            mouth_open = 0.5 + 0.5 * float(np.sin(2.0 * np.pi * 3.5 * t))
            _draw_shaded_portrait(frame, mouth_open)
            frame = cv2.GaussianBlur(frame, (5, 5), 1.0)
        else:
            # Scenic cutaway (no face)
            cv2.rectangle(frame, (0, 220), (640, 360), (35, 95, 45), -1)
            cv2.circle(frame, (520, 80), 34, (60, 210, 240), -1)
        writer.write(frame)
    writer.release()

    muxed_vid = work_dir / "test_12s_speaker.mp4"
    run_media_cmd(
        [
            settings.ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(raw_vid),
            "-i",
            str(audio_wav),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(muxed_vid),
        ]
    )
    return muxed_vid, audio_wav


class _MockT4Handler(BaseHTTPRequestHandler):
    """Lightweight local HTTP handler simulating notebooks/dubforge_t4_worker.ipynb."""

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            body = json.dumps({"status": "ok", "cuda": True, "device": "Mock-T4"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        if self.path != "/api/v1/lipsync/process":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length") or "0")
        raw_body = self.rfile.read(length)
        # Locate embedded PK zip inside multipart payload cleanly
        zip_start = raw_body.find(b"PK\x03\x04")
        assert zip_start >= 0, "Expected crops_zip inside multipart upload"
        # Trim trailing multipart boundary after EOCD record
        eocd = raw_body.rfind(b"PK\x05\x06")
        assert eocd > zip_start
        zip_bytes = raw_body[zip_start : eocd + 22]

        out_buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zin, zipfile.ZipFile(
            out_buf, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            for name in zin.namelist():
                if not name.startswith("crops/") or name.endswith("/"):
                    continue
                arr = np.frombuffer(zin.read(name), dtype=np.uint8)
                crop = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                assert crop is not None and crop.shape[:2] == (512, 512)
                # Simulate synced mouth articulation inside lower face
                h, w = crop.shape[:2]
                cv2.ellipse(crop, (w // 2, int(h * 0.72)), (24, 14), 0, 0, 360, (25, 20, 28), -1)
                ok, enc = cv2.imencode(".png", crop)
                assert ok
                zout.writestr(f"synced/{Path(name).name}", enc.tobytes())

        payload = out_buf.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("X-DubForge-Worker-Backend", "mock_t4_512")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> int:
    print("=== DubForge Milestone 3 End-to-End Verification ===")

    # Validate Jupyter notebook JSON structure
    nb_path = REPO_ROOT / "notebooks" / "dubforge_t4_worker.ipynb"
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4 and len(nb_data["cells"]) >= 4

    with tempfile.TemporaryDirectory(prefix="dubforge_m3_") as td_str:
        tmp_dir = Path(td_str)
        ws_dir = tmp_dir / "workspace"
        db_path = ws_dir / "dubforge_m3.sqlite"

        settings = DubForgeSettings(
            workspace_dir=ws_dir,
            models_dir=REPO_ROOT / "models",
            db_path=db_path,
        )
        settings.ensure_directories()

        print("[1/5] Generating 12s test video (active speaker + cutaway + locked singing)...")
        src_video, dubbed_wav = _generate_12s_face_and_cutaway_video(tmp_dir, settings)
        info = probe_media(src_video, settings.ffprobe_bin)
        assert 11.5 <= info.duration_sec <= 12.5

        print("[2/5] Testing Part 1 fixes (CORS, quoted path cleanup, 400 error, /jobs/upload)...")
        app = create_app(settings)
        with TestClient(app) as client:
            r_cors = client.get("/health", headers={"Origin": "http://localhost:5173"})
            assert r_cors.status_code == 200
            assert r_cors.headers.get("access-control-allow-origin") == "http://localhost:5173"

            # Quoted path should sanitize cleanly
            r_quoted = client.post(
                "/jobs/create",
                json={
                    "source_path": f'  "{src_video}"  ',
                    "source_language": "en",
                    "target_language": "hi",
                    "lipsync_mode": "draft_musetalk",
                    "auto_start": False,
                },
            )
            assert r_quoted.status_code == 201, r_quoted.text
            assert r_quoted.json()["job"]["source_path"] == str(src_video.resolve())

            # Missing file should return 400 Bad Request
            r_missing = client.post(
                "/jobs/create",
                json={"source_path": '"C:\\nonexistent\\missing_file.mp4"', "auto_start": False},
            )
            assert r_missing.status_code == 400

            # Streaming multipart upload -> workspace/uploads/
            with open(src_video, "rb") as fp:
                r_up = client.post(
                    "/jobs/upload",
                    files={"file": ("demo clip.mp4", fp, "video/mp4")},
                )
            assert r_up.status_code == 201, r_up.text
            up_body = r_up.json()
            assert Path(up_body["uploaded_path"]).exists()
            assert up_body["size_bytes"] == src_video.stat().st_size
            print(f"      Upload & quoted path checks OK ({up_body['size_bytes']} bytes)")

        print("[3/5] Testing Brahma jawline mask & 2-band Laplacian high-pass blend...")
        orig_512 = np.random.default_rng(7).integers(90, 175, size=(512, 512, 3), dtype=np.uint8)
        sync_512 = orig_512.copy()
        sync_512[300:460, 160:352] = [80, 95, 190]  # simulated lower-face tint/mouth change
        mask = build_jawline_mask(512)
        blended = laplacian_blend_and_color_match(orig_512, sync_512, mask)
        # Upper face / eye band (y < 0.38*512 = 194) must be bit-exact untouched
        upper_diff = int(np.max(np.abs(blended[:190].astype(int) - orig_512[:190].astype(int))))
        assert upper_diff == 0, f"Upper face/eyes altered by jawline mask: max_diff={upper_diff}"
        print("      2-Band Laplacian blend & upper-face protection OK (upper_diff=0)")

        print("[4/5] Running active-speaker gating & local draft_musetalk compositor...")
        chunk = ChunkRecord(
            job_id="m3_test",
            chunk_index=0,
            start_sec=0.0,
            end_sec=12.0,
            duration_sec=12.0,
            video_path=str(src_video),
            dubbed_audio_path=str(dubbed_wav),
        )
        segments = [
            SegmentRecord(
                id="m3_s0",
                job_id="m3_test",
                chunk_index=0,
                segment_index=0,
                speaker_label="SPEAKER_00",
                start_sec=0.0,
                end_sec=5.0,
                chunk_start_sec=0.0,
                chunk_end_sec=5.0,
                segment_type="dialogue",
                skip_dub=False,
            ),
            SegmentRecord(
                id="m3_s1",
                job_id="m3_test",
                chunk_index=0,
                segment_index=1,
                speaker_label="SPEAKER_00",
                start_sec=5.0,
                end_sec=8.5,
                chunk_start_sec=5.0,
                chunk_end_sec=8.5,
                segment_type="dialogue",
                skip_dub=False,
            ),
            SegmentRecord(
                id="m3_s2",
                job_id="m3_test",
                chunk_index=0,
                segment_index=2,
                speaker_label="LOCKED",
                start_sec=8.5,
                end_sec=12.0,
                chunk_start_sec=8.5,
                chunk_end_sec=12.0,
                segment_type="singing",
                skip_dub=True,
                lock_reason="singing_detected",
            ),
        ]

        job_ws = ws_dir / "m3_test"
        comp_local = LipSyncCompositor(settings, mode=LipSyncMode.DRAFT_MUSETALK)
        res_local = comp_local.composite_chunk(chunk, segments, src_video, dubbed_wav, job_ws)
        assert res_local.output_video_path.exists()
        assert res_local.active_frames > 0, "Expected active speaker frames in 0-5s"
        assert res_local.pass_through_ratio > 0.4, (
            f"Expected pass_through_ratio > 0.4, got {res_local.pass_through_ratio}"
        )
        print(
            f"      Local compositor ({res_local.detector_backend}): "
            f"active={res_local.active_frames}/{res_local.total_frames}, "
            f"pass_through_ratio={res_local.pass_through_ratio:.2f}"
        )

        print("[5/5] Testing RemoteWorkerClient T4 round-trip (512x512 crop upload -> blend)...")
        server = HTTPServer(("127.0.0.1", 0), _MockT4Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            worker_url = f"http://127.0.0.1:{port}"
            rw_client = RemoteWorkerClient(worker_url)
            assert rw_client.health_check()["status"] == "ok"

            comp_remote = LipSyncCompositor(
                settings,
                mode=LipSyncMode.REMOTE_T4,
                remote_worker=RemoteWorkerConfig(worker_url=worker_url),
            )
            res_remote = comp_remote.composite_chunk(
                chunk, segments, src_video, dubbed_wav, job_ws / "remote_case"
            )
            assert res_remote.output_video_path.exists()
            assert res_remote.pass_through_ratio > 0.4
            assert "remote_t4" in res_remote.compositor_backend
            print(
                f"      Remote T4 bridge OK ({res_remote.compositor_backend}, "
                f"active={res_remote.active_frames}/{res_remote.total_frames})"
            )
        finally:
            server.shutdown()
            server.server_close()

    print("=== ALL MILESTONE 3 VERIFICATION CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
