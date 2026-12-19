"""DubForge v2.7.0 Stage 8 Selective GPU Lip-Sync (MuseTalk 1.5) Verification Suite."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.config import DubForgeSettings
from engine.core.license_registry import get_musetalk_compliance_summary, load_model_registry
from engine.core.lipsync_compositor import (
    _count_exact_video_frames,
    build_lower_face_blend_mask,
    compose_stage8_selective_lipsync,
    compute_25fps_frame_mapping,
    laplacian_blend_and_color_match,
    match_patch_color_tone,
    plan_selective_lipsync_segments,
    resample_frames_exact_count,
    smooth_bbox_sequence,
)
from engine.core.media_utils import read_wav_float32, run_media_cmd, to_mono, write_wav_pcm16
from engine.core.remote_worker import RemoteWorkerClient
from engine.core.stage_checkpoints import StageCheckpointManager


def _make_test_mp4(ffmpeg_bin: str, out_mp4: Path, dur_sec: float = 6.0, fps: float = 24.0, w: int = 640, h: int = 360) -> None:
    tmp_v = out_mp4.with_suffix(".tmp.mp4")
    tmp_a = out_mp4.with_suffix(".tmp.wav")
    n_frames = int(round(dur_sec * fps))
    vw = cv2.VideoWriter(str(tmp_v), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
        # Upper eye/forehead fiducial rectangle (must stay untouched by Stage 8)
        cv2.rectangle(frame, (220, 70), (340, 120), (190, 180, 165), -1)
        # Lower mouth skin region
        cv2.rectangle(frame, (220, 140), (340, 250), (140, 155, 195), -1)
        vw.write(frame)
    vw.release()

    sr = 48000
    t = np.linspace(0.0, dur_sec, int(round(dur_sec * sr)), endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.12 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    write_wav_pcm16(tmp_a, sig, sr)

    run_media_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(tmp_v),
            "-i",
            str(tmp_a),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(out_mp4),
        ]
    )
    tmp_v.unlink(missing_ok=True)
    tmp_a.unlink(missing_ok=True)


def gate_1_selective_face_turn_router(settings: DubForgeSettings, tmp: Path) -> Path:
    print("[1/6] Testing Selective On-Camera Face Turn Router (on-cam, song-lock, VO, <64px, multi-face)...")
    vid = tmp / "selective_6s_24fps.mp4"
    _make_test_mp4(settings.ffmpeg_bin, vid, dur_sec=6.0, fps=24.0)

    wav_ok = tmp / "clip_ok.wav"
    sr = 24000
    tt = np.linspace(0.0, 0.8, int(0.8 * sr), endpoint=False, dtype=np.float32)
    write_wav_pcm16(wav_ok, (0.2 * np.sin(2.0 * np.pi * 180.0 * tt)).astype(np.float32), sr)

    st2 = {
        "locked_singing_zones": [
            {"start_s": 1.2, "end_s": 2.2, "max_singing_prob": 0.91, "reason": "LOCKED_SONG"}
        ]
    }
    st3 = {
        "characters": [
            {"speaker_id": "SPEAKER_00", "gender": "male", "visual_face_cluster_id": "FACE_00"},
            {"speaker_id": "SPEAKER_01", "gender": "female", "visual_face_cluster_id": "FACE_01"},
        ]
    }
    st5 = {
        "turns": [
            {"turn_id": "turn_001", "speaker_id": "SPEAKER_00", "start_s": 0.0, "end_s": 1.1, "visual_face_id": "FACE_00"},
            {"turn_id": "turn_002", "speaker_id": "SPEAKER_00", "start_s": 1.2, "end_s": 2.2, "visual_face_id": "FACE_00"},
            {"turn_id": "turn_003", "speaker_id": "SPEAKER_00", "start_s": 2.3, "end_s": 3.1, "is_voiceover": True},
            {"turn_id": "turn_004", "speaker_id": "SPEAKER_01", "start_s": 3.2, "end_s": 4.1, "visual_face_id": "FACE_01"},
            {"turn_id": "turn_005", "speaker_id": "SPEAKER_00", "start_s": 4.2, "end_s": 5.1, "visual_face_id": "FACE_00"},
            {"turn_id": "turn_006", "speaker_id": "SPEAKER_00", "start_s": 5.2, "end_s": 6.0, "visual_face_id": "FACE_00"},
        ]
    }
    st6 = {
        "clips": [
            {"turn_id": f"turn_{i:03d}", "wav_path": str(wav_ok)} for i in range(1, 7)
        ]
    }

    def _mock_detector(_frame_bgr: np.ndarray, turn: dict) -> list[dict]:
        tid = turn.get("turn_id")
        if tid == "turn_001":
            return [{"bbox": [200, 60, 360, 250], "face_id": "FACE_00", "yaw_asymmetry": 0.05, "mouth_motion": 0.7}]
        if tid == "turn_003":
            return []  # Off-camera voiceover
        if tid == "turn_004":
            return [{"bbox": [100, 100, 138, 142], "face_id": "FACE_01", "yaw_asymmetry": 0.04, "mouth_motion": 0.6}]  # 42px < 64px
        if tid == "turn_005":
            # Wrong speaker visible on screen while SPEAKER_00 is talking
            return [{"bbox": [400, 60, 540, 220], "face_id": "FACE_01", "yaw_asymmetry": 0.05, "mouth_motion": 0.2}]
        if tid == "turn_006":
            # Multi-face frame: must target FACE_00 [200,60,360,250], NOT FACE_01 [420,60,560,220]
            return [
                {"bbox": [420, 60, 560, 220], "face_id": "FACE_01", "yaw_asymmetry": 0.05, "mouth_motion": 0.1},
                {"bbox": [200, 60, 360, 250], "face_id": "FACE_00", "yaw_asymmetry": 0.04, "mouth_motion": 0.8},
            ]
        return []

    plan = plan_selective_lipsync_segments(
        video_path=vid,
        stage2_timeline=st2,
        stage3_cast=st3,
        stage5_payload=st5,
        stage6_payload=st6,
        detector=_mock_detector,
        min_face_height_px=64,
        min_face_coverage=0.40,
    )
    by_id = {t["turn_id"]: t for t in plan["turns"]}
    assert by_id["turn_001"]["eligible"] is True and len(by_id["turn_001"]["frame_boxes"]) == by_id["turn_001"]["expected_frames"]
    assert by_id["turn_002"]["eligible"] is False and by_id["turn_002"]["skip_reason"] == "locked_song_overlap"
    assert by_id["turn_003"]["eligible"] is False and by_id["turn_003"]["skip_reason"] == "off_camera_voiceover"
    assert by_id["turn_004"]["eligible"] is False and by_id["turn_004"]["skip_reason"] == "face_too_small"
    assert by_id["turn_005"]["eligible"] is False and by_id["turn_005"]["skip_reason"] == "wrong_speaker_on_camera"
    assert by_id["turn_006"]["eligible"] is True
    # Confirm multi-face selection picked FACE_00 around x=200..360 rather than FACE_01 x=420..560
    assert by_id["turn_006"]["frame_boxes"][0]["bbox"][0] < 250, by_id["turn_006"]["frame_boxes"][0]
    print("  [PASS] Selective face router verified (eligible=2, skipped=4 with exact reasons).")
    return vid


def gate_2_compositor_math_and_masks() -> None:
    print("[2/6] Testing EMA bbox smoothing, lower-face mask (eyes alpha==0.0) & LAB border color match...")
    jitter = [[100, 50, 260, 230], [116, 44, 276, 224], [92, 58, 252, 238], None, [114, 46, 274, 226], [96, 54, 256, 234]]
    sm = smooth_bbox_sequence(jitter, alpha=0.35, max_gap=3, frame_size=(640, 360))
    assert all(b is not None for b in sm), sm
    raw_xs = [100, 116, 92, 114, 96]
    sm_xs = [sm[i][0] for i in (0, 1, 2, 4, 5)]  # type: ignore[index]
    assert np.var(sm_xs) < 0.50 * np.var(raw_xs), (sm_xs, raw_xs)

    mask = build_lower_face_blend_mask(256)
    assert mask.shape == (256, 256)
    assert float(np.max(mask[: int(0.42 * 256), :])) == 0.0, "Eyes/forehead alpha must be strictly 0.0!"
    assert float(np.mean(mask[150:215, 96:160])) > 0.70

    orig = np.full((256, 256, 3), (120, 145, 190), dtype=np.uint8)
    orig[:100, :, :] = (30, 180, 220)  # distinct upper eye stripe
    shifted = np.full((256, 256, 3), (200, 90, 110), dtype=np.uint8)
    ring = (mask > 0.05) & (mask < 0.90)
    before_diff = float(np.mean(np.abs(orig[ring].astype(np.float32) - shifted[ring].astype(np.float32))))
    matched = match_patch_color_tone(orig, shifted, mask)
    after_diff = float(np.mean(np.abs(orig[ring].astype(np.float32) - matched[ring].astype(np.float32))))
    assert after_diff < 0.35 * before_diff, (before_diff, after_diff)

    blended = laplacian_blend_and_color_match(orig, shifted, mask)
    assert np.array_equal(blended[:100], orig[:100]), "Upper face eyes/brow pixels modified!"
    print("  [PASS] EMA smoothing, lower-face eyes-zero mask & LAB color matching verified.")


def gate_3_fps_roundtrip_and_lossless_splice(settings: DubForgeSettings, tmp: Path, src_vid: Path) -> None:
    print("[3/6] Testing 25fps<->24/29.97/30fps round-trip & Stage 8 lossless splice + cache...")
    for fps_t, n_src in ((23.976, 72), (24.0, 48), (29.97, 90), (30.0, 60)):
        mp_map = compute_25fps_frame_mapping(n_src, fps_t, work_fps=25.0)
        dummy_25 = [np.full((64, 64, 3), i, dtype=np.uint8) for i in range(mp_map["work_frame_count"])]
        conformed = resample_frames_exact_count(dummy_25, mp_map["orig_frame_count"])
        assert len(conformed) == n_src, (fps_t, len(conformed), n_src)

    wav_ok = tmp / "clip_ok_g3.wav"
    sr = 24000
    tt = np.linspace(0.0, 0.9, int(0.9 * sr), endpoint=False, dtype=np.float32)
    write_wav_pcm16(wav_ok, (0.2 * np.sin(2.0 * np.pi * 180.0 * tt)).astype(np.float32), sr)

    st2 = {"locked_singing_zones": [{"start_s": 1.2, "end_s": 2.2, "max_singing_prob": 0.9, "reason": "LOCKED_SONG"}]}
    st3 = {"characters": [{"speaker_id": "SPEAKER_00", "gender": "male", "visual_face_cluster_id": "FACE_00"}]}
    st5 = {
        "turns": [
            {"turn_id": "turn_001", "speaker_id": "SPEAKER_00", "start_s": 0.0, "end_s": 1.0, "visual_face_id": "FACE_00"},
            {"turn_id": "turn_002", "speaker_id": "SPEAKER_00", "start_s": 1.2, "end_s": 2.2, "visual_face_id": "FACE_00"},
        ]
    }
    st6 = {"clips": [{"turn_id": "turn_001", "wav_path": str(wav_ok)}, {"turn_id": "turn_002", "wav_path": str(wav_ok)}]}

    class _MockMuseTalkHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({
                    "status": "ok",
                    "version": "2.7.0",
                    "musetalk_loaded": True,
                    "musetalk_device": "cuda:1",
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path in ("/api/v1/lipsync/segment", "/lipsync/segment"):
                # Return deterministic 24-frame MP4 matching 1.0s @ 24fps with altered mouth patch + altered eye corner
                out_seg = tmp / "mock_t4_seg.mp4"
                vw = cv2.VideoWriter(str(out_seg), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (640, 360))
                for _i in range(24):
                    fr = np.full((360, 640, 3), (38, 42, 48), dtype=np.uint8)
                    # Deliberately corrupt upper eyes region to verify local mask blocks upper-face leakage
                    cv2.rectangle(fr, (200, 60), (360, 130), (10, 10, 240), -1)
                    # Altered synced lower mouth color
                    cv2.rectangle(fr, (220, 175), (340, 235), (80, 210, 140), -1)
                    vw.write(fr)
                vw.release()
                data_b = out_seg.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("X-DubForge-Worker-Backend", "t4:musetalk-1.5")
                self.send_header("X-DubForge-Frames-Out", "24")
                self.end_headers()
                self.wfile.write(data_b)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):
            return

    srv = HTTPServer(("127.0.0.1", 0), _MockMuseTalkHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        worker_url = f"http://127.0.0.1:{srv.server_address[1]}"
        det = lambda _f, t: [{"bbox": [200, 60, 360, 250], "face_id": "FACE_00", "yaw_asymmetry": 0.05}] if t["turn_id"] == "turn_001" else []
        cdir = tmp / "ckpt_g3"
        res1 = compose_stage8_selective_lipsync(
            settings=settings,
            stage7_master_mp4=src_vid,
            ckpt_dir=cdir,
            target_language="hi",
            stage2_timeline=st2,
            stage3_cast=st3,
            stage5_payload=st5,
            stage6_payload=st6,
            enable_lipsync=True,
            remote_worker_url=worker_url,
            detector=det,
        )
        assert res1["status"] == "completed", res1
        assert res1["frames_in"] == res1["frames_out"] and res1["frames_out"] == 144, res1
        assert res1["audio_stream_preserved"] is True and res1["rendered_turns"] == 1
        assert Path(res1["plan_path"]).exists() and Path(res1["master_mp4_path"]).exists()

        # Verify upper eyes in Stage 8 frame 10 match Stage 7 while mouth changed & audio stays bit-close
        cap7 = cv2.VideoCapture(str(src_vid))
        cap8 = cv2.VideoCapture(str(res1["master_mp4_path"]))
        cap7.set(cv2.CAP_PROP_POS_FRAMES, 10)
        cap8.set(cv2.CAP_PROP_POS_FRAMES, 10)
        _, f7 = cap7.read()
        _, f8 = cap8.read()
        cap7.release()
        cap8.release()
        eye_diff = float(np.mean(np.abs(f7[75:115, 225:335].astype(np.float32) - f8[75:115, 225:335].astype(np.float32))))
        mouth_diff = float(np.mean(np.abs(f7[180:230, 240:320].astype(np.float32) - f8[180:230, 240:320].astype(np.float32))))
        assert eye_diff < 3.5, f"Eyes region drifted unexpectedly: {eye_diff}"
        assert mouth_diff > 15.0, f"Lower mouth did not receive synced update: {mouth_diff}"

        # Audio preservation check
        a7_wav = tmp / "a7.wav"
        a8_wav = tmp / "a8.wav"
        for src_m, dst_w in ((src_vid, a7_wav), (Path(res1["master_mp4_path"]), a8_wav)):
            run_media_cmd([settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error", "-i", str(src_m), "-vn", "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "1", str(dst_w)])
        p7, _ = read_wav_float32(a7_wav)
        p8, _ = read_wav_float32(a8_wav)
        p7_m = to_mono(p7)
        p8_m = to_mono(p8)
        n_cmp = min(len(p7_m), len(p8_m))
        corr = float(np.corrcoef(p7_m[:n_cmp], p8_m[:n_cmp])[0, 1])
        assert corr > 0.999, f"Stage 7 audio modified during Stage 8 mux: corr={corr}"

        # Second call hits Stage 8 per-turn cache cleanly
        res2 = compose_stage8_selective_lipsync(
            settings=settings,
            stage7_master_mp4=src_vid,
            ckpt_dir=cdir,
            target_language="hi",
            stage2_timeline=st2,
            stage3_cast=st3,
            stage5_payload=st5,
            stage6_payload=st6,
            enable_lipsync=True,
            remote_worker_url=worker_url,
            detector=det,
        )
        assert res2["cache_hits"] == 1 and res2["rendered_turns"] == 1, res2
    finally:
        srv.shutdown()
        srv.server_close()
    print("  [PASS] FPS round-trip, selective splice, eye-mask lock, audio-copy & clip cache verified.")


def gate_4_graceful_fallback_and_retry(settings: DubForgeSettings, tmp: Path, src_vid: Path) -> None:
    print("[4/6] Testing graceful offline/unloaded fallback & RemoteWorkerClient segment retry...")
    det = lambda _f, _t: [{"bbox": [200, 60, 360, 250], "yaw_asymmetry": 0.05}]
    st5 = {"turns": [{"turn_id": "turn_001", "speaker_id": "SPEAKER_00", "start_s": 0.0, "end_s": 1.0}]}

    r_off = compose_stage8_selective_lipsync(
        settings=settings, stage7_master_mp4=src_vid, ckpt_dir=tmp / "ckpt_g4_off",
        target_language="hi", stage5_payload=st5, enable_lipsync=False, detector=det,
    )
    assert r_off["status"] == "skipped" and r_off["skip_reason"] == "lipsync_disabled"
    assert r_off["frames_in"] == r_off["frames_out"] and r_off["audio_stream_preserved"] is True

    r_unloaded = compose_stage8_selective_lipsync(
        settings=settings, stage7_master_mp4=src_vid, ckpt_dir=tmp / "ckpt_g4_unl",
        target_language="hi", stage5_payload=st5, enable_lipsync=True,
        remote_worker_url="https://mock-unloaded.example",
        worker_health={"status": "ok", "musetalk_loaded": False},
        detector=det,
    )
    assert r_unloaded["status"] == "skipped" and r_unloaded["skip_reason"] == "musetalk_not_loaded"
    assert r_unloaded["frames_in"] == r_unloaded["frames_out"]

    r_offline = compose_stage8_selective_lipsync(
        settings=settings, stage7_master_mp4=src_vid, ckpt_dir=tmp / "ckpt_g4_net",
        target_language="hi", stage5_payload=st5, enable_lipsync=True,
        remote_worker_url="http://127.0.0.1:9", detector=det,
    )
    assert r_offline["status"] == "skipped" and r_offline["skip_reason"] == "worker_offline"

    # RemoteWorkerClient.call_remote_lipsync_segment transient HTTP 504 -> retry -> 200
    import httpx2 as _httpx2
    attempt_cnt = 0
    dummy_v = tmp / "seg_v.mp4"
    dummy_a = tmp / "seg_a.wav"
    dummy_v.write_bytes(b"mp4bytes")
    dummy_a.write_bytes(b"wavbytes")

    class _FakeSegHttpx:
        def __init__(self, timeout=None, follow_redirects=True):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kw):
            nonlocal attempt_cnt
            attempt_cnt += 1
            if attempt_cnt == 1:
                req = _httpx2.Request("POST", url)
                r504 = _httpx2.Response(504, request=req, text="Gateway Timeout")
                raise _httpx2.HTTPStatusError("504", request=req, response=r504)

            class _Ok:
                content = b"synced_mp4"
                headers = {"X-DubForge-Worker-Backend": "t4:musetalk-1.5", "X-DubForge-Frames-Out": "24"}
                def raise_for_status(self):
                    return None
            return _Ok()

    rwc = RemoteWorkerClient("https://mock-ls-retry.example")
    with mock.patch("engine.core.remote_worker.httpx2.Client", side_effect=lambda **kw: _FakeSegHttpx(**kw)):
        out_r = rwc.call_remote_lipsync_segment(
            turn_id="turn_001", video_file=dummy_v, audio_file=dummy_a, output_mp4=tmp / "seg_out.mp4", retry_delay_sec=0.0
        )
    assert attempt_cnt == 2 and out_r["frames_out"] == 24
    print("  [PASS] Graceful fallbacks & remote segment retry verified.")


def gate_5_checkpoints_cli_and_license_registry(settings: DubForgeSettings, tmp: Path, src_vid: Path) -> None:
    print("[5/6] Testing StageCheckpointManager.run_stage8 (0 Stage 1-7 re-runs), CLI & MuseTalk license...")
    reg = load_model_registry(ROOT / "models")
    m_entry = reg.get("musetalk-1.5")
    assert m_entry is not None and m_entry.commercial_safe is True and "MIT" in m_entry.license_spdx
    comp = get_musetalk_compliance_summary(ROOT / "models")
    assert comp["commercial_inference_allowed"] is True and len(comp["subcomponents"]) >= 4

    mgr = StageCheckpointManager(settings)
    cdir = tmp / "ckpt_g5"
    cdir.mkdir(parents=True, exist_ok=True)
    with (
        mock.patch.object(mgr, "run_stage7", return_value={
            "master_mp4_path": str(src_vid),
            "stage1": {"duration_sec": 6.0},
            "stage2": {"locked_singing_zones": []},
            "stage3": {"characters": []},
            "stage4": {"source_language": "te"},
            "stage5": {"turns": []},
            "stage6": {"clips": []},
        }) as mock_s7,
    ):
        st8 = mgr.run_stage8(src_vid, target_lang="hi", enable_lipsync=False, ckpt_dir=cdir)
        assert mock_s7.call_count == 1
        assert st8["status"] == "skipped" and (cdir / "stage8_lipsync_hi.json").exists()
        st8_cached = mgr.run_stage8(src_vid, target_lang="hi", enable_lipsync=False, ckpt_dir=cdir)
        assert st8_cached.get("cache_hit") is True

    cli_help = subprocess.check_output([sys.executable, str(ROOT / "scripts" / "audit_stage.py"), "--help"], text=True)
    assert "--enable-lipsync" in cli_help and "--skip-lipsync" in cli_help and "8" in cli_help
    print("  [PASS] Stage 8 checkpoint manager, CLI flags & MuseTalk license governance verified.")


def gate_6_notebook_zero_mmlab_audit() -> None:
    print("[6/6] Auditing Kaggle 2xT4 notebook for zero-MMLab MuseTalk 1.5, AST safety & v2.7.0 health...")
    nb = json.loads((ROOT / "notebooks" / "dubforge_t4_worker.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    full_src = "\n".join(code_cells)

    # AST parse every code cell (stripping Jupyter '!' and '%%' magics)
    for idx, src in enumerate(code_cells):
        cleaned = "\n".join(
            "" if (ln.lstrip().startswith("!") or ln.lstrip().startswith("%%")) else ln
            for ln in src.splitlines()
        )
        if cleaned.strip():
            ast.parse(cleaned)

    for banned in ("mmcv", "mmdet", "mmpose", "openmim", "bbox_shift"):
        assert banned not in full_src, f"Banned clause '{banned}' found in v2.7.0 notebook!"

    for req in (
        "DubForge v2.7.0",
        '"version": "2.7.0"',
        "ENABLE_MUSETALK",
        "_StandaloneMuseTalk15",
        "TMElyralab/MuseTalk",
        "musetalkV15/unet.pth",
        "musetalkV15/musetalk.json",
        "stabilityai/sd-vae-ft-mse",
        "openai/whisper-tiny",
        "/api/v1/lipsync/segment",
        "musetalk_loaded",
        "musetalk_device",
        "musetalk_error",
        '"cuda:1"',
    ):
        assert req in full_src, f"Notebook missing required MuseTalk clause: {req}"

    # Verify MuseTalk failure isolates cleanly without affecting IndicF5 or Chatterbox
    worker_cell = next(src for src in code_cells if "def _load_neural_lipsync" in src)
    worker_py = "\n".join(ln for ln in worker_cell.splitlines() if not ln.lstrip().startswith("%%"))
    ns: dict = {}
    exec(compile(worker_py, "<t4_worker_v27>", "exec"), ns)
    ns["_MODEL_STATUS"]["indic_f5_loaded"] = True
    with mock.patch.dict(ns, {"_probe_cuda": lambda: False}):
        res = ns["_load_neural_lipsync"]()
        assert res is None
        assert ns["_MODEL_STATUS"]["musetalk_loaded"] is False
        assert ns["_MODEL_STATUS"]["musetalk_error"]
        assert ns["_MODEL_STATUS"]["indic_f5_loaded"] is True
        h = ns["health"]()
        assert h["version"] == "2.7.0" and "musetalk_device" in h and "musetalk_error" in h

    print("  [PASS] Notebook AST, zero-MMLab MuseTalk 1.5 & failure isolation verified.")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="df_v27_") as td:
        tmp = Path(td)
        settings = DubForgeSettings(workspace_dir=tmp / "ws", db_path=tmp / "ws" / "test.sqlite")
        settings.ensure_directories()
        vid = gate_1_selective_face_turn_router(settings, tmp)
        gate_2_compositor_math_and_masks()
        gate_3_fps_roundtrip_and_lossless_splice(settings, tmp, vid)
        gate_4_graceful_fallback_and_retry(settings, tmp, vid)
        gate_5_checkpoints_cli_and_license_registry(settings, tmp, vid)
        gate_6_notebook_zero_mmlab_audit()
    print("\nALL 6 DUBFORGE v2.7.0 STAGE 8 MUSETALK LIP-SYNC GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
