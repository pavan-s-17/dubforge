"""v2.1 Zero-Mock Real Cinema Fix End-to-End Verification.

Verifies all 4 forensic requirements:
1. Zero OpenCV black-oval/ellipse drawing in lipsync_compositor.py and dubforge_t4_worker.ipynb;
   when no GPU lip-sync model is loaded, output frames are bit-exact (-c:v copy, mean_abs_diff == 0.0).
2. Native Devanagari Hindi text synthesizes via authentic Hindi neural TTS (Edge-TTS hi-IN-MadhurNeural /
   hi-IN-SwaraNeural or GPU Chatterbox) with ZERO 'In ' prefix, ZERO English Kokoro routing, and
   faster-whisper detects real Hindi ('hi') matching the actual Hindi words.
3. Singing intervals overlapping YAMNet singing windows (>=35%) or marked `is_singing=True` remain
   strictly skip_dub=True ('singing_detected') after Gemini Cinema Audio, while same-speaker turns <0.35s merge.
4. Shouting male segment (F0=215 Hz, gender='male') stays routed to a male Hindi voice even if a raw
   pitch cluster thought 'female', and finishes smoothly with spillover/atempo + 30ms fade without mid-word clipping.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from faster_whisper import WhisperModel
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.asr_engine import (  # noqa: E402
    ASREngine,
    _GeminiTranscriptOnlyLine,
    _GeminiTranscriptOnlyResponse,
    enforce_singing_locks,
    merge_contiguous_dialogue_segments,
)
from engine.core.emotion_analyzer import analyze_segment_emotion  # noqa: E402
from engine.core.lipsync_compositor import (  # noqa: E402
    LipSyncCompositor,
    LipSyncMode,
    RemoteWorkerConfig,
)
from engine.core.media_utils import (  # noqa: E402
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.core.voice_cloner import (  # noqa: E402
    VoiceCloner,
    sanitize_dubbing_tts_text,
)
from engine.db.database import (  # noqa: E402
    ChunkRecord,
    DatabaseManager,
    JobRecord,
    SegmentRecord,
    SpeakerRecord,
)
from engine.settings_store import save_runtime_settings  # noqa: E402


def _synth_formant_voice(
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    dur_sec: float,
    target_rms: float,
    sr: int = 16000,
) -> np.ndarray:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    phase = 2.0 * math.pi * f0_hz * t
    glottal = np.zeros(n, dtype=np.float32)
    for k in range(1, 24):
        if k * f0_hz < 0.46 * sr:
            glottal += (1.0 / (k ** 0.55)) * np.sin(k * phase)
    x = np.zeros(n, dtype=np.float32)
    for fk, bw, weight in zip(formants_hz, (80.0, 110.0, 140.0), (1.0, 0.72, 0.48)):
        r = math.exp(-math.pi * bw / sr)
        a1 = -2.0 * r * math.cos(2.0 * math.pi * fk / sr)
        a2 = r * r
        res = signal.lfilter([1.0 - r], [1.0, a1, a2], glottal).astype(np.float32)
        res_rms = float(np.sqrt(np.mean(res * res) + 1e-12))
        if res_rms > 1e-9:
            x += (weight / res_rms) * res
    x *= (0.75 + 0.25 * np.sin(2.0 * math.pi * 4.2 * t)).astype(np.float32)
    cur = float(np.sqrt(np.mean(x * x) + 1e-12))
    return (x * (target_rms / cur)).astype(np.float32)


def _decode_all_frames(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return np.asarray(frames, dtype=np.uint8)


def test_zero_artifact_lipsync(settings: DubForgeSettings, tmp: Path) -> None:
    print("[1/4] Verifying zero black-oval code & pixel-identical -c:v copy when GPU lip-sync unloaded...")
    ls_src = (REPO_ROOT / "engine" / "core" / "lipsync_compositor.py").read_text(encoding="utf-8")
    nb_src = (REPO_ROOT / "notebooks" / "dubforge_t4_worker.ipynb").read_text(encoding="utf-8")
    for forbidden in ("cv2.ellipse", "_synthesize_cpu_lipsync_crops", "_articulate_mouth_crop"):
        assert forbidden not in ls_src, f"Forbidden fake lip-sync token {forbidden} in lipsync_compositor.py!"
        assert forbidden not in nb_src, f"Forbidden fake lip-sync token {forbidden} in dubforge_t4_worker.ipynb!"
    for expected in ("chatterbox_loaded", "indic_parler_loaded", "musetalk_loaded", "status_code=503"):
        assert expected in nb_src, f"Missing honest T4 readiness check '{expected}' in notebook!"

    # Build a synthetic video with visible face region so detector flags active mouth frames
    tmp.mkdir(parents=True, exist_ok=True)
    raw_avi = tmp / "face_raw.avi"
    src_mp4 = tmp / "face_in.mp4"
    wav_in = tmp / "speech.wav"
    w, h, fps, n_frames = 320, 240, 24.0, 48
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for i in range(n_frames):
        img = np.full((h, w, 3), (28, 32, 38), dtype=np.uint8)
        cv2.circle(img, (160, 120), 62, (168, 195, 224), -1)
        cv2.circle(img, (140, 102), 6, (40, 40, 45), -1)
        cv2.circle(img, (180, 102), 6, (40, 40, 45), -1)
        mouth_h = 3 + int(7 * abs(math.sin(i * 0.45)))
        cv2.rectangle(img, (142, 146 - mouth_h), (178, 146 + mouth_h), (65, 70, 110), -1)
        writer.write(img)
    writer.release()

    sp = _synth_formant_voice(128.0, (600.0, 1340.0, 2400.0), 2.0, 0.25, sr=44100)
    write_wav_pcm16(wav_in, np.stack([sp, sp], axis=1), 44100)
    run_media_cmd(
        [
            settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-i", str(raw_avi), "-i", str(wav_in),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", str(src_mp4),
        ]
    )

    chunk = ChunkRecord(
        job_id="v21_ls",
        chunk_index=0,
        start_sec=0.0,
        end_sec=2.0,
        duration_sec=2.0,
        video_path=str(src_mp4),
        dubbed_audio_path=str(wav_in),
    )
    segs = [
        SegmentRecord(
            id="v21_ls_s0",
            job_id="v21_ls",
            chunk_index=0,
            segment_index=0,
            speaker_label="SPEAKER_00",
            start_sec=0.0,
            end_sec=2.0,
            chunk_start_sec=0.0,
            chunk_end_sec=2.0,
            segment_type="dialogue",
            skip_dub=False,
        )
    ]

    # Local mode (draft_musetalk without CUDA weights) must leave every pixel untouched
    comp_local = LipSyncCompositor(settings, mode=LipSyncMode.DRAFT_MUSETALK)
    res_local = comp_local.composite_chunk(chunk, segs, src_mp4, wav_in, tmp / "ws_local")
    assert res_local.compositor_backend == "passthrough_copy_no_gpu_model", res_local
    in_frames = _decode_all_frames(src_mp4)
    out_frames = _decode_all_frames(res_local.output_video_path)
    assert in_frames.shape == out_frames.shape and in_frames.size > 0
    mean_abs_diff = float(np.mean(np.abs(in_frames.astype(np.float32) - out_frames.astype(np.float32))))
    assert mean_abs_diff == 0.0, f"Expected pixel-identical pass-through, got mean_abs_diff={mean_abs_diff}"

    # Remote T4 reporting musetalk_loaded=False must also preserve native video untouched
    class _HonestNoMuseHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            if self.path == "/health":
                body = json.dumps(
                    {
                        "status": "ok",
                        "cuda_available": True,
                        "gpu_name": "Tesla T4",
                        "chatterbox_loaded": True,
                        "indic_parler_loaded": False,
                        "musetalk_loaded": False,
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _HonestNoMuseHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        comp_rem = LipSyncCompositor(
            settings,
            mode=LipSyncMode.REMOTE_T4,
            remote_worker=RemoteWorkerConfig(worker_url=f"http://127.0.0.1:{srv.server_address[1]}"),
        )
        res_rem = comp_rem.composite_chunk(chunk, segs, src_mp4, wav_in, tmp / "ws_rem")
        assert res_rem.compositor_backend == "passthrough_copy_no_gpu_model", res_rem
        rem_frames = _decode_all_frames(res_rem.output_video_path)
        assert float(np.mean(np.abs(in_frames.astype(np.float32) - rem_frames.astype(np.float32)))) == 0.0
    finally:
        srv.shutdown()
        srv.server_close()

    print("      Pixel-identical native -c:v copy verified (mean_abs_diff=0.0)")


def test_real_devanagari_hindi_tts_and_asr(settings: DubForgeSettings, tmp: Path) -> None:
    print("[2/4] Verifying native Hindi Edge-TTS synthesis (no 'In ' prefix, no English Kokoro) + Whisper HI check...")
    tmp.mkdir(parents=True, exist_ok=True)
    assert sanitize_dubbing_tts_text("In ये पैन-इंडिया आशिकों का प्रॉब्लम है!", "hi") == "ये पैन-इंडिया आशिकों का प्रॉब्लम है!"

    cloner = VoiceCloner(settings, mode="chatterbox_hi")
    line1 = "अरे मिस्टर! तुम मेरा पीछा क्यों कर रहे हो?"
    line2 = "ये पैन-इंडिया आशिकों का प्रॉब्लम है!"

    seg1 = SegmentRecord(
        id="hi_m",
        job_id="v21_hi",
        chunk_index=0,
        segment_index=0,
        speaker_label="SPEAKER_00",
        start_sec=0.0,
        end_sec=3.6,
        chunk_start_sec=0.0,
        chunk_end_sec=3.6,
        segment_type="dialogue",
        skip_dub=False,
        detected_lang="te",
        source_text="Hello mister!",
        translated_text=line1,
        emotion="shouting",
        intensity=1.65,
        source_rms_db=-9.5,
        gender="male",
    )
    seg2 = SegmentRecord(
        id="hi_f",
        job_id="v21_hi",
        chunk_index=0,
        segment_index=1,
        speaker_label="SPEAKER_01",
        start_sec=4.0,
        end_sec=7.6,
        chunk_start_sec=4.0,
        chunk_end_sec=7.6,
        segment_type="dialogue",
        skip_dub=False,
        detected_lang="te",
        source_text="Pan India lovers problem!",
        translated_text=line2,
        emotion="playful",
        intensity=1.05,
        source_rms_db=-14.0,
        gender="female",
    )

    r1 = cloner.synthesize_segment(seg1, speaker=None, target_language="hi", output_dir=tmp / "tts")
    r2 = cloner.synthesize_segment(seg2, speaker=None, target_language="hi", output_dir=tmp / "tts")
    print(f"      Line 1 -> engine={r1.engine}, voice={r1.voice_name}, dur={r1.raw_duration_sec}s")
    print(f"      Line 2 -> engine={r2.engine}, voice={r2.voice_name}, dur={r2.raw_duration_sec}s")

    assert "edge-tts-neural" in r1.engine or "chatterbox" in r1.engine, f"Unexpected Hindi backend: {r1.engine}"
    assert "kokoro" not in r1.engine.lower(), f"Hindi leaked into Kokoro: {r1.engine}"
    assert r1.voice_name == "hi-IN-MadhurNeural", f"Expected male Hindi voice, got {r1.voice_name}"
    assert r2.voice_name == "hi-IN-SwaraNeural", f"Expected female Hindi voice, got {r2.voice_name}"

    # Verify Whisper transcribes real Hindi speech with NO spurious leading "In "
    w_model = WhisperModel(str(settings.whisper_model_dir), device="cpu", compute_type="int8", local_files_only=True)
    for wav_p, label, expected_tokens in (
        (r1.tts_wav_path, "Line 1", ("अरे", "मिस्टर", "पीछा", "कर", "रहे")),
        (r2.tts_wav_path, "Line 2", ("पैन", "इंडिया", "आशिक", "प्रॉब्लम", "है")),
    ):
        pcm, sr = read_wav_float32(wav_p)
        m16 = np.pad(resample_mono(to_mono(pcm), sr, 16000), (2400, 2400)).astype(np.float32)
        wsegs, winfo = w_model.transcribe(m16, vad_filter=False, beam_size=3)
        heard = " ".join((ws.text or "").strip() for ws in wsegs).strip()
        det = str(getattr(winfo, "language", "") or "")
        print(f"      Whisper heard ({label}) [lang={det}, p={getattr(winfo, 'language_probability', 0.0):.2f}]: {heard}")
        assert det == "hi", f"Expected Hindi audio detection, got {det} ({heard})"
        low = heard.lower().lstrip(".,! ")
        assert not (low.startswith("in ") or low.startswith("इन ")), f"Spurious 'In ' prefix heard: {heard}"
        assert any(tok in heard for tok in expected_tokens), f"Hindi words missing in Whisper transcript: {heard}"


def test_singing_lock_and_segment_merge_with_gemini(settings: DubForgeSettings, tmp: Path) -> None:
    print("[3/4] Verifying Gemini Cinema singing lock (is_singing + >=35% YAMNet overlap) & <0.35s merging...")
    tmp.mkdir(parents=True, exist_ok=True)
    save_runtime_settings(
        settings,
        gemini_api_key="AIzaFakeCinemaV21Key",
        ai_studio_polish=True,
        gemini_model="gemini-3.8-flash",
    )

    sr = 44100
    dur = 10.0
    dlg_m = _synth_formant_voice(130.0, (610.0, 1330.0, 2420.0), 3.2, 0.25, sr=sr)
    sing_t = np.arange(int(3.0 * sr), dtype=np.float32) / float(sr)
    sing = (0.30 * np.sin(2.0 * math.pi * 440.0 * (1.0 + 0.015 * np.sin(2.0 * math.pi * 5.0 * sing_t)) * sing_t)).astype(np.float32)
    dlg = np.zeros(int(dur * sr), dtype=np.float32)
    dlg[int(0.5 * sr) : int(0.5 * sr) + len(dlg_m)] = dlg_m
    dlg[int(5.5 * sr) : int(5.5 * sr) + len(sing)] = sing
    dlg_wav = tmp / "dialogue.wav"
    write_wav_pcm16(dlg_wav, np.stack([dlg, dlg], axis=1), sr)

    db = DatabaseManager(tmp / "v21_asr.sqlite")
    db.create_job(
        JobRecord(
            id="j21",
            source_path=str(dlg_wav),
            source_language="te",
            target_language="hi",
            status="running",
            progress=0.0,
            duration_sec=dur,
            width=0,
            height=0,
            fps=0.0,
            audio_sample_rate=sr,
            has_video=False,
            output_path=None,
            workspace_dir=str(tmp),
        )
    )
    chunk = ChunkRecord(
        job_id="j21",
        chunk_index=0,
        start_sec=0.0,
        end_sec=dur,
        duration_sec=dur,
        video_path="",
        dialogue_stem_path=str(dlg_wav),
        metadata={"singing_windows": [[5.4, 7.3]]},
    )
    db.upsert_chunk(chunk)

    # Fragmented same-speaker lines (<0.35s gap) + interval overlapping YAMNet singing window + is_singing=True interval
    segs = [
        SegmentRecord(
            id="s_frag1",
            job_id="j21",
            chunk_index=0,
            segment_index=0,
            speaker_label="SPEAKER_00",
            start_sec=0.5,
            end_sec=1.8,
            chunk_start_sec=0.5,
            chunk_end_sec=1.8,
            segment_type="dialogue",
            skip_dub=False,
        ),
        SegmentRecord(
            id="s_frag2",
            job_id="j21",
            chunk_index=0,
            segment_index=1,
            speaker_label="SPEAKER_00",
            start_sec=2.0,
            end_sec=3.6,
            chunk_start_sec=2.0,
            chunk_end_sec=3.6,
            segment_type="dialogue",
            skip_dub=False,
        ),
        SegmentRecord(
            id="s_ov_sing",
            job_id="j21",
            chunk_index=0,
            segment_index=2,
            speaker_label="SPEAKER_00",
            start_sec=5.6,
            end_sec=7.2,
            chunk_start_sec=5.6,
            chunk_end_sec=7.2,
            segment_type="dialogue",
            skip_dub=False,
        ),
        SegmentRecord(
            id="s_gem_sing",
            job_id="j21",
            chunk_index=0,
            segment_index=3,
            speaker_label="SPEAKER_00",
            start_sec=7.5,
            end_sec=8.4,
            chunk_start_sec=7.5,
            chunk_end_sec=8.4,
            segment_type="dialogue",
            skip_dub=False,
        ),
    ]
    db.replace_chunk_segments("j21", 0, segs)

    mock_gemini = SimpleNamespace(
        parsed=_GeminiTranscriptOnlyResponse(
            segments=[
                _GeminiTranscriptOnlyLine(
                    segment_id="s_frag1",
                    source_text="నేను వచ్చాను",
                    detected_lang="te",
                    speaker_id="SPEAKER_00",
                    gender="male",
                    is_singing=False,
                    emotion="tense",
                    intensity=0.75,
                ),
                _GeminiTranscriptOnlyLine(
                    segment_id="s_frag2",
                    source_text="ఎక్కడికి వెళ్ళావు?",
                    detected_lang="te",
                    speaker_id="SPEAKER_00",
                    gender="male",
                    is_singing=False,
                    emotion="tense",
                    intensity=0.80,
                ),
                # Simulate Gemini accidentally returning dialogue for a YAMNet singing window!
                _GeminiTranscriptOnlyLine(
                    segment_id="s_ov_sing",
                    source_text="ఓ ప్రియా ప్రియా",
                    detected_lang="te",
                    speaker_id="SPEAKER_00",
                    gender="male",
                    is_singing=False,
                    emotion="romantic",
                    intensity=0.60,
                ),
                # And Gemini explicitly flagging a song verse outside YAMNet range with is_singing=True
                _GeminiTranscriptOnlyLine(
                    segment_id="s_gem_sing",
                    source_text="",
                    detected_lang="te",
                    speaker_id="SPEAKER_00",
                    gender="male",
                    is_singing=True,
                    emotion="romantic",
                    intensity=0.60,
                ),
            ]
        )
    )

    asr = ASREngine(settings)
    with patch("google.genai.Client") as mcli:
        mcli.return_value.models.generate_content.return_value = mock_gemini
        asr.transcribe_chunk(
            job_id="j21",
            chunk=chunk,
            segments=segs,
            speakers=[],
            source_language="te",
            target_language="hi",
            db=db,
            job_workspace=tmp / "ws",
            asr_mode="gemini_cinema",
        )

    final_segs = db.get_segments("j21", chunk_index=0)
    # Apply pipeline_runner cross-checks too
    final_segs = enforce_singing_locks(final_segs, singing_windows=chunk.metadata["singing_windows"])
    final_segs = merge_contiguous_dialogue_segments(final_segs, target_language="hi", max_gap_sec=0.35)

    dlg_after = [s for s in final_segs if not s.skip_dub]
    locked_after = [s for s in final_segs if s.skip_dub]
    assert len(dlg_after) == 1, f"Expected <0.35s fragments to merge into 1 segment, got {len(dlg_after)}"
    # Stage 4 is strictly decoupled from target translation: verified source_text merges cleanly & translated_text stays empty until Stage 5
    assert dlg_after[0].translated_text == "", dlg_after[0].translated_text
    assert "నేను వచ్చాను" in dlg_after[0].source_text and "ఎక్కడికి వెళ్ళావు?" in dlg_after[0].source_text, dlg_after[0].source_text
    assert len(locked_after) == 2, f"Expected both singing intervals strictly locked, got {len(locked_after)}"
    for ls in locked_after:
        assert ls.skip_dub is True
        assert ls.lock_reason == "singing_detected"
        assert ls.translated_text == ""
    print(f"      Merged Stage 4 source='{dlg_after[0].source_text}' | Singing intervals locked={len(locked_after)}")


def test_shouting_male_gender_and_no_midword_clipping(settings: DubForgeSettings, tmp: Path) -> None:
    print("[4/4] Verifying shouting male @ 215 Hz stays male + spillover prevents mid-word clipping...")
    tmp.mkdir(parents=True, exist_ok=True)
    shout_16k = _synth_formant_voice(215.0, (615.0, 1345.0, 2410.0), 1.6, 0.30, sr=16000)

    # Even if noisy SpeakerBank raw pitch cluster said 'female' (262Hz), formant/Gemini 'male' wins!
    emo = analyze_segment_emotion(
        shout_16k,
        sr=16000,
        source_text="Ey! Stop right there right now!",
        hint_gender="male",
        speaker_gender="female",
        source_language="te",
        target_language="hi",
    )
    assert emo.gender == "male", f"Shouting male @ 215 Hz misclassified: {emo}"

    sr = 44100
    chunk_dur = 7.0
    silent = np.zeros((int(chunk_dur * sr), 2), dtype=np.float32)
    orig_wav = tmp / "orig.wav"
    dlg_wav = tmp / "dlg.wav"
    mus_wav = tmp / "mus.wav"
    sfx_wav = tmp / "sfx.wav"
    shout_44 = resample_mono(shout_16k, 16000, sr)
    write_wav_pcm16(orig_wav, silent, sr)
    write_wav_pcm16(dlg_wav, np.stack([shout_44, shout_44], axis=1), sr)
    write_wav_pcm16(mus_wav, silent, sr)
    write_wav_pcm16(sfx_wav, silent, sr)

    src_vid = tmp / "clip_in.mp4"
    run_media_cmd(
        [
            settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=#0b0d10:s=320x180:d={chunk_dur}:r=24",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src_vid),
        ]
    )

    db = DatabaseManager(tmp / "clip.sqlite")
    db.create_job(
        JobRecord(
            id="j_clip",
            source_path=str(src_vid),
            source_language="te",
            target_language="hi",
            status="running",
            progress=0.0,
            duration_sec=chunk_dur,
            width=320,
            height=180,
            fps=24.0,
            audio_sample_rate=sr,
            has_video=True,
            output_path=None,
            workspace_dir=str(tmp),
        )
    )
    chunk = ChunkRecord(
        job_id="j_clip",
        chunk_index=0,
        start_sec=0.0,
        end_sec=chunk_dur,
        duration_sec=chunk_dur,
        video_path=str(src_vid),
        audio_path=str(orig_wav),
        dialogue_stem_path=str(dlg_wav),
        music_stem_path=str(mus_wav),
        effects_stem_path=str(sfx_wav),
    )
    db.upsert_chunk(chunk)

    # Speaker record wrongly labeled female at 262 Hz in SpeakerBank, while segment is verified 'male'
    wrong_pitch_spk = SpeakerRecord(
        job_id="j_clip",
        speaker_label="SPEAKER_01",
        display_name="Speaker 2",
        ref_wav_path="",
        ref_start_sec=0.0,
        ref_end_sec=1.5,
        snr_db=22.0,
        total_speaking_sec=3.0,
        pitch_median_hz=262.0,
        gender="female",
    )
    # 2.8s cue followed by silent gap: requires +0.25s spillover / <=1.30x atempo to keep complete final word!
    seg = SegmentRecord(
        id="seg_shout",
        job_id="j_clip",
        chunk_index=0,
        segment_index=0,
        speaker_label="SPEAKER_01",
        start_sec=0.5,
        end_sec=3.3,
        chunk_start_sec=0.5,
        chunk_end_sec=3.3,
        segment_type="dialogue",
        skip_dub=False,
        detected_lang="te",
        source_text="Mister why are you following me right now?!",
        translated_text="अरे मिस्टर! तुम मेरा पीछा क्यों कर रहे हो?",
        emotion=emo.emotion,
        intensity=emo.intensity,
        source_rms_db=emo.source_rms_db,
        gender="male",
    )
    db.replace_speakers("j_clip", [wrong_pitch_spk])
    db.replace_chunk_segments("j_clip", 0, [seg])

    cloner = VoiceCloner(settings, mode="chatterbox_hi")
    res = cloner.synthesize_segment(seg, wrong_pitch_spk, "hi", tmp / "tts_clip", dialogue_wav_path=dlg_wav)
    assert res.voice_name == "hi-IN-MadhurNeural", f"Expected male voice despite SpeakerBank=female, got {res.voice_name}"
    seg.tts_audio_path = str(res.tts_wav_path)
    seg.atempo_factor = res.atempo_factor
    db.replace_chunk_segments("j_clip", 0, [seg])
    cloner.compose_and_mux_chunk(chunk, [seg], tmp)

    bus_pcm, bus_sr = read_wav_float32(tmp / "mix" / "chunk_0000_dubbed_dialogue.wav")
    bus_mono = to_mono(bus_pcm)
    end_edge = slice_audio(bus_mono, bus_sr, 3.25, 3.60)
    assert np.max(np.abs(end_edge[-int(0.015 * bus_sr) :])) < 0.02, "Expected clean faded tail at segment end!"
    w_model = WhisperModel(str(settings.whisper_model_dir), device="cpu", compute_type="int8", local_files_only=True)
    m16 = np.pad(resample_mono(slice_audio(bus_mono, bus_sr, 0.45, 3.70), bus_sr, 16000), (1600, 1600)).astype(np.float32)
    wsegs, _ = w_model.transcribe(m16, language="hi", vad_filter=False)
    heard = " ".join((ws.text or "").strip() for ws in wsegs).strip()
    print(f"      Shout male voice={res.voice_name}, atempo={res.atempo_factor}, Whisper='{heard}'")
    assert any(end_tok in heard for end_tok in ("हो", "रहे", "कर")), f"Sentence tail clipped in '{heard}'"


def main() -> None:
    print("=== DubForge v2.1 Zero-Mock Real Cinema Verification ===")
    tmp_root = Path(tempfile.mkdtemp(prefix="dubforge_v21_test_"))
    try:
        ws = tmp_root / "ws"
        settings = DubForgeSettings(
            workspace_dir=ws,
            db_path=ws / "v21.sqlite",
            models_dir=REPO_ROOT / "models",
        )
        test_zero_artifact_lipsync(settings, tmp_root / "t1")
        test_real_devanagari_hindi_tts_and_asr(settings, tmp_root / "t2")
        test_singing_lock_and_segment_merge_with_gemini(settings, tmp_root / "t3")
        test_shouting_male_gender_and_no_midword_clipping(settings, tmp_root / "t4")
        print("=== ALL v2.1 ZERO-MOCK REAL CINEMA CHECKS PASSED ===")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
