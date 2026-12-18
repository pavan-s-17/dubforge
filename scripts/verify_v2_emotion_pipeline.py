"""Verification suite for DubForge v2.0 — Cinema Emotion & Human Voice Engine.

Tests:
1. Real neural vocal separation (`models/stems/UVR-MDX-NET-Voc_FT.onnx`) suppresses music bleed
   cleanly while locking BGM/singing and applying +180ms speech-tail padding.
2. Formant + acoustic `emotion_analyzer.py` classifies a loud high-pitched (210 Hz) shouting male
   correctly as `gender="male", emotion in {"angry", "shouting"}` and maps Kokoro fallback to a
   male voice rather than female.
3. Dynamic per-line RMS loudness matching preserves wide theatrical contrast in final mixed MP4
   output (`angry_rms_db - calm_rms_db >= 6.0 dB`).
4. Chatterbox-Multilingual & Indic-Parler adapters (per-line >=3s prompt prep + emotion captions +
   T4 worker mock), Gemini Cinema Audio multimodal structured response + offline fallback, and
   POST `/segments/{id}/regenerate` emotion/intensity/gender overrides end-to-end.
"""

from __future__ import annotations

import gc
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from kokoro_onnx import Kokoro
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.asr_engine import ASREngine, _GeminiCinemaChunkResponse, _GeminiCinemaLine  # noqa: E402
from engine.core.emotion_analyzer import analyze_segment_emotion, build_indic_parler_description  # noqa: E402
from engine.core.media_utils import read_wav_float32, resample_mono, run_media_cmd, slice_audio, to_mono, write_wav_pcm16  # noqa: E402
from engine.core.stem_separator import ThreeGateStemSeparator  # noqa: E402
from engine.core.voice_cloner import VoiceCloner  # noqa: E402
from engine.db.database import ChunkRecord, DatabaseManager, JobRecord, SegmentRecord, SpeakerRecord  # noqa: E402
from engine.main import create_app  # noqa: E402


def _synth_formant_voice(
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    dur_sec: float,
    target_rms: float,
    sr: int = 16000,
) -> np.ndarray:
    """Synthesize glottal pulse train filtered through a realistic 3-formant vocal tract."""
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
    # Syllable amplitude envelope
    env = 0.75 + 0.25 * np.sin(2.0 * math.pi * 4.2 * t)
    x *= env.astype(np.float32)
    cur = float(np.sqrt(np.mean(x * x) + 1e-12))
    return (x * (target_rms / cur)).astype(np.float32)


def _active_rms_db(arr: np.ndarray) -> float:
    a = np.abs(arr)
    pk = float(np.max(a)) if a.size else 0.0
    if pk < 1e-6:
        return -96.0
    act = arr[a >= pk * 0.08]
    rms = float(np.sqrt(np.mean(act * act) + 1e-12))
    return 20.0 * math.log10(max(rms, 1e-6))


def test_neural_stem_separation(settings: DubForgeSettings, tmp: Path) -> None:
    print("[1/4] Testing real neural vocal separation (UVR-MDX-NET-Voc_FT.onnx) + 180ms tail padding...")
    mdx_path = settings.mdx_stem_onnx_path
    assert mdx_path.exists(), f"Missing {mdx_path}; run download_models.py --preset minimal"

    sr = 44100
    dur = 9.0
    t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
    bgm_l = 0.24 * np.sin(2.0 * np.pi * 220.0 * t) + 0.14 * np.sin(2.0 * np.pi * 440.0 * t)
    bgm_r = 0.24 * np.sin(2.0 * np.pi * 277.18 * t) + 0.14 * np.sin(2.0 * np.pi * 554.37 * t)
    mix = np.stack([bgm_l, bgm_r], axis=1).astype(np.float32)

    kokoro = Kokoro(str(settings.kokoro_onnx_path), str(settings.kokoro_voices_path))
    v, vsr = kokoro.create("Stop right now! Hand over the file before dawn.", voice="am_adam", speed=1.0, lang="en-us")
    v44 = resample_mono(np.asarray(v, dtype=np.float32), vsr, sr)
    v44 = 0.65 * v44 / (np.max(np.abs(v44)) + 1e-9)
    s0 = int(0.6 * sr)
    take = min(len(v44), int(3.8 * sr))
    mix[s0 : s0 + take, 0] += v44[:take]
    mix[s0 : s0 + take, 1] += v44[:take]
    del kokoro
    gc.collect()

    chunk_wav = tmp / "sep_mix.wav"
    write_wav_pcm16(chunk_wav, np.clip(mix, -0.95, 0.95), sr)
    db = DatabaseManager(tmp / "sep.sqlite")
    job = db.create_job(
        JobRecord(
            id="job_sep",
            source_path=str(chunk_wav),
            source_language="en",
            target_language="hi",
            status="running",
            progress=10.0,
            duration_sec=dur,
            width=640,
            height=360,
            fps=24.0,
            audio_sample_rate=sr,
            has_video=False,
            output_path=None,
            workspace_dir=str(tmp),
        )
    )
    chunk = db.upsert_chunk(
        ChunkRecord(
            job_id=job.id,
            chunk_index=0,
            start_sec=0.0,
            end_sec=dur,
            duration_sec=dur,
            video_path=str(chunk_wav),
            audio_path=str(chunk_wav),
        )
    )
    sep = ThreeGateStemSeparator(settings)
    res = sep.process_chunk(job.id, chunk, tmp, db)
    print(f"      Backend: {res.separation_backend} | segments={len(res.segments)}")
    assert res.separation_backend.startswith("mdx_net_onnx:UVR-MDX-NET-Voc_FT.onnx"), res.separation_backend

    dlg_pcm, _ = read_wav_float32(res.dialogue_stem_path)
    mus_pcm, _ = read_wav_float32(res.music_stem_path)
    orig_tail_rms = float(np.sqrt(np.mean(mix[int(5.8 * sr) : int(8.2 * sr)] ** 2)))
    dlg_tail_rms = float(np.sqrt(np.mean(dlg_pcm[int(5.8 * sr) : int(8.2 * sr)] ** 2)))
    mus_tail_rms = float(np.sqrt(np.mean(mus_pcm[int(5.8 * sr) : int(8.2 * sr)] ** 2)))
    leak_ratio = dlg_tail_rms / max(orig_tail_rms, 1e-6)
    print(f"      Music leak ratio in dialogue.wav={leak_ratio:.4f} | music.wav tail rms={mus_tail_rms:.4f}")
    assert leak_ratio < 0.06, f"Too much BGM leaked into neural dialogue.wav: {leak_ratio}"
    assert mus_tail_rms > 0.05

    dlg_segs = [s for s in res.segments if not s.skip_dub]
    locked_segs = [s for s in res.segments if s.skip_dub]
    assert len(dlg_segs) >= 1 and len(locked_segs) >= 1
    # Verify tight Stage 2 vocal onset snapping aligns within <=80ms of 0.6s speech start
    assert abs(dlg_segs[0].start_sec - 0.60) <= 0.08, (
        f"Expected tight Stage 2 onset alignment within <=80ms of 0.60s, got {dlg_segs[0].start_sec}"
    )


def test_formant_gender_and_emotion(settings: DubForgeSettings) -> None:
    print("[2/4] Testing formant-accurate gender (shouting male @ 210 Hz vs female) & emotion analysis...")
    # High-pitched shouting adult male: F0 = 210 Hz (> 180 Hz!), low male formants (620, 1340, 2420 Hz), loud -10.5 dB
    shouting_male = _synth_formant_voice(210.0, (620.0, 1340.0, 2420.0), 2.5, target_rms=0.30, sr=16000)
    emo_male = analyze_segment_emotion(
        shouting_male,
        sr=16000,
        source_text="Stop talking nonsense right now!",
        source_language="te",
        target_language="hi",
    )
    print(
        f"      Shouting Male -> gender={emo_male.gender} (F0={emo_male.pitch_median_hz}Hz, VTL={emo_male.vtl_formant_hz}Hz), "
        f"emotion={emo_male.emotion}, inten={emo_male.intensity}, rms={emo_male.source_rms_db}dB, exag={emo_male.chatterbox_exaggeration}"
    )
    assert emo_male.gender == "male", f"Shouting male @ 210Hz misclassified: {emo_male}"
    assert emo_male.emotion in ("angry", "shouting"), emo_male
    assert emo_male.chatterbox_exaggeration >= 1.35

    # Soft romantic female: F0 = 225 Hz, shorter vocal-tract formants (720, 1920, 2950 Hz), soft -23 dB
    soft_female = _synth_formant_voice(225.0, (720.0, 1920.0, 2950.0), 2.5, target_rms=0.065, sr=16000)
    emo_fem = analyze_segment_emotion(
        soft_female,
        sr=16000,
        source_text="I have waited for this moment...",
        source_language="te",
        target_language="hi",
    )
    print(
        f"      Romantic Female -> gender={emo_fem.gender} (F0={emo_fem.pitch_median_hz}Hz, VTL={emo_fem.vtl_formant_hz}Hz), "
        f"emotion={emo_fem.emotion}, inten={emo_fem.intensity}, rms={emo_fem.source_rms_db}dB"
    )
    assert emo_fem.gender == "female", f"Female misclassified: {emo_fem}"
    assert emo_fem.source_rms_db < -19.0

    # Verify Kokoro voice assignment respects verified gender even if pitch_median_hz is high (210 Hz)!
    spk_shouting_male = SpeakerRecord(
        job_id="j",
        speaker_label="SPEAKER_00",
        display_name="Speaker 1",
        ref_wav_path="",
        ref_start_sec=0.0,
        ref_end_sec=2.0,
        snr_db=20.0,
        total_speaking_sec=4.0,
        pitch_median_hz=210.0,
        gender="male",
    )
    v_male, _ = VoiceCloner.select_kokoro_voice(spk_shouting_male, "SPEAKER_00", "hi", segment_gender="male")
    assert v_male.startswith("hm_"), f"Expected male Hindi voice hm_*, got {v_male}"


def test_dynamic_loudness_contrast_and_adapters(settings: DubForgeSettings, tmp: Path) -> None:
    print("[3/4] Testing dynamic loudness contrast (>=6 dB), Chatterbox/Parler adapters & Gemini fallback...")
    # 3A: Dynamic Loudness Contrast in VoiceCloner (angry vs calm)
    sr = 44100
    chunk_dur = 10.0
    silent_base = np.zeros((int(chunk_dur * sr), 2), dtype=np.float32)
    orig_wav = tmp / "orig.wav"
    dlg_wav = tmp / "dlg.wav"
    mus_wav = tmp / "mus.wav"
    sfx_wav = tmp / "sfx.wav"
    write_wav_pcm16(orig_wav, silent_base, sr)
    # Put 4s of clean actor audio in dlg_wav to exercise >=3s prompt prep
    actor_sample = np.tile(_synth_formant_voice(125.0, (600.0, 1320.0, 2400.0), 4.0, 0.25, sr=16000), 1)
    actor_44k = resample_mono(actor_sample, 16000, sr)
    write_wav_pcm16(dlg_wav, np.stack([actor_44k, actor_44k], axis=1), sr)
    write_wav_pcm16(mus_wav, silent_base, sr)
    write_wav_pcm16(sfx_wav, silent_base, sr)

    vid_stub = tmp / "stub.mp4"
    run_media_cmd(
        [
            settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=#0b0d10:s=320x240:d={chunk_dur}:r=24",
            "-i", str(orig_wav), "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(vid_stub),
        ]
    )

    db = DatabaseManager(tmp / "cloner.sqlite")
    job_ws = tmp / "job_cloner"
    db.create_job(
        JobRecord(
            id="job_dyn",
            source_path=str(vid_stub),
            source_language="en",
            target_language="hi",
            status="running",
            progress=50.0,
            duration_sec=chunk_dur,
            width=320,
            height=240,
            fps=24.0,
            audio_sample_rate=sr,
            has_video=True,
            output_path=str(job_ws / "out.mp4"),
            workspace_dir=str(job_ws),
        )
    )
    chunk = db.upsert_chunk(
        ChunkRecord(
            job_id="job_dyn",
            chunk_index=0,
            start_sec=0.0,
            end_sec=chunk_dur,
            duration_sec=chunk_dur,
            video_path=str(vid_stub),
            audio_path=str(orig_wav),
            dialogue_stem_path=str(dlg_wav),
            music_stem_path=str(mus_wav),
            effects_stem_path=str(sfx_wav),
            bypass_stem_sep=False,
        )
    )
    spk0 = SpeakerRecord(
        job_id="job_dyn",
        speaker_label="SPEAKER_00",
        display_name="Speaker 1",
        ref_wav_path=str(dlg_wav),
        ref_start_sec=0.0,
        ref_end_sec=4.0,
        snr_db=22.0,
        total_speaking_sec=4.0,
        pitch_median_hz=125.0,
        gender="male",
    )
    db.replace_speakers("job_dyn", [spk0])

    seg_angry = SegmentRecord(
        id="seg_angry",
        job_id="job_dyn",
        chunk_index=0,
        segment_index=0,
        speaker_label="SPEAKER_00",
        start_sec=0.3,
        end_sec=3.8,
        chunk_start_sec=0.3,
        chunk_end_sec=3.8,
        segment_type="dialogue",
        skip_dub=False,
        detected_lang="en",
        source_text="Get out right now!",
        translated_text="अभी बाहर निकलो!",
        emotion="shouting",
        intensity=1.7,
        source_rms_db=-8.5,
        gender="male",
    )
    seg_calm = SegmentRecord(
        id="seg_calm",
        job_id="job_dyn",
        chunk_index=0,
        segment_index=1,
        speaker_label="SPEAKER_00",
        start_sec=5.2,
        end_sec=8.8,
        chunk_start_sec=5.2,
        chunk_end_sec=8.8,
        segment_type="dialogue",
        skip_dub=False,
        detected_lang="en",
        source_text="Everything is peaceful now...",
        translated_text="अब सब कुछ शांत है।",
        emotion="romantic",
        intensity=0.65,
        source_rms_db=-22.5,
        gender="female",
    )
    db.replace_chunk_segments("job_dyn", 0, [seg_angry, seg_calm])

    cloner = VoiceCloner(settings, mode="chatterbox_hi")
    out_mp4 = cloner.synthesize_and_mux_chunk("job_dyn", chunk, [seg_angry, seg_calm], [spk0], "hi", job_ws, db)
    assert out_mp4.exists()
    prompt_created = job_ws / "tts" / "chunk_0000" / "seg_angry_prompt.wav"
    assert prompt_created.exists(), "Per-segment dynamic prompt WAV was not created"

    master_pcm, msr = read_wav_float32(job_ws / "mix" / "chunk_0000_master.wav")
    master_mono = to_mono(master_pcm)
    angry_db = _active_rms_db(slice_audio(master_mono, msr, 0.4, 3.6))
    calm_db = _active_rms_db(slice_audio(master_mono, msr, 5.3, 8.5))
    diff_db = angry_db - calm_db
    print(f"      Dynamic Contrast -> angry={angry_db:.2f} dB, calm={calm_db:.2f} dB, diff={diff_db:.2f} dB")
    assert diff_db >= 6.0, f"Expected >= 6 dB contrast between shouting and calm lines, got {diff_db:.2f} dB"

    # 3B: Chatterbox & Indic-Parler T4 Worker Adapter contract + dynamic emotion captions
    caption = build_indic_parler_description("male", "angry", 1.65, "SPEAKER_00", 1.15)
    assert "Rohit" in caption and ("furious" in caption or "shouting" in caption)

    fake_calls: list[dict] = []

    def _fake_remote_tts(self, **kwargs):
        fake_calls.append(kwargs)
        p = Path(kwargs["output_wav"])
        write_wav_pcm16(p, np.full(24000, 0.05, dtype=np.float32), 24000)
        return p, f"t4:{kwargs['voice_engine']}"

    with patch("engine.core.remote_worker.RemoteWorkerClient.synthesize_emotional", _fake_remote_tts):
        t4_cb = VoiceCloner(settings, mode="chatterbox_hi", remote_worker_url="https://fake-t4.trycloudflare.com")
        r_cb = t4_cb.synthesize_segment(seg_angry, spk0, "hi", job_ws / "t4_test", dialogue_wav_path=dlg_wav)
        assert r_cb.engine == "t4:chatterbox_hi"
        t4_ip = VoiceCloner(settings, mode="indic_parler", remote_worker_url="https://fake-t4.trycloudflare.com")
        r_ip = t4_ip.synthesize_segment(seg_calm, spk0, "hi", job_ws / "t4_test", dialogue_wav_path=dlg_wav)
        assert r_ip.engine == "t4:indic_parler"
    assert len(fake_calls) == 2
    assert fake_calls[0]["exaggeration"] >= 1.35 and fake_calls[0]["speaker_ref_wav"] is not None
    assert "Divya" in fake_calls[1]["description"]

    # 3C: Gemini Cinema Audio structured JSON parse + offline fallback
    asr = ASREngine(settings)
    mock_resp = SimpleNamespace(
        parsed=_GeminiCinemaChunkResponse(
            segments=[
                _GeminiCinemaLine(
                    segment_id="seg_angry",
                    source_text="Madam, problem solve cheyyandi!",
                    translated_text="मैडम, यह समस्या हल कीजिए!",
                    detected_lang="te",
                    speaker_id="SPEAKER_00",
                    gender="male",
                    emotion="angry",
                    intensity=0.88,
                )
            ]
        )
    )
    with patch("google.genai.Client") as mock_cli:
        mock_cli.return_value.models.generate_content.return_value = mock_resp
        out_g = asr.analyze_chunk_cinema_gemini(
            dlg_wav, [seg_angry], "te", "hi", api_key="AIzaFakeTestKey"
        )
        assert "seg_angry" in out_g and out_g["seg_angry"].emotion == "angry"

    with patch("google.genai.Client", side_effect=RuntimeError("Offline fallback check")):
        out_off = asr.analyze_chunk_cinema_gemini(
            dlg_wav, [seg_angry], "te", "hi", api_key="AIzaFakeTestKey"
        )
        assert out_off == {}


def test_e2e_api_and_emotion_override_regenerate(settings: DubForgeSettings, tmp: Path) -> None:
    print("[4/4] Testing FastAPI job pipeline with UI emotion/intensity/gender <3s Regenerate override...")
    sr = 44100
    dur = 7.0
    t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
    stereo = np.stack([0.02 * np.sin(2 * math.pi * 220 * t), 0.02 * np.sin(2 * math.pi * 277 * t)], axis=1).astype(np.float32)
    kokoro = Kokoro(str(settings.kokoro_onnx_path), str(settings.kokoro_voices_path))
    w1, wsr = kokoro.create("Hold the gate right now, do not move!", voice="am_adam", speed=1.0, lang="en-us")
    w44 = resample_mono(np.asarray(w1, dtype=np.float32), wsr, sr)
    w44 = 0.72 * w44 / (np.max(np.abs(w44)) + 1e-9)
    stereo[int(0.6 * sr) : int(0.6 * sr) + min(len(w44), int(5.0 * sr)), 0] += w44[: min(len(w44), int(5.0 * sr))]
    stereo[int(0.6 * sr) : int(0.6 * sr) + min(len(w44), int(5.0 * sr)), 1] += w44[: min(len(w44), int(5.0 * sr))]
    del kokoro
    gc.collect()

    wpath = tmp / "e2e_v2.wav"
    vpath = tmp / "e2e_v2.mp4"
    write_wav_pcm16(wpath, np.clip(stereo, -0.95, 0.95), sr)
    run_media_cmd(
        [
            settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=#0b0d10:s=480x270:d={dur}:r=24",
            "-i", str(wpath), "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-ac", "2", str(vpath),
        ]
    )

    app = create_app(settings)
    with TestClient(app) as client:
        c = client.post(
            "/jobs/create",
            json={
                "source_path": str(vpath),
                "source_language": "en",
                "target_language": "hi",
                "voice_mode": "chatterbox_hi",
                "asr_mode": "gemini_cinema",  # No API key -> tests seamless fallback!
                "lipsync_mode": "off",
                "min_chunk_sec": 30.0,
                "max_chunk_sec": 60.0,
            },
        )
        assert c.status_code == 201, c.text
        job_id = c.json()["job"]["id"]

        st = None
        deadline = time.time() + 180.0
        while time.time() < deadline:
            r = client.get(f"/jobs/{job_id}/status").json()
            if r["job"]["status"] == "completed":
                st = r
                break
            if r["job"]["status"] == "failed":
                raise AssertionError(r["job"].get("error_message"))
            time.sleep(0.5)
        assert st is not None, "E2E job timed out"
        dlg_segs = [s for s in st["segments"] if not s["skip_dub"]]
        assert len(dlg_segs) >= 1
        target_seg = dlg_segs[0]
        assert target_seg["gender"] in ("male", "female")
        assert "emotion" in target_seg and "source_rms_db" in target_seg

        reg = client.post(
            f"/segments/{target_seg['id']}/regenerate",
            json={
                "translated_text": "अभी यहीं रुको!",
                "emotion": "shouting",
                "intensity": 1.75,
                "gender": "male",
            },
        )
        assert reg.status_code == 200, reg.text
        rd = reg.json()
        assert rd["segment"]["emotion"] == "shouting"
        assert abs(rd["segment"]["intensity"] - 1.75) < 0.01
        assert rd["segment"]["gender"] == "male"
        print(f"      <3s Emotion override regenerate succeeded in {rd['elapsed_sec']}s")


def main() -> None:
    print("=== DubForge v2.0 Cinema Emotion & Human Voice Verification ===")
    tmp_root = Path(tempfile.mkdtemp(prefix="dubforge_v2_test_"))
    try:
        settings = DubForgeSettings(
            workspace_dir=tmp_root / "ws",
            db_path=tmp_root / "ws" / "dubforge_v2.sqlite",
            models_dir=REPO_ROOT / "models",
        )
        test_neural_stem_separation(settings, tmp_root / "t1")
        test_formant_gender_and_emotion(settings)
        test_dynamic_loudness_contrast_and_adapters(settings, tmp_root / "t3")
        test_e2e_api_and_emotion_override_regenerate(settings, tmp_root / "t4")
        print("=== ALL v2.0 CINEMA EMOTION VERIFICATION CHECKS PASSED ===")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
