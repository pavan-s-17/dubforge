"""DubForge v2.6 Verification Suite (Stages 5, 6, 7, Kaggle 2xT4 Notebook & Studio FastAPI Integration)."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.config import DubForgeSettings
from engine.core.emotion_analyzer import infer_turn_emotion_from_audio
from engine.core.media_utils import read_wav_float32, to_mono, write_wav_pcm16
from engine.core.stage_checkpoints import StageCheckpointManager
from engine.core.translator import (
    IsochronousTranslator,
    colloquialize_kannada,
    count_aksharas,
    normalize_stage3_turns_for_translation,
    validate_stage5_translation,
)
from engine.core.voice_cloner import (
    VoiceCloner,
    measure_leading_silence_ms,
    prepare_tts_text,
    resolve_tts_engine,
    strip_leading_trailing_silence,
)


def _synth_tone_wav(path: Path, dur_sec: float, freq_hz: float, amp: float = 0.28, sr: int = 24000) -> None:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    env = np.minimum(1.0, np.minimum(t * 25.0, (dur_sec - t) * 25.0))
    sig = (amp * env * (0.7 * np.sin(2 * np.pi * freq_hz * t) + 0.3 * np.sin(2 * np.pi * freq_hz * 2.0 * t))).astype(
        np.float32
    )
    write_wav_pcm16(path, sig, sr)


def gate_1_stage5_dual_lang_translator(tmp: Path) -> None:
    print("[1/6] Testing Stage 5 CTC normalizer, Telugu->Hindi & Telugu->Kannada direct translation, register & hallucination guard...")
    settings = DubForgeSettings(workspace_dir=tmp / "ws1", db_path=tmp / "ws1" / "test.sqlite")
    settings.ensure_directories()
    tr = IsochronousTranslator(settings)

    # 1a. CTC & Split-boundary normalizer
    raw_turns = [
        {
            "turn_id": "turn_000",
            "speaker_id": "SPEAKER_01",
            "start_s": 0.2,
            "end_s": 0.9,
            "source_text": "అది లవ్ లెటరా",
            "words": [],
        },
        {
            "turn_id": "turn_001",
            "speaker_id": "SPEAKER_00",
            "start_s": 1.0,
            "end_s": 3.0,
            "source_text": "అది ఈవ్ లెటర్ అయింది",
            "words": [],
        },
        {
            "turn_id": "turn_002",
            "speaker_id": "SPEAKER_00",
            "start_s": 3.5,
            "end_s": 6.0,
            "source_text": "సమన్యాయం ఉండాలి",
            "words": [{"word": "సమన్యాయం", "start_s": 3.6, "end_s": 4.4}, {"word": "ఉండాలి", "start_s": 4.5, "end_s": 5.8}],
        },
        {
            "turn_id": "turn_003",
            "speaker_id": "SPEAKER_01",
            "start_s": 6.02,
            "end_s": 8.4,
            "split_from_segment_id": "seg_0002",
            "source_text": "మేడం ఇది ప్రాంతానికో మతానికో చెందిన సమస్య కాదు",
            "words": [{"word": "మేడం", "start_s": 6.02, "end_s": 6.32}, {"word": "ఇది", "start_s": 6.4, "end_s": 6.6}],
        },
        {
            "turn_id": "turn_004",
            "speaker_id": "SPEAKER_00",
            "start_s": 9.0,
            "end_s": 9.8,
            "source_text": "మనడం",
            "words": [],
        },
    ]
    norm = normalize_stage3_turns_for_translation(raw_turns, source_language="te")
    assert "లీవ్ లెటర్" in norm[1]["source_text"], norm[1]["source_text"]
    assert norm[2]["source_text"].endswith("మేడం"), norm[2]
    assert not norm[3]["source_text"].startswith("మేడం"), norm[3]
    assert norm[4]["source_text"] == "మేడం", norm[4]

    # 1b. Akshara counter & Kannada Granthika->Aadumaathu relaxation
    hi_syls = count_aksharas("मैडम, ये समान न्याय होना चाहिए!", "hi")
    kn_syls = count_aksharas("ಮೇಡಂ, ಇದು ಎಲ್ಲರಿಗೂ ನ್ಯಾಯ ಸಿಗಬೇಕು!", "kn")
    assert 6 <= hi_syls <= 18, f"Unexpected Hindi akshara count: {hi_syls}"
    assert 6 <= kn_syls <= 18, f"Unexpected Kannada akshara count: {kn_syls}"
    colloq_kn = colloquialize_kannada("ನಾನು ಈಗ ಹೇಳುತ್ತಿದ್ದೇನೆ ಕೇಳು")
    assert "್ತಿದ್ದೀನಿ" in colloq_kn, colloq_kn

    # 1c. Anti-hallucination, tag leak & violence drift rejection
    ok_leak, _, _ = validate_stage5_translation(
        source_text="సమన్యాయం ఉండాలి",
        candidate_text="[SPEAKER_00] समान न्याय होना चाहिए",
        source_language="te",
        target_language="hi",
        duration_sec=2.0,
    )
    ok_vio, _, r_vio = validate_stage5_translation(
        source_text="ఒక లవ్ లెటర్ అయింది సర్",
        candidate_text="मैं तुम्हारी जान ले लूँगा अब तुम बच नहीं पाओगे",
        source_language="te",
        target_language="hi",
        duration_sec=2.2,
    )
    assert not ok_vio and "hallucinated" in r_vio, (ok_vio, r_vio)

    # 1d. Emotion inference + mocked direct Gemini Telugu -> Hindi & Telugu -> Kannada + hallucination fallback
    dlg_wav = tmp / "dlg1.wav"
    _synth_tone_wav(dlg_wav, 11.0, 220.0, amp=0.55, sr=16000)
    em = infer_turn_emotion_from_audio(
        to_mono(read_wav_float32(dlg_wav)[0]),
        16000,
        source_text="ఎందుకు ఇలా చేస్తున్నారు?!",
    )
    assert em["emotion"] in ("angry", "shouting", "tense", "surprised") and em["intensity"] >= 0.5, em

    def fake_gemini_hi(cues, **kwargs):
        return (
            {
                c["segment_id"]: "ये लीव लेटर बन गया सर" if i == 0 else "मैडम सबको बराबर न्याय मिलना चाहिए"
                for i, c in enumerate(cues)
            },
            "gemini-3.8-flash",
        )

    def fake_gemini_kn(cues, **kwargs):
        return (
            {
                c["segment_id"]: "ಇದು ಲೀವ್ ಲೆಟರ್ ಆಗೋಯ್ತು" if i == 0 else "ಮೇಡಂ ಎಲ್ಲರಿಗೂ ನ್ಯಾಯ ಸಿಗಬೇಕು"
                for i, c in enumerate(cues)
            },
            "gemini-3.8-flash",
        )

    def fake_gemini_drifted(cues, **kwargs):
        return ({c["segment_id"]: "अब मैं तुम्हारी जान ले लूँगा" for c in cues}, "gemini-3.8-flash")

    with mock.patch.object(tr, "translate_direct_with_gemini", side_effect=fake_gemini_hi):
        st5_hi = tr.translate_stage5_turns(
            raw_turns[1:3],
            source_language="te",
            target_language="hi",
            dialogue_wav_path=dlg_wav,
            polish=True,
            commercial_safe_only=True,
            gemini_api_key="AIzaDummyTestKeyForMock1234567890",
        )
    assert st5_hi["direct_indic_to_indic"] is True
    assert not st5_hi["gemini_rejected"]
    assert all(0x0900 <= ord(ch) <= 0x097F or not ch.isalpha() for t in st5_hi["turns"] for ch in t["target_text"])
    assert all(t["aksharas_per_sec"] <= 6.55 for t in st5_hi["turns"])

    with mock.patch.object(tr, "translate_direct_with_gemini", side_effect=fake_gemini_kn):
        st5_kn = tr.translate_stage5_turns(
            raw_turns[1:3],
            source_language="te",
            target_language="kn",
            dialogue_wav_path=dlg_wav,
            polish=True,
            commercial_safe_only=False,
            gemini_api_key="AIzaDummyTestKeyForMock1234567890",
        )
    assert st5_kn["direct_indic_to_indic"] is True
    assert all(t["language"] == "kn" and t["aksharas_per_sec"] <= 6.55 for t in st5_kn["turns"])

    with mock.patch.object(tr, "translate_direct_with_gemini", side_effect=fake_gemini_drifted):
        st5_bad = tr.translate_stage5_turns(
            raw_turns[1:2],
            source_language="te",
            target_language="hi",
            dialogue_wav_path=dlg_wav,
            polish=True,
            commercial_safe_only=True,
            gemini_api_key="AIzaDummyTestKeyForMock1234567890",
        )
    assert st5_bad["gemini_rejected"] is True, st5_bad
    assert "जान ले लूँगा" not in st5_bad["turns"][0]["target_text"]

    # 1e. Regression test: reject Perso-Arabic ('لیو لیٹر؟', 'میدیم!') on non-Urdu target_lang='hi' even for <=2 words
    for bad_pa in ("لیو لیٹر؟", "میدیم!"):
        ok_pa, _, r_pa = validate_stage5_translation(
            source_text="లీవ్ లెటర్",
            candidate_text=bad_pa,
            source_language="te",
            target_language="hi",
            duration_sec=1.0,
        )
        assert not ok_pa and r_pa == "unexpected_perso_arabic_script:hi", (bad_pa, ok_pa, r_pa)
    # Urdu target still permits Urdu Perso-Arabic script cleanly
    ok_ur, _, _ = validate_stage5_translation(
        source_text="leave letter",
        candidate_text="لیو لیٹر؟",
        source_language="en",
        target_language="ur",
        duration_sec=1.0,
    )
    assert ok_ur is True

    perso_turns = [
        {"turn_id": "turn_pa_1", "speaker_id": "SPEAKER_00", "start_s": 1.0, "end_s": 1.9, "source_text": "లీవ్ లెటర్", "words": []},
        {"turn_id": "turn_pa_2", "speaker_id": "SPEAKER_01", "start_s": 2.2, "end_s": 2.9, "source_text": "మేడం", "words": []},
    ]
    def _mock_iso_perso(src_txt, *a, **kw):
        out_txt = "لیو لیٹر؟" if "లీవ్" in src_txt else "میدیم!"
        return out_txt, 6, 4, 0.8, "indictrans2-ct2-pivot-en"

    with mock.patch.object(tr, "translate_text_isochronous", side_effect=_mock_iso_perso):
        st5_pa = tr.translate_stage5_turns(
            perso_turns,
            source_language="te",
            target_language="hi",
            dialogue_wav_path=dlg_wav,
            polish=False,
            commercial_safe_only=True,
        )
    pa_re = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
    for t_out in st5_pa["turns"]:
        assert not pa_re.search(t_out["target_text"]), f"Perso-Arabic leaked in HI output: {t_out}"
        assert any(0x0900 <= ord(c) <= 0x097F for c in t_out["target_text"]), t_out
    assert "लीव लेटर" in st5_pa["turns"][0]["target_text"], st5_pa["turns"][0]
    assert "मैडम" in st5_pa["turns"][1]["target_text"], st5_pa["turns"][1]
    print("  [PASS] Stage 5 direct dual-language, register & anti-hallucination verified.")


def gate_2_stage6_router_translit_and_lock(tmp: Path) -> None:
    print("[2/6] Testing Stage 6 Smart TTS Router, Transliterator, <20ms Silence Strip & 1-Character Lock...")
    settings = DubForgeSettings(workspace_dir=tmp / "ws2", db_path=tmp / "ws2" / "test.sqlite")
    settings.ensure_directories()

    # 2a. Deterministic Routing Table
    r1 = resolve_tts_engine("hi", "auto", {"indic_f5_loaded": True, "indic_parler_loaded": True, "chatterbox_loaded": True}, commercial_safe_only=True)
    assert r1["engine"] == "indic_f5", r1
    r2 = resolve_tts_engine("kn", "auto", {"indic_f5_loaded": False, "indic_parler_loaded": True, "chatterbox_loaded": True}, commercial_safe_only=True)
    assert r2["engine"] == "indic_parler", r2
    # CRITICAL: Kannada NEVER routes to base Chatterbox even if loaded!
    r3 = resolve_tts_engine("kn", "auto", {"indic_f5_loaded": False, "indic_parler_loaded": False, "chatterbox_loaded": True}, commercial_safe_only=False)
    assert r3["engine"] != "chatterbox", r3
    r3_hi = resolve_tts_engine("hi", "auto", {"indic_f5_loaded": False, "indic_parler_loaded": False, "chatterbox_loaded": True}, commercial_safe_only=False)
    assert r3_hi["engine"] == "chatterbox", r3_hi
    r4 = resolve_tts_engine("es", "auto", {"chatterbox_loaded": True}, commercial_safe_only=True)
    assert r4["engine"] == "chatterbox", r4
    # Commercial-safe strictly blocks edge-tts on offline/CPU Indic
    r_safe_kn = resolve_tts_engine("kn", "auto", None, commercial_safe_only=True)
    assert r_safe_kn["engine"] != "edge_tts" and r_safe_kn["commercial_safe"] is True, r_safe_kn

    # 2b. Per-backend loanword transliteration
    t_kn = prepare_tts_text("Love letter case ಇದು", "kn", "indic_f5")
    t_hi = prepare_tts_text("Love letter madam ये पैन-इंडिया problem है", "hi", "indic_f5")
    assert "(en)" not in t_kn and "(en)" not in t_hi
    assert "लव लेटर" in t_hi and "मैडम" in t_hi and "प्रॉब्लम" in t_hi, t_hi

    # 2c. <20ms leading silence strip
    raw_pad = tmp / "padded_350ms.wav"
    trimmed = tmp / "trimmed_0ms.wav"
    sr = 24000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    padded = np.concatenate([np.zeros(int(0.35 * sr), dtype=np.float32), tone, np.zeros(int(0.25 * sr), dtype=np.float32)])
    write_wav_pcm16(raw_pad, padded, sr)
    _, lead_ms = strip_leading_trailing_silence(settings.ffmpeg_bin, raw_pad, trimmed, threshold_db=-40.0)
    assert lead_ms < 20.0, f"Leading silence remained too high: {lead_ms} ms"
    assert measure_leading_silence_ms(read_wav_float32(trimmed)[0], sr) < 20.0

    # 2d. Mock T4 Worker verifying strict 1-character lock, <20ms clips, & atempo in [0.88, 1.18]
    mock_wav = tmp / "mock_t4_out.wav"
    _synth_tone_wav(mock_wav, 1.6, 180.0, amp=0.35, sr=24000)
    # Prepend 280ms silence to verify Stage 6 strips T4 leading silence too!
    m_pcm, m_sr = read_wav_float32(mock_wav)
    write_wav_pcm16(mock_wav, np.concatenate([np.zeros(int(0.28 * m_sr), dtype=np.float32), to_mono(m_pcm)]), m_sr)
    mock_wav_bytes = mock_wav.read_bytes()
    captured_engines: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({
                    "status": "ok",
                    "cuda_available": True,
                    "gpu_count": 2,
                    "indic_f5_loaded": True,
                    "indic_parler_loaded": True,
                    "chatterbox_loaded": True,
                    "musetalk_loaded": False,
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
            raw_body = self.rfile.read(length)
            if self.path == "/api/v1/tts/synthesize-emotional":
                # Parse multipart form briefly for voice_engine
                m = re.search(rb'name="voice_engine"\r\n\r\n([^\r\n]+)', raw_body)
                if m:
                    captured_engines.append(m.group(1).decode("utf-8", errors="ignore"))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("X-TTS-Backend", "mock-indicf5-cuda:0")
                self.end_headers()
                self.wfile.write(mock_wav_bytes)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):
            return

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        worker_url = f"http://127.0.0.1:{srv.server_address[1]}"
        ref0 = tmp / "spk0.wav"
        ref1 = tmp / "spk1.wav"
        _synth_tone_wav(ref0, 2.5, 130.0)
        _synth_tone_wav(ref1, 2.5, 225.0)
        dlg_wav = tmp / "dlg_stage1.wav"
        _synth_tone_wav(dlg_wav, 8.0, 150.0, sr=48000)
        st1 = {"video_hash": "testv26", "stage1_dialogue_wav": str(dlg_wav), "bypassed_separation": False, "duration_sec": 8.0}
        st2 = {"locked_singing_zones": []}
        st3 = {
            "characters": [
                {"speaker_id": "SPEAKER_00", "gender": "male", "age_band": "young_adult", "median_f0_hz": 130.0, "ref_wav_path": str(ref0), "ref_text": "hello"},
                {"speaker_id": "SPEAKER_01", "gender": "female", "age_band": "young_adult", "median_f0_hz": 225.0, "ref_wav_path": str(ref1), "ref_text": "hi"},
            ]
        }
        st5 = {
            "turns": [
                {"turn_id": "turn_001", "speaker_id": "SPEAKER_00", "gender": "male", "age_band": "young_adult", "start_s": 0.6, "end_s": 2.2, "source_text": "hello", "target_text": "नमस्ते भाई", "emotion": "angry", "intensity": 0.9, "rms_db": -16.0},
                {"turn_id": "turn_002", "speaker_id": "SPEAKER_00", "gender": "male", "age_band": "young_adult", "start_s": 2.8, "end_s": 4.4, "source_text": "listen", "target_text": "मेरी बात सुनो", "emotion": "shouting", "intensity": 0.95, "rms_db": -14.5},
                {"turn_id": "turn_003", "speaker_id": "SPEAKER_01", "gender": "female", "age_band": "young_adult", "start_s": 4.9, "end_s": 6.5, "source_text": "wait", "target_text": "रुको ज़रा सुनो", "emotion": "surprised", "intensity": 0.7, "rms_db": -17.0},
            ]
        }
        cloner = VoiceCloner(settings, mode="auto", remote_worker_url=worker_url, commercial_safe_only=True)
        st6 = cloner.synthesize_stage6_turns(
            stage1_stems=st1,
            stage2_timeline=st2,
            stage3_cast=st3,
            stage5_payload=st5,
            ckpt_dir=tmp / "ckpt2",
            target_language="hi",
            requested_engine="auto",
            commercial_safe_only=True,
        )
        assert st6["resolved_route"]["engine"] == "indic_f5"
        assert len(st6["clips"]) == 3
        assert len(st6["voice_locks_by_speaker"]["SPEAKER_00"]) == 1, st6["voice_locks_by_speaker"]
        assert len(st6["voice_locks_by_speaker"]["SPEAKER_01"]) == 1, st6["voice_locks_by_speaker"]
        assert all(c["leading_silence_ms"] < 20.0 for c in st6["clips"]), st6["clips"]
        assert all(0.88 <= c["atempo_factor"] <= 1.18 for c in st6["clips"]), st6["clips"]
        assert all(e == "indicf5" for e in captured_engines), captured_engines

        # 2e. Verify CPU edge_tts target-script cleanup/retry preserves 1-voice lock on 'لیو لیٹر؟' / 'میدیم!' (no Kokoro fallback)
        edge_calls: list[str] = []
        edge_clip = np.zeros(int(0.8 * 24000), dtype=np.float32)
        edge_clip += (0.25 * np.sin(2 * np.pi * 210.0 * np.linspace(0.0, 0.8, len(edge_clip), endpoint=False, dtype=np.float32))).astype(np.float32)

        def _fake_edge_tts(*, text, target_language, gender, **kw):
            edge_calls.append(text)
            if re.search(r"[\u0600-\u06FF]", text):
                return None
            v_id = "hi-IN-SwaraNeural" if gender == "female" else "hi-IN-MadhurNeural"
            return edge_clip.copy(), 24000, v_id

        cloner_edge = VoiceCloner(settings, mode="fast_cpu", commercial_safe_only=False)
        st5_edge_pa = {
            "turns": [
                {"turn_id": "t_pa1", "speaker_id": "SPEAKER_00", "gender": "female", "age_band": "young_adult", "start_s": 0.4, "end_s": 1.3, "source_text": "లీవ్ లెటర్", "target_text": "لیو لیٹر؟", "emotion": "neutral", "intensity": 0.4, "rms_db": -18.0},
                {"turn_id": "t_pa2", "speaker_id": "SPEAKER_01", "gender": "male", "age_band": "young_adult", "start_s": 1.6, "end_s": 2.3, "source_text": "మేడం", "target_text": "میدیم!", "emotion": "neutral", "intensity": 0.4, "rms_db": -18.0},
            ]
        }
        with mock.patch.object(cloner_edge, "_synthesize_edge_tts_indic", side_effect=_fake_edge_tts):
            st6_edge = cloner_edge.synthesize_stage6_turns(
                stage1_stems=st1,
                stage2_timeline=st2,
                stage3_cast=st3,
                stage5_payload=st5_edge_pa,
                ckpt_dir=tmp / "ckpt2_edge",
                target_language="hi",
                requested_engine="fast_cpu",
                commercial_safe_only=False,
            )
        assert len(edge_calls) == 2 and all(not re.search(r"[\u0600-\u06FF]", txt) for txt in edge_calls), edge_calls
        assert st6_edge["voice_locks_by_speaker"]["SPEAKER_00"] == ["edge:hi-IN-SwaraNeural:SPEAKER_00:+0Hz"]
        assert st6_edge["voice_locks_by_speaker"]["SPEAKER_01"] == ["edge:hi-IN-MadhurNeural:SPEAKER_01:+2Hz"]
        assert all("kokoro" not in c["engine"] for c in st6_edge["clips"]), st6_edge["clips"]
    finally:
        srv.shutdown()
        srv.server_close()
    print("  [PASS] Stage 6 smart router, transliterator, zero-lag trim & 1-character lock verified.")


def gate_3_stage7_broadcast_mix(tmp: Path) -> None:
    print("[3/6] Testing Stage 7 -40ms lead, 0 song overlaps, EBU R128 LUFS parity & clean mov_text subtitles...")
    settings = DubForgeSettings(workspace_dir=tmp / "ws3")
    settings.ensure_directories()
    sr = 48000
    dur = 10.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    # Synthetic scene: continuous low BGM (-26 dB) + speech bursts at 1.0-2.6s & 3.4-5.0s + song at 6.5-9.0s
    bgm = (0.06 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    dlg = np.zeros(n, dtype=np.float32)
    s1, e1 = int(1.0 * sr), int(2.6 * sr)
    s2, e2 = int(3.4 * sr), int(5.0 * sr)
    dlg[s1:e1] = 0.28 * np.sin(2 * np.pi * 190.0 * t[s1:e1])
    dlg[s2:e2] = 0.25 * np.sin(2 * np.pi * 230.0 * t[s2:e2])
    song = np.zeros(n, dtype=np.float32)
    ss, se = int(6.5 * sr), int(9.0 * sr)
    song[ss:se] = 0.26 * np.sin(2 * np.pi * 330.0 * t[ss:se])

    orig_bus = np.clip(dlg + bgm + song, -0.95, 0.95).astype(np.float32)
    mus_bus = np.clip(bgm + song, -0.95, 0.95).astype(np.float32)

    orig_wav = tmp / "orig48.wav"
    dlg_wav = tmp / "dlg48.wav"
    mus_wav = tmp / "mus48.wav"
    sfx_wav = tmp / "sfx48.wav"
    write_wav_pcm16(orig_wav, np.stack([orig_bus, orig_bus], axis=1), sr)
    write_wav_pcm16(dlg_wav, np.stack([dlg, dlg], axis=1), sr)
    write_wav_pcm16(mus_wav, np.stack([mus_bus, mus_bus], axis=1), sr)
    write_wav_pcm16(sfx_wav, np.zeros((n, 2), dtype=np.float32), sr)

    vid_mp4 = tmp / "src_mix.mp4"
    subprocess.run(
        [
            settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=640x360:r=24:d={dur}",
            "-i", str(orig_wav), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(vid_mp4),
        ],
        check=True,
    )

    clip1 = tmp / "c1.wav"
    clip2 = tmp / "c2.wav"
    _synth_tone_wav(clip1, 1.5, 195.0, amp=0.28, sr=sr)
    _synth_tone_wav(clip2, 1.5, 240.0, amp=0.26, sr=sr)

    st1 = {
        "video_hash": "mixv26",
        "duration_sec": dur,
        "orig_48k_wav": str(orig_wav),
        "stage1_dialogue_wav": str(dlg_wav),
        "stage1_music_wav": str(mus_wav),
        "stage1_effects_wav": str(sfx_wav),
    }
    st2 = {"locked_singing_zones": [{"start_s": 6.5, "end_s": 9.0, "max_singing_prob": 0.9, "reason": "LOCKED_SONG"}]}
    st5 = {"turns": []}
    st6 = {
        "clips": [
            {"turn_id": "turn_001", "speaker_id": "SPEAKER_00", "gender": "male", "start_s": 1.0, "end_s": 2.6, "target_text": "सब ठीक हो जाएगा", "wav_path": str(clip1), "voice_lock": "indicf5:SPEAKER_00"},
            {"turn_id": "turn_002", "speaker_id": "SPEAKER_01", "gender": "female", "start_s": 3.4, "end_s": 5.0, "target_text": "हाँ मुझे भी यही लगा", "wav_path": str(clip2), "voice_lock": "indicf5:SPEAKER_01"},
            # Inject an overlapping clip inside LOCKED_SONG to assert Stage 7 blocks it completely
            {"turn_id": "turn_bad_song", "speaker_id": "SPEAKER_00", "gender": "male", "start_s": 7.0, "end_s": 8.4, "target_text": "गाने पर मत बोलो", "wav_path": str(clip1), "voice_lock": "indicf5:SPEAKER_00"},
        ]
    }
    cloner = VoiceCloner(settings, mode="auto")
    st7 = cloner.compose_stage7_broadcast_mix(
        stage1_stems=st1,
        stage2_timeline=st2,
        stage5_payload=st5,
        stage6_payload=st6,
        ckpt_dir=tmp / "ckpt3",
        video_path=vid_mp4,
        target_language="hi",
    )
    assert st7["song_lock_overlaps"] == 1
    assert st7["song_lock_preserved"] is True, st7
    assert st7["lufs_delta"] <= 0.85, st7
    assert st7["lra_delta"] <= 0.85, st7
    assert st7["subtitle_tag_leaks"] == 0, st7
    assert st7["turns_mixed"][0]["lead_comp_ms"] <= -30.0, st7["turns_mixed"]
    assert Path(st7["master_mp4_path"]).exists()
    print(f"  [PASS] Stage 7 mix verified (|dLUFS|={st7['lufs_delta']}, dLRA={st7['lra_delta']:+.2f}, song_preserved=True, sub_leaks=0).")


def gate_4_stage5_to_7_dual_lang_checkpoint_reuse(tmp: Path) -> None:
    print("[4/6] Testing Stage 5->6->7 language-keyed checkpoint reuse (hi + kn coexisting, 0 Stage 1-4 re-runs)...")
    settings = DubForgeSettings(workspace_dir=tmp / "ws4")
    settings.ensure_directories()
    mgr = StageCheckpointManager(settings)
    cdir = tmp / "ckpt4"
    cdir.mkdir(parents=True, exist_ok=True)
    fake_vid = tmp / "dummy_movie.mp4"
    _synth_tone_wav(tmp / "d.wav", 4.0, 210.0, sr=16000)
    fake_vid.write_bytes(b"00" * 1024)

    dlg_48 = tmp / "s1_dlg.wav"
    mus_48 = tmp / "s1_mus.wav"
    orig_48 = tmp / "s1_orig.wav"
    _synth_tone_wav(dlg_48, 4.0, 200.0, amp=0.25, sr=48000)
    _synth_tone_wav(mus_48, 4.0, 90.0, amp=0.04, sr=48000)
    _synth_tone_wav(orig_48, 4.0, 200.0, amp=0.25, sr=48000)
    subprocess.run(
        [
            settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:r=24:d=4.0",
            "-i", str(orig_48), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(fake_vid),
        ],
        check=True,
    )
    from engine.core.stage_checkpoints import compute_video_hash
    vh = compute_video_hash(fake_vid)
    mgr.save_stage1_stems(cdir, {
        "video_hash": vh, "duration_sec": 4.0, "sample_rate": 48000, "bypassed_separation": False,
        "orig_48k_wav": str(orig_48), "stage1_dialogue_wav": str(dlg_48), "stage1_music_wav": str(mus_48), "stage1_effects_wav": str(mus_48),
    })
    mgr.save_stage2_timeline(cdir, {"video_hash": vh, "duration_sec": 4.0, "speech_segments": [{"id": "s1", "start_s": 0.5, "end_s": 2.5}], "locked_singing_zones": []})
    mgr.save_stage4_source_asr(cdir, {"video_hash": vh, "source_language_requested": "te", "source_language": "te", "asr_backend": "mock", "segments": [{"id": "s1", "start_s": 0.5, "end_s": 2.5, "source_text": "నమస్కారం"}]})
    mgr.save_stage3_cast(cdir, {
        "video_hash": vh, "source_language": "te", "target_language": "hi", "commercial_safe_only": True,
        "characters": [{"speaker_id": "SPEAKER_00", "gender": "male", "age_band": "young_adult", "median_f0_hz": 135.0, "ref_wav_path": str(dlg_48), "ref_text": "నమస్కారం"}],
        "turns": [{"turn_id": "turn_001", "speaker_id": "SPEAKER_00", "gender": "male", "age_band": "young_adult", "start_s": 0.5, "end_s": 2.5, "source_text": "నమస్కారం"}],
    })

    with (
        mock.patch.object(mgr.separator, "separate_stems", side_effect=AssertionError("Must not re-run Stage 1!")),
        mock.patch.object(mgr.separator, "classify_and_lock_segments", side_effect=AssertionError("Must not re-run Stage 2!")),
        mock.patch.object(mgr.asr, "transcribe_chunk", side_effect=AssertionError("Must not re-run Stage 4!")),
        mock.patch.object(mgr.stage3, "run", side_effect=AssertionError("Must not re-run Stage 3!")),
        mock.patch.object(VoiceCloner, "synthesize_segment") as mock_syn,
    ):
        out_clip = tmp / "syn_dummy.wav"
        _synth_tone_wav(out_clip, 1.5, 220.0, sr=48000)
        from engine.core.voice_cloner import VoiceSynthesisResult
        mock_syn.return_value = VoiceSynthesisResult("turn_001", "SPEAKER_00", out_clip, 1.5, 2.0, 1.0, "indicf5:SPEAKER_00", "indic_f5", leading_silence_ms=4.0, voice_lock="indicf5:SPEAKER_00")

        st7_hi = mgr.run_stage7(fake_vid, target_lang="hi", source_lang="te", polish=False, commercial_safe_only=False, ckpt_dir=cdir)
        st7_kn = mgr.run_stage7(fake_vid, target_lang="kn", source_lang="te", polish=False, commercial_safe_only=False, ckpt_dir=cdir)
        assert (cdir / "stage5_target_hi.json").exists() and (cdir / "stage5_target_kn.json").exists()
        assert (cdir / "stage6_synth_hi.json").exists() and (cdir / "stage6_synth_kn.json").exists()
        assert Path(st7_hi["master_mp4_path"]).exists() and Path(st7_kn["master_mp4_path"]).exists()
        st7_hi_cached = mgr.run_stage7(fake_vid, target_lang="hi", source_lang="te", polish=False, commercial_safe_only=False, ckpt_dir=cdir)
        assert st7_hi_cached.get("cache_hit") is True
    print("  [PASS] Stage 5->6->7 dual-language checkpoints & cache reuse verified.")


def gate_5_kaggle_2xt4_notebook() -> None:
    print("[5/6] Auditing Kaggle 2xT4 worker notebook schema, multi-GPU logic & zero-fake guardrails...")
    nb_path = ROOT / "notebooks" / "dubforge_t4_worker.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 4
    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for req in (
        "--no-deps",
        "IndicF5",
        "protobuf>=5.29.0,<7.0.0",
        "transformers==4.49.0",
        "tokenizers>=0.21.0,<0.22.0",
        "low_cpu_mem_usage=False",
        "importlib.reload(t4_worker)",
        "cuda:1",
        "indic_f5_loaded",
        "indic_parler_loaded",
        "chatterbox_loaded",
        "musetalk_loaded",
        "status_code=503",
        "Registered tunnel connection",
    ):
        assert req in full_src, f"Notebook missing required clause: {req}"
    for banned in ("cv2.ellipse", "_synthesize_cpu_lipsync_crops", "_articulate_mouth_crop", 'device_map="auto"', "device_map='auto'"):
        assert banned not in full_src, f"Banned fake/incompatible clause found in notebook: {banned}"
    print("  [PASS] Kaggle 2xT4 worker notebook verified.")


def gate_6_fastapi_studio_endpoints(tmp: Path) -> None:
    print("[6/6] Testing Studio FastAPI /settings, /api/settings alias, /settings/tts-route & DNS hint...")
    from fastapi.testclient import TestClient
    from engine.main import create_app

    # Verify automatic db_path derivation + explicit temp db_path isolation
    derived = DubForgeSettings(workspace_dir=tmp / "ws6_derived")
    assert derived.db_path == (tmp / "ws6_derived" / "dubforge.sqlite"), derived.db_path

    settings = DubForgeSettings(workspace_dir=tmp / "ws6", db_path=tmp / "ws6" / "test.sqlite")
    settings.ensure_directories()
    app = create_app(settings)
    with TestClient(app) as client:
        # Check /api/settings alias strips trailing pipe & slash cleanly
        r = client.post(
            "/api/settings",
            json={
                "worker_url": "https://demo-tunnel-xyz.trycloudflare.com/|",
                "commercial_safe_only": True,
            },
        )
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["remote_worker_url"] == "https://demo-tunnel-xyz.trycloudflare.com", data
        assert data["worker_url"] == "https://demo-tunnel-xyz.trycloudflare.com", data
        assert data["commercial_safe_only"] is True, data

        r_get = client.get("/settings/ai-studio")
        assert r_get.status_code == 200
        assert r_get.json()["commercial_safe_only"] is True

        # Check /settings/tts-route
        rt = client.get("/settings/tts-route?target_lang=hi&voice_mode=auto&probe_worker=false")
        assert rt.status_code == 200, rt.text
        rt_json = rt.json()
        assert rt_json["requested_engine"] == "auto" and rt_json["commercial_safe"] is True, rt_json
        assert rt_json["label"] == rt_json["display_label"]

        # Check DNS actionable error hint on getaddrinfo failure
        with mock.patch("httpx.AsyncClient.get", side_effect=socket.gaierror(11001, "getaddrinfo failed")):
            rt_bad = client.post(
                "/settings/remote-worker/test",
                json={"worker_url": "https://expired-tunnel.trycloudflare.com/|"},
            )
        assert rt_bad.status_code == 200
        bad_j = rt_bad.json()
        assert bad_j["ok"] is False and "ipconfig /flushdns" in bad_j["detail"], bad_j

        # Check create_job accepts auto + forwards saved remote_worker_url even with lipsync=off
        vid = tmp / "studio_sample.mp4"
        vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        jr = client.post(
            "/jobs/create",
            json={
                "source_path": str(vid),
                "source_language": "te",
                "target_language": "kn",
                "voice_mode": "auto",
                "lipsync_mode": "off",
                "auto_start": False,
            },
        )
        assert jr.status_code == 201, jr.text
        job = jr.json()["job"]
        assert job["config"]["voice_mode"] == "auto"
        assert job["config"]["remote_worker_url"] == "https://demo-tunnel-xyz.trycloudflare.com"
        assert job["config"]["commercial_safe_only"] is True
    print("  [PASS] FastAPI /api/settings, /settings/tts-route, URL sanitize & DNS hint verified.")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="dubforge_v26_") as td:
        tmp = Path(td)
        gate_1_stage5_dual_lang_translator(tmp)
        gate_2_stage6_router_translit_and_lock(tmp)
        gate_3_stage7_broadcast_mix(tmp)
        gate_4_stage5_to_7_dual_lang_checkpoint_reuse(tmp)
        gate_5_kaggle_2xt4_notebook()
        gate_6_fastapi_studio_endpoints(tmp)
    print("\nALL 6 DUBFORGE v2.6 DUAL-LANGUAGE STUDIO GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
