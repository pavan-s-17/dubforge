"""DubForge v2.6 Verification Suite (Stages 5, 6, 7, Kaggle 2xT4 Notebook & Studio FastAPI Integration)."""

from __future__ import annotations

import ast
import contextlib
import inspect
import io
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
from engine.core.media_utils import read_wav_float32, resample_mono, to_mono, write_wav_pcm16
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
    _trim_pcm_silence_fast,
    detect_vocoder_buzz,
    inspect_remote_audio_clip,
    measure_leading_silence_ms,
    prepare_tts_text,
    resolve_tts_engine,
    select_same_actor_emotion_reference,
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
    assert all(t["aksharas_per_sec"] <= 8.25 for t in st5_hi["turns"]), st5_hi["turns"]
    assert "सबको बराबर न्याय" in st5_hi["turns"][1]["target_text"], st5_hi["turns"][1]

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
    assert all(t["language"] == "kn" and t["aksharas_per_sec"] <= 8.25 for t in st5_kn["turns"]), st5_kn["turns"]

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

    # 1f. v2.6.1 Regression: Gemini >=35% quality failover (e.g. -> gemini-3.1-flash-lite),
    #     native script loanword prompts, source-relative Akshara preservation (zero word deletion),
    #     Kannada young-man->woman 'అండి' -> 'ರೀ'/'ಮೇಡಂ', and fused semantic+acoustic emotions.
    from types import SimpleNamespace
    from engine.settings_store import clear_exhausted_model_cooldowns

    clear_exhausted_model_cooldowns()
    seen_q_models: list[str] = []
    seen_q_prompts: list[str] = []

    class _FakeQualityFailoverClient:
        def __init__(self, **kwargs):
            self.models = self

        def list(self):
            return [
                SimpleNamespace(name="models/gemini-3.1-flash-lite", supported_actions=["generateContent"]),
            ]

        def generate_content(self, **kwargs):
            m = kwargs.get("model", "")
            cfg = kwargs.get("config")
            seen_q_models.append(m)
            seen_q_prompts.append(str(getattr(cfg, "system_instruction", "") or ""))
            if m in ("gemini-3.8-flash", "gemini-3.5-flash-lite"):
                # Return HTTP 200 but 2/3 (67% >= 35%) fail Stage 5 script/hallucination validation!
                return SimpleNamespace(
                    text=json.dumps({
                        "lines": [
                            {"segment_id": "qf_1", "polished_text": "لیو لیٹر؟", "emotion": "playful"},
                            {"segment_id": "qf_2", "polished_text": "अब तुम बच नहीं पाओगे जान ले लूँगा", "emotion": "angry"},
                            {"segment_id": "qf_3", "polished_text": "मैडम सबको समान न्याय चाहिए", "emotion": "authoritative"},
                        ]
                    })
                )
            # Failover candidate gemini-3.1-flash-lite succeeds with clean Devanagari loanwords + emotions!
            return SimpleNamespace(
                text=json.dumps({
                    "lines": [
                        {"segment_id": "qf_1", "polished_text": "ये तो लव लेटर निकला!", "emotion": "playful"},
                        {"segment_id": "qf_2", "polished_text": "तुम रोज़ लीव लेटर लिख कर मेरा काम बढ़ा रहे हो", "emotion": "angry"},
                        {"segment_id": "qf_3", "polished_text": "मैडम इस देश में सबको बराबर न्याय मिलना चाहिए", "emotion": "authoritative"},
                    ]
                })
            )

    # Synthetic courtroom close-mic loud flat RMS vs dynamic high-centroid shouting
    sr16 = 16000
    t_flat = np.linspace(0.0, 2.0, int(2.0 * sr16), endpoint=False, dtype=np.float32)
    flat_courtroom = (0.38 * np.sin(2.0 * np.pi * 145.0 * t_flat)).astype(np.float32)  # high constant RMS (-11dB) low centroid/span
    em_court = infer_turn_emotion_from_audio(
        flat_courtroom, sr16, source_text="సమన్యాయం ఉండాలి మేడం", baseline_rms_db=-12.0
    )
    assert em_court["emotion"] in ("authoritative", "sarcastic"), em_court

    t_sh = np.linspace(0.0, 2.0, int(2.0 * sr16), endpoint=False, dtype=np.float32)
    f_sweep = 185.0 + 75.0 * np.sin(2.0 * np.pi * 3.0 * t_sh)
    amp_env = 0.08 + 0.55 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t_sh))
    shout_wave = (amp_env * (0.4 * np.sin(2.0 * np.pi * np.cumsum(f_sweep) / sr16) + 0.6 * np.sin(2.0 * np.pi * 1950.0 * t_sh))).astype(np.float32)
    em_shout = infer_turn_emotion_from_audio(
        shout_wave, sr16, source_text="ఆపు! ఏంటిది!", baseline_rms_db=-16.0
    )
    assert em_shout["emotion"] == "angry" and em_shout["intensity"] >= 0.75, em_shout

    qf_turns = [
        {"turn_id": "qf_1", "speaker_id": "SPEAKER_01", "start_s": 0.2, "end_s": 2.2, "source_text": "ఇది లవ్ లెటరా?", "words": []},
        {"turn_id": "qf_2", "speaker_id": "SPEAKER_00", "start_s": 2.5, "end_s": 5.0, "source_text": "నువ్వు రోజుకో లీవ్ లెటర్ పెట్టి నాకు తలనొప్పి తెప్పిస్తున్నావు", "words": []},
        {"turn_id": "qf_3", "speaker_id": "SPEAKER_02", "start_s": 5.2, "end_s": 8.0, "source_text": "సమన్యాయం ఉండాలి మేడం", "words": []},
    ]
    out_ems: dict[str, str] = {}
    with mock.patch("google.genai.Client", side_effect=lambda **kw: _FakeQualityFailoverClient(**kw)):
        qf_cues = [
            {"segment_id": t["turn_id"], "source_text": t["source_text"], "duration_sec": t["end_s"] - t["start_s"]}
            for t in qf_turns
        ]
        qf_map, qf_model = tr.translate_direct_with_gemini(
            qf_cues,
            source_language="te",
            target_language="hi",
            api_key="AIzaDummyQualityTestKey123456",
            model="gemini-3.8-flash",
            out_emotions=out_ems,
        )
    assert qf_model == "gemini-3.1-flash-lite", (qf_model, seen_q_models)
    assert "gemini-3.8-flash" in seen_q_models and "gemini-3.1-flash-lite" in seen_q_models, seen_q_models
    assert "लव लेटर" in seen_q_prompts[0] and "पैन-इंडिया" in seen_q_prompts[0]
    assert "PRESERVE EXACT POLARITY" in seen_q_prompts[0] and "8.5–9.0 aksharas/sec" in seen_q_prompts[0]
    assert out_ems.get("qf_1") == "playful" and out_ems.get("qf_3") == "authoritative", out_ems
    assert "ली" in qf_map["qf_2"] and "काम बढ़ा रहे हो" in qf_map["qf_2"], qf_map

    # Semantic-first emotion weighting against raw loudness/centroid spikes on short/plea/sarcastic lines
    t_short = np.linspace(0.0, 1.1, int(1.1 * sr16), endpoint=False, dtype=np.float32)
    loud_high_centroid = (0.36 * (0.4 * np.sin(2.0 * np.pi * 230.0 * t_short) + 0.6 * np.sin(2.0 * np.pi * 1850.0 * t_short))).astype(np.float32)
    em_play = infer_turn_emotion_from_audio(loud_high_centroid, sr16, source_text="ఇది లవ్ లెటరా?", target_text="लव लेटर है क्या", semantic_emotion="playful", baseline_rms_db=-16.0)
    assert em_play["emotion"] == "playful", em_play
    em_plea = infer_turn_emotion_from_audio(loud_high_centroid, sr16, source_text="యాక్సెప్ట్ చెయ్యండి ప్లీజ్ ఇంకెప్పుడూ పెట్టను", target_text="प्लीज़ मान जाइए अब कभी नहीं करूँगा", semantic_emotion="pleading", baseline_rms_db=-16.0)
    assert em_plea["emotion"] == "pleading", em_plea
    em_sarc = infer_turn_emotion_from_audio(loud_high_centroid, sr16, source_text="ఒక సామెత చెప్పనా", target_text="एक कहावत सुनिए", semantic_emotion="sarcastic", baseline_rms_db=-16.0)
    assert em_sarc["emotion"] == "sarcastic", em_sarc
    em_short_q = infer_turn_emotion_from_audio(loud_high_centroid, sr16, source_text="లీవ్ లెటర్?", target_text="लीव लेटर?", baseline_rms_db=-16.0)
    assert em_short_q["emotion"] in ("surprised", "playful", "neutral"), em_short_q

    # Source-relative Akshara budget & non-destructive sentence preservation (Stage 6 atempo handles speed)
    fast_te_turn = [
        {"turn_id": "src_ak_1", "speaker_id": "SPEAKER_00", "start_s": 0.0, "end_s": 2.0, "source_text": "నువ్వు రోజుకో లీవ్ లెటర్ రాసి మా ప్రాణం తియ్యకురా", "words": []},
    ]
    long_clean_hi = "तुम हर दिन नई लीव लेटर लिखकर मेरा दिमाग मत खाओ यार"
    with mock.patch.object(tr, "translate_direct_with_gemini", return_value=({"src_ak_1": long_clean_hi}, "gemini-3.1-flash-lite")):
        st5_ak = tr.translate_stage5_turns(
            fast_te_turn,
            source_language="te",
            target_language="hi",
            dialogue_wav_path=dlg_wav,
            polish=True,
            commercial_safe_only=True,
            gemini_api_key="AIzaDummyQualityTestKey123456",
        )
    ak_turn = st5_ak["turns"][0]
    assert 6.8 <= ak_turn["target_ak_budget_per_sec"] <= 8.2, ak_turn
    assert "दिमाग मत खाओ" in ak_turn["target_text"], f"Unexpected mid-sentence deletion: {ak_turn['target_text']}"

    # Kannada 'అండి' honorific replacement without breaking mother kinship
    kn_andi = colloquialize_kannada("ಏನಮ್ಮಾ, ಯಾಕೆ ಹಿಂಗೆ ನೋಡ್ತಿದ್ದೀಯಾ?", source_text="ఏమండీ, ఎందుకు అలా చూస్తున్నారు?")
    assert "ಅಮ್ಮ" not in kn_andi and ("ರೀ" in kn_andi or "ಮೇಡಂ" in kn_andi), kn_andi
    kn_mom = colloquialize_kannada("ನನ್ನ ಅಮ್ಮ ಇವತ್ತು ಮನೆಗೆ ಬಂದರು", source_text="మా అమ్మ ఈరోజు ఇంటికి వచ్చింది")
    assert "ಅಮ್ಮ" in kn_mom, kn_mom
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
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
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
        prog_out = stdout_buf.getvalue()
        assert "[Stage 6] turn_001/3 (SPEAKER_00, indic_f5) sending..." in prog_out, prog_out
        assert "done in " in prog_out and "(clip=" in prog_out, prog_out
        assert st6["resolved_route"]["engine"] == "indic_f5"
        assert len(st6["clips"]) == 3
        assert len(st6["voice_locks_by_speaker"]["SPEAKER_00"]) == 1, st6["voice_locks_by_speaker"]
        assert len(st6["voice_locks_by_speaker"]["SPEAKER_01"]) == 1, st6["voice_locks_by_speaker"]
        assert all(c["leading_silence_ms"] < 20.0 for c in st6["clips"]), st6["clips"]

        # 2e. RemoteWorkerClient split timeout (15s connect, 120s warmup -> 90s steady) & transient timeout/502 retry
        import httpx2 as _httpx2
        from engine.core.remote_worker import RemoteWorkerClient

        rw_calls: list[tuple[float, float]] = []
        rw_attempt_n = 0

        class _FakeRemoteHttpxClient:
            def __init__(self, timeout=None, follow_redirects=True):
                if timeout is not None:
                    rw_calls.append((float(timeout.connect), float(timeout.read)))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, **kwargs):
                nonlocal rw_attempt_n
                rw_attempt_n += 1
                if rw_attempt_n == 1:
                    raise _httpx2.ReadTimeout("Simulated IndicF5 cold warmup timeout")
                if rw_attempt_n == 3:
                    req = _httpx2.Request("POST", url)
                    resp502 = _httpx2.Response(502, request=req, text="Bad Gateway transient")
                    raise _httpx2.HTTPStatusError("502 Bad Gateway", request=req, response=resp502)

                class _OkResp:
                    content = mock_wav_bytes
                    headers = {"X-DubForge-TTS-Backend": "t4:ai4bharat-indicf5"}
                    def raise_for_status(self):
                        return None
                return _OkResp()

        rwc = RemoteWorkerClient("https://mock-t4-retry.example")
        out_rw = tmp / "rw_retry.wav"
        with mock.patch("engine.core.remote_worker.httpx2.Client", side_effect=lambda **kw: _FakeRemoteHttpxClient(**kw)):
            _, rw_bk1 = rwc.synthesize_emotional("नमस्ते", "hi", out_rw, retry_delay_sec=0.0)
            _, rw_bk2 = rwc.synthesize_emotional("ठीक है", "hi", out_rw, retry_delay_sec=0.0)
        assert rw_bk1 == "t4:ai4bharat-indicf5" and rw_bk2 == "t4:ai4bharat-indicf5"
        assert rw_calls[0] == (15.0, 120.0) and rw_calls[1] == (15.0, 120.0), rw_calls
        assert rw_calls[2] == (15.0, 90.0) and rw_calls[3] == (15.0, 90.0), rw_calls
        assert all(0.97 <= c["atempo_factor"] <= 1.18 for c in st6["clips"]), st6["clips"]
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

    # 2f. v2.6.3 T4 _normalize_audio_to_float32 PCM scaling & Stage 6 hard-clip guard
    nb_data = json.loads((ROOT / "notebooks" / "dubforge_t4_worker.ipynb").read_text(encoding="utf-8"))
    worker_src = "\n".join(
        "".join(c.get("source", []))
        for c in nb_data["cells"]
        if "def _normalize_audio_to_float32" in "".join(c.get("source", []))
    )
    worker_src_clean = "\n".join(
        line for line in worker_src.splitlines() if not line.lstrip().startswith("%%")
    )
    tree = ast.parse(worker_src_clean)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_normalize_audio_to_float32"
    )
    fn_src = ast.get_source_segment(worker_src_clean, fn_node)
    assert fn_src, "Could not extract _normalize_audio_to_float32 from notebook"
    ns: dict = {"np": np}
    exec(compile(fn_src, "<t4_worker>", "exec"), ns)
    norm_fn = ns["_normalize_audio_to_float32"]

    sr_t4 = 24000
    seg_n = int(0.45 * sr_t4)
    tt = np.linspace(0.0, 0.45, seg_n, endpoint=False, dtype=np.float64)
    carrier = np.sin(2.0 * np.pi * 190.0 * tt)
    dyn_f = np.concatenate([
        0.80 * carrier,
        0.04 * carrier,
        0.65 * carrier,
        0.03 * carrier,
        0.75 * carrier,
    ])
    # Case 1: int16 [-20000, 20000] with quiet pauses
    sig_i16 = np.round(dyn_f * 25000.0).astype(np.int16)
    assert int(np.max(np.abs(sig_i16))) == 20000
    out_i16 = norm_fn(sig_i16)
    assert out_i16.dtype == np.float32 and float(np.max(np.abs(out_i16))) < 0.99, out_i16.dtype
    hl_i16 = inspect_remote_audio_clip(out_i16, sr_t4)
    assert not hl_i16["is_hard_clipped"] and hl_i16["spread_db"] >= 10.0, hl_i16

    # Case 2: pre-cast float32 still in [-32768.0, 32767.0]
    sig_f32_large = (dyn_f * (32767.0 / 0.80)).astype(np.float32)
    out_f32_large = norm_fn(sig_f32_large)
    assert out_f32_large.dtype == np.float32 and float(np.max(np.abs(out_f32_large))) < 0.99
    hl_f32_large = inspect_remote_audio_clip(out_f32_large, sr_t4)
    assert not hl_f32_large["is_hard_clipped"] and hl_f32_large["spread_db"] >= 10.0, hl_f32_large

    # Case 3: normal float32 in [-0.8, 0.8]
    sig_f32_ok = dyn_f.astype(np.float32)
    out_norm = norm_fn(sig_f32_ok)
    assert float(np.max(np.abs(out_norm))) < 0.99
    hl_norm = inspect_remote_audio_clip(out_norm, sr_t4)
    assert not hl_norm["is_hard_clipped"] and hl_norm["spread_db"] >= 10.0, hl_norm

    # Case 4: Stage 6 hard-clip detector triggers on 0.0 dBFS square wave and stays silent on normal speech
    sq_wave = np.where(
        np.sin(2.0 * np.pi * 180.0 * np.linspace(0.0, 1.0, sr_t4, endpoint=False)) >= 0.0,
        1.0,
        -1.0,
    ).astype(np.float32)
    hl_sq = inspect_remote_audio_clip(sq_wave, sr_t4)
    assert hl_sq["is_hard_clipped"] is True and hl_sq["clip_ratio"] > 0.95, hl_sq

    clipped_wav = tmp / "t4_clipped.wav"
    clean_wav = tmp / "t4_clean.wav"
    write_wav_pcm16(clipped_wav, sq_wave, sr_t4)
    write_wav_pcm16(clean_wav, out_norm, sr_t4)
    cloner_guard = VoiceCloner(settings, mode="auto", remote_worker_url="https://mock-t4-clip.example")

    class _MockClipClient:
        def __init__(self, src_path: Path):
            self.src_path = src_path

        def synthesize_emotional(self, **kw):
            out_p = Path(kw["output_wav"])
            out_p.write_bytes(self.src_path.read_bytes())
            return out_p, "t4:ai4bharat-indicf5"

    with mock.patch.object(cloner_guard, "_get_remote_client", return_value=_MockClipClient(clipped_wav)):
        cap_bad = io.StringIO()
        with contextlib.redirect_stdout(cap_bad):
            cloner_guard._call_remote_t4_tts(
                segment_id="turn_bad",
                voice_engine="indicf5",
                text="नमस्ते",
                target_language="hi",
                output_wav=tmp / "guard_bad.wav",
                emotion="neutral",
                intensity=0.5,
                exaggeration=0.5,
                cfg_weight=0.5,
                description="",
                speaker_ref_wav=None,
                ref_text="",
            )
        assert "[Stage 6] ERROR: Remote T4 WAV hard-clipped" in cap_bad.getvalue(), cap_bad.getvalue()

    with mock.patch.object(cloner_guard, "_get_remote_client", return_value=_MockClipClient(clean_wav)):
        cap_ok = io.StringIO()
        with contextlib.redirect_stdout(cap_ok):
            cloner_guard._call_remote_t4_tts(
                segment_id="turn_ok",
                voice_engine="indicf5",
                text="नमस्ते",
                target_language="hi",
                output_wav=tmp / "guard_ok.wav",
                emotion="neutral",
                intensity=0.5,
                exaggeration=0.5,
                cfg_weight=0.5,
                description="",
                speaker_ref_wav=None,
                ref_text="",
            )
        assert "hard-clipped" not in cap_ok.getvalue(), cap_ok.getvalue()

    # 2g. v2.6.6 Outer-edge trim guard, 1-word-only carrier, INF5Model.forward safety, speech-band anti-buzz & dynamic refs
    ext_ns: dict = {"np": np, "Path": Path, "tempfile": tempfile, "Optional": None, "sf": None, "inspect": inspect, "re": re}
    for fn_nm in ("_normalize_audio_to_float32", "detect_vocoder_buzz", "should_use_carrier_doubling", "_trim_silence_preserve_onset", "_extract_carrier_second_utterance", "_call_indicf5_safe"):
        fnode = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_nm)
        fsrc = ast.get_source_segment(worker_src_clean, fnode)
        assert fsrc, f"Missing {fn_nm} in t4_worker cell"
        exec(compile(fsrc, "<t4_worker>", "exec"), ext_ns)
    nb_buzz_fn = ext_ns["detect_vocoder_buzz"]
    nb_carrier_fn = ext_ns["_extract_carrier_second_utterance"]
    nb_call_f5_fn = ext_ns["_call_indicf5_safe"]
    nb_use_carrier_fn = ext_ns["should_use_carrier_doubling"]

    # v2.6.6 Carrier doubling applies strictly to 1-word utterances (not 2-word lines)
    assert nb_use_carrier_fn("मैडम!") is True
    assert nb_use_carrier_fn("ಮೇಡಂ!") is True
    assert nb_use_carrier_fn("लीव लेटर?") is False
    assert nb_use_carrier_fn("ಲವ್ ಲೆಟರಾ?") is False

    # Soft-onset word (-30 dB opening + 80 ms pause + -10 dB main word) is preserved by outer-only trimmer
    soft_w_head = np.zeros(int(0.18 * sr_t4), dtype=np.float32)
    soft_word = (0.045 * np.sin(2.0 * np.pi * 200.0 * np.linspace(0.0, 0.24, int(0.24 * sr_t4), endpoint=False))).astype(np.float32)
    mid_gap_80ms = np.zeros(int(0.08 * sr_t4), dtype=np.float32)
    loud_word = (0.31 * np.sin(2.0 * np.pi * 190.0 * np.linspace(0.0, 0.55, int(0.55 * sr_t4), endpoint=False))).astype(np.float32)
    soft_w_tail = np.zeros(int(0.18 * sr_t4), dtype=np.float32)
    soft_phrase = np.concatenate([soft_w_head, soft_word, mid_gap_80ms, loud_word, soft_w_tail]).astype(np.float32)
    kept_phrase, kept_lead = _trim_pcm_silence_fast(soft_phrase, sr_t4, threshold_db=-40.0, word_count=2)
    assert len(kept_phrase) / float(sr_t4) >= 0.85, f"Soft-onset word clipped! dur={len(kept_phrase)/sr_t4:.3f}s"
    assert float(np.sqrt(np.mean(kept_phrase[int(0.03 * sr_t4) : int(0.20 * sr_t4)] ** 2))) >= 0.015
    assert kept_lead < 20.0

    # Offline verification on real saved v2.6.5 checkpoint clips if present on disk
    ckpt_v265 = ROOT / "workspace" / "checkpoints" / "672167048ea48cf7"
    kn_006 = ckpt_v265 / "stage6_clips_kn" / "turn_006_t4_indicf5.wav"
    if kn_006.exists():
        k_pcm, k_sr = read_wav_float32(kn_006)
        k_trim, _ = _trim_pcm_silence_fast(to_mono(k_pcm), k_sr, threshold_db=-40.0, word_count=4)
        assert len(k_trim) / float(k_sr) >= 0.50, f"KN turn_006 over-trimmed: {len(k_trim)/k_sr:.3f}s"
        k_ff = tmp / "kn_006_ff.wav"
        strip_leading_trailing_silence(settings.ffmpeg_bin, kn_006, k_ff, threshold_db=-40.0, word_count=4)
        k_ff_pcm, k_ff_sr = read_wav_float32(k_ff)
        assert len(to_mono(k_ff_pcm)) / float(k_ff_sr) >= 0.50
    hi_009 = ckpt_v265 / "stage6_clips_hi" / "turn_009_t4_indicf5.wav"
    if hi_009.exists():
        h_pcm, h_sr = read_wav_float32(hi_009)
        h_trim, _ = _trim_pcm_silence_fast(to_mono(h_pcm), h_sr, threshold_db=-40.0, word_count=6)
        assert len(h_trim) / float(h_sr) >= 0.85, f"HI turn_009 over-trimmed: {len(h_trim)/h_sr:.3f}s"
        h_ff = tmp / "hi_009_ff.wav"
        strip_leading_trailing_silence(settings.ffmpeg_bin, hi_009, h_ff, threshold_db=-40.0, word_count=6)
        h_ff_pcm, h_ff_sr = read_wav_float32(h_ff)
        assert len(to_mono(h_ff_pcm)) / float(h_ff_sr) >= 0.85

    # v2.6.5 INF5Model nn.Module wrapper test: __call__(*args, **kwargs) must inspect .forward() and NOT pass cfg_strength/speed
    seen_f5_kwargs: list[dict] = []

    class _FakeINF5Module:
        def __call__(self, *args, **kwargs):
            seen_f5_kwargs.append(dict(kwargs))
            return self.forward(*args, **kwargs)

        def forward(self, text, ref_audio_path="", ref_text=""):
            return np.ones(1200, dtype=np.float32) * 0.1

    fake_f5_mod = _FakeINF5Module()
    res_f5_mod = nb_call_f5_fn(fake_f5_mod, "नमस्ते", Path("ref.wav"), "hello", "angry", 0.90, speed_override=0.92)
    assert len(res_f5_mod) == 1200
    assert seen_f5_kwargs and set(seen_f5_kwargs[0].keys()) == {"ref_audio_path", "ref_text"}, seen_f5_kwargs

    # Synthetic 93.75 Hz stationary sawtooth/buzz (uniform amplitude, repeating harmonics -> buzz=True)
    tb = np.linspace(0.0, 0.35, int(0.35 * sr_t4), endpoint=False, dtype=np.float64)
    buzz_sig = (0.45 * (2.0 * ((tb * 93.75) % 1.0) - 1.0)).astype(np.float32)
    assert detect_vocoder_buzz(buzz_sig, sr_t4) is True
    assert nb_buzz_fn(buzz_sig, sr_t4) is True

    # Modulated spoken-like waveform (first half phoneme differs from second half phoneme + crest + dynamics -> buzz=False)
    tm1 = np.linspace(0.0, 0.30, int(0.30 * sr_t4), endpoint=False, dtype=np.float64)
    tm2 = np.linspace(0.0, 0.30, int(0.30 * sr_t4), endpoint=False, dtype=np.float64)
    ph1 = (0.55 * np.sin(2.0 * np.pi * (150.0 + 90.0 * tm1) * tm1) + 0.25 * np.sin(2.0 * np.pi * 620.0 * tm1)) * (0.25 + 0.75 * np.sin(np.pi * tm1 / 0.30) ** 2)
    ph2 = (0.15 * np.sin(2.0 * np.pi * 240.0 * tm2) + 0.45 * np.sin(2.0 * np.pi * 2200.0 * tm2)) * (0.15 + 0.85 * np.exp(-8.0 * tm2))
    gap_mid = np.zeros(int(0.04 * sr_t4), dtype=np.float64)
    spoken_mod = np.concatenate([0.05 * ph1[:1600], ph1, gap_mid, ph2, 0.04 * ph2[-1600:]]).astype(np.float32)
    assert detect_vocoder_buzz(spoken_mod, sr_t4) is False
    assert nb_buzz_fn(spoken_mod, sr_t4) is False

    # Upsampled 24 kHz -> 44.1 kHz speech with dead band >12 kHz and healthy crest (~11-15 dB) -> buzz=False
    t_up = np.linspace(0.0, 0.90, int(0.90 * 24000), endpoint=False, dtype=np.float64)
    env_up = np.where((t_up % 0.30) < 0.08, 0.08, 0.30 + 0.65 * np.sin(np.pi * ((t_up % 0.30) / 0.30)) ** 4)
    spoken_24k = (env_up * (0.50 * np.sin(2.0 * np.pi * (145.0 + 40.0 * np.sin(5.0 * t_up)) * t_up) + 0.35 * np.sin(2.0 * np.pi * 1150.0 * t_up))).astype(np.float32)
    spoken_44k = resample_mono(spoken_24k, 24000, 44100)
    assert detect_vocoder_buzz(spoken_44k, 44100) is False
    assert nb_buzz_fn(spoken_44k, 44100) is False

    # Carrier extraction selects clean utterance over buzz occurrence
    pause = np.zeros(int(0.28 * sr_t4), dtype=np.float32)
    ext_clean_2nd = nb_carrier_fn(np.concatenate([buzz_sig, pause, spoken_mod]), sr_t4)
    assert len(ext_clean_2nd) >= int(0.15 * sr_t4) and not nb_buzz_fn(ext_clean_2nd, sr_t4)
    ext_clean_1st = nb_carrier_fn(np.concatenate([spoken_mod, pause, buzz_sig]), sr_t4)
    assert len(ext_clean_1st) >= int(0.15 * sr_t4) and not nb_buzz_fn(ext_clean_1st, sr_t4)

    # Soft leading vowel protection: >=15ms soft onset pre-roll preserved with <20ms leading silence
    sil_head = np.zeros(int(0.15 * sr_t4), dtype=np.float32)
    soft_vowel = (0.006 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0.0, 0.018, int(0.018 * sr_t4), endpoint=False))).astype(np.float32)
    main_speech = (0.28 * np.sin(2.0 * np.pi * 210.0 * np.linspace(0.0, 0.75, int(0.75 * sr_t4), endpoint=False))).astype(np.float32)
    sil_tail = np.zeros(int(0.15 * sr_t4), dtype=np.float32)
    soft_pcm = np.concatenate([sil_head, soft_vowel, main_speech, sil_tail]).astype(np.float32)
    trimmed_soft, lead_soft_ms = _trim_pcm_silence_fast(soft_pcm, sr_t4, threshold_db=-40.0)
    assert 15.0 <= lead_soft_ms < 20.0, f"Expected 15<=lead<20ms, got {lead_soft_ms}"
    assert float(np.sqrt(np.mean(trimmed_soft[int(0.006 * sr_t4) : int(0.017 * sr_t4)] ** 2))) > 1e-4

    # Stage 6 removes 0.88x slow-motion drag when clip_dur <= slot_dur
    from engine.db.database import SegmentRecord as _SegRec, SpeakerRecord as _SpkRec
    short_synth = (0.25 * np.sin(2.0 * np.pi * 170.0 * np.linspace(0.0, 0.85, int(0.85 * sr_t4), endpoint=False))).astype(np.float32)
    cloner_nt = VoiceCloner(settings, mode="fast_cpu", commercial_safe_only=False)
    with mock.patch.object(cloner_nt, "_synthesize_edge_tts_indic", return_value=(short_synth, sr_t4, "hi-IN-MadhurNeural")):
        seg_nt = _SegRec(
            id="t_nodrag", job_id="j_nodrag", chunk_index=0, segment_index=0, speaker_label="SPEAKER_00",
            start_sec=0.0, end_sec=2.3, chunk_start_sec=0.0, chunk_end_sec=2.3, segment_type="dialogue",
            skip_dub=False, detected_lang="te", source_text="hello", translated_text="नमस्ते",
            emotion="neutral", intensity=0.5, source_rms_db=-18.0, gender="male",
        )
        res_nt = cloner_nt.synthesize_segment(
            seg_nt,
            _SpkRec(
                job_id="j_nodrag", speaker_label="SPEAKER_00", display_name="SPEAKER_00",
                ref_wav_path="", ref_start_sec=0.0, ref_end_sec=2.3,
                snr_db=20.0, total_speaking_sec=2.3, pitch_median_hz=140.0, gender="male",
            ),
            "hi",
            tmp / "nodrag",
        )
        assert res_nt.atempo_factor >= 0.97 and res_nt.atempo_factor == 1.0, res_nt.atempo_factor

    # Dynamic same-actor emotion-matched ref selection <= 4.8s & 1-actor lock
    dlg_sr = 48000
    t_calm = np.linspace(0.0, 2.7, int(2.7 * dlg_sr), endpoint=False, dtype=np.float32)
    t_ang = np.linspace(0.0, 2.9, int(2.9 * dlg_sr), endpoint=False, dtype=np.float32)
    t_sh = np.linspace(0.0, 0.4, int(0.4 * dlg_sr), endpoint=False, dtype=np.float32)
    calm_seg = (0.14 * np.sin(2.0 * np.pi * 145.0 * t_calm)).astype(np.float32)
    ang_seg = (0.35 * np.sin(2.0 * np.pi * 195.0 * t_ang)).astype(np.float32)
    sh_seg = (0.18 * np.sin(2.0 * np.pi * 150.0 * t_sh)).astype(np.float32)
    full_dlg = np.concatenate([
        np.zeros(int(0.5 * dlg_sr), dtype=np.float32),
        calm_seg,
        np.zeros(int(0.8 * dlg_sr), dtype=np.float32),
        ang_seg,
        np.zeros(int(0.6 * dlg_sr), dtype=np.float32),
        sh_seg,
    ]).astype(np.float32)
    dyn_dlg_wav = tmp / "dyn_stage1_dlg.wav"
    write_wav_pcm16(dyn_dlg_wav, full_dlg, dlg_sr)
    long_def_ref = tmp / "SPEAKER_01_7740ms.wav"
    write_wav_pcm16(long_def_ref, (0.16 * np.sin(2.0 * np.pi * 140.0 * np.linspace(0.0, 7.74, int(7.74 * 24000), endpoint=False))).astype(np.float32), 24000)

    spk_turns = [
        {"turn_id": "t_calm", "speaker_id": "SPEAKER_01", "start_s": 0.5, "end_s": 3.2, "source_text": "ప్రశాంతంగా చెప్పు", "emotion": "neutral", "intensity": 0.45},
        {"turn_id": "t_ang", "speaker_id": "SPEAKER_01", "start_s": 4.0, "end_s": 6.9, "source_text": "ఆపు ఈ నాటకం!", "emotion": "angry", "intensity": 0.88},
        {"turn_id": "t_sh", "speaker_id": "SPEAKER_01", "start_s": 7.5, "end_s": 7.9, "source_text": "మేడం", "emotion": "neutral", "intensity": 0.40},
        {"turn_id": "t_other", "speaker_id": "SPEAKER_00", "start_s": 0.5, "end_s": 3.0, "source_text": "వేరే వ్యక్తి", "emotion": "angry", "intensity": 0.95},
    ]
    sel_ang = select_same_actor_emotion_reference(
        speaker_id="SPEAKER_01", current_turn=spk_turns[1], speaker_turns=spk_turns,
        dialogue_wav_path=dyn_dlg_wav, default_ref_wav=long_def_ref, default_ref_text="default ref",
        ref_cache_dir=tmp / "actor_refs",
    )
    assert sel_ang["selection_reason"] == "current_turn_slice" and sel_ang["source_turn_id"] == "t_ang"
    assert sel_ang["ref_text"] == "ఆపు ఈ నాటకం!" and sel_ang["ref_duration_s"] <= 4.8

    sel_short_calm = select_same_actor_emotion_reference(
        speaker_id="SPEAKER_01", current_turn=spk_turns[2], speaker_turns=spk_turns,
        dialogue_wav_path=dyn_dlg_wav, default_ref_wav=long_def_ref, default_ref_text="default ref",
        ref_cache_dir=tmp / "actor_refs",
    )
    assert sel_short_calm["selection_reason"] == "speaker_default_capped" and 4.0 <= sel_short_calm["ref_duration_s"] <= 4.8, sel_short_calm

    sel_short_ang = select_same_actor_emotion_reference(
        speaker_id="SPEAKER_01",
        current_turn={"turn_id": "t_sh_ang", "speaker_id": "SPEAKER_01", "start_s": 7.5, "end_s": 7.9, "source_text": "వెళ్ళు!", "emotion": "angry", "intensity": 0.85},
        speaker_turns=spk_turns, dialogue_wav_path=dyn_dlg_wav, default_ref_wav=long_def_ref,
        default_ref_text="default ref", ref_cache_dir=tmp / "actor_refs",
    )
    assert sel_short_ang["selection_reason"] == "same_actor_tier_match" and sel_short_ang["source_turn_id"] == "t_ang"
    assert sel_short_ang["ref_text"] != "వేరే వ్యక్తి" and sel_short_ang["ref_duration_s"] <= 4.8

    # Sustained confrontation restores 'angry' >= 0.75 even when semantic drifted neutral, + Kannada spelling guard
    confront_audio = (0.28 * np.sin(2.0 * np.pi * np.linspace(150.0, 235.0, int(2.1 * 16000)) * np.linspace(0.0, 2.1, int(2.1 * 16000), endpoint=False)) + 0.16 * np.sin(2.0 * np.pi * 2300.0 * np.linspace(0.0, 2.1, int(2.1 * 16000), endpoint=False))).astype(np.float32)
    confront_audio[:8000] *= 0.25
    em_c = infer_turn_emotion_from_audio(confront_audio, 16000, source_text="నిన్ను వదలను!", semantic_emotion="neutral")
    assert em_c["emotion"] == "angry" and em_c["intensity"] >= 0.75, em_c
    assert colloquialize_kannada("ಏನ್ ಇರ್ಬೇಲ್ವಾ?") == "ಏನ್ ಇರ್ಬೇಕಲ್ವಾ?"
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
        "Tunnelstore request failed",
        'pinggy.start_tunnel(forwardto="127.0.0.1:8765")',
        "resemble-perth",
        "conformer",
        "s3tokenizer",
        "omegaconf",
        "pyloudnorm",
        "PyWavelets",
        "x-transformers==1.42.11",
        "einx",
        "beartype",
        "hyper-connections",
        "ema-pytorch",
        "cached-path",
        "jieba",
        "hydra-core",
        "antlr4-python3-runtime",
        "pydub",
        "unidecode",
        "loguru",
        "diffusers==0.32.2",
        "google.colab",
        "env=os.environ.copy()",
        "is_single_t4",
        "torch.cuda.empty_cache()",
        "DubForge v2.7.0",
        '"version": "2.7.0"',
        "should_use_carrier_doubling",
        "_normalize_audio_to_float32",
        "detect_vocoder_buzz",
        "_extract_carrier_second_utterance",
        "_trim_ref_wav_to_window",
        'getattr(f5_model, "forward", f5_model)',
        "speech_band_scorr",
        "peak={peak_db:.1f}dB rms={rms_db:.1f}dB",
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

    # Verify engine.settings_store load_settings/save_settings compatibility aliases & audit_stage --worker-url helper
    from engine.settings_store import load_settings, save_settings
    from scripts.audit_stage import resolve_audit_worker_url_and_health

    ws_alias = DubForgeSettings(workspace_dir=tmp / "ws_alias", db_path=tmp / "ws_alias" / "alias.sqlite")
    save_settings(ws_alias, worker_url="https://alias-worker.run.pinggy.link/|")
    loaded_alias = load_settings(ws_alias)
    assert loaded_alias.remote_worker_url == "https://alias-worker.run.pinggy.link", loaded_alias

    class _MockAuditHealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ok", "cuda_available": True, "gpu_name": "Tesla T4", "indic_f5_loaded": True, "indic_parler_loaded": True, "chatterbox_loaded": False, "musetalk_loaded": False, "whisper_loaded": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        def log_message(self, *args):
            return

    httpd = HTTPServer(("127.0.0.1", 0), _MockAuditHealthHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        mock_url = f"http://127.0.0.1:{httpd.server_port}/|"
        clean_u, eff_use, h_info = resolve_audit_worker_url_and_health(
            ws_alias, mock_url, use_t4_worker=False, probe_health=True
        )
        assert clean_u == f"http://127.0.0.1:{httpd.server_port}", clean_u
        assert eff_use is True
        assert h_info is not None and h_info.get("indic_f5_loaded") is True, h_info
        assert load_settings(ws_alias).remote_worker_url == clean_u
    finally:
        httpd.shutdown()
        httpd.server_close()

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
