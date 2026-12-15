"""v2.5 Stage 3 Neural Diarization, Cross-Speaker Splitting, Visual/Age Casting & commercial_safe Verification.

Verifies all 5 v2.5 hard gates:
1. License & `commercial_safe` Governance (`model_registry.json`, `actor_bank.json`, strict filtering).
2. Cross-Speaker Turn Splitting (6.4s multi-speaker Stage 4 segment splits at word boundary, 100% text retained).
3. Anti-Fragmentation & Age/Gender Lock (calm 130 Hz VO + shouting 215 Hz -> 1 `young_adult` male ID vs female & senior).
4. Strict 1-Character = 1-Ref-WAV & 1-Distinct-Artist + VisualCastAnalyzer (`opencv_yunet_sface`) check.
5. Checkpoint Resume Integrity (`run_stage3` reuses cached Stage 1/2/4 JSONs with zero re-runs + CLI audit).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.license_registry import load_model_registry  # noqa: E402
from engine.core.media_utils import (  # noqa: E402
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    to_mono,
    write_wav_pcm16,
)
from engine.core.stage3_diarizer import (  # noqa: E402
    Stage3NeuralDiarizer,
    analyze_shouting_immune_gender,
)
from engine.core.stage_checkpoints import (  # noqa: E402
    StageCheckpointManager,
    compute_video_hash,
    get_checkpoint_dir,
)
from engine.core.visual_cast import VisualCastAnalyzer  # noqa: E402
from engine.core.voice_casting import ActorVoiceBank  # noqa: E402
from engine.settings_store import load_runtime_settings, save_runtime_settings  # noqa: E402


def _make_settings(ws_dir: Path) -> DubForgeSettings:
    s = DubForgeSettings(
        workspace_dir=ws_dir,
        db_path=ws_dir / "dubforge.sqlite",
        models_dir=REPO_ROOT / "models",
    )
    s.ensure_directories()
    return s


def _synth_voice(
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    dur_sec: float,
    target_rms: float = 0.20,
    sr: int = 16000,
) -> np.ndarray:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f_inst = f0_hz * (1.0 + 0.014 * np.sin(2.0 * math.pi * 4.8 * t))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
    glottal = np.zeros(n, dtype=np.float32)
    for k in range(1, 20):
        if k * f0_hz < 0.44 * sr:
            glottal += (1.0 / (k**0.62)) * np.sin(k * phase)
    out = np.zeros(n, dtype=np.float32)
    for fk, w in zip(formants_hz, (1.0, 0.72, 0.48)):
        r = math.exp(-math.pi * 92.0 / sr)
        a1 = -2.0 * r * math.cos(2.0 * math.pi * fk / sr)
        a2 = r * r
        y = np.zeros(n, dtype=np.float32)
        for i in range(2, n):
            y[i] = glottal[i] - a1 * y[i - 1] - a2 * y[i - 2]
        out += w * y
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    out *= target_rms / max(rms, 1e-6)
    fade = min(int(0.015 * sr), n // 8)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out.astype(np.float32)


def test_1_license_and_commercial_safe_governance() -> None:
    print("\n[1/5] Verifying model_registry.json, actor_bank.json SPDX Enrichment & commercial_safe_only Filter...")
    with tempfile.TemporaryDirectory(prefix="df_v25_lic_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")

        reg = load_model_registry(settings.models_dir)
        assert reg.manifest_path and reg.manifest_path.exists(), "Missing models/model_registry.json"
        for mid in (
            "UVR-MDX-NET-Voc_FT.onnx",
            "silero_vad_onnx",
            "yamnet_onnx",
            "pyannote/speaker-diarization-community-1",
            "opencv_yunet_sface",
            "manasdutta04/indic-conformer-600m-multilingual-onnx",
            "faster-whisper-large-v3",
            "ai4bharat/IndicTrans2",
            "ai4bharat/IndicF5",
            "ai4bharat/indic-parler-tts",
            "bodhan-ai/indic-speak",
            "chatterbox-multilingual",
            "musetalk-1.5",
        ):
            assert reg.is_commercial_safe(mid) is True, f"Expected {mid} commercial_safe=True"

        for bad_mid in ("insightface_buffalo_l", "meta_nllb_200", "edge_tts", "latentsync_1_5"):
            entry = reg.get(bad_mid)
            assert entry is not None and entry.commercial_safe is False, f"Expected {bad_mid} commercial_safe=False"
            assert entry.commercial_safe_fallback, f"Expected fallback for {bad_mid}"

        safe_list = {e.model_id for e in reg.filter_models(commercial_safe_only=True)}
        assert "opencv_yunet_sface" in safe_list
        assert "insightface_buffalo_l" not in safe_list
        assert "edge_tts" not in safe_list
        assert "meta_nllb_200" not in safe_list

        # Check runtime settings persistence for commercial_safe_only
        save_runtime_settings(settings, commercial_safe_only=True)
        rt = load_runtime_settings(settings)
        assert rt.commercial_safe_only is True and rt.to_public_dict()["commercial_safe_only"] is True

        # Check actor_bank.json enrichment and strict filtering
        raw_bank = json.loads((settings.models_dir / "actor_voice_bank" / "actor_bank.json").read_text(encoding="utf-8"))
        for item in raw_bank["artists"] + raw_bank["clips"]:
            for req_key in ("dataset_source", "license_spdx", "commercial_safe", "age_band", "attribution_text"):
                assert req_key in item, f"Missing {req_key} in actor_bank.json item {item.get('artist_id')}"

        bank_all = ActorVoiceBank(settings, commercial_safe_only=False)
        artists_all = bank_all.list_artists()
        assert any(a["dataset_source"] == "ravdess" for a in artists_all)

        bank_safe = ActorVoiceBank(settings)  # honors runtime commercial_safe_only=True
        artists_safe = bank_safe.list_artists()
        assert artists_safe, "Expected commercial-safe artists (IndicTTS / CREMA-D)!"
        assert all(a["commercial_safe"] is True for a in artists_safe), "Unsafe artist leaked into safe list!"
        assert not any(a["dataset_source"] in ("ravdess", "expresso", "emov_db") for a in artists_safe)
        assert bank_safe.get_artist("ravdess_actor_05") is None

    print(f"      PASS: {len(safe_list)} commercial-safe models & {len(artists_safe)}/{len(artists_all)} commercial-safe artists strictly governed.")


def test_2_cross_speaker_turn_splitting() -> None:
    print("\n[2/5] Testing Cross-Speaker Turn Splitter on 6.4s Multi-Speaker Stage 4 Segment...")
    with tempfile.TemporaryDirectory(prefix="df_v25_split_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")
        ckpt_dir = tmp / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        sr = 16000
        # Speaker A (Young Male Lead) [0.0 .. 3.1s], Speaker B (Older Baritone / Distinct Speaker) [3.2 .. 6.4s]
        sp_a = _synth_voice(135.0, (630.0, 1500.0, 2520.0), 3.10, target_rms=0.22, sr=sr)
        sp_b = _synth_voice(96.0, (480.0, 1180.0, 2060.0), 3.20, target_rms=0.22, sr=sr)
        dlg = np.zeros(int(6.40 * sr), dtype=np.float32)
        dlg[0 : len(sp_a)] = sp_a
        dlg[int(3.20 * sr) : int(3.20 * sr) + len(sp_b)] = sp_b
        dlg_wav = ckpt_dir / "stage1_dialogue.wav"
        write_wav_pcm16(dlg_wav, np.stack([dlg, dlg], axis=1), sr)

        words = [
            {"word": "అబ్బాయిలకి", "start_s": 0.10, "end_s": 0.85, "prob": 0.95},
            {"word": "సమన్యాయం", "start_s": 0.90, "end_s": 1.65, "prob": 0.95},
            {"word": "ఉండాలి", "start_s": 1.70, "end_s": 2.30, "prob": 0.94},
            {"word": "మేడం", "start_s": 2.35, "end_s": 3.00, "prob": 0.94},
            {"word": "ఇది", "start_s": 3.25, "end_s": 3.70, "prob": 0.95},
            {"word": "ప్రాంతానికో", "start_s": 3.75, "end_s": 4.60, "prob": 0.95},
            {"word": "కులానికో", "start_s": 4.65, "end_s": 5.40, "prob": 0.94},
            {"word": "కాదురా", "start_s": 5.45, "end_s": 6.25, "prob": 0.94},
        ]
        orig_text = " ".join(w["word"] for w in words)

        diarizer = Stage3NeuralDiarizer(settings)
        st3 = diarizer.run(
            stage1_stems={"video_hash": "hsplit", "stage1_dialogue_wav": str(dlg_wav)},
            stage2_timeline={"locked_singing_zones": []},
            stage4_source_asr={
                "video_hash": "hsplit",
                "source_language": "te",
                "segments": [
                    {
                        "id": "seg_merged_01",
                        "start_s": 0.0,
                        "end_s": 6.40,
                        "refined_start_s": 0.0,
                        "refined_end_s": 6.40,
                        "language": "te",
                        "source_text": orig_text,
                        "words": words,
                    }
                ],
            },
            ckpt_dir=ckpt_dir,
            target_language="hi",
        )

        turns = st3["turns"]
        assert len(turns) == 2, f"Expected 6.4s dual-speaker segment to split into 2 turns, got {len(turns)}: {turns}"
        assert turns[0]["speaker_id"] != turns[1]["speaker_id"], f"Split turns still got same speaker! {turns}"
        assert turns[0]["split_from_segment_id"] == "seg_merged_01" and turns[1]["split_from_segment_id"] == "seg_merged_01"
        joined = f"{turns[0]['source_text']} {turns[1]['source_text']}".split()
        assert joined == orig_text.split(), f"Verbatim text mutated during split!\nExpected: {orig_text}\nGot: {joined}"

    print(f"      PASS: 6.4s segment split cleanly at {turns[0]['end_s']}s into {turns[0]['speaker_id']} & {turns[1]['speaker_id']} with 100% text intact.")


def test_3_and_4_antifrag_age_band_refs_and_distinct_cast() -> None:
    print("\n[3/5 & 4/5] Verifying Calm-vs-Shout Anti-Fragmentation, Young-Lead Age Lock, 1-Char=1-Ref-WAV & Distinct Commercial Artists...")
    with tempfile.TemporaryDirectory(prefix="df_v25_cast_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")
        ckpt_dir = tmp / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sr = 16000

        # T1 (0.5..2.5s): Hero Calm VO 130 Hz | T2 (3.0..5.0s): Female 230 Hz
        # T3 (5.5..7.5s): Same Hero Shouting 215 Hz | T4 (8.0..10.2s): Older Heavy Male 92 Hz
        hero_calm = _synth_voice(130.0, (620.0, 1480.0, 2500.0), 2.0, target_rms=0.14, sr=sr)
        female = _synth_voice(230.0, (780.0, 1780.0, 2950.0), 2.0, target_rms=0.18, sr=sr)
        hero_shout = _synth_voice(215.0, (620.0, 1480.0, 2500.0), 2.0, target_rms=0.30, sr=sr)
        senior = _synth_voice(92.0, (480.0, 1180.0, 2050.0), 2.2, target_rms=0.22, sr=sr)

        dlg = np.zeros(int(10.6 * sr), dtype=np.float32)
        dlg[int(0.5 * sr) : int(2.5 * sr)] = hero_calm
        dlg[int(3.0 * sr) : int(5.0 * sr)] = female
        dlg[int(5.5 * sr) : int(7.5 * sr)] = hero_shout
        dlg[int(8.0 * sr) : int(10.2 * sr)] = senior
        dlg_wav = ckpt_dir / "stage1_dialogue.wav"
        write_wav_pcm16(dlg_wav, np.stack([dlg, dlg], axis=1), sr)

        diarizer = Stage3NeuralDiarizer(settings)
        st3 = diarizer.run(
            stage1_stems={"video_hash": "hcast", "stage1_dialogue_wav": str(dlg_wav)},
            stage2_timeline={"locked_singing_zones": []},
            stage4_source_asr={
                "video_hash": "hcast",
                "source_language": "te",
                "segments": [
                    {"id": "s1", "start_s": 0.5, "end_s": 2.5, "refined_start_s": 0.5, "refined_end_s": 2.5, "source_text": "నేను రోజు మిమల్ని ఫాలో అవుతున్నాను", "words": []},
                    {"id": "s2", "start_s": 3.0, "end_s": 5.0, "refined_start_s": 3.0, "refined_end_s": 5.0, "source_text": "ఏ మిస్టర్ ఎందుకు ఫాలో అవుతున్నావు", "words": []},
                    {"id": "s3", "start_s": 5.5, "end_s": 7.5, "refined_start_s": 5.5, "refined_end_s": 7.5, "source_text": "అబ్బాయిలకి కూడా సమన్యాయం ఉండాలి మేడం", "words": []},
                    {"id": "s4", "start_s": 8.0, "end_s": 10.2, "refined_start_s": 8.0, "refined_end_s": 10.2, "source_text": "రగ్గు బయటపడినంత వరకే పుణ్యక్షేత్రమే", "words": []},
                ],
            },
            ckpt_dir=ckpt_dir,
            target_language="hi",
            commercial_safe_only=True,
        )

        turns = st3["turns"]
        chars = {c["speaker_id"]: c for c in st3["characters"]}
        assert len(turns) == 4
        # Gate [3]: Calm Hero (T1) & Shouting Hero (T3) MUST share ONE canonical SPEAKER_ID
        assert turns[0]["speaker_id"] == turns[2]["speaker_id"], (
            f"Hero fragmented across calm 130Hz VO ({turns[0]['speaker_id']}) & 215Hz shout ({turns[2]['speaker_id']})!"
        )
        hero = chars[turns[0]["speaker_id"]]
        fem = chars[turns[1]["speaker_id"]]
        sen = chars[turns[3]["speaker_id"]]

        assert hero["gender"] == "male" and hero["age_band"] == "young_adult", f"Hero mis-aged: {hero}"
        assert hero["timbre_profile"] == "young_lead", f"Hero wrong timbre: {hero}"
        assert fem["speaker_id"] != hero["speaker_id"] and fem["gender"] == "female", f"Female collided: {fem}"
        assert sen["speaker_id"] not in (hero["speaker_id"], fem["speaker_id"]), f"Senior collided with Hero: {sen}"
        assert sen["age_band"] in ("mature_adult", "senior"), f"Older male mapped wrong age_band: {sen}"
        assert len(chars) == 3, f"Expected exactly 3 canonical characters, got {len(chars)}: {chars}"

        # Gate [4]: Every character has valid stage3_refs/<SPEAKER_XX>.wav, non-empty ref_text, and unique safe artist
        locked_artists: list[str] = []
        for sid, c in chars.items():
            rp = Path(c["ref_wav_path"])
            assert rp.exists() and rp.parent.name == "stage3_refs", f"Missing stage3_refs WAV for {sid}: {rp}"
            assert c["ref_duration_s"] >= 1.5 and c["ref_text"].strip(), f"Invalid ref metadata for {sid}: {c}"
            assert c["locked_artist_id"], f"Missing locked_artist_id for {sid}"
            assert c["locked_artist_commercial_safe"] is True, f"Unsafe artist locked under commercial_safe_only=True: {c}"
            locked_artists.append(c["locked_artist_id"])

        assert len(set(locked_artists)) == len(chars), f"Duplicate locked_artist_id assigned: {locked_artists}"

        # Verify VisualCastAnalyzer YuNet+SFace runs cleanly & detects voiceover on dark frames
        vis = VisualCastAnalyzer(settings)
        assert vis.is_yunet_sface_ready(), "Expected YuNet + SFace ONNX models cached in models/face_cast/"
        vo_mp4 = tmp / "vo_test.mp4"
        run_media_cmd(
            [
                settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
                "-f", "lavfi", "-i", "color=c=#0b0d10:s=320x180:d=2.0:r=24",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vo_mp4),
            ]
        )
        vrep = vis.analyze_turns(
            vo_mp4,
            [{"turn_id": "turn_001", "start_s": 0.2, "end_s": 1.8}],
            commercial_safe_only=True,
        )
        assert vrep.backend == "opencv_yunet_sface"
        assert vrep.turns["turn_001"].is_voiceover is True

    print(f"      PASS: Hero united (130Hz+215Hz -> {hero['speaker_id']} young_adult); 3 distinct characters & commercial_safe artists={locked_artists}.")


def test_5_checkpoint_resume_and_audit_cli() -> None:
    print("\n[5/5] Verifying StageCheckpointManager.run_stage3() Cache Reuse & audit_stage.py Stage 3 CLI...")
    with tempfile.TemporaryDirectory(prefix="df_v25_ckpt_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")

        clip_a, sra = read_wav_float32(REPO_ROOT / "models" / "actor_voice_bank" / "clips" / "indictts_te_male_01.wav")
        clip_b, srb = read_wav_float32(REPO_ROOT / "models" / "actor_voice_bank" / "clips" / "indictts_hi_female_01.wav")
        a48 = resample_mono(to_mono(clip_a), sra, 48000)[: int(2.2 * 48000)]
        b48 = resample_mono(to_mono(clip_b), srb, 48000)[: int(2.2 * 48000)]
        mix = np.zeros(int(5.4 * 48000), dtype=np.float32)
        mix[int(0.3 * 48000) : int(0.3 * 48000) + len(a48)] = a48 * 0.8
        mix[int(2.9 * 48000) : int(2.9 * 48000) + len(b48)] = b48 * 0.8

        wav_tmp = tmp / "duo.wav"
        vid = tmp / "duo.mp4"
        write_wav_pcm16(wav_tmp, np.stack([mix, mix], axis=1), 48000)
        run_media_cmd(
            [
                settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
                "-f", "lavfi", "-i", "color=c=#0b0d10:s=320x180:d=5.4:r=24",
                "-i", str(wav_tmp), "-c:v", "libx264", "-preset", "ultrafast",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2", "-shortest", str(vid),
            ]
        )

        mgr = StageCheckpointManager(settings)
        ckpt_dir = get_checkpoint_dir(settings, vid, compute_video_hash(vid))
        mgr.run_stage4(vid, ckpt_dir=ckpt_dir, source_language="te", force=True, force_stage2=True, force_stage1=True)

        # Stage 3 MUST reuse cached Stages 1, 2 & 4 JSONs without calling MDX-Net, VAD, or ASR again!
        with (
            patch.object(mgr.separator, "separate_stems", side_effect=AssertionError("Stage 1 should not rerun!")),
            patch.object(mgr.separator, "classify_and_lock_segments", side_effect=AssertionError("Stage 2 should not rerun!")),
            patch.object(mgr.asr, "transcribe_chunk", side_effect=AssertionError("Stage 4 should not rerun!")),
        ):
            st3 = mgr.run_stage3(
                vid,
                ckpt_dir=ckpt_dir,
                source_language="te",
                target_language="hi",
                commercial_safe_only=True,
                force=True,
            )
            assert (ckpt_dir / "stage3_cast.json").exists(), "Missing stage3_cast.json"
            assert st3["characters"] and st3["turns"]
            for ch in st3["characters"]:
                assert Path(ch["ref_wav_path"]).exists()

        proc = subprocess.run(
            [
                sys.executable, "-u", str(REPO_ROOT / "scripts" / "audit_stage.py"),
                "--video", str(vid), "--source-lang", "te", "--target-lang", "hi",
                "--resume-from-stage", "3", "--stop-after-stage", "3", "--commercial-safe-only",
            ],
            cwd=str(REPO_ROOT),
            env={**os.environ, "DUBFORGE_WORKSPACE_DIR": str(tmp / "ws")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"audit_stage.py Stage 3 CLI failed:\n{proc.stdout}\n{proc.stderr}"
        assert "STAGE 3 CAST ROSTER" in proc.stdout
        assert "STAGE 3 SPEAKER-ASSIGNED TIMELINE" in proc.stdout

    print("      PASS: Stage 3 reused Stage 1/2/4 caches cleanly, wrote stage3_cast.json, and CLI printed both tables.")


def test_6_short_shouting_male_never_splits_or_flips_gender() -> None:
    print("\n[6/6] Verifying v2.5.1 Guard: <3.5s Shouting Male Never Splits Mid-Sentence or Flips Female + Target-Lang Artist Priority...")
    with tempfile.TemporaryDirectory(prefix="df_v251_shout_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")
        ckpt_dir = tmp / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sr = 16000

        # Build a 2.20s (<3.50s) expressive shouting male utterance whose pitch jumps dramatically
        # (135 Hz -> 222 Hz with male vocal-tract formants (620, 1460, 2450) across 6 words).
        part_a = _synth_voice(135.0, (620.0, 1460.0, 2450.0), 1.05, target_rms=0.18, sr=sr)
        part_b = _synth_voice(222.0, (620.0, 1460.0, 2450.0), 1.15, target_rms=0.28, sr=sr)
        dlg = np.concatenate([part_a, part_b]).astype(np.float32)

        bio_full = analyze_shouting_immune_gender(dlg, sr)
        bio_shout = analyze_shouting_immune_gender(part_b, sr)
        assert bio_full["gender"] == "male", f"Expressive male flipped female! {bio_full}"
        assert bio_shout["gender"] == "male", f"222 Hz shouting male with male VTL flipped female! {bio_shout}"

        dlg_wav = ckpt_dir / "stage1_dialogue.wav"
        write_wav_pcm16(dlg_wav, np.stack([dlg, dlg], axis=1), sr)
        words = [
            {"word": "చచి", "start_s": 0.10, "end_s": 0.35, "prob": 0.9},
            {"word": "ఈవ్", "start_s": 0.38, "end_s": 0.75, "prob": 0.9},
            {"word": "లెటర్", "start_s": 0.78, "end_s": 1.15, "prob": 0.9},
            {"word": "అండి", "start_s": 1.18, "end_s": 1.48, "prob": 0.9},
            {"word": "మేడం", "start_s": 1.52, "end_s": 1.82, "prob": 0.9},
            {"word": "ఇది", "start_s": 1.85, "end_s": 2.12, "prob": 0.9},
        ]
        diarizer = Stage3NeuralDiarizer(settings)
        st3 = diarizer.run(
            stage1_stems={"video_hash": "hshout", "stage1_dialogue_wav": str(dlg_wav)},
            stage2_timeline={"locked_singing_zones": []},
            stage4_source_asr={
                "video_hash": "hshout",
                "source_language": "te",
                "segments": [
                    {
                        "id": "s_short_shout",
                        "start_s": 0.0,
                        "end_s": 2.20,
                        "refined_start_s": 0.0,
                        "refined_end_s": 2.20,
                        "source_text": "చచి ఈవ్ లెటర్ అండి మేడం ఇది",
                        "words": words,
                    }
                ],
            },
            ckpt_dir=ckpt_dir,
            target_language="hi",
            commercial_safe_only=True,
        )
        assert len(st3["turns"]) == 1, f"<3.5s shouting turn falsely split! {st3['turns']}"
        assert len(st3["characters"]) == 1 and st3["characters"][0]["gender"] == "male", st3["characters"]
        # Target language preference: Hindi target MUST pick an `indictts_hi_male_*` voice first!
        assert str(st3["characters"][0]["locked_artist_id"]).startswith("indictts_hi_male_"), (
            f"Target=hi failed to prioritize Hindi male artist: {st3['characters'][0]}"
        )

    print("      PASS: <3.5s shouting male stayed unbroken (1 turn), stayed male, and cast a native Hindi artist.")


def main() -> int:
    print("=== DubForge v2.5.1 Stage 3 Neural WeSpeaker Diarization, Casting & commercial_safe Verification ===")
    test_1_license_and_commercial_safe_governance()
    test_2_cross_speaker_turn_splitting()
    test_3_and_4_antifrag_age_band_refs_and_distinct_cast()
    test_5_checkpoint_resume_and_audit_cli()
    test_6_short_shouting_male_never_splits_or_flips_gender()
    print("\n=== ALL 6 V2.5.1 STAGE 3 & COMMERCIAL_SAFE GATES PASSED (EXIT CODE 0) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
