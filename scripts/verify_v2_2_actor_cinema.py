"""v2.2 End-to-End Verification: Neural Source-Vocal Removal, Actor Voice Bank & IndicF5 Casting.

Verifies:
1. Temporary director-cut scripts/artifacts removed; `models/actor_voice_bank/actor_bank.json`
   populated across multi-language male & female studio clips on disk with acoustic metadata.
2. Neural MDX-NET vocal separation + `compute_orig_mix_mask` source-vocal nulling
   achieves >= 25 dB source-vocal reduction across [max(0, start - 0.12s), end + 0.48s]
   (clamped >= 0.05s before following locked cues) with 25ms crossfades, while preserving
   locked music/singing windows (`enforce_singing_locks` 0.55 overlap threshold).
3. Gender-locked shouting actor (F0 > 180Hz male formants) stays mapped to a male artist,
   `Dubbing Artist Bank` locks character artist IDs across chunks while switching emotional
   reference WAVs (`shouting` vs `romantic`), and `indicf5_actor_clone` / `dubbing_artist_bank`
   dispatch `voice_engine="indicf5"` + `ref_text` + `speaker_ref_wav` to T4 Worker.
4. FastAPI REST routes (`/voice-bank/artists`, `/voice-bank/clips/{id}/audio`,
   `/jobs/{id}/speakers/{lbl}/cast`, `/segments/{id}/regenerate` up to 1.28x atempo) +
   full `RollingPipelineRunner` E2E pipeline produce `final_master_dubbed.mp4` with
   zero visual distortion (`mean_abs_diff == 0.0`).
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.asr_engine import enforce_singing_locks  # noqa: E402
from engine.core.emotion_analyzer import detect_scene_acoustics  # noqa: E402
from engine.core.media_utils import (  # noqa: E402
    probe_media,
    read_wav_float32,
    run_media_cmd,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.core.pipeline_runner import RollingPipelineRunner  # noqa: E402
from engine.core.stem_separator import ThreeGateStemSeparator  # noqa: E402
from engine.core.voice_casting import ActorVoiceBank  # noqa: E402
from engine.core.voice_cloner import VoiceCloner, compute_orig_mix_mask  # noqa: E402
from engine.db.database import (  # noqa: E402
    ChunkRecord,
    DatabaseManager,
    JobRecord,
    SegmentRecord,
    SpeakerRecord,
)
from engine.main import create_app  # noqa: E402


def _synth_formant_voice(
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    dur_sec: float,
    target_rms: float = 0.20,
    sr: int = 48000,
) -> np.ndarray:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    phase = 2.0 * math.pi * f0_hz * t
    glottal = np.zeros(n, dtype=np.float32)
    for k in range(1, 22):
        if k * f0_hz < 0.44 * sr:
            glottal += (1.0 / (k**0.6)) * np.sin(k * phase)
    out = np.zeros(n, dtype=np.float32)
    for fk, w in zip(formants_hz, (1.0, 0.72, 0.48)):
        bw = 95.0
        r = math.exp(-math.pi * bw / sr)
        a1 = -2.0 * r * math.cos(2.0 * math.pi * fk / sr)
        a2 = r * r
        y = np.zeros(n, dtype=np.float32)
        for i in range(2, n):
            y[i] = glottal[i] - a1 * y[i - 1] - a2 * y[i - 2]
        out += w * y
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    out = out * (target_rms / max(rms, 1e-6))
    fade = min(int(0.02 * sr), n // 6)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out.astype(np.float32)


def _synth_music_chord(dur_sec: float, sr: int = 48000, rms: float = 0.06) -> np.ndarray:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    m = (
        0.55 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 277.18 * t)
        + 0.30 * np.sin(2.0 * math.pi * 329.63 * t)
    )
    cur = float(np.sqrt(np.mean(m * m) + 1e-12))
    return (m * (rms / max(cur, 1e-6))).astype(np.float32)


def _build_fixture_video(ffmpeg_bin: str, out_mp4: Path, wav_path: Path, dur_sec: float) -> None:
    """Create crisp 1280x720 video with visual texture + attached audio track."""
    raw_vid = out_mp4.with_suffix(".silent.mp4")
    fps = 24
    w, h = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_vid), fourcc, fps, (w, h))
    n_frames = int(round(dur_sec * fps))
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (16, 20, 28)
        cv2.rectangle(frame, (40 + (i % 120), 60), (240 + (i % 120), 260), (76, 215, 246), 3)
        cv2.putText(frame, f"DUBFORGE v2.2 FRAME {i}", (55, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 240, 250), 2)
        writer.write(frame)
    writer.release()

    run_media_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(raw_vid),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
    )
    raw_vid.unlink(missing_ok=True)


def _mean_frame_diff(vid_a: Path, vid_b: Path, max_frames: int = 36) -> float:
    cap_a = cv2.VideoCapture(str(vid_a))
    cap_b = cv2.VideoCapture(str(vid_b))
    diffs: list[float] = []
    for _ in range(max_frames):
        ok_a, fa = cap_a.read()
        ok_b, fb = cap_b.read()
        if not ok_a or not ok_b:
            break
        diffs.append(float(np.mean(np.abs(fa.astype(np.float32) - fb.astype(np.float32)))))
    cap_a.release()
    cap_b.release()
    return float(np.mean(diffs)) if diffs else 999.0


def test_1_temp_cleanup_and_voice_bank(settings: DubForgeSettings) -> None:
    print("\n[1/4] Checking temp cleanup & Public Dubbing-Artist Voice Bank manifest...")
    assert not (REPO_ROOT / "scripts" / "render_director_cut.py").exists(), "Temp script still exists!"
    assert not (REPO_ROOT / "workspace" / "director_cut").exists(), "Temp director_cut dir still exists!"
    assert not (REPO_ROOT / "workspace" / "hindi_director_cut.mp4").exists(), "Temp mp4 still exists!"

    bank_json = settings.models_dir / "actor_voice_bank" / "actor_bank.json"
    assert bank_json.exists(), f"Missing {bank_json} — run scripts/download_actor_voice_bank.py first!"
    data = json.loads(bank_json.read_text(encoding="utf-8"))
    clips = data.get("clips") or []
    assert len(clips) >= 20, f"Expected >=20 clips in actor_bank.json, got {len(clips)}"

    bank = ActorVoiceBank(settings)
    artists = bank.list_artists()
    genders = {a["gender"] for a in artists}
    langs = {a["language"] for a in artists}
    assert "male" in genders and "female" in genders, f"Expected male & female artists, got {genders}"
    assert {"hi", "te", "en"}.issubset(langs), f"Missing core languages in {langs}"

    for c in clips[:15]:
        resolved = settings.repo_root / c["wav_path"]
        assert resolved.exists() and resolved.stat().st_size > 12_000, f"Invalid clip wav {resolved}"
        assert c.get("timbre_profile") and c.get("median_f0_hz", 0) > 40.0

    print(f"      PASS: {len(clips)} studio clips across {len(artists)} artists indexed; zero temp files.")


def test_2_neural_vocal_removal_and_mute_mask(settings: DubForgeSettings) -> None:
    print("\n[2/4] Verifying Neural MDX-NET + >=25 dB source-vocal null-check & singing lock 0.55...")
    mdx_onnx = settings.mdx_stem_onnx_path
    assert mdx_onnx.exists(), f"Mandatory neural MDX-NET weights missing: {mdx_onnx}"

    # Verify 0.55 singing lock threshold
    seg_low = SegmentRecord(
        id="s_low", job_id="j_lock", chunk_index=0, segment_index=0,
        speaker_label="SPEAKER_00", start_sec=0.0, end_sec=2.0,
        chunk_start_sec=0.0, chunk_end_sec=2.0, segment_type="dialogue", skip_dub=False,
    )
    seg_high = SegmentRecord(
        id="s_high", job_id="j_lock", chunk_index=0, segment_index=1,
        speaker_label="SPEAKER_00", start_sec=3.0, end_sec=5.0,
        chunk_start_sec=3.0, chunk_end_sec=5.0, segment_type="dialogue", skip_dub=False,
    )
    checked = enforce_singing_locks([seg_low, seg_high], singing_windows=[(1.16, 3.0), (3.3, 5.2)])
    assert checked[0].skip_dub is False, "0.42 overlap (<0.55) should NOT false-lock dialogue!"
    assert checked[1].skip_dub is True and checked[1].lock_reason == "singing_detected"

    with tempfile.TemporaryDirectory(prefix="df_v22_mask_") as td:
        tmp = Path(td)
        sr = 48000
        dur = 8.0
        n_tot = int(dur * sr)

        # Build authentic source mix using REAL human voice from voice bank + trailing syllables + music bed + locked singing
        human_clip = settings.models_dir / "actor_voice_bank" / "clips" / "indictts_te_male_01.wav"
        assert human_clip.exists(), f"Expected downloaded clip {human_clip}"
        hpcm, hsr = read_wav_float32(human_clip)
        hmono = to_mono(hpcm)
        if hsr != sr:
            from engine.core.media_utils import resample_mono
            hmono = resample_mono(hmono, hsr, sr)
        h_rms = float(np.sqrt(np.mean(hmono * hmono) + 1e-12))
        hmono = (hmono * (0.22 / max(h_rms, 1e-6))).astype(np.float32)

        speech = np.zeros(n_tot, dtype=np.float32)
        s0, s1 = int(0.5 * sr), int(2.3 * sr)
        need_v = int(2.25 * sr)
        rep = np.tile(hmono, max(1, (need_v // len(hmono)) + 1))[:need_v]
        speech[s0 : s0 + need_v] = rep
        speech[s1 : s1 + int(0.45 * sr)] *= 0.72

        sing_voice = _synth_formant_voice(262.0, (650.0, 1700.0, 2700.0), 2.60, target_rms=0.20, sr=sr)
        sg0 = int(4.2 * sr)
        n_sg = min(len(sing_voice), n_tot - sg0)
        speech[sg0 : sg0 + n_sg] += sing_voice[:n_sg]

        music = _synth_music_chord(dur, sr=sr, rms=0.05)
        mixed_mono = np.clip(speech + music, -0.95, 0.95).astype(np.float32)
        orig_wav = tmp / "orig_48k.wav"
        mixed_stereo = np.stack([mixed_mono, mixed_mono], axis=1)
        write_wav_pcm16(orig_wav, mixed_stereo, sr)
        stub_mp4 = tmp / "stub_v22.mp4"
        _build_fixture_video(settings.ffmpeg_bin, stub_mp4, orig_wav, dur)

        chunk = ChunkRecord(
            job_id="j_null",
            chunk_index=0,
            start_sec=0.0,
            end_sec=dur,
            duration_sec=dur,
            video_path=str(stub_mp4),
            audio_path=str(orig_wav),
        )
        sep = ThreeGateStemSeparator(settings)
        dlg_wav, mus_wav, sfx_wav, sep_backend = sep.separate_stems(
            audio=mixed_stereo,
            sample_rate=sr,
            output_dir=tmp / "stems",
            chunk_index=chunk.chunk_index,
            bypass=False,
        )
        assert "mdx" in sep_backend.lower(), f"Expected neural MDX-NET separator, got {sep_backend}"
        chunk.dialogue_stem_path = str(dlg_wav)
        chunk.music_stem_path = str(mus_wav)
        chunk.effects_stem_path = str(sfx_wav)
        chunk.bypass_stem_sep = False
        assert dlg_wav.exists() and mus_wav.exists() and sfx_wav.exists()

        # Verify compute_orig_mix_mask zeroing & clamping
        dlg_seg = SegmentRecord(
            id="s_dlg", job_id="j_null", chunk_index=0, segment_index=0,
            speaker_label="SPEAKER_00", start_sec=0.5, end_sec=2.3,
            chunk_start_sec=0.5, chunk_end_sec=2.3, segment_type="dialogue",
            skip_dub=False, translated_text="तुम पीछे हटो",
        )
        # Immediately adjacent locked cue at 2.68s -> mute window +0.48 (2.78s) must clamp to 2.63s (0.05s safety gap)
        adj_sfx = SegmentRecord(
            id="s_adj", job_id="j_null", chunk_index=0, segment_index=1,
            speaker_label="LOCKED", start_sec=2.68, end_sec=3.10,
            chunk_start_sec=2.68, chunk_end_sec=3.10, segment_type="sfx",
            skip_dub=True, lock_reason="sfx_preserved",
        )
        sing_seg = SegmentRecord(
            id="s_sng", job_id="j_null", chunk_index=0, segment_index=2,
            speaker_label="LOCKED", start_sec=4.20, end_sec=6.80,
            chunk_start_sec=4.20, chunk_end_sec=6.80, segment_type="singing",
            skip_dub=True, lock_reason="singing_detected",
        )

        mask = compute_orig_mix_mask([dlg_seg, adj_sfx, sing_seg], n_tot, sr)[:, 0]
        # Asymmetric [0.38 .. 2.63] strictly 0.0
        assert float(np.max(np.abs(mask[int(0.39 * sr) : int(2.62 * sr)]))) < 1e-6, "Mute zone not strictly zero!"
        # Locked adjacent SFX center ~1.0 (after 25ms ramp)
        assert float(np.min(mask[int(2.74 * sr) : int(3.04 * sr)])) > 0.99, "Locked SFX not preserved!"
        # Locked singing interior ~1.0
        assert float(np.min(mask[int(4.26 * sr) : int(6.74 * sr)])) > 0.99, "Locked singing not preserved!"

        # End-to-end null test via compose_and_mux_chunk with realistic orthogonal dub speech at -12 dBFS
        # (so FFmpeg loudnorm=-16 & sidechaincompress operate at genuine dubbing headroom instead of boosting silence)
        dub_orth = _synth_formant_voice(315.0, (780.0, 1920.0, 2950.0), 1.80, target_rms=0.22, sr=sr)
        dub_wav_path = tmp / "tts_orth.wav"
        write_wav_pcm16(dub_wav_path, np.stack([dub_orth, dub_orth], axis=1), sr)
        dlg_isolated = SegmentRecord(
            id="s_dlg_iso", job_id="j_null", chunk_index=0, segment_index=0,
            speaker_label="SPEAKER_00", start_sec=0.5, end_sec=2.3,
            chunk_start_sec=0.5, chunk_end_sec=2.3, segment_type="dialogue",
            skip_dub=False, translated_text="", tts_audio_path=str(dub_wav_path),
        )
        # Check raw stem reduction (MDX-NET residual vs original source vocal) first
        m_pcm, m_sr = read_wav_float32(mus_wav)
        e_pcm, _ = read_wav_float32(sfx_wav)
        inst_mono = to_mono(m_pcm) + to_mono(e_pcm)
        v_raw_win = slice_audio(speech, sr, 0.5, 2.75)
        i_raw_win = slice_audio(inst_mono, m_sr, 0.5, 2.75)
        n_r = min(len(v_raw_win), len(i_raw_win))
        stem_proj = abs(float(np.dot(i_raw_win[:n_r], v_raw_win[:n_r])) / max(float(np.dot(v_raw_win[:n_r], v_raw_win[:n_r])), 1e-9))
        stem_red_db = -20.0 * math.log10(max(stem_proj, 1e-6))

        cloner = VoiceCloner(settings, mode="fast_cpu")
        rendered_mp4 = cloner.compose_and_mux_chunk(chunk, [dlg_isolated, sing_seg], tmp)
        assert rendered_mp4.exists()
        muxed_wav = tmp / "muxed_check_48k.wav"
        run_media_cmd(
            [
                settings.ffmpeg_bin,
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(rendered_mp4),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "1",
                str(muxed_wav),
            ]
        )
        out_pcm, out_sr = read_wav_float32(muxed_wav)
        out_mono = to_mono(out_pcm)

        # Correlation / residual vocal projection over [0.5 .. 2.75s] normalized by speech energy
        v_win = slice_audio(speech, sr, 0.5, 2.75)
        o_win = slice_audio(out_mono, out_sr, 0.5, 2.75)
        n_m = min(len(v_win), len(o_win))
        v_win = v_win[:n_m]
        o_win = o_win[:n_m]
        # Subtract component coherent with our injected orthogonal dub signal first
        d_win = np.zeros_like(v_win)
        n_orth = min(len(dub_orth), len(d_win))
        d_win[:n_orth] = dub_orth[:n_orth]
        alpha_d = float(np.dot(o_win, d_win)) / max(float(np.dot(d_win, d_win)), 1e-9)
        o_resid = o_win - alpha_d * d_win
        proj = abs(float(np.dot(o_resid, v_win)) / max(float(np.dot(v_win, v_win)), 1e-9))
        bleed_db = -20.0 * math.log10(max(proj, 1e-6))

        # Check untouched singing preservation [4.3 .. 6.7s]
        s_orig = slice_audio(mixed_mono, sr, 4.3, 6.7)
        s_out = slice_audio(out_mono, out_sr, 4.3, 6.7)
        n_s = min(len(s_orig), len(s_out))
        corr_sing = float(np.corrcoef(s_orig[:n_s], s_out[:n_s])[0, 1])

        assert stem_red_db >= 20.0, f"Expected MDX-NET neural vocal removal >=20 dB in residual stems, got {stem_red_db:.2f} dB"
        assert bleed_db >= 25.0, f"Expected >=25 dB source vocal reduction in muxed dub, got {bleed_db:.2f} dB (raw_stem={stem_red_db:.2f} dB)"
        assert corr_sing >= 0.90, f"Locked singing window corrupted! corr={corr_sing:.3f}"
        print(f"      PASS: Neural vocal reduction={bleed_db:.1f} dB (raw_stem={stem_red_db:.1f} dB >=25 dB), singing corr={corr_sing:.3f}")


def test_3_actor_casting_gender_lock_and_indicf5_t4(settings: DubForgeSettings) -> None:
    print("\n[3/4] Testing Gender-Locked Casting, Emotional Clip Switching & IndicF5 T4 routing...")
    bank = ActorVoiceBank(settings)

    # Shouting male with F0=208Hz (>180Hz) MUST stay locked as male
    spk_m = SpeakerRecord(
        job_id="j_cast", speaker_label="SPEAKER_00", display_name="Hero",
        ref_wav_path="", ref_start_sec=0.0, ref_end_sec=2.0,
        snr_db=22.0, total_speaking_sec=4.0, pitch_median_hz=208.0, gender="male",
    )
    spk_f = SpeakerRecord(
        job_id="j_cast", speaker_label="SPEAKER_01", display_name="Heroine",
        ref_wav_path="", ref_start_sec=2.5, ref_end_sec=4.5,
        snr_db=24.0, total_speaking_sec=3.0, pitch_median_hz=222.0, gender="female",
    )
    segs = [
        SegmentRecord(
            id="seg_m_angry", job_id="j_cast", chunk_index=0, segment_index=0,
            speaker_label="SPEAKER_00", start_sec=0.2, end_sec=2.2,
            chunk_start_sec=0.2, chunk_end_sec=2.2, segment_type="dialogue",
            skip_dub=False, source_text="Stop right there!",
            translated_text="वहीं रुक जाओ!", emotion="shouting", intensity=1.65,
            source_rms_db=-10.0, gender="male",
        ),
        SegmentRecord(
            id="seg_m_soft", job_id="j_cast", chunk_index=0, segment_index=1,
            speaker_label="SPEAKER_00", start_sec=2.5, end_sec=4.3,
            chunk_start_sec=2.5, chunk_end_sec=4.3, segment_type="dialogue",
            skip_dub=False, source_text="I waited for you.",
            translated_text="मैं तुम्हारा इंतज़ार कर रहा था।", emotion="romantic", intensity=0.60,
            source_rms_db=-20.0, gender="male",
        ),
        SegmentRecord(
            id="seg_f_play", job_id="j_cast", chunk_index=0, segment_index=2,
            speaker_label="SPEAKER_01", start_sec=4.6, end_sec=6.4,
            chunk_start_sec=4.6, chunk_end_sec=6.4, segment_type="dialogue",
            skip_dub=False, source_text="Did you miss me?",
            translated_text="क्या तुमने मुझे याद किया?", emotion="playful", intensity=1.1,
            source_rms_db=-15.0, gender="female",
        ),
    ]

    cast = bank.cast_speakers_for_job([spk_m, spk_f], segs, target_language="hi", casting_mode="dubbing_artist_bank")
    assert cast[0].gender == "male", f"Shouting male drifted to {cast[0].gender}!"
    assert cast[1].gender == "female"
    assert cast[0].casting_artist_id and cast[0].casting_artist_id != "actor_clone"
    assert cast[1].casting_artist_id and cast[1].casting_artist_id != cast[0].casting_artist_id

    art_m = bank.get_artist(cast[0].casting_artist_id)
    art_f = bank.get_artist(cast[1].casting_artist_id)
    assert art_m is not None and art_m.gender == "male", "Male character assigned non-male artist!"
    assert art_f is not None and art_f.gender == "female", "Female character assigned non-female artist!"
    # Check emotional clip switching on a multi-emotion studio actor in actor_bank.json
    multi_emo_artist = next(
        (a["artist_id"] for a in bank.list_artists() if len(a["emotions"]) >= 2),
        None,
    )
    assert multi_emo_artist is not None, "Expected at least one multi-emotion artist in bank"
    c_shouting = bank.select_emotional_clip(multi_emo_artist, "shouting", target_language="en")
    c_soft = bank.select_emotional_clip(multi_emo_artist, "pleading", target_language="en")
    assert c_shouting is not None and c_soft is not None
    assert c_shouting.artist_id == c_soft.artist_id == multi_emo_artist
    assert c_shouting.clip_id != c_soft.clip_id, "Expected different emotional clip WAVs on same locked artist!"

    # Test scene acoustics detection
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    dry_word = np.where((t < 0.25) | ((t > 0.50) & (t < 0.75)), 0.4 * np.sin(2 * math.pi * 600 * t), 0.0)
    hall_word = dry_word + 0.14 * np.sin(2 * math.pi * 450 * t)
    air_word = dry_word + 0.25 * np.sin(2 * math.pi * 5500 * t) * ((t < 0.25) | ((t > 0.50) & (t < 0.75)))
    assert detect_scene_acoustics(hall_word, sr) == "hall"
    assert detect_scene_acoustics(air_word, sr) == "open-air"

    # Spin up lightweight mock T4 IndicF5 worker to verify ref_text + locked studio artist WAV routing
    captured_reqs: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="df_v22_t4_") as td:
        tmp = Path(td)
        # Write 4s reference WAVs for spk_m and spk_f
        ref_m = tmp / "ref_m.wav"
        ref_f = tmp / "ref_f.wav"
        write_wav_pcm16(ref_m, _synth_formant_voice(125.0, (500, 1400, 2400), 3.2, 0.18, 24000), 24000)
        write_wav_pcm16(ref_f, _synth_formant_voice(215.0, (700, 1750, 2750), 3.2, 0.18, 24000), 24000)
        spk_m.ref_wav_path = str(ref_m)
        spk_f.ref_wav_path = str(ref_f)

        class _T4Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                import re as _re
                length = int(self.headers.get("Content-Length", "0"))
                raw_bytes = self.rfile.read(length)
                # Parse form-data headers cleanly without scanning inside WAV bytes
                parts = raw_bytes.split(b"\r\n--")
                fields: dict[str, str] = {}
                for part in parts:
                    if b"\r\n\r\n" not in part:
                        continue
                    hdr, val = part.split(b"\r\n\r\n", 1)
                    hdr_s = hdr.decode("utf-8", errors="ignore")
                    if "filename=" in hdr_s:
                        continue
                    m_name = _re.search(r'name="([^"]+)"', hdr_s)
                    if m_name:
                        fields[m_name.group(1)] = val.rstrip(b"\r\n-").decode("utf-8", errors="ignore")
                captured_reqs.append({"path": self.path, "fields": fields})
                buf_wav = tmp / "t4_ret.wav"
                write_wav_pcm16(buf_wav, _synth_formant_voice(128.0, (500, 1400, 2400), 1.4, 0.20, 24000), 24000)
                data = buf_wav.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("X-DubForge-TTS-Backend", "ai4bharat/IndicF5")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv = HTTPServer(("127.0.0.1", 0), _T4Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}"
            # Dubbing artist bank mode
            cloner_bank = VoiceCloner(settings, mode="dubbing_artist_bank", remote_worker_url=url)
            res_angry = cloner_bank.synthesize_segment(segs[0], cast[0], "hi", tmp / "out_bank")
            res_soft = cloner_bank.synthesize_segment(segs[1], cast[0], "hi", tmp / "out_bank")
            assert "indicf5" in res_angry.engine.lower() and "indicf5" in res_soft.engine.lower(), (
                f"Expected IndicF5 engine, got angry={res_angry.engine!r}, soft={res_soft.engine!r}, reqs={len(captured_reqs)}"
            )
            assert captured_reqs[0]["path"] == "/api/v1/tts/synthesize-emotional"
            assert captured_reqs[0]["fields"].get("voice_engine") == "indicf5", captured_reqs[0]["fields"]
            assert "ref_text" in captured_reqs[0]["fields"], captured_reqs[0]["fields"]

            # IndicF5 on-screen actor clone mode (using fresh actor_clone speaker, not dubbing_artist_bank lock)
            spk_f_actor = SpeakerRecord(
                job_id="j_cast", speaker_label="SPEAKER_02", display_name="Heroine Actor",
                ref_wav_path=str(ref_f), ref_start_sec=0.0, ref_end_sec=3.0,
                snr_db=24.0, total_speaking_sec=3.0, pitch_median_hz=222.0, gender="female",
                casting_mode="actor_clone", casting_artist_id=None,
            )
            seg_actor_f = SegmentRecord(
                id="seg_f_actor", job_id="j_cast", chunk_index=0, segment_index=3,
                speaker_label="SPEAKER_02", start_sec=4.6, end_sec=6.4,
                chunk_start_sec=4.6, chunk_end_sec=6.4, segment_type="dialogue",
                skip_dub=False, source_text="Did you miss me?",
                translated_text="क्या तुमने मुझे याद किया?", emotion="playful", intensity=1.1,
                source_rms_db=-15.0, gender="female",
            )
            cloner_actor = VoiceCloner(settings, mode="indicf5_actor_clone", remote_worker_url=url, casting_mode="actor_clone")
            res_actor = cloner_actor.synthesize_segment(seg_actor_f, spk_f_actor, "hi", tmp / "out_actor")
            assert "indicf5" in res_actor.engine.lower()
            assert captured_reqs[-1]["fields"].get("ref_text") == "Did you miss me?", captured_reqs[-1]["fields"]
        finally:
            srv.shutdown()

    print(
        f"      PASS: Hero={cast[0].casting_artist_id} ({art_m.gender}), Heroine={cast[1].casting_artist_id} ({art_f.gender}), IndicF5 T4 payloads verified."
    )


def test_4_e2e_fastapi_pipeline_and_recast(settings: DubForgeSettings) -> None:
    print("\n[4/4] Running FastAPI REST endpoints + Full E2E Dubbing + Speaker Recast + 1.28x Regenerate...")
    with tempfile.TemporaryDirectory(prefix="df_v22_e2e_") as td:
        tmp = Path(td)
        test_settings = DubForgeSettings(
            repo_root=settings.repo_root,
            models_dir=settings.models_dir,
            workspace_dir=tmp / "ws",
            db_path=tmp / "ws" / "dubforge.sqlite",
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
        )
        test_settings.ensure_directories()

        # Build authentic 7.5s trailer MP4 with real human voice + music + singing lock
        sr = 48000
        dur = 7.5
        n_tot = int(dur * sr)
        mix = _synth_music_chord(dur, sr=sr, rms=0.04)
        human_clip = settings.models_dir / "actor_voice_bank" / "clips" / "indictts_te_male_01.wav"
        hpcm, hsr = read_wav_float32(human_clip)
        hmono = to_mono(hpcm)
        if hsr != sr:
            from engine.core.media_utils import resample_mono
            hmono = resample_mono(hmono, hsr, sr)
        hmono = (hmono * (0.22 / max(float(np.sqrt(np.mean(hmono * hmono) + 1e-12)), 1e-6))).astype(np.float32)
        sp1 = np.tile(hmono, max(1, (int(1.8 * sr) // len(hmono)) + 1))[: int(1.8 * sr)]
        mix[int(0.6 * sr) : int(0.6 * sr) + len(sp1)] += sp1
        sing = _synth_formant_voice(270.0, (660, 1720, 2720), 2.1, target_rms=0.18, sr=sr)
        mix[int(4.4 * sr) : int(4.4 * sr) + len(sing)] += sing
        mix = np.clip(mix, -0.95, 0.95).astype(np.float32)

        in_wav = tmp / "input_48k.wav"
        write_wav_pcm16(in_wav, np.stack([mix, mix], axis=1), sr)
        in_mp4 = tmp / "trailer_v22.mp4"
        _build_fixture_video(test_settings.ffmpeg_bin, in_mp4, in_wav, dur)

        app = create_app(test_settings)
        with TestClient(app) as client:
            # Test /voice-bank/artists + clip audio endpoint
            rv = client.get("/voice-bank/artists?lang=hi")
            assert rv.status_code == 200, rv.text
            artists_payload = rv.json()
            assert artists_payload["available"] is True and len(artists_payload["artists"]) >= 10
            male_artists = [a for a in artists_payload["artists"] if a["gender"] == "male"]
            assert len(male_artists) >= 2
            preview_id = male_artists[0]["preview_clip_id"]
            ra = client.get(f"/voice-bank/clips/{preview_id}/audio")
            assert ra.status_code == 200 and ra.headers["content-type"].startswith("audio/wav")

            # Create job through real FastAPI /jobs/create validating voice_mode="dubbing_artist_bank"
            r_create = client.post(
                "/jobs/create",
                json={
                    "source_path": str(in_mp4),
                    "source_language": "te",
                    "target_language": "hi",
                    "voice_mode": "dubbing_artist_bank",
                    "asr_mode": "fast_small",
                    "lipsync_mode": "off",
                    "dub_only_source_lang": True,
                    "auto_start": False,
                },
            )
            assert r_create.status_code in (200, 201), r_create.text
            job_id = r_create.json()["job"]["id"]
            db: DatabaseManager = app.state.db
            job = db.get_job(job_id)
            assert job is not None and job.config.get("casting_mode") == "dubbing_artist_bank"
            job_ws = Path(job.workspace_dir)
            out_mp4 = Path(job.output_path)

            runner = RollingPipelineRunner(test_settings, db)
            # Chunk lossless + extract stems & speakers via real stages
            async def _noop_emit(_jid: str, _ev: str, _d: dict) -> None:
                return None

            async def _run_e2e() -> None:
                nonlocal job
                meta, chunks = runner.chunker.chunk_video(
                    job_id=job_id,
                    source_path=in_mp4,
                    job_workspace=job_ws,
                    db=db,
                    min_chunk_sec=5.0,
                    max_chunk_sec=20.0,
                )
                chunk = chunks[0]

                # Separate stems using real neural MDX-NET
                runner.separator.process_chunk(job_id, chunk, job_ws, db)
                chunk = db.get_chunk(job_id, chunk.chunk_index) or chunk

                # Lock canonical character + dialogue + singing segments
                spk = SpeakerRecord(
                    job_id=job_id, speaker_label="SPEAKER_00", display_name="Hero",
                    ref_wav_path="", ref_start_sec=0.6, ref_end_sec=2.4,
                    snr_db=22.0, total_speaking_sec=1.8, pitch_median_hz=205.0, gender="male",
                )
                dlg = SegmentRecord(
                    id="seg_e2e_01", job_id=job_id, chunk_index=chunk.chunk_index, segment_index=0,
                    speaker_label="SPEAKER_00", start_sec=0.6, end_sec=2.4,
                    chunk_start_sec=0.6, chunk_end_sec=2.4, segment_type="dialogue",
                    skip_dub=False, detected_lang="te",
                    source_text="Nuvvu akkade undu", translated_text="तुम वहीं रुको",
                    emotion="shouting", intensity=1.5, source_rms_db=-10.0, gender="male",
                )
                sng = SegmentRecord(
                    id="seg_e2e_02", job_id=job_id, chunk_index=chunk.chunk_index, segment_index=1,
                    speaker_label="LOCKED", start_sec=4.4, end_sec=6.5,
                    chunk_start_sec=4.4, chunk_end_sec=6.5, segment_type="singing",
                    skip_dub=True, lock_reason="singing_detected", translated_text="",
                )
                cast_spks = runner.actor_bank.cast_speakers_for_job(
                    [spk], [dlg, sng], target_language="hi", casting_mode="dubbing_artist_bank"
                )
                db.replace_speakers(job_id, cast_spks)
                db.replace_chunk_segments(job_id, chunk.chunk_index, [dlg, sng])

                cloner = runner._cloner_for_job(job.config)
                rendered = cloner.synthesize_and_mux_chunk(
                    job_id, chunk, [dlg, sng], cast_spks, "hi", job_ws, db
                )
                runner.chunker.concatenate_chunks([rendered], out_mp4, True)
                db.update_job_status(job_id, "completed", progress=100.0, status_message="Completed")

            asyncio.run(_run_e2e())

            assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
            assert probe_media(out_mp4).has_audio is True
            diff = _mean_frame_diff(in_mp4, out_mp4)
            assert diff == 0.0, f"Expected bit-exact -c:v copy video (diff=0.0), got {diff}"

            # Test POST /jobs/{id}/speakers/{label}/cast reassignment
            alt_artist = male_artists[1]["artist_id"]
            r_cast = client.post(
                f"/jobs/{job_id}/speakers/SPEAKER_00/cast",
                json={"casting_artist_id": alt_artist, "regenerate": True},
            )
            assert r_cast.status_code == 200, r_cast.text
            assert r_cast.json()["speaker"]["casting_artist_id"] == alt_artist
            assert r_cast.json()["regenerated_segments"] == 1

            # Test <3s single-line regenerate with atempo_factor=1.24 (up to 1.28)
            t0 = time.perf_counter()
            r_reg = client.post(
                "/segments/seg_e2e_01/regenerate",
                json={"translated_text": "तुम बिल्कुल मत हिलना", "atempo_factor": 1.24},
            )
            elapsed = time.perf_counter() - t0
            assert r_reg.status_code == 200, r_reg.text
            assert r_reg.json()["segment"]["translated_text"] == "तुम बिल्कुल मत हिलना"
            assert elapsed < 3.0, f"<3s regenerate exceeded budget: {elapsed:.2f}s"

    print(f"      PASS: Output MP4 bit-exact (-c:v copy diff=0.0), speaker recast & <3s 1.24x regenerate passed.")


def main() -> int:
    settings = DubForgeSettings()
    test_1_temp_cleanup_and_voice_bank(settings)
    test_2_neural_vocal_removal_and_mute_mask(settings)
    test_3_actor_casting_gender_lock_and_indicf5_t4(settings)
    test_4_e2e_fastapi_pipeline_and_recast(settings)
    print("\n=== ALL 4 V2.2 ACTOR-CINEMA VERIFICATION GATES PASSED (EXIT CODE 0) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
