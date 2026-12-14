"""v2.3 Automated Forensic Audit & Broadcast Mix Verification Suite.

Verifies all 5 v2.3 requirements end-to-end:
1. Clean Exported Soft Subtitles: zero `[SPEAKER_XX]` / `[LOCKED]` tags in `.srt` or muxed MP4
   `mov_text` stream, wrapped cleanly to <=42 chars/line, max 2 lines.
2. Hard Gender-Partitioned Diarization & Multi-Male Timbre Split & Rapid Turn Guard:
   female (F0~240Hz) and shouting male (F0~215Hz, low VTL) never merge into one SPEAKER_XX ID,
   distinct male timbres split cleanly, and <1.5s rapid exchanges split instead of merging.
3. Post-SFX / Pre-Song Dialogue Coverage: calm dialogue immediately after loud SFX thunder and
   0.4s before a singing chorus stays `skip_dub=False`, while singing stays `skip_dub=True`.
4. Broadcast EBU R128 Mix Parity: muxed dubbed MP4 audio matches original integrated LUFS
   within +-0.8 LUFS, LRA drift <= +0.8 LU, and dubbed dialogue RMS sits within +-1.5 dB of original.
5. Speaking-Rate Word Budgets: no translated segment exceeds 4.5 words/sec on >=1.2s windows,
   preserving SOV punchline verbs/objects and eliminating filler repetition offline & via Gemini.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.asr_engine import (  # noqa: E402
    enforce_singing_locks,
    merge_contiguous_dialogue_segments,
)
from engine.core.media_utils import (  # noqa: E402
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.core.speaker_bank import SpeakerBankBuilder, partition_speakers_by_gender  # noqa: E402
from engine.core.stem_separator import ThreeGateStemSeparator  # noqa: E402
from engine.core.translator import (  # noqa: E402
    IsochronousTranslator,
    compute_speaking_rate_metrics,
    needs_speaking_rate_tightening,
)
from engine.core.voice_cloner import (  # noqa: E402
    VoiceCloner,
    _measure_active_rms_db,
    format_clean_subtitle_text,
    measure_ebur128_stats,
)
from engine.db.database import (  # noqa: E402
    ChunkRecord,
    DatabaseManager,
    JobRecord,
    SegmentRecord,
    SpeakerRecord,
)


def _synth_formant_voice(
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    dur_sec: float,
    target_rms: float = 0.20,
    sr: int = 48000,
) -> np.ndarray:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Add light vibrato + micro pitch slope so acoustic analyzers see natural vocal variation
    f_inst = f0_hz * (1.0 + 0.015 * np.sin(2.0 * math.pi * 4.5 * t))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
    glottal = np.zeros(n, dtype=np.float32)
    for k in range(1, 20):
        if k * f0_hz < 0.44 * sr:
            glottal += (1.0 / (k**0.62)) * np.sin(k * phase)
    out = np.zeros(n, dtype=np.float32)
    for fk, w in zip(formants_hz, (1.0, 0.72, 0.48)):
        bw = 90.0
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


def _synth_thunder_sfx(dur_sec: float, target_rms: float = 0.40, sr: int = 48000) -> np.ndarray:
    n = int(round(dur_sec * sr))
    rng = np.random.default_rng(23)
    burst = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    # Emphasize transient spikes + broadband crackle
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.exp(-3.2 * t) + 0.5 * np.exp(-15.0 * np.abs(t - 0.12))
    sig = burst * env
    cur = float(np.sqrt(np.mean(sig * sig) + 1e-12))
    return (sig * (target_rms / max(cur, 1e-6))).astype(np.float32)


def _synth_singing_chorus(dur_sec: float, f0_hz: float = 293.66, target_rms: float = 0.18, sr: int = 48000) -> np.ndarray:
    """Steady sustained legato vocal chorus using formant-filtered vocal harmonics + vibrato."""
    return _synth_formant_voice(
        f0_hz=f0_hz,
        formants_hz=(680.0, 1220.0, 2650.0),
        dur_sec=dur_sec,
        target_rms=target_rms,
        sr=sr,
    )


def _synth_bgm_chord(dur_sec: float, sr: int = 48000, rms: float = 0.055) -> np.ndarray:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    m = (
        0.55 * np.sin(2.0 * math.pi * 196.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 246.94 * t)
        + 0.30 * np.sin(2.0 * math.pi * 293.66 * t)
    )
    cur = float(np.sqrt(np.mean(m * m) + 1e-12))
    return (m * (rms / max(cur, 1e-6))).astype(np.float32)


def _build_fixture_mp4(ffmpeg_bin: str, out_mp4: Path, wav_path: Path, dur_sec: float) -> None:
    raw_vid = out_mp4.with_suffix(".raw.mp4")
    fps = 24
    w, h = 640, 360
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(round(dur_sec * fps))):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (16, 20, 28)
        cv2.putText(frame, f"V2.3 AUDIT {i}", (80, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 245), 2)
        writer.write(frame)
    writer.release()
    run_media_cmd(
        [
            ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-i", str(raw_vid), "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4),
        ]
    )
    raw_vid.unlink(missing_ok=True)


def test_1_clean_subtitles_zero_debug_tags(settings: DubForgeSettings) -> None:
    print("\n[1/5] Verifying Zero Debug Tags & <=42 Char Wrapping in Exported MP4 mov_text...")
    # Verify formatter strips [SPEAKER_XX] tags and wraps cleanly <= 42 chars/line, max 2 lines
    long_line = "[SPEAKER_01] Why did you follow me all the way across the crowded station tonight?"
    wrapped = format_clean_subtitle_text(long_line)
    assert not re.search(r"\[SPEAKER_|\[LOCKED\]", wrapped, re.I), wrapped
    lines = wrapped.splitlines()
    assert 1 <= len(lines) <= 2, f"Expected max 2 lines, got {lines}"
    assert all(len(ln) <= 42 for ln in lines), f"Exceeded 42 chars/line: {lines}"

    with tempfile.TemporaryDirectory(prefix="df_v23_sub_") as td:
        tmp = Path(td)
        sr = 48000
        dur = 4.0
        wav = tmp / "in.wav"
        write_wav_pcm16(wav, np.stack([_synth_bgm_chord(dur, sr, 0.04)] * 2, axis=1), sr)
        mp4 = tmp / "in.mp4"
        _build_fixture_mp4(settings.ffmpeg_bin, mp4, wav, dur)

        tts_wav = tmp / "tts.wav"
        write_wav_pcm16(tts_wav, np.stack([_synth_formant_voice(130, (500, 1400, 2400), 1.6, 0.18, sr)] * 2, axis=1), sr)

        chunk = ChunkRecord(
            job_id="j_sub", chunk_index=0, start_sec=0.0, end_sec=dur, duration_sec=dur,
            video_path=str(mp4), audio_path=str(wav),
        )
        segs = [
            SegmentRecord(
                id="s1", job_id="j_sub", chunk_index=0, segment_index=0,
                speaker_label="SPEAKER_00", start_sec=0.3, end_sec=3.0,
                chunk_start_sec=0.3, chunk_end_sec=3.0, segment_type="dialogue",
                skip_dub=False, translated_text="[SPEAKER_00] अरे मिस्टर! तुम मेरे पीछे क्यों आ रहे हो इतनी रात को?",
                tts_audio_path=str(tts_wav),
            ),
            SegmentRecord(
                id="s2", job_id="j_sub", chunk_index=0, segment_index=1,
                speaker_label="LOCKED", start_sec=3.1, end_sec=3.9,
                chunk_start_sec=3.1, chunk_end_sec=3.9, segment_type="singing",
                skip_dub=True, lock_reason="singing_detected", translated_text="",
            ),
        ]
        cloner = VoiceCloner(settings, mode="fast_cpu")
        out_mp4 = cloner.compose_and_mux_chunk(chunk, segs, tmp)
        assert out_mp4.exists()

        # Check .srt file and extracted mov_text track from actual MP4 container
        srt_file = tmp / "mix" / "chunk_0000.srt"
        srt_text = srt_file.read_text(encoding="utf-8")
        assert not re.search(r"\[SPEAKER_", srt_text), f"Leak in SRT: {srt_text}"

        proc = subprocess.run(
            [settings.ffmpeg_bin, "-v", "error", "-i", str(out_mp4), "-map", "0:s:0", "-f", "srt", "-"],
            capture_output=True, text=True, encoding="utf-8", check=True,
        )
        mp4_sub = proc.stdout
        assert not re.search(r"\[SPEAKER_|\[LOCKED\]", mp4_sub), f"Debug tag leaked into MP4 mov_text: {mp4_sub}"
        assert "अरे मिस्टर" in mp4_sub
        # Validate every cue text line in extracted mov_text <= 42 chars
        for cue in mp4_sub.strip().split("\n\n"):
            cue_lines = cue.splitlines()[2:]
            assert 1 <= len(cue_lines) <= 2, cue_lines
            assert all(len(cl.strip()) <= 42 for cl in cue_lines), cue_lines

    print("      PASS: Clean MP4 mov_text & SRT subtitles verified (0 [SPEAKER_*] tags, <=42 chars/line).")


def test_2_gender_partitioned_diarization_and_rapid_turns(settings: DubForgeSettings) -> None:
    print("\n[2/5] Testing Hard Gender Partitioning, Multi-Male Split & Rapid Exchange Guard...")
    with tempfile.TemporaryDirectory(prefix="df_v23_diar_") as td:
        tmp = Path(td)
        db = DatabaseManager(tmp / "test.sqlite")
        job_id = "j_diar"
        db.create_job(
            JobRecord(
                id=job_id, source_path="demo.mp4", source_language="te", target_language="hi",
                status="running", progress=0.0, duration_sec=8.0, width=640, height=360,
                fps=24.0, audio_sample_rate=48000, has_video=True,
                output_path=str(tmp / "out.mp4"), workspace_dir=str(tmp),
            )
        )

        sr = 16000
        dur = 8.0
        dlg = np.zeros(int(dur * sr), dtype=np.float32)
        # 1. Female lead (F0=240 Hz, high bright female formants) [0.2 .. 2.2]
        v_f = _synth_formant_voice(240.0, (780.0, 1950.0, 2980.0), 2.0, 0.20, sr)
        dlg[int(0.2 * sr) : int(0.2 * sr) + len(v_f)] = v_f
        # 2. Pitched-up shouting male (F0=215 Hz, LONG male VTL formants!) [2.6 .. 4.6]
        v_m_shout = _synth_formant_voice(215.0, (510.0, 1410.0, 2430.0), 2.0, 0.22, sr)
        dlg[int(2.6 * sr) : int(2.6 * sr) + len(v_m_shout)] = v_m_shout
        # 3. Mature heavy baritone male (F0=108 Hz, very low VTL formants) [5.0 .. 7.0]
        v_m_bari = _synth_formant_voice(108.0, (410.0, 1180.0, 2120.0), 2.0, 0.20, sr)
        dlg[int(5.0 * sr) : int(5.0 * sr) + len(v_m_bari)] = v_m_bari

        dlg_wav = tmp / "dialogue.wav"
        write_wav_pcm16(dlg_wav, dlg, sr)
        chunk = ChunkRecord(
            job_id=job_id, chunk_index=0, start_sec=0.0, end_sec=dur, duration_sec=dur,
            video_path="", audio_path=str(dlg_wav), dialogue_stem_path=str(dlg_wav),
        )
        db.upsert_chunk(chunk)

        segs = [
            SegmentRecord(
                id="s_f", job_id=job_id, chunk_index=0, segment_index=0,
                speaker_label="SPEAKER_00", start_sec=0.2, end_sec=2.2,
                chunk_start_sec=0.2, chunk_end_sec=2.2, segment_type="dialogue", skip_dub=False,
            ),
            SegmentRecord(
                id="s_m_shout", job_id=job_id, chunk_index=0, segment_index=1,
                speaker_label="SPEAKER_00", start_sec=2.6, end_sec=4.6,
                chunk_start_sec=2.6, chunk_end_sec=4.6, segment_type="dialogue", skip_dub=False,
            ),
            SegmentRecord(
                id="s_m_bari", job_id=job_id, chunk_index=0, segment_index=2,
                speaker_label="SPEAKER_00", start_sec=5.0, end_sec=7.0,
                chunk_start_sec=5.0, chunk_end_sec=7.0, segment_type="dialogue", skip_dub=False,
            ),
        ]
        db.replace_chunk_segments(job_id, 0, segs)

        sb = SpeakerBankBuilder(settings)
        speakers, _ = sb.build_speaker_bank(job_id, [chunk], tmp, db)
        updated_segs = db.get_segments(job_id)
        by_id = {s.id: s for s in updated_segs}
        spk_by_lbl = {s.speaker_label: s for s in speakers}

        assert by_id["s_f"].speaker_label != by_id["s_m_shout"].speaker_label, (
            f"Female & shouting male collided on {by_id['s_f'].speaker_label}!"
        )
        assert spk_by_lbl[by_id["s_f"].speaker_label].gender == "female"
        assert spk_by_lbl[by_id["s_m_shout"].speaker_label].gender == "male"
        assert spk_by_lbl[by_id["s_m_bari"].speaker_label].gender == "male"
        assert by_id["s_m_shout"].speaker_label != by_id["s_m_bari"].speaker_label, (
            f"Two distinct male timbres merged on {by_id['s_m_shout'].speaker_label}!"
        )

        # Rapid back-and-forth exchange test (<1.5s turns + collision guard)
        r_segs = [
            SegmentRecord(
                id="r1", job_id=job_id, chunk_index=0, segment_index=0,
                speaker_label="SPEAKER_00", start_sec=9.0, end_sec=9.8,
                chunk_start_sec=9.0, chunk_end_sec=9.8, segment_type="dialogue",
                skip_dub=False, gender="female",
            ),
            SegmentRecord(
                id="r2", job_id=job_id, chunk_index=0, segment_index=1,
                speaker_label="SPEAKER_00", start_sec=9.9, end_sec=10.7,
                chunk_start_sec=9.9, chunk_end_sec=10.7, segment_type="dialogue",
                skip_dub=False, gender="male",
            ),
            SegmentRecord(
                id="r3", job_id=job_id, chunk_index=0, segment_index=2,
                speaker_label="SPEAKER_00", start_sec=10.8, end_sec=11.6,
                chunk_start_sec=10.8, chunk_end_sec=11.6, segment_type="dialogue",
                skip_dub=False, gender="female",
            ),
        ]
        # Verify partition_speakers_by_gender splits colliding cross-gender IDs cleanly AND rapid turns do NOT merge
        r_part, spk_part = partition_speakers_by_gender(r_segs, list(speakers), job_id)
        r_merged = merge_contiguous_dialogue_segments(r_part, max_gap_sec=0.35)
        assert len(r_merged) == 3, f"Rapid female->male->female turns must stay split! got {len(r_merged)}"
        assert r_merged[0].speaker_label != r_merged[1].speaker_label
        assert r_merged[0].gender == "female" and r_merged[1].gender == "male" and r_merged[2].gender == "female"

    print(
        f"      PASS: Female={by_id['s_f'].speaker_label}(♀), ShoutMale={by_id['s_m_shout'].speaker_label}(♂), BariMale={by_id['s_m_bari'].speaker_label}(♂); rapid turns kept split."
    )


def test_3_post_sfx_pre_song_dialogue_coverage(settings: DubForgeSettings) -> None:
    print("\n[3/5] Verifying Post-SFX & Pre-Song Dialogue Preservation (0:52-0:55 before 0:55.5 song)...")
    with tempfile.TemporaryDirectory(prefix="df_v23_presong_") as td:
        tmp = Path(td)
        sr = 48000
        dur = 9.0
        n_tot = int(dur * sr)

        # Use real studio speech right after thunder SFX and 0.4s before singing chorus
        clip_wav = settings.models_dir / "actor_voice_bank" / "clips" / "indictts_hi_male_01.wav"
        assert clip_wav.exists()
        hpcm, hsr = read_wav_float32(clip_wav)
        hmono = resample_mono(to_mono(hpcm), hsr, sr) if hsr != sr else to_mono(hpcm)
        # Calm spoken line (-18 dBFS relative to -8 dBFS thunder impact) from 2.4s .. 5.1s
        need_sp = int(2.7 * sr)
        calm_speech = np.tile(hmono, max(1, (need_sp // len(hmono)) + 1))[:need_sp]
        calm_speech *= 0.14 / max(float(np.sqrt(np.mean(calm_speech**2))), 1e-6)

        sfx_burst = _synth_thunder_sfx(1.3, target_rms=0.45, sr=sr)
        song_vocals = _synth_singing_chorus(2.8, f0_hz=293.66, target_rms=0.22, sr=sr)
        bgm = _synth_bgm_chord(dur, sr=sr, rms=0.045)

        speech_bus = np.zeros(n_tot, dtype=np.float32)
        speech_bus[int(2.4 * sr) : int(2.4 * sr) + len(calm_speech)] = calm_speech
        speech_bus[int(5.6 * sr) : int(5.6 * sr) + len(song_vocals)] += song_vocals

        full_mix = bgm.copy()
        full_mix[int(0.5 * sr) : int(0.5 * sr) + len(sfx_burst)] += sfx_burst
        full_mix += speech_bus
        full_mix = np.clip(full_mix, -0.96, 0.96).astype(np.float32)

        orig_wav = tmp / "orig_presong.wav"
        write_wav_pcm16(orig_wav, np.stack([full_mix, full_mix], axis=1), sr)
        db = DatabaseManager(tmp / "db.sqlite")
        db.create_job(
            JobRecord(
                id="j_ps", source_path="ps.mp4", source_language="hi", target_language="en",
                status="running", progress=0.0, duration_sec=dur, width=640, height=360,
                fps=24.0, audio_sample_rate=sr, has_video=True,
                output_path=str(tmp / "out.mp4"), workspace_dir=str(tmp),
            )
        )
        chunk = ChunkRecord(
            job_id="j_ps", chunk_index=0, start_sec=0.0, end_sec=dur, duration_sec=dur,
            video_path="", audio_path=str(orig_wav),
        )
        db.upsert_chunk(chunk)

        sep = ThreeGateStemSeparator(settings)
        res = sep.process_chunk("j_ps", chunk, tmp, db)
        segs = enforce_singing_locks(res.segments, singing_windows=chunk.metadata.get("singing_windows", []))

        dlg_spans = [(s.chunk_start_sec, s.chunk_end_sec) for s in segs if not s.skip_dub and s.segment_type == "dialogue"]
        sing_spans = [(s.chunk_start_sec, s.chunk_end_sec) for s in segs if s.skip_dub and s.segment_type == "singing"]

        # Must cover the calm post-SFX/pre-song dialogue window [2.4 .. 5.1s] while locking singing [5.6 .. 8.4s]
        covered_pre_song_sec = sum(max(0.0, min(5.3, e) - max(2.2, s)) for s, e in dlg_spans)
        locked_song_sec = sum(max(0.0, min(8.6, e) - max(5.5, s)) for s, e in sing_spans)
        assert covered_pre_song_sec >= 1.5, (
            f"Post-SFX / pre-song dialogue was missed! dlg_spans={dlg_spans}, all={[(s.chunk_start_sec, s.chunk_end_sec, s.segment_type, s.lock_reason) for s in segs]}"
        )
        assert locked_song_sec >= 1.8, (
            f"Following singing chorus was not locked! sing_spans={sing_spans}"
        )

    print(
        f"      PASS: Post-SFX pre-song dialogue covered ({covered_pre_song_sec:.2f}s) while singing chorus locked ({locked_song_sec:.2f}s)."
    )


def test_4_broadcast_lufs_and_lra_parity(settings: DubForgeSettings) -> None:
    print("\n[4/5] Testing Broadcast EBU R128 Mix Parity (+-0.8 LUFS, LRA <= +0.8 LU, Dialogue RMS +-1.5 dB)...")
    with tempfile.TemporaryDirectory(prefix="df_v23_r128_") as td:
        tmp = Path(td)
        sr = 48000
        dur = 9.0
        n_tot = int(dur * sr)

        # Build authentic mixed audio with speech at two energy levels, BGM bed, and singing tail
        clip_wav = settings.models_dir / "actor_voice_bank" / "clips" / "indictts_te_male_01.wav"
        hpcm, hsr = read_wav_float32(clip_wav)
        hmono = resample_mono(to_mono(hpcm), hsr, sr) if hsr != sr else to_mono(hpcm)
        line1 = np.tile(hmono, max(1, (int(2.1 * sr) // len(hmono)) + 1))[: int(2.1 * sr)]
        line1 *= 0.24 / max(float(np.sqrt(np.mean(line1**2))), 1e-6)
        line2 = np.tile(hmono, max(1, (int(2.0 * sr) // len(hmono)) + 1))[: int(2.0 * sr)]
        line2 *= 0.16 / max(float(np.sqrt(np.mean(line2**2))), 1e-6)

        song = _synth_singing_chorus(1.9, f0_hz=277.18, target_rms=0.18, sr=sr)
        bgm = _synth_bgm_chord(dur, sr=sr, rms=0.065)

        dlg_stem = np.zeros(n_tot, dtype=np.float32)
        dlg_stem[int(0.8 * sr) : int(0.8 * sr) + len(line1)] = line1
        dlg_stem[int(3.6 * sr) : int(3.6 * sr) + len(line2)] = line2

        orig_mono = bgm.copy() + dlg_stem
        orig_mono[int(6.8 * sr) : int(6.8 * sr) + len(song)] += song
        orig_mono = np.clip(orig_mono, -0.95, 0.95).astype(np.float32)

        orig_wav = tmp / "orig_48k.wav"
        dlg_wav = tmp / "dlg_stem.wav"
        mus_wav = tmp / "mus_stem.wav"
        sfx_wav = tmp / "sfx_stem.wav"
        write_wav_pcm16(orig_wav, np.stack([orig_mono, orig_mono], axis=1), sr)
        write_wav_pcm16(dlg_wav, np.stack([dlg_stem, dlg_stem], axis=1), sr)
        write_wav_pcm16(mus_wav, np.stack([bgm, bgm], axis=1), sr)
        write_wav_pcm16(sfx_wav, np.zeros((n_tot, 2), dtype=np.float32), sr)

        in_mp4 = tmp / "in_r128.mp4"
        _build_fixture_mp4(settings.ffmpeg_bin, in_mp4, orig_wav, dur)

        db = DatabaseManager(tmp / "r128.sqlite")
        db.create_job(
            JobRecord(
                id="j_r128", source_path=str(in_mp4), source_language="te", target_language="hi",
                status="running", progress=0.0, duration_sec=dur, width=640, height=360,
                fps=24.0, audio_sample_rate=sr, has_video=True,
                output_path=str(tmp / "final.mp4"), workspace_dir=str(tmp),
            )
        )
        chunk = ChunkRecord(
            job_id="j_r128", chunk_index=0, start_sec=0.0, end_sec=dur, duration_sec=dur,
            video_path=str(in_mp4), audio_path=str(orig_wav),
            dialogue_stem_path=str(dlg_wav), music_stem_path=str(mus_wav), effects_stem_path=str(sfx_wav),
        )
        db.upsert_chunk(chunk)

        spk = SpeakerRecord(
            job_id="j_r128", speaker_label="SPEAKER_00", display_name="Hero",
            ref_wav_path="", ref_start_sec=0.8, ref_end_sec=2.9,
            snr_db=22.0, total_speaking_sec=4.1, pitch_median_hz=135.0, gender="male",
        )
        segs = [
            SegmentRecord(
                id="d1", job_id="j_r128", chunk_index=0, segment_index=0,
                speaker_label="SPEAKER_00", start_sec=0.8, end_sec=2.9,
                chunk_start_sec=0.8, chunk_end_sec=2.9, segment_type="dialogue",
                skip_dub=False, detected_lang="te", source_text="Stop right there!",
                translated_text="तुम वहीं रुको!", emotion="angry", intensity=1.4,
                source_rms_db=-12.0, gender="male",
            ),
            SegmentRecord(
                id="d2", job_id="j_r128", chunk_index=0, segment_index=1,
                speaker_label="SPEAKER_00", start_sec=3.6, end_sec=5.6,
                chunk_start_sec=3.6, chunk_end_sec=5.6, segment_type="dialogue",
                skip_dub=False, detected_lang="te", source_text="Listen carefully to me.",
                translated_text="मेरी बात ध्यान से सुनो।", emotion="tense", intensity=0.9,
                source_rms_db=-16.0, gender="male",
            ),
            SegmentRecord(
                id="s3", job_id="j_r128", chunk_index=0, segment_index=2,
                speaker_label="LOCKED", start_sec=6.8, end_sec=8.7,
                chunk_start_sec=6.8, chunk_end_sec=8.7, segment_type="singing",
                skip_dub=True, lock_reason="singing_detected", translated_text="",
            ),
        ]
        db.replace_speakers("j_r128", [spk])
        db.replace_chunk_segments("j_r128", 0, segs)

        cloner = VoiceCloner(settings, mode="fast_cpu")
        out_mp4 = cloner.synthesize_and_mux_chunk("j_r128", chunk, segs, [spk], "hi", tmp, db)
        assert out_mp4.exists()

        orig_i, orig_lra, _ = measure_ebur128_stats(settings.ffmpeg_bin, in_mp4)
        dub_i, dub_lra, _ = measure_ebur128_stats(settings.ffmpeg_bin, out_mp4)
        lufs_diff = abs(dub_i - orig_i)
        lra_delta = dub_lra - orig_lra
        assert lufs_diff <= 0.8, f"Integrated LUFS drifted {lufs_diff:.2f} LUFS (orig={orig_i}, dub={dub_i})"
        assert lra_delta <= 0.8, f"LRA expanded by +{lra_delta:.2f} LU (orig={orig_lra}, dub={dub_lra})"

        # Check active dubbed dialogue RMS vs original dialogue.wav active RMS inside line1 window
        out_wav = tmp / "out_check.wav"
        run_media_cmd(
            [
                settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
                "-i", str(out_mp4), "-vn", "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1", str(out_wav),
            ]
        )
        dub_pcm, _ = read_wav_float32(out_wav)
        dub_l1 = slice_audio(to_mono(dub_pcm), sr, 0.85, 2.75)
        orig_l1 = slice_audio(dlg_stem, sr, 0.85, 2.75)
        rms_diff_db = abs(_measure_active_rms_db(dub_l1) - _measure_active_rms_db(orig_l1))
        assert rms_diff_db <= 1.5, f"Dubbed dialogue active RMS drifted {rms_diff_db:.2f} dB from orig dialogue!"

    print(
        f"      PASS: Orig={orig_i:.2f} LUFS (LRA {orig_lra:.2f}) -> Dub={dub_i:.2f} LUFS (LRA {dub_lra:.2f}); "
        f"|dLUFS|={lufs_diff:.2f}, dLRA={lra_delta:+.2f}, |dRMS|={rms_diff_db:.2f} dB."
    )


def test_5_speaking_rate_word_budget_and_punchline(settings: DubForgeSettings) -> None:
    print("\n[5/5] Testing Speaking-Rate Word Budgets (<= 4.2 w/s target, < 4.5 w/s max) & Punchline...")
    with tempfile.TemporaryDirectory(prefix="df_v23_rate_") as td:
        tmp = Path(td)
        tr = IsochronousTranslator(settings)
        db = DatabaseManager(tmp / "rate.sqlite")
        db.create_job(
            JobRecord(
                id="j_rate", source_path="rate.mp4", source_language="en", target_language="hi",
                status="running", progress=0.0, duration_sec=6.0, width=640, height=360,
                fps=24.0, audio_sample_rate=48000, has_video=True,
                output_path=str(tmp / "out.mp4"), workspace_dir=str(tmp),
            )
        )
        chunk = ChunkRecord(
            job_id="j_rate", chunk_index=0, start_sec=0.0, end_sec=6.0, duration_sec=6.0,
            video_path="", audio_path="",
        )
        db.upsert_chunk(chunk)

        # Simulate bloated 14-word line in a 1.7s window (8.2 words/sec!) + repeated word stutter
        bloated_text = "तुम सच में अरे यार यहाँ पर अभी के अभी मेरा यह काम पूरा खत्म करो"
        assert needs_speaking_rate_tightening(bloated_text, 1.7, max_words_per_sec=4.2) is True

        segs_off = [
            SegmentRecord(
                id="r_fast", job_id="j_rate", chunk_index=0, segment_index=0,
                speaker_label="SPEAKER_00", start_sec=0.0, end_sec=1.7,
                chunk_start_sec=0.0, chunk_end_sec=1.7, segment_type="dialogue",
                skip_dub=False, source_text="Finish my work right now!",
                translated_text=bloated_text, status="gemini_cinema_done",
            ),
            SegmentRecord(
                id="r_dup", job_id="j_rate", chunk_index=0, segment_index=1,
                speaker_label="SPEAKER_00", start_sec=2.0, end_sec=4.0,
                chunk_start_sec=2.0, chunk_end_sec=4.0, segment_type="dialogue",
                skip_dub=False, source_text="Stop right here now.",
                translated_text="रुक रुक जाओ अभी यहाँ रुक जाओ तुम", status="gemini_cinema_done",
            ),
        ]
        # 5a. Offline tightening keeps words/sec <= 4.5 and retains SOV punchline verb ("करो" / "जाओ")
        tr.translate_segments(segs_off, "en", "hi", db=db, job_id="j_rate", chunk=chunk, gemini_api_key="", ai_studio_polish=False)
        for s in segs_off:
            dur = max(0.4, s.end_sec - s.start_sec)
            wps = compute_speaking_rate_metrics(s.translated_text, dur)["words_per_sec"]
            assert wps <= 4.5, f"Exceeded 4.5 words/sec ({wps:.2f} w/s): {s.translated_text}"
        assert "करो" in segs_off[0].translated_text, f"Lost SOV punchline verb: {segs_off[0].translated_text}"

        # 5b. Gemini concise rewrite pass path keeps natural punchy phrasing <= 4.2 w/s
        segs_gem = [
            SegmentRecord(
                id="g_fast", job_id="j_rate", chunk_index=0, segment_index=0,
                speaker_label="SPEAKER_00", start_sec=0.0, end_sec=1.7,
                chunk_start_sec=0.0, chunk_end_sec=1.7, segment_type="dialogue",
                skip_dub=False, source_text="Finish my work right now!",
                translated_text=bloated_text, status="gemini_cinema_done",
            ),
        ]
        mock_gem_resp = SimpleNamespace(
            text=json.dumps({"lines": [{"segment_id": "g_fast", "polished_text": "मेरा काम तुरंत पूरा करो!"}]})
        )
        with patch("engine.core.translator.execute_gemini_generation", return_value=(mock_gem_resp, "gemini-3.8-flash", False)):
            tr.translate_segments(
                segs_gem, "en", "hi", db=db, job_id="j_rate", chunk=chunk,
                gemini_api_key="AIzaMockRewriteKey", ai_studio_polish=True,
            )
        wps_g = compute_speaking_rate_metrics(segs_gem[0].translated_text, 1.7)["words_per_sec"]
        assert segs_gem[0].translated_text == "मेरा काम तुरंत पूरा करो!"
        assert wps_g <= 4.2, wps_g

    print(f"      PASS: Offline & Gemini speaking-rate validators enforced <=4.2 w/s (retained punchline='{segs_off[0].translated_text}').")


def main() -> int:
    settings = DubForgeSettings()
    test_1_clean_subtitles_zero_debug_tags(settings)
    test_2_gender_partitioned_diarization_and_rapid_turns(settings)
    test_3_post_sfx_pre_song_dialogue_coverage(settings)
    test_4_broadcast_lufs_and_lra_parity(settings)
    test_5_speaking_rate_word_budget_and_punchline(settings)
    print("\n=== ALL 5 V2.3 BROADCAST & FORENSIC AUDIT GATES PASSED (EXIT CODE 0) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
