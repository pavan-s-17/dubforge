"""v2.4.1 Stage-by-Stage Checkpointing, Millisecond Stage 2 Timeline & Grounded Stage 4 ASR Verification.

Verifies all v2.4 + v2.4.1 hard gates:
1. Checkpoint Persistence & Resume + Song/Shot-Cut Splitting:
   - `stage1_stems.json`, `stage2_timeline.json`, and `stage4_source_asr.json` save cleanly;
     resuming from Stage 2 reuses Stage 1 WAVs without MDX-Net; repeated Stage 4 runs are idempotent.
   - Pre-song dialogue adjacent to a singing chorus splits into SPEECH + LOCKED_SONG (never merged 10s block).
   - Long >4.0s speech block across a hard video shot cut splits cleanly into two Stage 2 SPEECH segments.
2. Impenetrable Singing Wall + IndicConformer-600M-ONNX & Hardened Whisper:
   - Dialogue cue 0.4s before a 6s chorus is captured while interior chorus energy yields 0 false segments.
   - `IndicConformer-ONNX` routes cleanly for `te`, `kn`, `hi` with zero CTC token loops.
   - Hardened `faster-whisper` logs concrete model size (`faster-whisper:<size>:int8`) and sets
     `task="transcribe"`, `repetition_penalty=1.15`, `no_repeat_ngram_size=3`, `compression_ratio_threshold=2.0`.
3. Zero-Lag Onset Precision + Hallucinated Word-Timestamp Anchor Guard:
   - Speech cues over rain/thunder recover <=80 ms onset on stage1_dialogue.wav.
   - Hallucinated +2.2s/+5.0s word timestamps never shift `refined_start_s` away from Stage 2 anchors.
4. Active Speech Preservation (1:1 Stage 2 -> Stage 4 Map) + Anti-Hallucination Rescue:
   - Active segments (`rms > -32 dBFS`) never drop between Stage 2 & Stage 4; secondary rescue runs cleanly.
   - Mocked Gemini thriller hallucination on `te` is rejected in favor of grounded draft.
5. All-Languages Routing & Full-English Translation Leak Guard:
   - `validate_asr_segment` catches >=5-word pure ASCII English leaks on `source_lang="te"` while allowing
     short 1-4 word loanwords (`"love letter?"`, `"leave letter"`).
   - Explicit language routing works across `te`, `hi`, `kn`, `en`, and `ja`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.asr_engine import (  # noqa: E402
    ASREngine,
    _GeminiTranscriptOnlyLine,
    _GeminiTranscriptOnlyResponse,
    _has_looping_ngram,
    validate_asr_segment,
)
from engine.core.media_utils import (  # noqa: E402
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    to_mono,
    write_wav_pcm16,
)
from engine.core.stage_checkpoints import (  # noqa: E402
    StageCheckpointManager,
    compute_video_hash,
    get_checkpoint_dir,
)
from engine.db.database import ChunkRecord, DatabaseManager, JobRecord, SegmentRecord  # noqa: E402


def _make_settings(workspace_dir: Path) -> DubForgeSettings:
    s = DubForgeSettings(
        workspace_dir=workspace_dir,
        db_path=workspace_dir / "dubforge.sqlite",
        models_dir=REPO_ROOT / "models",
    )
    s.ensure_directories()
    return s


def _build_mp4_from_mono(ffmpeg_bin: str, out_mp4: Path, mono_48k: np.ndarray, dur_sec: float) -> None:
    wav_tmp = out_mp4.with_suffix(".tmp.wav")
    stereo = np.stack([mono_48k, mono_48k], axis=1)
    write_wav_pcm16(wav_tmp, np.clip(stereo, -0.96, 0.96), 48000)
    run_media_cmd(
        [
            ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=#0b0d10:s=320x180:d={dur_sec:.2f}:r=24",
            "-i", str(wav_tmp),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", "-b:a", "128k",
            "-shortest", str(out_mp4),
        ]
    )
    wav_tmp.unlink(missing_ok=True)


def _synth_formant_vocals(
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    dur_sec: float,
    target_rms: float = 0.22,
    sr: int = 48000,
) -> np.ndarray:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f_inst = f0_hz * (1.0 + 0.014 * np.sin(2.0 * math.pi * 4.5 * t))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
    glottal = np.zeros(n, dtype=np.float32)
    for k in range(1, 20):
        if k * f0_hz < 0.44 * sr:
            glottal += (1.0 / (k**0.62)) * np.sin(k * phase)
    out = np.zeros(n, dtype=np.float32)
    for fk, w in zip(formants_hz, (1.0, 0.72, 0.48)):
        r = math.exp(-math.pi * 90.0 / sr)
        a1 = -2.0 * r * math.cos(2.0 * math.pi * fk / sr)
        a2 = r * r
        y = np.zeros(n, dtype=np.float32)
        for i in range(2, n):
            y[i] = glottal[i] - a1 * y[i - 1] - a2 * y[i - 2]
        out += w * y
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    out = out * (target_rms / max(rms, 1e-6))
    fade = min(int(0.012 * sr), n // 6)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out.astype(np.float32)


def test_1_checkpoint_persistence_and_resume() -> None:
    print("\n[1/5] Verifying Stage-by-Stage Checkpoint Persistence & --resume-from-stage 2 Reuse...")
    with tempfile.TemporaryDirectory(prefix="df_v24_ckpt_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")

        # Build authentic 4s speech MP4 using studio voice bank WAV
        clip_wav = REPO_ROOT / "models" / "actor_voice_bank" / "clips" / "ravdess_actor_05_tense.wav"
        hpcm, hsr = read_wav_float32(clip_wav)
        h48 = resample_mono(to_mono(hpcm), hsr, 48000)
        mix = np.zeros(int(4.5 * 48000), dtype=np.float32)
        take = min(len(h48), int(2.6 * 48000))
        mix[int(0.8 * 48000) : int(0.8 * 48000) + take] = h48[:take] * (0.20 / max(float(np.sqrt(np.mean(h48[:take] ** 2))), 1e-6))

        vid = tmp / "sample_ckpt.mp4"
        _build_mp4_from_mono(settings.ffmpeg_bin, vid, mix, 4.5)

        mgr = StageCheckpointManager(settings)
        ckpt_dir = get_checkpoint_dir(settings, vid, compute_video_hash(vid))

        st4 = mgr.run_stage4(vid, ckpt_dir=ckpt_dir, source_language="en", force=True, force_stage2=True, force_stage1=True)
        # Verify repeated run_stage4 back-to-back on the exact same video hash is 100% idempotent (zero UNIQUE constraint errors)
        st4_repeat = mgr.run_stage4(vid, ckpt_dir=ckpt_dir, source_language="en", force=True, force_stage2=False, force_stage1=False)
        assert st4_repeat["video_hash"] == st4["video_hash"]
        assert (ckpt_dir / "stage1_stems.json").exists(), "Missing stage1_stems.json"
        assert (ckpt_dir / "stage2_timeline.json").exists(), "Missing stage2_timeline.json"
        assert (ckpt_dir / "stage4_source_asr.json").exists(), "Missing stage4_source_asr.json"
        assert Path(st4["stage1"]["stage1_dialogue_wav"]).exists()
        assert Path(st4["stage1"]["stage1_music_wav"]).exists()
        assert Path(st4["stage1"]["orig_48k_wav"]).exists()

        # Resuming from Stage 2 MUST reuse Stage 1 stems without invoking MDX-Net separate_stems again
        with patch.object(
            mgr.separator,
            "separate_stems",
            side_effect=AssertionError("Stage 1 MDX-Net should NOT run when Stage 1 cache exists!"),
        ):
            st2_resumed = mgr.run_stage2(vid, ckpt_dir=ckpt_dir, force=True, force_stage1=False)
            assert st2_resumed["stage1"]["cache_hit"] is True
            assert len(st2_resumed["speech_segments"]) >= 1

        # Verify CLI script runs cleanly with --stop-after-stage 2 and --resume-from-stage 4
        proc = subprocess.run(
            [sys.executable, "-u", str(REPO_ROOT / "scripts" / "audit_stage.py"), "--video", str(vid), "--source-lang", "en", "--resume-from-stage", "2", "--stop-after-stage", "2"],
            cwd=str(REPO_ROOT),
            env={**dict(__import__("os").environ), "DUBFORGE_WORKSPACE_DIR": str(tmp / "ws")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"audit_stage.py failed:\n{proc.stdout}\n{proc.stderr}"
        assert "STAGE 2 TIMELINE" in proc.stdout

        # v2.4.1 Gate [1a]: Pre-song spoken dialogue closely preceding a singing chorus MUST split cleanly
        sr = 48000
        dur_song_split = 9.4
        n_tot = int(dur_song_split * sr)
        te_pcm, te_sr = read_wav_float32(REPO_ROOT / "models" / "actor_voice_bank" / "clips" / "indictts_te_male_01.wav")
        te48 = resample_mono(to_mono(te_pcm), te_sr, sr)
        sp_len = int(2.2 * sr)
        sp_seg = np.tile(te48, max(1, (sp_len // len(te48)) + 1))[:sp_len]
        sp_seg *= 0.24 / max(float(np.sqrt(np.mean(sp_seg**2))), 1e-6)
        chorus_v = _synth_formant_vocals(311.13, (670.0, 1210.0, 2620.0), 6.0, target_rms=0.22, sr=sr)
        t_ch = np.arange(len(chorus_v), dtype=np.float32) / float(sr)
        mus_l = (0.14 * np.sin(2.0 * math.pi * 196.0 * t_ch) + 0.10 * np.sin(2.0 * math.pi * 246.94 * t_ch)).astype(np.float32)
        mus_r = (0.14 * np.sin(2.0 * math.pi * 293.66 * t_ch) + 0.10 * np.sin(2.0 * math.pi * 392.00 * t_ch)).astype(np.float32)

        mix_ss = np.zeros((n_tot, 2), dtype=np.float32)
        mix_ss[int(0.5 * sr) : int(0.5 * sr) + len(sp_seg), 0] += sp_seg
        mix_ss[int(0.5 * sr) : int(0.5 * sr) + len(sp_seg), 1] += sp_seg
        # Tight 0.12s gap before chorus [2.82 .. 8.82s]
        ch_idx = int(2.82 * sr)
        mix_ss[ch_idx : ch_idx + len(chorus_v), 0] += chorus_v + mus_l
        mix_ss[ch_idx : ch_idx + len(chorus_v), 1] += chorus_v + mus_r

        vid_ss = tmp / "presong_boundary_split.mp4"
        wav_ss = tmp / "presong_boundary_split.wav"
        write_wav_pcm16(wav_ss, np.clip(mix_ss, -0.96, 0.96), sr)
        run_media_cmd(
            [
                settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
                "-f", "lavfi", "-i", f"color=c=#0b0d10:s=320x180:d={dur_song_split:.2f}:r=24",
                "-i", str(wav_ss), "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", "-ac", "2", "-shortest", str(vid_ss),
            ]
        )
        st2_ss = mgr.run_stage2(vid_ss, ckpt_dir=get_checkpoint_dir(settings, vid_ss, compute_video_hash(vid_ss)), force=True, force_stage1=True)
        ss_speech = st2_ss["speech_segments"]
        ss_sing = st2_ss["locked_singing_zones"]
        assert ss_speech and ss_sing, f"Expected both pre-song SPEECH and LOCKED_SONG: speech={ss_speech} sing={ss_sing}"
        max_sp_end = max(float(s["end_s"]) for s in ss_speech)
        assert max_sp_end <= 3.6, f"Pre-song speech merged across chorus! ss_speech={ss_speech}, ss_sing={ss_sing}"

        # v2.4.1 Gate [1b]: Long >4.0s speech block across hard HSV shot cut splits cleanly at dip
        hi_pcm, hi_sr = read_wav_float32(REPO_ROOT / "models" / "actor_voice_bank" / "clips" / "indictts_hi_female_01.wav")
        hi48 = resample_mono(to_mono(hi_pcm), hi_sr, sr)
        dur_cut = 6.4
        n_cut = int(dur_cut * sr)
        seg_a = np.tile(te48, max(1, (int(2.55 * sr) // len(te48)) + 1))[: int(2.55 * sr)]
        seg_a *= 0.25 / max(float(np.sqrt(np.mean(seg_a**2))), 1e-6)
        seg_b = np.tile(hi48, max(1, (int(2.45 * sr) // len(hi48)) + 1))[: int(2.45 * sr)]
        seg_b *= 0.25 / max(float(np.sqrt(np.mean(seg_b**2))), 1e-6)
        # Brief 110ms quiet transition right at shot cut t=3.20s (<280ms VAD silence, >=10dB RMS dip)
        mono_cut = np.zeros(n_cut, dtype=np.float32)
        mono_cut[int(0.60 * sr) : int(0.60 * sr) + len(seg_a)] = seg_a
        mono_cut[int(3.26 * sr) : int(3.26 * sr) + len(seg_b)] = seg_b
        wav_cut = tmp / "shot_cut.wav"
        vid_cut = tmp / "shot_cut.mp4"
        write_wav_pcm16(wav_cut, np.stack([mono_cut, mono_cut], axis=1), sr)
        run_media_cmd(
            [
                settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
                "-f", "lavfi", "-i", "color=c=#00E5FF:s=320x180:d=3.20:r=24",
                "-f", "lavfi", "-i", "color=c=#B71C1C:s=320x180:d=3.20:r=24",
                "-i", str(wav_cut),
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[vout]",
                "-map", "[vout]", "-map", "2:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ac", "2", "-shortest", str(vid_cut),
            ]
        )
        st2_cut = mgr.run_stage2(vid_cut, ckpt_dir=get_checkpoint_dir(settings, vid_cut, compute_video_hash(vid_cut)), force=True, force_stage1=True)
        cut_speech = st2_cut["speech_segments"]
        assert len(cut_speech) >= 2, f"Expected >4.0s speech block to split at 3.20s shot cut! Got {cut_speech}"
        assert any(2.90 <= float(s["end_s"]) <= 3.55 for s in cut_speech), f"Split boundary missed shot cut: {cut_speech}"

    print("      PASS: Checkpoints persisted, Stage 2 resume cached, pre-song boundary & shot-cut split passed.")


def test_2_impenetrable_singing_wall() -> None:
    print("\n[2/5] Testing Impenetrable Singing Wall (0.4s Pre-Song Speech + Interior Chorus Bursts Blocked)...")
    with tempfile.TemporaryDirectory(prefix="df_v24_songwall_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")
        sr = 48000
        dur = 10.0
        n_tot = int(dur * sr)

        # Spoken cue [0.5s .. 2.4s] -> 0.4s silence gap [2.4 .. 2.8] -> 6.0s singing chorus [2.8 .. 8.8]
        clip_wav = REPO_ROOT / "models" / "actor_voice_bank" / "clips" / "indictts_te_male_01.wav"
        hpcm, hsr = read_wav_float32(clip_wav)
        hmono = resample_mono(to_mono(hpcm), hsr, sr)
        n_sp = int(1.9 * sr)
        speech_cue = np.tile(hmono, max(1, (n_sp // len(hmono)) + 1))[:n_sp]
        speech_cue *= 0.22 / max(float(np.sqrt(np.mean(speech_cue**2))), 1e-6)

        chorus = _synth_formant_vocals(293.66, (680.0, 1220.0, 2650.0), 6.0, target_rms=0.20, sr=sr)
        # Add energetic stereo music/percussive burst strictly INSIDE chorus (+2.0s to +5.0s -> [4.8 .. 7.8s])
        rng = np.random.default_rng(77)
        t = np.arange(int(3.0 * sr), dtype=np.float32) / float(sr)
        burst_l = (0.14 * np.sin(2.0 * math.pi * 110.0 * t) + 0.08 * rng.normal(0.0, 1.0, len(t))).astype(np.float32)
        burst_r = (0.14 * np.sin(2.0 * math.pi * 165.0 * t) - 0.08 * rng.normal(0.0, 1.0, len(t))).astype(np.float32)

        mix = np.zeros((n_tot, 2), dtype=np.float32)
        mix[int(0.5 * sr) : int(0.5 * sr) + len(speech_cue), 0] += speech_cue
        mix[int(0.5 * sr) : int(0.5 * sr) + len(speech_cue), 1] += speech_cue
        mix[int(2.8 * sr) : int(2.8 * sr) + len(chorus), 0] += chorus
        mix[int(2.8 * sr) : int(2.8 * sr) + len(chorus), 1] += chorus
        mix[int(4.8 * sr) : int(4.8 * sr) + len(burst_l), 0] += burst_l
        mix[int(4.8 * sr) : int(4.8 * sr) + len(burst_r), 1] += burst_r

        vid = tmp / "song_wall.mp4"
        wav_tmp = tmp / "song_wall.wav"
        write_wav_pcm16(wav_tmp, np.clip(mix, -0.96, 0.96), sr)
        run_media_cmd(
            [
                settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
                "-f", "lavfi", "-i", f"color=c=#0b0d10:s=320x180:d={dur:.2f}:r=24",
                "-i", str(wav_tmp), "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", "-ac", "2", "-shortest", str(vid),
            ]
        )

        mgr = StageCheckpointManager(settings)
        ckpt_dir = get_checkpoint_dir(settings, vid, compute_video_hash(vid))
        st2 = mgr.run_stage2(vid, ckpt_dir=ckpt_dir, force=True, force_stage1=True)

        speech_segs = st2["speech_segments"]
        sing_zones = st2["locked_singing_zones"]
        assert any(s["start_s"] <= 1.2 and s["end_s"] >= 1.9 for s in speech_segs), f"Missed pre-song dialogue! {speech_segs}"
        assert sum(max(0.0, float(z["end_s"]) - float(z["start_s"])) for z in sing_zones) >= 4.5, (
            f"6s singing chorus not properly locked! sing_zones={sing_zones}"
        )

        # Ensure ZERO false speech segments appear inside the chorus interior [2.95s .. 8.70s]
        interior_breaches = [
            s for s in speech_segs
            if min(float(s["end_s"]), 8.70) - max(float(s["start_s"]), 2.95) >= 0.15
        ]
        assert not interior_breaches, f"Singing interior breached by false speech segments: {interior_breaches}"

        # v2.4.1 Gate [2b]: IndicConformer-600M-ONNX loop-free routing across te, kn, hi + hardened Whisper size label
        asr = ASREngine(settings)
        _, wh_label = asr._get_model("whisper_large_v3")
        assert wh_label.startswith("faster-whisper:") and ":whisper:" not in wh_label, (
            f"Vague Whisper backend label detected: {wh_label}"
        )
        assert asr.indic_asr.is_available_local(), "Expected models/indic_conformer_onnx to be cached!"

        indic_samples = {
            "te": "indictts_te_male_01.wav",
            "kn": "indictts_kn_female_01.wav",
            "hi": "indictts_hi_female_01.wav",
        }
        for ilang, cname in indic_samples.items():
            cpath = REPO_ROOT / "models" / "actor_voice_bank" / "clips" / cname
            pcm_i, sr_i = read_wav_float32(cpath)
            m16 = resample_mono(to_mono(pcm_i), sr_i, 16000) if sr_i != 16000 else to_mono(pcm_i)
            slice_wav = tmp / f"indic_{ilang}.wav"
            write_wav_pcm16(slice_wav, np.stack([m16, m16], axis=1), 16000)
            dur_i = round(len(m16) / 16000.0, 3)

            db_i = DatabaseManager(tmp / f"db_ind_{ilang}.sqlite")
            db_i.create_job(
                JobRecord(
                    id=f"j_ind_{ilang}", source_path="v.mp4", source_language=ilang,
                    target_language="en", status="running", progress=0.0, duration_sec=dur_i,
                    width=320, height=180, fps=24.0, audio_sample_rate=16000, has_video=True,
                    output_path=str(tmp / "o.mp4"), workspace_dir=str(tmp / "ws"),
                )
            )
            chk_i = ChunkRecord(
                job_id=f"j_ind_{ilang}", chunk_index=0, start_sec=0.0, end_sec=dur_i, duration_sec=dur_i,
                video_path="v.mp4", audio_path=str(slice_wav), dialogue_stem_path=str(slice_wav),
            )
            db_i.upsert_chunk(chk_i)
            seg_i = SegmentRecord(
                id=f"seg_ind_{ilang}", job_id=f"j_ind_{ilang}", chunk_index=0, segment_index=0,
                speaker_label="SPEAKER_00", start_sec=0.0, end_sec=dur_i, chunk_start_sec=0.0,
                chunk_end_sec=dur_i, segment_type="dialogue", skip_dub=False,
            )
            db_i.replace_chunk_segments(f"j_ind_{ilang}", 0, [seg_i])
            res_i = asr.transcribe_chunk(
                job_id=f"j_ind_{ilang}", chunk=chk_i, segments=[seg_i], speakers=[],
                source_language=ilang, target_language="en", db=db_i, asr_mode="whisper_large_v3",
                dub_only_source_lang=False,
            )
            assert res_i.backend.startswith(f"indic-conformer-600m-onnx:{ilang}"), f"Expected IndicConformer ONNX backend: {res_i.backend}"
            out_txt = res_i.raw_segment_metrics[f"seg_ind_{ilang}"]["source_text"]
            assert out_txt.strip(), f"Empty IndicConformer transcript for {ilang}"
            assert not _has_looping_ngram(out_txt.split()), f"Token loop detected in IndicConformer ({ilang}): {out_txt}"

    print(f"      PASS: Singing wall intact; IndicConformer-ONNX routed te/kn/hi loop-free; Whisper={wh_label}.")


def test_3_zero_lag_onset_precision() -> None:
    print("\n[3/5] Verifying Zero-Lag Vocal Onset Precision (<= 80 ms over Rain/Thunder Noise)...")
    with tempfile.TemporaryDirectory(prefix="df_v24_onset_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")
        sr = 48000
        dur = 8.5
        n_tot = int(dur * sr)

        # Wide stereo rain bed + thunder crackle so MDX-Net separates dialogue cleanly
        rng = np.random.default_rng(109)
        rain_l = rng.normal(0.0, 0.11, n_tot).astype(np.float32)
        rain_r = rng.normal(0.0, 0.11, n_tot).astype(np.float32)
        # Sharp thunder impact at [0.2 .. 0.9s]
        t_th = np.arange(int(0.7 * sr), dtype=np.float32) / float(sr)
        th = (0.30 * np.exp(-4.5 * t_th) * rng.normal(0.0, 1.0, len(t_th))).astype(np.float32)
        rain_l[int(0.2 * sr) : int(0.2 * sr) + len(th)] += th
        rain_r[int(0.2 * sr) : int(0.2 * sr) + len(th)] -= th

        def _load_trimmed_speech(name: str, length_s: float) -> np.ndarray:
            p, fs = read_wav_float32(REPO_ROOT / "models" / "actor_voice_bank" / "clips" / name)
            m = resample_mono(to_mono(p), fs, sr) if fs != sr else to_mono(p)
            nz = np.where(np.abs(m) >= max(0.02, float(np.max(np.abs(m))) * 0.12))[0]
            if nz.size > 0:
                m = m[int(nz[0]) :]
            need = int(round(length_s * sr))
            out = np.tile(m, max(1, (need // max(1, len(m))) + 1))[:need]
            out *= 0.25 / max(float(np.sqrt(np.mean(out * out) + 1e-12)), 1e-6)
            return out.astype(np.float32)

        # Embed two sharp real human speech lines starting at EXACT ground-truth onsets 1.500s and 5.200s
        v1 = _load_trimmed_speech("indictts_te_male_01.wav", 1.80)
        v2 = _load_trimmed_speech("indictts_hi_female_01.wav", 1.80)
        mix = np.stack([rain_l, rain_r], axis=1)
        t1_gt = 1.500
        t2_gt = 5.200
        mix[int(t1_gt * sr) : int(t1_gt * sr) + len(v1), 0] += v1
        mix[int(t1_gt * sr) : int(t1_gt * sr) + len(v1), 1] += v1
        mix[int(t2_gt * sr) : int(t2_gt * sr) + len(v2), 0] += v2
        mix[int(t2_gt * sr) : int(t2_gt * sr) + len(v2), 1] += v2

        vid = tmp / "rain_onset.mp4"
        wav_tmp = tmp / "rain_onset.wav"
        write_wav_pcm16(wav_tmp, np.clip(mix, -0.96, 0.96), sr)
        run_media_cmd(
            [
                settings.ffmpeg_bin, "-y", "-nostdin", "-v", "error",
                "-f", "lavfi", "-i", f"color=c=#0b0d10:s=320x180:d={dur:.2f}:r=24",
                "-i", str(wav_tmp), "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", "-ac", "2", "-shortest", str(vid),
            ]
        )

        mgr = StageCheckpointManager(settings)
        st2 = mgr.run_stage2(vid, force=True, force_stage1=True)
        segs = st2["speech_segments"]

        errs_ms: list[float] = []
        for gt in (t1_gt, t2_gt):
            matches = [s for s in segs if abs(float(s["start_s"]) - gt) <= 0.35 and float(s["end_s"]) > gt + 0.6]
            assert matches, f"Missing speech cue near onset {gt:.3f}s! Got {segs}"
            err_ms = abs(float(matches[0]["start_s"]) - gt) * 1000.0
            errs_ms.append(err_ms)
            assert err_ms <= 80.0, f"Onset lag {err_ms:.1f}ms > 80ms at ground truth {gt:.3f}s (detected {matches[0]['start_s']})"

        # v2.4.1 Gate [3b]: Hallucinated +2.2s / +5.0s word timestamps NEVER shift Stage 2 anchors
        asr = ASREngine(settings)
        clip_p = REPO_ROOT / "models" / "actor_voice_bank" / "clips" / "ravdess_actor_05_tense.wav"
        p_pcm, p_sr = read_wav_float32(clip_p)
        m16 = resample_mono(to_mono(p_pcm), p_sr, 16000)
        pad_audio = np.zeros(int(7.0 * 16000), dtype=np.float32)
        take = min(len(m16), int(1.8 * 16000))
        pad_audio[int(1.0 * 16000) : int(1.0 * 16000) + take] = m16[:take]
        anchor_wav = tmp / "anchor_dlg.wav"
        write_wav_pcm16(anchor_wav, np.stack([pad_audio, pad_audio], axis=1), 16000)

        db_a = DatabaseManager(tmp / "anchor.sqlite")
        db_a.create_job(
            JobRecord(
                id="j_anc", source_path="v.mp4", source_language="en", target_language="hi",
                status="running", progress=0.0, duration_sec=7.0, width=320, height=180, fps=24.0,
                audio_sample_rate=16000, has_video=True, output_path=str(tmp / "o.mp4"),
                workspace_dir=str(tmp / "ws"),
            )
        )
        chk_a = ChunkRecord(
            job_id="j_anc", chunk_index=0, start_sec=0.0, end_sec=7.0, duration_sec=7.0,
            video_path="v.mp4", audio_path=str(anchor_wav), dialogue_stem_path=str(anchor_wav),
        )
        db_a.upsert_chunk(chk_a)
        seg_a = SegmentRecord(
            id="s_anc_late", job_id="j_anc", chunk_index=0, segment_index=0, speaker_label="SPEAKER_00",
            start_sec=1.00, end_sec=2.80, chunk_start_sec=1.00, chunk_end_sec=2.80,
            segment_type="dialogue", skip_dub=False,
        )
        db_a.replace_chunk_segments("j_anc", 0, [seg_a])

        def _late_words_transcribe(audio, **kw):
            # Simulate hallucinated +2.22s late word start inside padded chunk slice
            wseg = SimpleNamespace(
                text="Look over there",
                avg_logprob=-0.30,
                no_speech_prob=0.05,
                compression_ratio=1.0,
                words=[
                    SimpleNamespace(word="Look", start=2.30, end=2.55, probability=0.80),
                    SimpleNamespace(word="there", start=2.60, end=2.90, probability=0.80),
                ],
            )
            return [wseg], SimpleNamespace(language="en", language_probability=0.95)

        fake_late_model = SimpleNamespace(
            detect_language=lambda audio: ("en", 0.95, None),
            transcribe=_late_words_transcribe,
        )
        with patch.object(asr, "_get_model", return_value=(fake_late_model, "faster-whisper:small:int8")):
            res_anc = asr.transcribe_chunk(
                job_id="j_anc", chunk=chk_a, segments=[seg_a], speakers=[],
                source_language="en", target_language="hi", db=db_a, asr_mode="whisper_large_v3",
            )
        m_anc = res_anc.raw_segment_metrics["s_anc_late"]
        assert m_anc["refined_start_s"] == 1.00 and m_anc["refined_end_s"] == 2.80, (
            f"Hallucinated +2.2s late words shifted Stage 2 anchor! Got {m_anc}"
        )

    print(f"      PASS: Zero-lag onset cue1={errs_ms[0]:.1f}ms, cue2={errs_ms[1]:.1f}ms (<=80ms); +2.2s late word shift blocked.")


def test_4_anti_hallucination_and_script_guard() -> None:
    print("\n[4/5] Verifying Anti-Hallucination & Script-Mismatch Guard (Gemini & Whisper Boilerplate)...")
    # 4a. Direct validate_asr_segment unit checks
    v_dev_for_te = validate_asr_segment("अब तुम बच नहीं पाओगे", source_language="te", duration_sec=2.0, target_language="hi")
    assert not v_dev_for_te.is_valid and v_dev_for_te.hallucination_warning
    assert "script_mismatch" in v_dev_for_te.warning_reason

    v_boiler = validate_asr_segment("Thanks for watching!", source_language="en", duration_sec=2.0)
    assert not v_boiler.is_valid and v_boiler.hallucination_warning and v_boiler.action == "drop_silence"

    v_silent = validate_asr_segment("कुछ भी सुनाई", source_language="hi", duration_sec=2.0, active_rms_db=-44.0, no_speech_prob=0.86)
    assert not v_silent.is_valid and v_silent.action == "drop_silence"

    v_fast = validate_asr_segment(
        "तुम तुम तुम सच में यहाँ अभी के अभी पूरा खत्म करो तुम तुम तुम सच में यहाँ अभी",
        source_language="hi",
        duration_sec=1.5,
    )
    assert not v_fast.is_valid and v_fast.hallucination_warning

    v_codemix = validate_asr_segment("అరే love letter problem madam", source_language="te", duration_sec=2.5, target_language="hi")
    assert v_codemix.is_valid and not v_codemix.hallucination_warning, v_codemix

    # v2.4.1 Gate [5a]: >=5-word pure ASCII English translation leak rejected on Indic source; short loanwords pass!
    v_eng_leak = validate_asr_segment(
        "Hey mister, why are you following me?",
        source_language="te",
        duration_sec=2.2,
        target_language="hi",
    )
    assert (
        not v_eng_leak.is_valid
        and v_eng_leak.hallucination_warning
        and v_eng_leak.warning_reason == "script_mismatch:unexpected_full_english_translation"
    ), f"Failed to flag full-English translation leak on te: {v_eng_leak}"

    for short_loan in ("love letter?", "leave letter"):
        v_ok = validate_asr_segment(short_loan, source_language="te", duration_sec=1.2, target_language="hi")
        assert v_ok.is_valid and not v_ok.hallucination_warning, f"False rejection of loanword '{short_loan}': {v_ok}"

    # 4b. End-to-end transcribe_chunk check: Gemini returns Devanagari thriller hallucination on source_lang='te'
    with tempfile.TemporaryDirectory(prefix="df_v24_halluc_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")
        from engine.settings_store import save_runtime_settings

        save_runtime_settings(settings, gemini_api_key="AIzaFakeVerifyKey123", gemini_model="gemini-3.8-flash", ai_studio_polish=False)

        clip_wav = REPO_ROOT / "models" / "actor_voice_bank" / "clips" / "indictts_te_male_01.wav"
        pcm, sr = read_wav_float32(clip_wav)
        mono = resample_mono(to_mono(pcm), sr, 16000)
        dlg_wav = tmp / "stage1_dialogue.wav"
        write_wav_pcm16(dlg_wav, np.stack([mono, mono], axis=1), 16000)
        dur = round(len(mono) / 16000.0, 3)

        db = DatabaseManager(tmp / "halluc.sqlite")
        db.create_job(
            JobRecord(
                id="jh", source_path="jh.mp4", source_language="te", target_language="hi",
                status="running", progress=0.0, duration_sec=dur, width=320, height=180,
                fps=24.0, audio_sample_rate=16000, has_video=True,
                output_path=str(tmp / "o.mp4"), workspace_dir=str(tmp / "ws"),
            )
        )
        chunk = ChunkRecord(
            job_id="jh", chunk_index=0, start_sec=0.0, end_sec=dur, duration_sec=dur,
            video_path="jh.mp4", audio_path=str(dlg_wav), dialogue_stem_path=str(dlg_wav),
        )
        db.upsert_chunk(chunk)
        seg = SegmentRecord(
            id="seg_te_01", job_id="jh", chunk_index=0, segment_index=0, speaker_label="SPEAKER_00",
            start_sec=0.0, end_sec=dur, chunk_start_sec=0.0, chunk_end_sec=dur,
            segment_type="dialogue", skip_dub=False,
        )
        db.replace_chunk_segments("jh", 0, [seg])

        asr = ASREngine(settings)
        fake_whisper_seg = SimpleNamespace(
            text="నన్ను క్షమించండి",
            avg_logprob=-0.28,
            no_speech_prob=0.04,
            compression_ratio=1.1,
            words=[
                SimpleNamespace(word="నన్ను", start=0.10, end=0.55, probability=0.92),
                SimpleNamespace(word="క్షమించండి", start=0.60, end=min(dur - 0.1, 1.4), probability=0.90),
            ],
        )
        fake_model = SimpleNamespace(
            detect_language=lambda audio: ("te", 0.96, None),
            transcribe=lambda *a, **kw: ([fake_whisper_seg], SimpleNamespace(language="te", language_probability=0.96)),
        )
        mock_gem_halluc = SimpleNamespace(
            parsed=_GeminiTranscriptOnlyResponse(
                segments=[
                    _GeminiTranscriptOnlyLine(
                        segment_id="seg_te_01",
                        source_text="अब तुम बच नहीं पाओगे जान ले लूँगा",
                        detected_lang="hi",
                        speaker_id="SPEAKER_00",
                        gender="male",
                    )
                ]
            )
        )
        with (
            patch.object(asr.indic_asr, "is_available_local", return_value=False),
            patch.object(asr, "_get_model", return_value=(fake_model, "faster-whisper:small:int8")),
            patch("engine.core.asr_engine.execute_gemini_generation", return_value=(mock_gem_halluc, "gemini-3.8-flash", False)),
        ):
            res = asr.transcribe_chunk(
                job_id="jh", chunk=chunk, segments=[seg], speakers=[],
                source_language="te", target_language="hi", db=db,
                job_workspace=tmp / "ws", asr_mode="gemini_cinema",
            )

        out_segs = db.get_segments("jh", chunk_index=0)
        assert out_segs[0].source_text == "నన్ను క్షమించండి", f"Failed to revert hallucination: {out_segs[0].source_text}"
        assert out_segs[0].translated_text == "", "Stage 4 must NEVER populate translated_text!"
        m = res.segment_metrics["seg_te_01"]
        assert m["hallucination_warning"] is True and "script_mismatch" in m["warning_reason"]

        # v2.4.1 Gate [4c]: Active speech (>-32 dBFS) NEVER silently dropped; rescue recovers & preserves 1:1 raw map
        seg_r1 = SegmentRecord(
            id="s_keep_1", job_id="jh", chunk_index=0, segment_index=0, speaker_label="SPEAKER_00",
            start_sec=0.0, end_sec=1.0, chunk_start_sec=0.0, chunk_end_sec=1.0,
            segment_type="dialogue", skip_dub=False,
        )
        seg_r2 = SegmentRecord(
            id="s_keep_2", job_id="jh", chunk_index=0, segment_index=1, speaker_label="SPEAKER_00",
            start_sec=1.15, end_sec=min(dur, 2.2), chunk_start_sec=1.15, chunk_end_sec=min(dur, 2.2),
            segment_type="dialogue", skip_dub=False,
        )
        db.replace_chunk_segments("jh", 0, [seg_r1, seg_r2])
        call_temps: list[Any] = []

        def _primary_fail_rescue_pass(audio, **kw):
            call_temps.append(kw.get("temperature"))
            if len(call_temps) == 1:
                # Primary fails with Telugu loop
                bad = SimpleNamespace(
                    text="ని ని ని ని ని ని",
                    avg_logprob=-0.9,
                    no_speech_prob=0.1,
                    compression_ratio=2.8,
                    words=[],
                )
                return [bad], SimpleNamespace(language="te", language_probability=0.95)
            good = SimpleNamespace(
                text="అందుకే ఈ లీవ్ లెటర్",
                avg_logprob=-0.2,
                no_speech_prob=0.04,
                compression_ratio=1.1,
                words=[SimpleNamespace(word="అందుకే", start=0.10, end=0.45, probability=0.94)],
            )
            return [good], SimpleNamespace(language="te", language_probability=0.97)

        fake_rescue_model = SimpleNamespace(
            detect_language=lambda audio: ("te", 0.96, None),
            transcribe=_primary_fail_rescue_pass,
        )
        with (
            patch.object(asr.indic_asr, "is_available_local", return_value=False),
            patch.object(asr, "_get_model", return_value=(fake_rescue_model, "faster-whisper:small:int8")),
        ):
            res_1to1 = asr.transcribe_chunk(
                job_id="jh", chunk=chunk, segments=[seg_r1, seg_r2], speakers=[],
                source_language="te", target_language="hi", db=db, asr_mode="whisper_large_v3",
            )
        assert set(res_1to1.raw_segment_metrics.keys()) == {"s_keep_1", "s_keep_2"}, (
            f"1:1 Stage 2->4 row map lost an active segment across <0.35s gap! {res_1to1.raw_segment_metrics}"
        )
        assert res_1to1.raw_segment_metrics["s_keep_1"]["source_text"] == "అందుకే ఈ లీవ్ లెటర్", (
            f"Secondary rescue failed on active looping segment: {res_1to1.raw_segment_metrics['s_keep_1']}"
        )

    print("      PASS: Script/English-leak guards, active 1:1 preservation & secondary rescue all passed.")


def test_5_all_languages_parameter_routing() -> None:
    print("\n[5/5] Verifying Explicit All-Languages Source Routing (te, hi, kn, en, ja)...")
    with tempfile.TemporaryDirectory(prefix="df_v24_langs_") as td:
        tmp = Path(td)
        settings = _make_settings(tmp / "ws")
        asr = ASREngine(settings)

        dlg_wav = tmp / "dlg16.wav"
        tone = _synth_formant_vocals(140.0, (600.0, 1400.0, 2400.0), 2.0, target_rms=0.22, sr=16000)
        write_wav_pcm16(dlg_wav, np.stack([tone, tone], axis=1), 16000)

        sample_texts = {
            "te": "నమస్కారం, कैसे हो नहीं Teluguలో చెప్పండి",
            "hi": "नमस्ते दोस्तों कैसे हो",
            "kn": "ನಮಸ್ಕಾರ ಹೇಗಿದ್ದೀರಾ",
            "en": "Welcome back to the studio.",
            "ja": "こんにちは、元気ですか",
        }
        # Clean Telugu sample for script test
        sample_texts["te"] = "నమస్కారం మీరు ఎలా ఉన్నారు"

        routed_langs: list[str] = []
        for lang_code, sample_txt in sample_texts.items():
            db = DatabaseManager(tmp / f"db_{lang_code}.sqlite")
            db.create_job(
                JobRecord(
                    id=f"j_{lang_code}", source_path="v.mp4", source_language=lang_code,
                    target_language="en" if lang_code != "en" else "hi",
                    status="running", progress=0.0, duration_sec=2.0, width=320, height=180,
                    fps=24.0, audio_sample_rate=16000, has_video=True,
                    output_path=str(tmp / f"o_{lang_code}.mp4"), workspace_dir=str(tmp / "ws"),
                )
            )
            chunk = ChunkRecord(
                job_id=f"j_{lang_code}", chunk_index=0, start_sec=0.0, end_sec=2.0, duration_sec=2.0,
                video_path="v.mp4", audio_path=str(dlg_wav), dialogue_stem_path=str(dlg_wav),
            )
            db.upsert_chunk(chunk)
            seg = SegmentRecord(
                id=f"s_{lang_code}", job_id=f"j_{lang_code}", chunk_index=0, segment_index=0,
                speaker_label="SPEAKER_00", start_sec=0.0, end_sec=2.0, chunk_start_sec=0.0, chunk_end_sec=2.0,
                segment_type="dialogue", skip_dub=False,
            )
            db.replace_chunk_segments(f"j_{lang_code}", 0, [seg])

            seen_kwargs: list[dict] = []

            def _fake_transcribe(audio, **kw):
                seen_kwargs.append(kw)
                wseg = SimpleNamespace(
                    text=sample_txt,
                    avg_logprob=-0.22,
                    no_speech_prob=0.02,
                    compression_ratio=1.05,
                    words=[SimpleNamespace(word=sample_txt.split()[0], start=0.12, end=0.80, probability=0.95)],
                )
                return [wseg], SimpleNamespace(language=lang_code, language_probability=0.98)

            fake_model = SimpleNamespace(
                detect_language=lambda audio, _lc=lang_code: (_lc, 0.98, None),
                transcribe=_fake_transcribe,
            )
            with (
                patch.object(asr.indic_asr, "is_available_local", return_value=False),
                patch.object(asr, "_get_model", return_value=(fake_model, "faster-whisper:mock:int8")),
            ):
                res = asr.transcribe_chunk(
                    job_id=f"j_{lang_code}", chunk=chunk, segments=[seg], speakers=[],
                    source_language=lang_code, target_language="en" if lang_code != "en" else "hi",
                    db=db, asr_mode="whisper_large_v3",
                )

            assert seen_kwargs and seen_kwargs[0]["language"] == lang_code, f"Explicit language mismatch: {seen_kwargs}"
            assert seen_kwargs[0]["task"] == "transcribe"
            assert seen_kwargs[0]["repetition_penalty"] == 1.15
            assert seen_kwargs[0]["no_repeat_ngram_size"] == 3
            assert seen_kwargs[0]["compression_ratio_threshold"] == 2.0
            assert seen_kwargs[0]["condition_on_previous_text"] is False
            assert seen_kwargs[0]["word_timestamps"] is True
            assert res.segment_metrics[f"s_{lang_code}"]["language"] == lang_code
            assert res.segment_metrics[f"s_{lang_code}"]["hallucination_warning"] is False
            routed_langs.append(lang_code)

    print(f"      PASS: Explicit `language` & grounded parameters routed cleanly across {routed_langs}.")


def main() -> int:
    print("=== DubForge v2.4.1 Stage-by-Stage Checkpoints, Stage 2 Timeline & Grounded Stage 4 Verification ===")
    test_1_checkpoint_persistence_and_resume()
    test_2_impenetrable_singing_wall()
    test_3_zero_lag_onset_precision()
    test_4_anti_hallucination_and_script_guard()
    test_5_all_languages_parameter_routing()
    print("\n=== ALL V2.4.1 STAGE 2 & STAGE 4 GATES PASSED (EXIT CODE 0) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
