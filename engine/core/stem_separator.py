"""3-Gate dialogue-only audio filter:
Gate 1: Clean-speech auto-bypass detector (lectures/podcasts skip separation).
Gate 2: 3-Stem separator (Dialogue vs. Music/Songs vs. Effects/Foley).
Gate 3: Silero VAD + YAMNet/acoustic singing & SFX locker (skip_dub=True).
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal

from engine.config import DubForgeSettings
from engine.core.media_utils import (
    detect_vad_intervals,
    read_wav_float32,
    resample_mono,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.db.database import ChunkRecord, DatabaseManager, SegmentRecord

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dep
    ort = None


@dataclass(slots=True)
class CleanSpeechReport:
    """Gate 1 diagnostic output."""

    is_clean_speech: bool
    confidence: float
    speech_band_ratio: float
    pause_floor_db: float
    stereo_side_ratio: float
    sustained_tonal_ratio: float
    reason: str


@dataclass(slots=True)
class ChunkSeparationResult:
    """Complete 3-Gate processing output for one chunk."""

    chunk_index: int
    gate1_report: CleanSpeechReport
    bypassed_separation: bool
    separation_backend: str
    classifier_backend: str
    dialogue_stem_path: Path
    music_stem_path: Path
    effects_stem_path: Path
    speech_ratio: float
    music_ratio: float
    singing_locked_sec: float
    segments: list[SegmentRecord] = field(default_factory=list)


class ThreeGateStemSeparator:
    """Isolates spoken dialogue while strictly locking songs, BGM, and fight SFX."""

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings

    # ------------------------------------------------------------------
    # Gate 1: Clean-Speech Auto-Bypass Detector
    # ------------------------------------------------------------------
    def detect_clean_speech(
        self, audio: np.ndarray, sample_rate: int
    ) -> CleanSpeechReport:
        """
        Determine whether an audio chunk is clean speech (lecture/podcast)
        that can safely bypass stem separation for 3x-5x CPU acceleration.
        """
        if audio.size == 0:
            return CleanSpeechReport(
                is_clean_speech=True,
                confidence=1.0,
                speech_band_ratio=1.0,
                pause_floor_db=-96.0,
                stereo_side_ratio=0.0,
                sustained_tonal_ratio=0.0,
                reason="empty_audio",
            )

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            mid = 0.5 * (arr[:, 0] + arr[:, 1])
            side = 0.5 * (arr[:, 0] - arr[:, 1])
            mid_rms = float(np.sqrt(np.mean(mid * mid) + 1e-12))
            side_rms = float(np.sqrt(np.mean(side * side) + 1e-12))
            stereo_side_ratio = side_rms / max(mid_rms, 1e-6)
        else:
            mid = to_mono(arr)
            stereo_side_ratio = 0.0

        # 1. Out-of-band energy check (speech core: 180 Hz - 4200 Hz)
        sos_speech = signal.butter(
            4, [180.0, min(4200.0, 0.45 * sample_rate)], btype="bandpass", fs=sample_rate, output="sos"
        )
        speech_band = signal.sosfiltfilt(sos_speech, mid)
        full_energy = float(np.mean(mid * mid) + 1e-12)
        speech_energy = float(np.mean(speech_band * speech_band) + 1e-12)
        speech_band_ratio = min(1.0, speech_energy / full_energy)

        # 2. Pause floor check over 50ms windows (detects continuous BGM bed)
        win = max(1, int(0.05 * sample_rate))
        n_win = max(1, len(mid) // win)
        trimmed = mid[: n_win * win].reshape(n_win, win)
        win_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
        win_db = 20.0 * np.log10(win_rms + 1e-9)
        pause_floor_db = float(np.percentile(win_db, 15))
        active_peak_db = float(np.percentile(win_db, 90))
        dynamic_range_db = active_peak_db - pause_floor_db

        # 3. Sustained tonal persistence (singing / musical pads)
        mono_16k = resample_mono(mid, sample_rate, 16000)
        sustained_tonal_ratio = self._estimate_sustained_tonal_ratio(mono_16k, 16000)

        # Score cleanliness
        is_narrow_stereo = stereo_side_ratio < 0.14
        has_clean_pauses = pause_floor_db < -40.0 or dynamic_range_db > 22.0
        has_speech_spectrum = speech_band_ratio >= 0.72
        low_tonal_sustain = sustained_tonal_ratio < 0.20

        score = 0.0
        score += 0.30 if is_narrow_stereo else 0.0
        score += 0.30 if has_clean_pauses else 0.0
        score += 0.25 if has_speech_spectrum else 0.0
        score += 0.15 if low_tonal_sustain else 0.0

        is_clean = (
            score >= self.settings.clean_speech_bypass_threshold
            and is_narrow_stereo
            and low_tonal_sustain
            and (pause_floor_db < -38.0 or speech_band_ratio >= 0.80)
        )

        reasons: list[str] = []
        if not is_narrow_stereo:
            reasons.append(f"stereo_bed={stereo_side_ratio:.2f}")
        if not has_clean_pauses:
            reasons.append(f"bgm_floor={pause_floor_db:.1f}dB")
        if not has_speech_spectrum:
            reasons.append(f"speech_band={speech_band_ratio:.2f}")
        if not low_tonal_sustain:
            reasons.append(f"tonal_sustain={sustained_tonal_ratio:.2f}")

        reason = "clean_speech_bypass" if is_clean else f"mixed_audio({', '.join(reasons)})"
        return CleanSpeechReport(
            is_clean_speech=is_clean,
            confidence=round(score, 3),
            speech_band_ratio=round(speech_band_ratio, 3),
            pause_floor_db=round(pause_floor_db, 2),
            stereo_side_ratio=round(stereo_side_ratio, 3),
            sustained_tonal_ratio=round(sustained_tonal_ratio, 3),
            reason=reason,
        )

    # ------------------------------------------------------------------
    # Gate 2: 3-Stem Separation (Dialogue / Music / Effects)
    # ------------------------------------------------------------------
    def separate_stems(
        self,
        audio: np.ndarray,
        sample_rate: int,
        output_dir: Path,
        chunk_index: int,
        bypass: bool = False,
    ) -> tuple[Path, Path, Path, str]:
        """
        Separate audio into dialogue, music, and effects WAV stems.
        Uses ONNX RoFormer/MDX-Net when available, else energy-preserving STFT HPSS + Mid-Side masks.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        dialogue_path = output_dir / f"chunk_{chunk_index:04d}_dialogue.wav"
        music_path = output_dir / f"chunk_{chunk_index:04d}_music.wav"
        effects_path = output_dir / f"chunk_{chunk_index:04d}_effects.wav"

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]

        if bypass:
            zeros = np.zeros_like(arr, dtype=np.float32)
            write_wav_pcm16(dialogue_path, arr, sample_rate)
            write_wav_pcm16(music_path, zeros, sample_rate)
            write_wav_pcm16(effects_path, zeros, sample_rate)
            return dialogue_path, music_path, effects_path, "gate1_bypass"

        onnx_model = self._find_stem_onnx_model()
        if onnx_model is not None and ort is not None:
            try:
                dialogue, music, effects = self._separate_stems_onnx(
                    arr, sample_rate, onnx_model
                )
                write_wav_pcm16(dialogue_path, dialogue, sample_rate)
                write_wav_pcm16(music_path, music, sample_rate)
                write_wav_pcm16(effects_path, effects, sample_rate)
                return dialogue_path, music_path, effects_path, f"onnx:{onnx_model.name}"
            except Exception as exc:
                logger.warning("ONNX stem separation failed (%s); falling back to DSP.", exc)

        dialogue, music, effects = self._separate_stems_dsp(arr, sample_rate)
        write_wav_pcm16(dialogue_path, dialogue, sample_rate)
        write_wav_pcm16(music_path, music, sample_rate)
        write_wav_pcm16(effects_path, effects, sample_rate)
        return dialogue_path, music_path, effects_path, "dsp_mid_side_hpss_wiener"

    def _find_stem_onnx_model(self) -> Path | None:
        for name in ("roformer_vocals.onnx", "bs_roformer.onnx", "mdx_net_vocals.onnx"):
            candidate = self.settings.model_path(name)
            if candidate.exists():
                return candidate
        return None

    def _separate_stems_onnx(
        self, audio: np.ndarray, sample_rate: int, model_path: Path
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run overlap-add ONNX vocal extraction and split residual into music + effects."""
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp = session.get_inputs()[0]
        inp_shape = inp.shape

        # Stereo conversion for standard MDX/RoFormer models
        if audio.shape[1] == 1:
            stereo = np.repeat(audio, 2, axis=1)
        else:
            stereo = audio[:, :2]

        # Standard MDX-Net STFT tensor input [batch, 4, F, T] or time-domain [batch, 2, samples]
        if len(inp_shape) == 3:
            win_samples = int(inp_shape[2]) if isinstance(inp_shape[2], int) else sample_rate * 6
            hop = max(win_samples // 2, 1)
            out_vocals = np.zeros_like(stereo)
            weights = np.zeros((stereo.shape[0], 1), dtype=np.float32)
            window = np.hanning(win_samples).astype(np.float32)[:, np.newaxis]

            for start in range(0, stereo.shape[0], hop):
                chunk = stereo[start : start + win_samples]
                orig_len = chunk.shape[0]
                if orig_len < win_samples:
                    chunk = np.pad(chunk, ((0, win_samples - orig_len), (0, 0)))
                x = chunk.T[np.newaxis, :, :].astype(np.float32)
                pred = session.run(None, {inp.name: x})[0][0].T
                out_vocals[start : start + orig_len] += pred[:orig_len] * window[:orig_len]
                weights[start : start + orig_len] += window[:orig_len]

            dialogue = out_vocals / np.maximum(weights, 1e-6)
        else:
            raise ValueError(f"Unsupported ONNX stem tensor shape: {inp_shape}")

        residual = stereo - dialogue
        music, effects = self._split_residual_music_effects(residual, sample_rate)
        if audio.shape[1] == 1:
            return (
                to_mono(dialogue)[:, np.newaxis],
                to_mono(music)[:, np.newaxis],
                to_mono(effects)[:, np.newaxis],
            )
        return dialogue, music, effects

    def _split_residual_music_effects(
        self, residual: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, np.ndarray]:
        n_fft = 2048
        hop = 512
        music_ch = []
        effects_ch = []
        for ch in range(residual.shape[1]):
            freqs, _, Z = signal.stft(
                residual[:, ch], fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop
            )
            mag = np.abs(Z)
            H = ndimage.median_filter(mag, size=(1, 17))
            P = ndimage.median_filter(mag, size=(17, 1))
            denom = H * H + P * P + 1e-12
            m_mask = (H * H) / denom
            e_mask = (P * P) / denom
            _, m_rec = signal.istft(Z * m_mask, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            _, e_rec = signal.istft(Z * e_mask, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            n = residual.shape[0]
            music_ch.append(m_rec[:n].astype(np.float32))
            effects_ch.append(e_rec[:n].astype(np.float32))
        return np.stack(music_ch, axis=1), np.stack(effects_ch, axis=1)

    def _separate_stems_dsp(
        self, audio: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Energy-preserving STFT Mid-Side + HPSS + Speech-Formant Wiener separation.
        Guarantees dialogue + music + effects ≈ original audio across every sample.
        """
        n_samples, n_channels = audio.shape
        n_fft = 2048
        hop = 512

        if n_channels >= 2:
            left = audio[:, 0]
            right = audio[:, 1]
            mid = 0.5 * (left + right)
            side = 0.5 * (left - right)
        else:
            mid = audio[:, 0]
            side = np.zeros_like(mid)

        freqs, _, Z_mid = signal.stft(mid, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
        _, _, Z_side = signal.stft(side, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)

        mag_mid = np.abs(Z_mid)
        mag_side = np.abs(Z_side)

        # Center-channel affinity (soft floor avoids notching speech formants against BGM)
        center_ratio = np.clip(
            (mag_mid - 0.65 * mag_side) / (mag_mid + mag_side + 1e-9), 0.15, 1.0
        )

        # Speech vocal range weight (75 Hz fundamental - 4800 Hz formants)
        f_col = freqs[:, np.newaxis]
        low_taper = np.clip((f_col - 65.0) / 45.0, 0.0, 1.0)
        high_taper = np.clip((5200.0 - f_col) / 1400.0, 0.0, 1.0)
        vocal_band_weight = low_taper * high_taper

        # Harmonic-Percussive separation on mid magnitude
        H_mid = ndimage.median_filter(mag_mid, size=(1, 17))
        P_mid = ndimage.median_filter(mag_mid, size=(17, 1))

        # Vocal power concentrates in center-panned harmonic/formant band
        vocal_power = (mag_mid * center_ratio * vocal_band_weight) ** 2
        # Percussive power concentrates in broadband vertical transients
        percussive_power = (P_mid * np.clip(1.15 - 0.5 * vocal_band_weight * center_ratio, 0.25, 1.0)) ** 2
        # Music accompaniment power covers steady harmonics, out-of-band bass/treble, and stereo side
        music_non_vocal = mag_mid * (1.0 - center_ratio * vocal_band_weight)
        music_power = (music_non_vocal ** 2) + (mag_side ** 2) + (0.20 * H_mid * (1.0 - center_ratio)) ** 2

        total_power = vocal_power + music_power + percussive_power + 1e-12
        M_dialogue = vocal_power / total_power
        M_music = music_power / total_power
        M_effects = percussive_power / total_power

        # Reconstruct stems: Dialogue uses center-focused mid projection;
        # Music & Effects preserve exact stereo spatiality via residual complementary masks
        if n_channels >= 2:
            _, _, Z_left = signal.stft(left, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            _, _, Z_right = signal.stft(right, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)

            _, d_mid = signal.istft(Z_mid * M_dialogue, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            d_mid = d_mid[:n_samples].astype(np.float32)
            dialogue = np.stack([d_mid, d_mid], axis=1)

            # Residual stereo ensures dialogue + music + effects == original
            Z_d_stereo_l = Z_mid * M_dialogue
            Z_d_stereo_r = Z_mid * M_dialogue
            Z_res_l = Z_left - Z_d_stereo_l
            Z_res_r = Z_right - Z_d_stereo_r

            res_den = M_music + M_effects + 1e-12
            rel_m = M_music / res_den
            rel_e = M_effects / res_den

            _, m_l = signal.istft(Z_res_l * rel_m, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            _, m_r = signal.istft(Z_res_r * rel_m, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            _, e_l = signal.istft(Z_res_l * rel_e, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            _, e_r = signal.istft(Z_res_r * rel_e, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)

            music = np.stack([m_l[:n_samples], m_r[:n_samples]], axis=1).astype(np.float32)
            effects = np.stack([e_l[:n_samples], e_r[:n_samples]], axis=1).astype(np.float32)
        else:
            _, d_rec = signal.istft(Z_mid * M_dialogue, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            _, m_rec = signal.istft(Z_mid * M_music, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            _, e_rec = signal.istft(Z_mid * M_effects, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
            dialogue = d_rec[:n_samples, np.newaxis].astype(np.float32)
            music = m_rec[:n_samples, np.newaxis].astype(np.float32)
            effects = e_rec[:n_samples, np.newaxis].astype(np.float32)

        return dialogue, music, effects

    # ------------------------------------------------------------------
    # Gate 3: Silero VAD + YAMNet Singing/Music/SFX Segment Locker
    # ------------------------------------------------------------------
    def classify_and_lock_segments(
        self,
        job_id: str,
        chunk_index: int,
        chunk_start_sec: float,
        dialogue_wav: Path,
        music_wav: Path,
        effects_wav: Path,
    ) -> tuple[list[SegmentRecord], str]:
        """
        Run VAD + YAMNet/acoustic classifier on the dialogue stem so singing,
        chants, background music, and fight SFX are strictly locked (skip_dub=True).
        """
        dlg_pcm, sr = read_wav_float32(dialogue_wav)
        mus_pcm, _ = read_wav_float32(music_wav)
        sfx_pcm, _ = read_wav_float32(effects_wav)

        dlg_16k = resample_mono(to_mono(dlg_pcm), sr, 16000)
        mus_16k = resample_mono(to_mono(mus_pcm), sr, 16000)
        sfx_16k = resample_mono(to_mono(sfx_pcm), sr, 16000)
        total_dur = len(dlg_16k) / 16000.0

        vad_intervals, vad_backend = detect_vad_intervals(
            dlg_16k,
            sample_rate=16000,
            silero_onnx_path=self.settings.model_path("silero_vad.onnx"),
            min_speech_sec=0.30,
            min_silence_sec=0.25,
        )

        yamnet_path = self.settings.model_path("yamnet.onnx")
        use_yamnet = yamnet_path.exists() and ort is not None
        classifier_backend = f"{vad_backend}+yamnet_onnx" if use_yamnet else f"{vad_backend}+acoustic_classifier"

        # Classify sub-windows inside each active VAD interval so speech/singing transitions split cleanly
        raw_labeled: list[tuple[float, float, str, float, str | None]] = []
        for iv in vad_intervals:
            sub_segments = self._classify_interval(
                dlg_16k=dlg_16k,
                mus_16k=mus_16k,
                sfx_16k=sfx_16k,
                sr=16000,
                start_sec=iv.start_sec,
                end_sec=iv.end_sec,
                vad_conf=iv.confidence,
                yamnet_path=yamnet_path if use_yamnet else None,
            )
            raw_labeled.extend(sub_segments)

        # Also scan non-VAD gaps for dominant music/action-SFX events so timeline tracks stay complete
        gap_events = self._detect_non_vocal_events(
            dlg_16k, mus_16k, sfx_16k, 16000, vad_intervals, total_dur
        )
        raw_labeled.extend(gap_events)
        raw_labeled.sort(key=lambda x: x[0])

        merged = self._merge_adjacent_segments(raw_labeled)

        records: list[SegmentRecord] = []
        for seg_idx, (s_t, e_t, seg_type, conf, lock_reason) in enumerate(merged):
            skip_dub = seg_type != "dialogue"
            records.append(
                SegmentRecord(
                    id=f"{job_id}_c{chunk_index:04d}_s{seg_idx:04d}",
                    job_id=job_id,
                    chunk_index=chunk_index,
                    segment_index=seg_idx,
                    speaker_label="LOCKED" if skip_dub else "SPEAKER_00",
                    start_sec=round(chunk_start_sec + s_t, 3),
                    end_sec=round(chunk_start_sec + e_t, 3),
                    chunk_start_sec=round(s_t, 3),
                    chunk_end_sec=round(e_t, 3),
                    segment_type=seg_type,
                    skip_dub=skip_dub,
                    lock_reason=lock_reason,
                    confidence=round(conf, 3),
                    status="locked" if skip_dub else "detected",
                )
            )
        return records, classifier_backend

    def _classify_interval(
        self,
        dlg_16k: np.ndarray,
        mus_16k: np.ndarray,
        sfx_16k: np.ndarray,
        sr: int,
        start_sec: float,
        end_sec: float,
        vad_conf: float,
        yamnet_path: Path | None,
    ) -> list[tuple[float, float, str, float, str | None]]:
        dur = end_sec - start_sec
        if dur <= 1.2:
            seg_type, conf, reason = self._classify_window(
                slice_audio(dlg_16k, sr, start_sec, end_sec),
                slice_audio(mus_16k, sr, start_sec, end_sec),
                slice_audio(sfx_16k, sr, start_sec, end_sec),
                sr,
                vad_conf,
                yamnet_path,
            )
            return [(start_sec, end_sec, seg_type, conf, reason)]

        # Sliding 0.8s window with 0.4s hop catches speech <-> singing transitions inside one VAD island
        win_sec = 0.80
        hop_sec = 0.40
        window_labels: list[tuple[float, float, str, float, str | None]] = []
        t = start_sec
        while t < end_sec - 0.15:
            w_end = min(end_sec, t + win_sec)
            if (w_end - t) < 0.35 and window_labels:
                prev_s, _, prev_t, prev_c, prev_r = window_labels[-1]
                window_labels[-1] = (prev_s, end_sec, prev_t, prev_c, prev_r)
                break
            seg_type, conf, reason = self._classify_window(
                slice_audio(dlg_16k, sr, t, w_end),
                slice_audio(mus_16k, sr, t, w_end),
                slice_audio(sfx_16k, sr, t, w_end),
                sr,
                vad_conf,
                yamnet_path,
            )
            window_labels.append((t, w_end, seg_type, conf, reason))
            if w_end >= end_sec:
                break
            t += hop_sec

        # Convert overlapping windows into non-overlapping timeline segments
        timeline: list[tuple[float, float, str, float, str | None]] = []
        for idx, (ws, we, stype, conf, reason) in enumerate(window_labels):
            clip_s = start_sec if idx == 0 else max(ws, timeline[-1][1])
            clip_e = end_sec if idx == len(window_labels) - 1 else min(we, ws + hop_sec)
            if clip_e <= clip_s:
                continue
            if timeline and timeline[-1][2] == stype:
                ps, _, _, pc, pr = timeline[-1]
                timeline[-1] = (ps, clip_e, stype, 0.5 * (pc + conf), pr)
            else:
                timeline.append((clip_s, clip_e, stype, conf, reason))

        # Suppress brief <0.6s flips caused by single syllable elongation
        if len(timeline) >= 3:
            smoothed = [timeline[0]]
            for i in range(1, len(timeline) - 1):
                cur = timeline[i]
                nxt = timeline[i + 1]
                prv = smoothed[-1]
                if (cur[1] - cur[0]) < 0.65 and prv[2] == nxt[2]:
                    smoothed[-1] = (prv[0], cur[1], prv[2], prv[3], prv[4])
                else:
                    smoothed.append(cur)
            smoothed.append(timeline[-1])
            return self._merge_adjacent_segments(smoothed)
        return timeline

    def _classify_window(
        self,
        dlg: np.ndarray,
        mus: np.ndarray,
        sfx: np.ndarray,
        sr: int,
        vad_conf: float,
        yamnet_path: Path | None,
    ) -> tuple[str, float, str | None]:
        if yamnet_path is not None and ort is not None:
            try:
                yamnet_res = self._classify_with_yamnet_onnx(dlg, sr, yamnet_path)
                if yamnet_res is not None:
                    return yamnet_res
            except Exception as exc:
                logger.debug("YAMNet ONNX fallback triggered: %s", exc)

        dlg_rms = float(np.sqrt(np.mean(dlg * dlg) + 1e-12))
        mus_rms = float(np.sqrt(np.mean(mus * mus) + 1e-12))
        sfx_rms = float(np.sqrt(np.mean(sfx * sfx) + 1e-12))

        if sfx_rms > dlg_rms * 1.25 and sfx_rms > 0.025:
            return "sfx", 0.86, "action_sfx"

        features = self._extract_vocal_acoustics(dlg, sr)
        singing_score = features["singing_score"]
        sfx_score = features["sfx_score"]

        # Music bleed dominance check
        if mus_rms > dlg_rms * 1.35 and singing_score > 0.42:
            return "music", round(min(0.98, 0.6 + 0.35 * singing_score), 3), "music_dominant"

        if sfx_score >= self.settings.sfx_lock_threshold and sfx_score > singing_score:
            return "sfx", round(sfx_score, 3), "action_sfx"

        if singing_score >= self.settings.singing_lock_threshold:
            return "singing", round(singing_score, 3), "singing_detected"

        dialogue_conf = max(0.55, min(0.98, 0.55 * vad_conf + 0.45 * (1.0 - singing_score)))
        return "dialogue", round(dialogue_conf, 3), None

    _YAMNET_CACHE: dict[str, tuple[Any, dict[str, list[int]]]] = {}

    def _get_yamnet(self, yamnet_path: Path) -> tuple[Any, dict[str, list[int]]]:
        key = str(yamnet_path.resolve())
        if key in self._YAMNET_CACHE:
            return self._YAMNET_CACHE[key]

        session = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
        class_map_path = yamnet_path.parent / "yamnet_class_map.csv"
        indices: dict[str, list[int]] = {
            "speech": [0, 1, 2, 3],
            "singing": [24, 25, 26, 27, 28, 29, 30, 31, 32],
            "music": [132, 133],
            "sfx": [420, 421, 430, 460, 461, 498],
        }
        if class_map_path.exists():
            speech_i, singing_i, music_i, sfx_i = [], [], [], []
            with open(class_map_path, encoding="utf-8") as fp:
                for row in csv.DictReader(fp):
                    idx = int(row["index"])
                    name = row["display_name"].lower()
                    if idx in (0, 1, 2, 3) or "narration" in name:
                        speech_i.append(idx)
                    elif idx in (24, 25, 26, 27, 28, 29, 30, 31, 32) or (
                        ("singing" in name or "chant" in name or "choir" in name)
                        and "bowl" not in name
                    ):
                        singing_i.append(idx)
                    elif idx in (132, 133) or "musical instrument" in name:
                        music_i.append(idx)
                    elif any(
                        kw in name
                        for kw in ("explosion", "gunshot", "boom", "bang", "slap", "smash", "crash")
                    ):
                        sfx_i.append(idx)
            indices = {
                "speech": speech_i or indices["speech"],
                "singing": singing_i or indices["singing"],
                "music": music_i or indices["music"],
                "sfx": sfx_i or indices["sfx"],
            }
        self._YAMNET_CACHE[key] = (session, indices)
        return session, indices

    def _classify_with_yamnet_onnx(
        self, audio_16k: np.ndarray, sr: int, yamnet_path: Path
    ) -> tuple[str, float, str | None] | None:
        session, idx_map = self._get_yamnet(yamnet_path)
        inp = session.get_inputs()[0]
        wav = audio_16k.astype(np.float32)
        if len(wav) < int(0.96 * sr):
            wav = np.pad(wav, (0, int(0.96 * sr) - len(wav)))
        scores = session.run(None, {inp.name: wav})[0]
        mean_scores = np.mean(scores, axis=0) if scores.ndim == 2 else scores

        speech_p = float(np.max(mean_scores[idx_map["speech"]]))
        singing_p = float(np.max(mean_scores[idx_map["singing"]]))
        music_p = float(np.max(mean_scores[idx_map["music"]]))
        sfx_p = float(np.max(mean_scores[idx_map["sfx"]]))

        if singing_p >= 0.20 and singing_p >= speech_p * 0.70:
            return "singing", round(min(0.99, singing_p + 0.35), 3), "yamnet_singing"
        if sfx_p >= 0.26 and sfx_p > speech_p * 1.1:
            return "sfx", round(min(0.99, sfx_p + 0.25), 3), "yamnet_action_sfx"
        if music_p >= 0.30 and music_p > speech_p * 1.2:
            return "music", round(min(0.99, music_p + 0.25), 3), "yamnet_music"
        if speech_p >= 0.22 and speech_p >= max(singing_p, sfx_p):
            return "dialogue", round(min(0.99, speech_p + 0.30), 3), None
        return None

    def _extract_vocal_acoustics(self, audio: np.ndarray, sr: int) -> dict[str, float]:
        """
        Distinguish singing (sustained harmonic pitch plateaus + legato envelope)
        and action SFX (high spectral flatness + crest factor) from spoken dialogue
        (syllabic 3-8 Hz modulation + rapid pitch glides + inter-word gaps).
        """
        if len(audio) < int(0.15 * sr):
            return {"singing_score": 0.0, "sfx_score": 0.0}

        frame_len = int(0.030 * sr)  # 30ms
        hop_len = int(0.015 * sr)    # 15ms
        if len(audio) < frame_len:
            return {"singing_score": 0.0, "sfx_score": 0.0}

        n_frames = 1 + (len(audio) - frame_len) // hop_len
        frames = np.lib.stride_tricks.sliding_window_view(audio, frame_len)[::hop_len][:n_frames]
        win = np.hanning(frame_len).astype(np.float32)
        windowed = frames * win

        # Frame RMS envelope
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        active_mask = rms > max(0.012, 0.22 * float(np.percentile(rms, 90)))

        # Spectral flatness & flux across frames
        spec = np.abs(np.fft.rfft(windowed, axis=1)) + 1e-10
        geo_mean = np.exp(np.mean(np.log(spec), axis=1))
        arith_mean = np.mean(spec, axis=1)
        flatness = float(np.median(geo_mean / (arith_mean + 1e-10)))

        spec_norm = spec / (np.linalg.norm(spec, axis=1, keepdims=True) + 1e-9)
        flux = float(np.mean(np.linalg.norm(np.diff(spec_norm, axis=0), axis=1))) if n_frames > 1 else 0.5

        # Autocorrelation periodicity & F0 stability (80 Hz - 650 Hz)
        lag_min = max(1, int(sr / 650))
        lag_max = min(frame_len - 1, int(sr / 80))
        r_peaks: list[float] = []
        f0_vals: list[float] = []
        voiced_flags: list[bool] = []

        for i in range(n_frames):
            if not active_mask[i]:
                voiced_flags.append(False)
                continue
            f = windowed[i]
            ac = np.correlate(f, f, mode="full")[frame_len - 1 :]
            ac0 = float(ac[0]) + 1e-12
            if lag_max <= lag_min:
                voiced_flags.append(False)
                continue
            sub = ac[lag_min:lag_max] / ac0
            best_idx = int(np.argmax(sub))
            r_peak = float(sub[best_idx])
            r_peaks.append(r_peak)
            if r_peak >= 0.52:
                f0_vals.append(float(sr) / float(lag_min + best_idx))
                voiced_flags.append(True)
            else:
                voiced_flags.append(False)

        # Longest contiguous voiced run (in seconds)
        max_run = 0
        cur_run = 0
        for vf in voiced_flags:
            if vf:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 0
        max_voiced_run_sec = max_run * (hop_len / float(sr))

        # Pitch stability (percentage of voiced frames within 1.5 semitones of local median)
        if len(f0_vals) >= 4:
            f0_arr = np.asarray(f0_vals, dtype=np.float32)
            # Semitone step jumps frame-to-frame
            semitone_diffs = np.abs(12.0 * np.log2((f0_arr[1:] + 1e-6) / (f0_arr[:-1] + 1e-6)))
            steady_step_ratio = float(np.mean(semitone_diffs < 0.75))
            median_r = float(np.median(r_peaks)) if r_peaks else 0.0
        else:
            steady_step_ratio = 0.0
            median_r = 0.0

        # Envelope legato vs syllabic dip ratio
        active_rms = rms[active_mask] if np.any(active_mask) else rms
        env_cv = float(np.std(active_rms) / (np.mean(active_rms) + 1e-9))
        dip_ratio = float(np.mean(rms < 0.30 * float(np.percentile(rms, 85))))

        # Singing indicators: long unbroken voiced runs + steady pitch steps + smooth legato envelope + high harmonicity
        run_score = float(np.clip((max_voiced_run_sec - 0.28) / 0.45, 0.0, 1.0))
        pitch_score = float(np.clip((steady_step_ratio - 0.52) / 0.38, 0.0, 1.0))
        harmonic_score = float(np.clip((median_r - 0.50) / 0.35, 0.0, 1.0))
        legato_score = float(np.clip(1.0 - (dip_ratio / 0.35), 0.0, 1.0)) * float(
            np.clip(1.0 - max(0.0, env_cv - 0.28) / 0.45, 0.0, 1.0)
        )
        low_flux_score = float(np.clip(1.0 - (flux - 0.12) / 0.35, 0.0, 1.0))

        singing_score = (
            0.30 * run_score
            + 0.28 * pitch_score
            + 0.20 * harmonic_score
            + 0.12 * legato_score
            + 0.10 * low_flux_score
        )

        # Action SFX indicators: high spectral flatness + impulsive crest factor + low periodicity
        crest = float(np.max(np.abs(audio)) / (np.sqrt(np.mean(audio * audio) + 1e-12)))
        sfx_score = (
            0.45 * float(np.clip((flatness - 0.20) / 0.35, 0.0, 1.0))
            + 0.30 * float(np.clip((crest - 4.5) / 6.0, 0.0, 1.0))
            + 0.25 * float(np.clip(1.0 - median_r / 0.55, 0.0, 1.0))
        )
        return {
            "singing_score": float(np.clip(singing_score, 0.0, 1.0)),
            "sfx_score": float(np.clip(sfx_score, 0.0, 1.0)),
        }

    def _estimate_sustained_tonal_ratio(self, mono_16k: np.ndarray, sr: int) -> float:
        if len(mono_16k) < int(0.5 * sr):
            return 0.0
        win = int(0.4 * sr)
        hop = int(0.2 * sr)
        tonal_windows = 0
        total_windows = 0
        for s in range(0, len(mono_16k) - win + 1, hop):
            seg = mono_16k[s : s + win]
            if float(np.sqrt(np.mean(seg * seg))) < 0.015:
                continue
            total_windows += 1
            feat = self._extract_vocal_acoustics(seg, sr)
            if feat["singing_score"] >= 0.55:
                tonal_windows += 1
        return tonal_windows / max(total_windows, 1)

    def _detect_non_vocal_events(
        self,
        dlg_16k: np.ndarray,
        mus_16k: np.ndarray,
        sfx_16k: np.ndarray,
        sr: int,
        vad_intervals: list[Any],
        total_dur: float,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """Label significant music-only or action-SFX gaps outside VAD speech islands."""
        gaps: list[tuple[float, float]] = []
        cursor = 0.0
        for iv in vad_intervals:
            if iv.start_sec - cursor >= 0.45:
                gaps.append((cursor, iv.start_sec))
            cursor = max(cursor, iv.end_sec)
        if total_dur - cursor >= 0.45:
            gaps.append((cursor, total_dur))

        events: list[tuple[float, float, str, float, str | None]] = []
        for g_s, g_e in gaps:
            mus_slice = slice_audio(mus_16k, sr, g_s, g_e)
            sfx_slice = slice_audio(sfx_16k, sr, g_s, g_e)
            dlg_slice = slice_audio(dlg_16k, sr, g_s, g_e)

            mus_rms = float(np.sqrt(np.mean(mus_slice * mus_slice) + 1e-12))
            sfx_rms = float(np.sqrt(np.mean(sfx_slice * sfx_slice) + 1e-12))
            dlg_rms = float(np.sqrt(np.mean(dlg_slice * dlg_slice) + 1e-12))

            if sfx_rms > 0.025 and sfx_rms >= mus_rms * 0.95:
                events.append((g_s, g_e, "sfx", 0.85, "action_sfx"))
            elif dlg_rms > 0.045:
                # Check sub-windows in non-VAD gap for sustained singing/vocal melodies
                cur = g_s
                while cur < g_e - 0.35:
                    sub_e = min(g_e, cur + 1.5)
                    sub_dlg = slice_audio(dlg_16k, sr, cur, sub_e)
                    sub_mus = slice_audio(mus_16k, sr, cur, sub_e)
                    if float(np.sqrt(np.mean(sub_dlg * sub_dlg) + 1e-12)) > 0.045:
                        feat = self._extract_vocal_acoustics(sub_dlg, sr)
                        if feat["singing_score"] >= self.settings.singing_lock_threshold:
                            events.append(
                                (cur, sub_e, "singing", round(feat["singing_score"], 3), "singing_detected")
                            )
                        elif float(np.sqrt(np.mean(sub_mus * sub_mus) + 1e-12)) > 0.015:
                            events.append((cur, sub_e, "music", 0.88, "music_bed"))
                    elif float(np.sqrt(np.mean(sub_mus * sub_mus) + 1e-12)) > 0.015:
                        events.append((cur, sub_e, "music", 0.88, "music_bed"))
                    cur = sub_e
            elif mus_rms > 0.015 or dlg_rms > 0.02:
                events.append((g_s, g_e, "music", 0.88, "music_bed"))
        return events

    @staticmethod
    def _merge_adjacent_segments(
        segments: list[tuple[float, float, str, float, str | None]],
    ) -> list[tuple[float, float, str, float, str | None]]:
        if not segments:
            return []
        merged: list[tuple[float, float, str, float, str | None]] = [segments[0]]
        for s_t, e_t, stype, conf, reason in segments[1:]:
            ps, pe, ptype, pconf, preason = merged[-1]
            if stype == ptype and (s_t - pe) <= 0.22:
                d1 = max(0.05, pe - ps)
                d2 = max(0.05, e_t - s_t)
                wconf = (pconf * d1 + conf * d2) / (d1 + d2)
                merged[-1] = (ps, max(pe, e_t), ptype, wconf, preason or reason)
            else:
                merged.append((s_t, e_t, stype, conf, reason))
        return merged

    # ------------------------------------------------------------------
    # Orchestrator per chunk (with SQLite checkpoint resume)
    # ------------------------------------------------------------------
    def process_chunk(
        self,
        job_id: str,
        chunk: ChunkRecord,
        job_workspace: Path,
        db: DatabaseManager,
    ) -> ChunkSeparationResult:
        """Execute Gates 1, 2, and 3 on a chunk and checkpoint stems & segments in SQLite."""
        if not chunk.audio_path or not Path(chunk.audio_path).exists():
            raise FileNotFoundError(
                f"Chunk {chunk.chunk_index} audio WAV missing: {chunk.audio_path}"
            )

        stems_dir = job_workspace / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        audio_path = Path(chunk.audio_path)
        audio, sr = read_wav_float32(audio_path)

        # Gate 1
        gate1 = self.detect_clean_speech(audio, sr)

        # Gate 2
        dlg_wav, mus_wav, sfx_wav, sep_backend = self.separate_stems(
            audio=audio,
            sample_rate=sr,
            output_dir=stems_dir,
            chunk_index=chunk.chunk_index,
            bypass=gate1.is_clean_speech,
        )

        # Gate 3
        segments, cls_backend = self.classify_and_lock_segments(
            job_id=job_id,
            chunk_index=chunk.chunk_index,
            chunk_start_sec=chunk.start_sec,
            dialogue_wav=dlg_wav,
            music_wav=mus_wav,
            effects_wav=sfx_wav,
        )

        dialogue_sec = sum(
            max(0.0, s.chunk_end_sec - s.chunk_start_sec)
            for s in segments
            if not s.skip_dub
        )
        locked_music_sec = sum(
            max(0.0, s.chunk_end_sec - s.chunk_start_sec)
            for s in segments
            if s.segment_type in {"singing", "music"}
        )
        singing_locked_sec = sum(
            max(0.0, s.chunk_end_sec - s.chunk_start_sec)
            for s in segments
            if s.segment_type == "singing"
        )

        dur = max(chunk.duration_sec, 0.01)
        speech_ratio = round(min(1.0, dialogue_sec / dur), 3)
        music_ratio = round(min(1.0, locked_music_sec / dur), 3)

        db.replace_chunk_segments(job_id, chunk.chunk_index, segments)

        chunk.dialogue_stem_path = str(dlg_wav)
        chunk.music_stem_path = str(mus_wav)
        chunk.effects_stem_path = str(sfx_wav)
        chunk.bypass_stem_sep = gate1.is_clean_speech
        chunk.speech_ratio = speech_ratio
        chunk.music_ratio = music_ratio
        chunk.singing_locked_sec = round(singing_locked_sec, 3)
        chunk.status = "separated"
        chunk.checkpoint_stage = "separated"
        chunk.metadata = {
            **(chunk.metadata or {}),
            "gate1_reason": gate1.reason,
            "gate1_confidence": gate1.confidence,
            "separation_backend": sep_backend,
            "classifier_backend": cls_backend,
        }
        db.upsert_chunk(chunk)

        return ChunkSeparationResult(
            chunk_index=chunk.chunk_index,
            gate1_report=gate1,
            bypassed_separation=gate1.is_clean_speech,
            separation_backend=sep_backend,
            classifier_backend=cls_backend,
            dialogue_stem_path=dlg_wav,
            music_stem_path=mus_wav,
            effects_stem_path=sfx_wav,
            speech_ratio=speech_ratio,
            music_ratio=music_ratio,
            singing_locked_sec=round(singing_locked_sec, 3),
            segments=segments,
        )
