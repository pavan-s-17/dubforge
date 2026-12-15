"""3-Gate dialogue-only audio filter:
Gate 1: Clean-speech auto-bypass detector (lectures/podcasts skip separation).
Gate 2: 3-Stem separator (Dialogue vs. Music/Songs vs. Effects/Foley).
Gate 3: Silero VAD + YAMNet/acoustic singing & SFX locker (skip_dub=True).
"""

from __future__ import annotations

import csv
import logging
import math
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal

from engine.config import DubForgeSettings
from engine.core.emotion_analyzer import analyze_gender_and_formants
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
    speech_segments_meta: list[dict[str, Any]] = field(default_factory=list)
    locked_singing_zones: list[dict[str, Any]] = field(default_factory=list)
    locked_bgm_gaps: list[dict[str, Any]] = field(default_factory=list)


class ThreeGateStemSeparator:
    """Isolates spoken dialogue via MDX-Net ONNX while locking songs, BGM, and fight SFX."""

    _MDX_LOCK = threading.Lock()
    _MDX_SESSION_CACHE: dict[str, Any] = {}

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

        # Score cleanliness strictly so movie scenes with any background score always run MDX-Net
        is_narrow_stereo = stereo_side_ratio < 0.12
        has_clean_pauses = pause_floor_db < -45.0 or dynamic_range_db > 25.0
        has_speech_spectrum = speech_band_ratio >= 0.75
        low_tonal_sustain = sustained_tonal_ratio < 0.14

        score = 0.0
        score += 0.30 if is_narrow_stereo else 0.0
        score += 0.30 if has_clean_pauses else 0.0
        score += 0.25 if has_speech_spectrum else 0.0
        score += 0.15 if low_tonal_sustain else 0.0

        is_clean = (
            score >= self.settings.clean_speech_bypass_threshold
            and is_narrow_stereo
            and low_tonal_sustain
            and (pause_floor_db < -44.0 or speech_band_ratio >= 0.85)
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
        if onnx_model is not None:
            if ort is None:
                raise RuntimeError(
                    f"Neural stem model {onnx_model.name} exists, but onnxruntime is unavailable. "
                    "Refusing weak mid-side DSP fallback."
                )
            # Mandatory neural MDX-Net vocal/instrumental separation whenever ONNX weights are present
            dialogue, music, effects = self._separate_stems_onnx(
                arr, sample_rate, onnx_model
            )
            write_wav_pcm16(dialogue_path, dialogue, sample_rate)
            write_wav_pcm16(music_path, music, sample_rate)
            write_wav_pcm16(effects_path, effects, sample_rate)
            return dialogue_path, music_path, effects_path, f"mdx_net_onnx:{onnx_model.name}"

        sep_res = self._try_audio_separator_pkg(arr, sample_rate)
        if sep_res is not None:
            dialogue, music, effects, sep_tag = sep_res
            write_wav_pcm16(dialogue_path, dialogue, sample_rate)
            write_wav_pcm16(music_path, music, sample_rate)
            write_wav_pcm16(effects_path, effects, sample_rate)
            return dialogue_path, music_path, effects_path, sep_tag

        dialogue, music, effects = self._separate_stems_dsp(arr, sample_rate)
        write_wav_pcm16(dialogue_path, dialogue, sample_rate)
        write_wav_pcm16(music_path, music, sample_rate)
        write_wav_pcm16(effects_path, effects, sample_rate)
        return dialogue_path, music_path, effects_path, "dsp_mid_side_hpss_wiener"

    def _find_stem_onnx_model(self) -> Path | None:
        stems_dir = self.settings.models_dir / "stems"
        preferred = [
            stems_dir / "UVR-MDX-NET-Voc_FT.onnx",
            stems_dir / "Kim_Vocal_2.onnx",
            self.settings.model_path("roformer_vocals.onnx"),
            self.settings.model_path("bs_roformer.onnx"),
            self.settings.model_path("mdx_net_vocals.onnx"),
        ]
        for cand in preferred:
            if cand.exists():
                return cand
        if stems_dir.exists():
            any_onnx = sorted(stems_dir.glob("*.onnx"))
            if any_onnx:
                return any_onnx[0]
        return None

    def _get_mdx_session(self, model_path: Path) -> "ort.InferenceSession":
        key = str(model_path.resolve())
        with self._MDX_LOCK:
            if key not in self._MDX_SESSION_CACHE:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(2, self.settings.cpu_threads)
                providers = [
                    p
                    for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                    if p in ort.get_available_providers()
                ] or ["CPUExecutionProvider"]
                logger.info("Loading neural vocal separator ONNX: %s (%s)", model_path.name, providers[0])
                self._MDX_SESSION_CACHE[key] = ort.InferenceSession(
                    key, sess_options=opts, providers=providers
                )
            return self._MDX_SESSION_CACHE[key]

    def _try_audio_separator_pkg(
        self, audio: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
        """Optional fallback to python `audio-separator` package if installed in environment."""
        try:
            from audio_separator.separator import Separator  # type: ignore
        except ImportError:
            return None

        tmp_dir = Path(tempfile.mkdtemp(prefix="dubforge_audio_sep_"))
        try:
            in_wav = tmp_dir / "mix_in.wav"
            write_wav_pcm16(in_wav, audio, sample_rate)
            stems_dir = self.settings.models_dir / "stems"
            stems_dir.mkdir(parents=True, exist_ok=True)
            sep = Separator(
                model_file_dir=str(stems_dir),
                output_dir=str(tmp_dir),
                output_format="WAV",
            )
            sep.load_model(model_filename="UVR-MDX-NET-Voc_FT.onnx")
            files = sep.separate(str(in_wav))
            voc_file = next((tmp_dir / Path(f).name for f in files if "vocals" in str(f).lower()), None)
            inst_file = next((tmp_dir / Path(f).name for f in files if "instrumental" in str(f).lower()), None)
            if not voc_file or not voc_file.exists():
                return None
            voc_pcm, v_sr = read_wav_float32(voc_file)
            if v_sr != sample_rate:
                c0 = resample_mono(voc_pcm[:, 0], v_sr, sample_rate)
                c1 = resample_mono(voc_pcm[:, 1], v_sr, sample_rate) if voc_pcm.shape[1] > 1 else c0
                voc_pcm = np.stack([c0, c1], axis=1)
            n = min(audio.shape[0], voc_pcm.shape[0])
            stereo = np.repeat(audio[:n], 2, axis=1) if audio.shape[1] == 1 else audio[:n, :2]
            voc_stereo = np.repeat(voc_pcm[:n], 2, axis=1) if voc_pcm.shape[1] == 1 else voc_pcm[:n, :2]
            if inst_file and inst_file.exists():
                inst_pcm, i_sr = read_wav_float32(inst_file)
                if i_sr != sample_rate:
                    c0 = resample_mono(inst_pcm[:, 0], i_sr, sample_rate)
                    c1 = resample_mono(inst_pcm[:, 1], i_sr, sample_rate) if inst_pcm.shape[1] > 1 else c0
                    inst_pcm = np.stack([c0, c1], axis=1)
                residual = np.repeat(inst_pcm[:n], 2, axis=1) if inst_pcm.shape[1] == 1 else inst_pcm[:n, :2]
            else:
                residual = stereo - voc_stereo
            music, effects = self._split_residual_music_effects(residual, sample_rate)
            return voc_stereo, music, effects, "audio_separator:UVR-MDX-NET-Voc_FT.onnx"
        except Exception as exc:
            logger.debug("audio-separator package fallback skipped: %s", exc)
            return None
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _separate_stems_onnx(
        self, audio: np.ndarray, sample_rate: int, model_path: Path
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run neural MDX-Net STFT or time-domain ONNX vocal separation + residual HPSS split."""
        session = self._get_mdx_session(model_path)
        inp = session.get_inputs()[0]
        inp_shape = inp.shape

        # Normalize to stereo 44.1 kHz for trained UVR MDX-Net frequency bins
        target_sr = 44100 if len(inp_shape) == 4 else sample_rate
        if sample_rate != target_sr and audio.size > 0:
            c0 = resample_mono(audio[:, 0], sample_rate, target_sr)
            c1 = resample_mono(audio[:, 1], sample_rate, target_sr) if audio.shape[1] > 1 else c0
            work_stereo = np.stack([c0, c1], axis=1).astype(np.float32)
        else:
            work_stereo = (
                np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
            ).astype(np.float32)

        if len(inp_shape) == 4:
            # 4D MDX-Net STFT tensor: [batch, 4, dim_f, dim_t] (e.g. [batch, 4, 3072, 256])
            dim_f = int(inp_shape[2]) if isinstance(inp_shape[2], int) else 3072
            dim_t = int(inp_shape[3]) if isinstance(inp_shape[3], int) else 256
            n_fft = dim_f * 2
            n_bins = n_fft // 2 + 1
            hop = 1024
            win = np.hanning(n_fft).astype(np.float32)
            win2 = win * win
            pad_half = n_fft // 2
            chunk_samples = hop * (dim_t - 1)
            step = max(hop, chunk_samples // 2)

            total_len = work_stereo.shape[0]
            out_vocals = np.zeros((total_len, 2), dtype=np.float32)
            out_weights = np.zeros((total_len, 1), dtype=np.float32)
            overlap_win = np.hanning(chunk_samples).astype(np.float32)[:, np.newaxis]

            def _istft_segment(S: np.ndarray) -> np.ndarray:
                frames_t = np.fft.irfft(S.T, n=n_fft, axis=1).astype(np.float32) * win
                buf_len = (dim_t - 1) * hop + n_fft
                y = np.zeros(buf_len, dtype=np.float32)
                ws = np.zeros(buf_len, dtype=np.float32)
                for fi in range(dim_t):
                    pos = fi * hop
                    y[pos : pos + n_fft] += frames_t[fi]
                    ws[pos : pos + n_fft] += win2
                y = y / np.maximum(ws, 1e-8)
                return y[pad_half : pad_half + chunk_samples]

            for start in range(0, max(1, total_len), step):
                end = min(total_len, start + chunk_samples)
                seg = work_stereo[start:end]
                orig_len = seg.shape[0]
                if orig_len < chunk_samples:
                    seg = np.pad(seg, ((0, chunk_samples - orig_len), (0, 0)))

                padded = np.pad(seg, ((pad_half, pad_half), (0, 0)), mode="reflect")
                fl = (
                    np.lib.stride_tricks.sliding_window_view(padded[:, 0], n_fft)[::hop][:dim_t]
                    * win
                )
                fr = (
                    np.lib.stride_tricks.sliding_window_view(padded[:, 1], n_fft)[::hop][:dim_t]
                    * win
                )
                sl = np.fft.rfft(fl, axis=1).T[:dim_f, :]
                sr_spec = np.fft.rfft(fr, axis=1).T[:dim_f, :]
                x = np.stack([sl.real, sl.imag, sr_spec.real, sr_spec.imag], axis=0)[
                    np.newaxis, :, :, :
                ].astype(np.float32)
                pred = session.run(None, {inp.name: x})[0][0]

                cplx_l = np.zeros((n_bins, dim_t), dtype=np.complex64)
                cplx_r = np.zeros((n_bins, dim_t), dtype=np.complex64)
                cplx_l[:dim_f, :] = pred[0] + 1j * pred[1]
                cplx_r[:dim_f, :] = pred[2] + 1j * pred[3]
                voc_seg = np.stack([_istft_segment(cplx_l), _istft_segment(cplx_r)], axis=1)

                w_slice = overlap_win[:orig_len]
                # Keep full unity weights near boundaries when only 1 window covers edges
                if start == 0:
                    w_slice = np.maximum(w_slice, overlap_win[chunk_samples // 2 : chunk_samples // 2 + 1])
                out_vocals[start : start + orig_len] += voc_seg[:orig_len] * w_slice
                out_weights[start : start + orig_len] += w_slice
                if end >= total_len:
                    break

            dialogue_work = out_vocals / np.maximum(out_weights, 1e-6)
            if sample_rate != target_sr and audio.size > 0:
                n_orig = audio.shape[0]
                c0 = resample_mono(dialogue_work[:, 0], target_sr, sample_rate)[:n_orig]
                c1 = resample_mono(dialogue_work[:, 1], target_sr, sample_rate)[:n_orig]
                dialogue = np.stack([c0, c1], axis=1).astype(np.float32)
                stereo_orig = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
                if dialogue.shape[0] < n_orig:
                    dialogue = np.pad(dialogue, ((0, n_orig - dialogue.shape[0]), (0, 0)))
                residual = stereo_orig - dialogue
            else:
                dialogue = dialogue_work
                residual = work_stereo - dialogue
        elif len(inp_shape) == 3:
            win_samples = int(inp_shape[2]) if isinstance(inp_shape[2], int) else sample_rate * 6
            hop = max(win_samples // 2, 1)
            out_vocals = np.zeros_like(work_stereo)
            weights = np.zeros((work_stereo.shape[0], 1), dtype=np.float32)
            window = np.hanning(win_samples).astype(np.float32)[:, np.newaxis]

            for start in range(0, work_stereo.shape[0], hop):
                chunk = work_stereo[start : start + win_samples]
                orig_len = chunk.shape[0]
                if orig_len < win_samples:
                    chunk = np.pad(chunk, ((0, win_samples - orig_len), (0, 0)))
                x = chunk.T[np.newaxis, :, :].astype(np.float32)
                pred = session.run(None, {inp.name: x})[0][0].T
                out_vocals[start : start + orig_len] += pred[:orig_len] * window[:orig_len]
                weights[start : start + orig_len] += window[:orig_len]

            dialogue = out_vocals / np.maximum(weights, 1e-6)
            residual = work_stereo - dialogue
        else:
            raise ValueError(f"Unsupported ONNX stem tensor shape: {inp_shape}")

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
        orig_audio_wav: Path | None = None,
        video_path: Path | None = None,
    ) -> tuple[list[SegmentRecord], str]:
        """
        Run Stage 2 neural Silero VAD on clean `dialogue.wav`, YAMNet + dual-stem singing
        detection on full `orig_48k.wav` + stems, truncate speeches cleanly at song boundaries,
        split >4.0s speech blocks at hard video shot cuts, and snap onsets cleanly.
        """
        dlg_pcm, sr = read_wav_float32(dialogue_wav)
        mus_pcm, mus_sr = read_wav_float32(music_wav)
        sfx_pcm, sfx_sr = read_wav_float32(effects_wav)

        dlg_16k = resample_mono(to_mono(dlg_pcm), sr, 16000)
        mus_16k = resample_mono(to_mono(mus_pcm), mus_sr, 16000)
        sfx_16k = resample_mono(to_mono(sfx_pcm), sfx_sr, 16000)
        if orig_audio_wav is not None and orig_audio_wav.exists():
            orig_pcm, orig_sr = read_wav_float32(orig_audio_wav)
            orig_16k = resample_mono(to_mono(orig_pcm), orig_sr, 16000)
        else:
            n_min = min(len(dlg_16k), len(mus_16k), len(sfx_16k))
            orig_16k = np.clip(dlg_16k[:n_min] + mus_16k[:n_min] + sfx_16k[:n_min], -1.0, 1.0).astype(np.float32)
        total_dur = len(dlg_16k) / 16000.0

        # Tight neural Silero VAD (fallback: multi-band spectral flux + adaptive RMS) strictly on clean dialogue stem
        vad_intervals, vad_backend = detect_vad_intervals(
            dlg_16k,
            sample_rate=16000,
            silero_onnx_path=self.settings.model_path("silero_vad.onnx"),
            min_speech_sec=0.22,
            min_silence_sec=0.28,
            onset_threshold=0.35,
            speech_pad_sec=0.06,
        )

        yamnet_path = self.settings.model_path("yamnet.onnx")
        use_yamnet = yamnet_path.exists() and ort is not None
        classifier_backend = f"{vad_backend}+yamnet_onnx" if use_yamnet else f"{vad_backend}+acoustic_classifier"
        eff_yamnet = yamnet_path if use_yamnet else None

        # Classify sub-windows inside each active VAD interval using orig_48k for YAMNet + dual-stem acoustics
        raw_labeled: list[tuple[float, float, str, float, str | None]] = []
        for iv in vad_intervals:
            sub_segments = self._classify_interval(
                dlg_16k=dlg_16k,
                mus_16k=mus_16k,
                sfx_16k=sfx_16k,
                orig_16k=orig_16k,
                sr=16000,
                start_sec=iv.start_sec,
                end_sec=iv.end_sec,
                vad_conf=iv.confidence,
                yamnet_path=eff_yamnet,
            )
            raw_labeled.extend(sub_segments)

        # Dual-stem + orig_48k sustained singing detector catches songs fused onto trailing dialogue
        sustained_songs = self._detect_sustained_song_zones(
            dlg_16k=dlg_16k,
            mus_16k=mus_16k,
            orig_16k=orig_16k,
            sr=16000,
            total_dur=total_dur,
            yamnet_path=eff_yamnet,
        )
        raw_labeled.extend(sustained_songs)

        # Also scan non-VAD gaps for dominant music/action-SFX events & singing choruses
        gap_events = self._detect_non_vocal_events(
            dlg_16k, mus_16k, sfx_16k, orig_16k, 16000, vad_intervals, total_dur, yamnet_path=eff_yamnet
        )
        raw_labeled.extend(gap_events)
        raw_labeled.sort(key=lambda x: x[0])

        # Build impenetrable interior singing zones BEFORE post-SFX recovery so chorus bursts never break songs
        raw_labeled, locked_singing_zones = self._consolidate_singing_zones(
            raw_labeled, dlg_16k, mus_16k, orig_16k, 16000, eff_yamnet
        )
        raw_labeled = self._recover_post_sfx_dialogue(
            dlg_16k,
            sfx_16k,
            orig_16k,
            16000,
            raw_labeled,
            locked_singing_zones=locked_singing_zones,
            yamnet_path=eff_yamnet,
        )
        raw_labeled = self._split_rapid_gender_turns(dlg_16k, 16000, raw_labeled)
        merged = self._merge_adjacent_segments(raw_labeled)
        merged = self._trim_singing_boundary_forward(merged, dlg_16k, 16000, max_trim_sec=0.60)
        merged = self._enforce_impenetrable_singing_wall(
            merged, dlg_16k, mus_16k, orig_16k, 16000, eff_yamnet
        )
        if video_path is not None and video_path.exists():
            merged = self._split_long_speech_at_shot_cuts(
                merged, dlg_16k, 16000, video_path=video_path, chunk_start_sec=chunk_start_sec
            )
        merged = self._pad_dialogue_tails(merged, total_dur=total_dur, pad_sec=0.14)
        merged = self._snap_vocal_onsets(merged, dlg_16k, 16000)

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
        self._last_vad_backend = vad_backend
        return records, classifier_backend

    def _classify_interval(
        self,
        dlg_16k: np.ndarray,
        mus_16k: np.ndarray,
        sfx_16k: np.ndarray,
        orig_16k: np.ndarray,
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
                slice_audio(orig_16k, sr, start_sec, end_sec),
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
                slice_audio(orig_16k, sr, t, w_end),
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
        orig: np.ndarray,
        sr: int,
        vad_conf: float,
        yamnet_path: Path | None,
    ) -> tuple[str, float, str | None]:
        yamnet_probs: dict[str, float] | None = None
        if yamnet_path is not None and ort is not None:
            try:
                yamnet_probs = self._get_yamnet_probs(orig if orig.size >= 160 else dlg, sr, yamnet_path)
            except Exception as exc:
                logger.debug("YAMNet ONNX fallback triggered: %s", exc)

        dlg_rms = float(np.sqrt(np.mean(dlg * dlg) + 1e-12))
        mus_rms = float(np.sqrt(np.mean(mus * mus) + 1e-12))
        sfx_rms = float(np.sqrt(np.mean(sfx * sfx) + 1e-12))
        dlg_db = 20.0 * math.log10(max(dlg_rms, 1e-5))
        mus_db = 20.0 * math.log10(max(mus_rms, 1e-5))

        features = self._extract_vocal_acoustics(dlg, sr)
        singing_score = features["singing_score"]
        sfx_score = features["sfx_score"]

        if yamnet_probs is not None:
            speech_p = yamnet_probs["speech"]
            singing_p = yamnet_probs["singing"]
            music_p = yamnet_probs["music"]
            sfx_p = yamnet_probs["sfx"]
            if singing_p >= 0.35 or (singing_p >= 0.20 and singing_p >= speech_p * 0.70):
                return "singing", round(min(0.99, max(singing_p + 0.35, singing_score)), 3), "yamnet_singing"
            if singing_score >= 0.76 and (mus_db > -22.0 or music_p >= 0.25 or singing_p >= 0.08):
                return "singing", round(min(0.99, max(singing_score, singing_p + 0.30)), 3), "singing_detected"
            if music_p >= 0.55 and dlg_db > -26.0 and singing_score >= 0.50:
                return "singing", round(min(0.98, 0.55 * music_p + 0.45 * singing_score + 0.15), 3), "dual_stem_singing"
            if sfx_p >= 0.26 and sfx_p > speech_p * 1.1:
                return "sfx", round(min(0.99, sfx_p + 0.25), 3), "yamnet_action_sfx"
            if music_p >= 0.55 and dlg_db <= -26.0 and singing_score >= 0.44:
                return "music", round(min(0.99, music_p + 0.25), 3), "yamnet_music"
            if speech_p >= 0.22 and speech_p >= max(singing_p, sfx_p):
                if sfx_rms > dlg_rms * 1.25 and sfx_rms > 0.025:
                    return "sfx", 0.86, "action_sfx"
                return "dialogue", round(min(0.99, speech_p + 0.30), 3), None

        if sfx_rms > dlg_rms * 1.25 and sfx_rms > 0.025:
            return "sfx", 0.86, "action_sfx"

        # Music bleed dominance check
        if mus_rms > dlg_rms * 1.35 and singing_score > 0.48:
            return "music", round(min(0.98, 0.6 + 0.35 * singing_score), 3), "music_dominant"

        if sfx_score >= self.settings.sfx_lock_threshold and sfx_score > singing_score:
            return "sfx", round(sfx_score, 3), "action_sfx"

        if singing_score >= max(0.72, self.settings.singing_lock_threshold):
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
            "singing": [24, 25, 27, 29, 30, 249, 256, 257, 261],
            "music": [132, 133, 211, 262, 263, 265],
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
                    elif (
                        idx in (24, 25, 27, 29, 30, 31, 32, 249, 256, 257, 261)
                        or any(kw in name for kw in ("singing", "choir", "chant", "vocal music", "song"))
                    ) and "bowl" not in name and "bird" not in name and "whale" not in name:
                        singing_i.append(idx)
                    elif idx in (132, 133, 211, 262, 263, 265) or any(
                        kw in name for kw in ("musical instrument", "pop music", "soundtrack", "background music", "theme music", "music of ")
                    ):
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

    def _get_yamnet_probs(
        self, audio_16k: np.ndarray, sr: int, yamnet_path: Path
    ) -> dict[str, float]:
        session, idx_map = self._get_yamnet(yamnet_path)
        inp = session.get_inputs()[0]
        wav = audio_16k.astype(np.float32)
        if len(wav) < int(0.96 * sr):
            wav = np.pad(wav, (0, int(0.96 * sr) - len(wav)))
        scores = session.run(None, {inp.name: wav})[0]
        mean_scores = np.mean(scores, axis=0) if scores.ndim == 2 else scores
        return {
            "speech": float(np.max(mean_scores[idx_map["speech"]])),
            "singing": float(np.max(mean_scores[idx_map["singing"]])),
            "music": float(np.max(mean_scores[idx_map["music"]])),
            "sfx": float(np.max(mean_scores[idx_map["sfx"]])),
        }

    def _classify_with_yamnet_onnx(
        self, audio_16k: np.ndarray, sr: int, yamnet_path: Path
    ) -> tuple[str, float, str | None] | None:
        probs = self._get_yamnet_probs(audio_16k, sr, yamnet_path)
        speech_p = probs["speech"]
        singing_p = probs["singing"]
        music_p = probs["music"]
        sfx_p = probs["sfx"]

        if singing_p >= 0.20 and singing_p >= speech_p * 0.70:
            return "singing", round(min(0.99, singing_p + 0.35), 3), "yamnet_singing"
        if sfx_p >= 0.26 and sfx_p > speech_p * 1.1:
            return "sfx", round(min(0.99, sfx_p + 0.25), 3), "yamnet_action_sfx"
        if music_p >= 0.30 and music_p > speech_p * 1.2:
            return "music", round(min(0.99, music_p + 0.25), 3), "yamnet_music"
        if speech_p >= 0.22 and speech_p >= max(singing_p, sfx_p):
            return "dialogue", round(min(0.99, speech_p + 0.30), 3), None
        return None

    def _singing_or_music_vocal_prob(
        self,
        dlg_16k: np.ndarray,
        sr: int,
        yamnet_path: Path | None,
        orig_16k: np.ndarray | None = None,
    ) -> float:
        """Combined orig-audio YAMNet + stem vocal harmonic probability that audio is singing/music-vocals."""
        feat_score = self._extract_vocal_acoustics(dlg_16k, sr)["singing_score"]
        ym_audio = orig_16k if (orig_16k is not None and orig_16k.size >= 160) else dlg_16k
        if yamnet_path is not None and yamnet_path.exists() and ort is not None:
            try:
                p = self._get_yamnet_probs(ym_audio, sr, yamnet_path)
                ym_prob = max(p["singing"], 0.85 * p["singing"] + 0.30 * p["music"])
                return round(float(min(0.99, max(feat_score, ym_prob + 0.25 if ym_prob >= 0.15 else feat_score))), 3)
            except Exception:
                pass
        return round(float(feat_score), 3)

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

    def _detect_sustained_song_zones(
        self,
        dlg_16k: np.ndarray,
        mus_16k: np.ndarray,
        orig_16k: np.ndarray,
        sr: int,
        total_dur: float,
        yamnet_path: Path | None = None,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        Dual-Stem Sustained Singing Detector combining:
        (a) full-mix orig_48k.wav YAMNet singing (>=0.35) or music (>=0.55 with >-26dBFS vocals >=2.2s), and
        (b) clean stage1_dialogue.wav sustained pitch-plateau runs (>=2.2s) + stage1_music.wav energy.
        Catches closing film songs even when attached directly after dialogue cues.
        """
        if total_dur < 2.2 or dlg_16k.size < int(2.0 * sr):
            return []

        win_sec = 0.90
        hop_sec = 0.25
        # Track (start, end, strong, soft, ac_sg, ym_sg, ym_mu, m_db)
        records: list[tuple[float, float, float, float, float, float, float, float]] = []
        t = 0.0
        while t + 0.65 <= total_dur:
            w_e = min(total_dur, t + win_sec)
            d_sl = slice_audio(dlg_16k, sr, t, w_e)
            m_sl = slice_audio(mus_16k, sr, t, w_e)
            o_sl = slice_audio(orig_16k, sr, t, w_e)
            d_rms = float(np.sqrt(np.mean(d_sl * d_sl) + 1e-12))
            m_rms = float(np.sqrt(np.mean(m_sl * m_sl) + 1e-12))
            d_db = 20.0 * math.log10(max(d_rms, 1e-5))
            m_db = 20.0 * math.log10(max(m_rms, 1e-5))
            ac_sg = self._extract_vocal_acoustics(d_sl, sr)["singing_score"] if d_db > -30.0 else 0.0
            ym_sg, ym_mu = 0.0, 0.0
            if yamnet_path is not None and ort is not None and (d_db > -28.0 or m_db > -26.0):
                try:
                    yp = self._get_yamnet_probs(o_sl, sr, yamnet_path)
                    ym_sg = yp["singing"]
                    ym_mu = yp["music"]
                except Exception:
                    pass

            strong_hit = (
                ym_sg >= 0.35
                or (ym_mu >= 0.55 and d_db > -24.0 and ac_sg >= 0.50)
                or (d_db > -26.0 and m_db > -22.0 and ac_sg >= 0.50)
                or (d_db > -26.0 and ac_sg >= 0.50)
            )
            soft_hit = strong_hit or (d_db > -26.0 and (ac_sg >= 0.36 or (ym_mu >= 0.25 and ac_sg >= 0.32)))
            records.append((t, w_e, 1.0 if strong_hit else 0.0, 1.0 if soft_hit else 0.0, ac_sg, ym_sg, ym_mu, m_db))
            if w_e >= total_dur:
                break
            t += hop_sec

        if len(records) < 4:
            return []

        # Merge contiguous runs allowing up to 2 soft chorus frames (<=0.75s) inside a sustained chorus
        n = len(records)
        in_run = [False] * n
        for i in range(n):
            if records[i][2] > 0.5:
                in_run[i] = True
            elif records[i][3] > 0.5:
                has_left = any(records[k][2] > 0.5 for k in range(max(0, i - 2), i))
                has_right = any(records[k][2] > 0.5 for k in range(i + 1, min(n, i + 3)))
                if has_left and has_right:
                    in_run[i] = True

        # Phase 1: collect raw qualifying song runs
        raw_zones: list[tuple[float, float, float, float, float]] = []
        i = 0
        while i < n:
            if not in_run[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and (
                in_run[j + 1]
                or (j + 2 < n and records[j + 1][3] > 0.5 and in_run[j + 2])
                or (j + 3 < n and records[j + 1][3] > 0.5 and records[j + 2][3] > 0.5 and in_run[j + 3])
            ):
                j += 1

            # Include trailing chorus cadence (ym_mu >= 0.25 or ac_sg >= 0.36) before checking run gates
            ext_idx = j
            while ext_idx + 1 < n and records[ext_idx + 1][3] > 0.5 and (records[ext_idx + 1][0] - records[ext_idx][1]) <= 0.60:
                ext_idx += 1

            run = records[i : ext_idx + 1]
            run_s = run[0][0]
            run_e = run[-1][1]
            run_dur = run_e - run_s
            ac_vals = [r[4] for r in run]
            mean_ac = float(np.mean(ac_vals))
            peak_ac = float(np.max(ac_vals))
            n_high_peaks = sum(1 for v in ac_vals if v >= 0.65)
            max_ym_sg = float(np.max([r[5] for r in run]))
            n_ym_mu_dual = sum(1 for r in run if r[6] >= 0.55 and r[4] >= 0.50)
            n_m_db_dual = sum(1 for r in run if r[7] > -22.0 and r[4] >= 0.50)
            strong_frac = float(np.mean([r[2] for r in run]))

            qualifies = (
                (run_dur >= 1.5 and max_ym_sg >= 0.35)
                or (run_dur >= 2.2 and n_ym_mu_dual >= 3 and mean_ac >= 0.55 and strong_frac >= 0.65)
                or (run_dur >= 2.2 and n_m_db_dual >= 3 and mean_ac >= 0.55 and strong_frac >= 0.65)
                or (run_dur >= 2.4 and mean_ac >= 0.66 and peak_ac >= 0.72 and strong_frac >= 0.72)
                or (run_dur >= 3.6 and mean_ac >= 0.54 and n_high_peaks >= 3)
            )
            if qualifies:
                # Snap song start forward past low-singing dialogue tail so lawyer cue isn't clipped early
                refined_s = run_s
                probe = max(0.0, run_s - 0.10)
                limit = min(run_e - 1.2, run_s + 0.60)
                while probe + 0.45 <= limit:
                    psl = slice_audio(dlg_16k, sr, probe, probe + 0.45)
                    p_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(psl * psl) + 1e-12)), 1e-5))
                    p_sg = self._extract_vocal_acoustics(psl, sr)["singing_score"] if p_db > -28.0 else 0.0
                    if p_sg >= 0.48:
                        refined_s = probe
                        break
                    probe += 0.10
                conf = round(float(np.clip(max(mean_ac + 0.28, max_ym_sg + 0.35, 0.80), 0.70, 0.99)), 3)
                raw_zones.append((round(refined_s, 3), round(run_e, 3), conf, mean_ac, max_ym_sg))
            i = ext_idx + 1

        # Fuse two song runs separated by <= 1.2s internal breath/cadence gap inside one song
        zones: list[tuple[float, float, str, float, str | None]] = []
        for zs, ze, zconf, _, _ in raw_zones:
            if zones and (zs - zones[-1][1]) <= 1.25:
                ps, pe, _, pconf, _ = zones[-1]
                zones[-1] = (ps, max(pe, ze), "singing", max(pconf, zconf), "dual_stem_singing")
            else:
                zones.append((zs, ze, "singing", zconf, "dual_stem_singing"))
        return zones

    def _detect_non_vocal_events(
        self,
        dlg_16k: np.ndarray,
        mus_16k: np.ndarray,
        sfx_16k: np.ndarray,
        orig_16k: np.ndarray,
        sr: int,
        vad_intervals: list[Any],
        total_dur: float,
        yamnet_path: Path | None = None,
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
                    sub_orig = slice_audio(orig_16k, sr, cur, sub_e)
                    if float(np.sqrt(np.mean(sub_dlg * sub_dlg) + 1e-12)) > 0.045:
                        s_prob = self._singing_or_music_vocal_prob(sub_dlg, sr, yamnet_path, orig_16k=sub_orig)
                        if s_prob >= self.settings.singing_lock_threshold:
                            events.append(
                                (cur, sub_e, "singing", round(s_prob, 3), "singing_detected")
                            )
                        elif float(np.sqrt(np.mean(sub_mus * sub_mus) + 1e-12)) > 0.015:
                            events.append((cur, sub_e, "music", 0.88, "music_bed"))
                    elif float(np.sqrt(np.mean(sub_mus * sub_mus) + 1e-12)) > 0.015:
                        events.append((cur, sub_e, "music", 0.88, "music_bed"))
                    cur = sub_e
            elif mus_rms > 0.015 or dlg_rms > 0.02:
                events.append((g_s, g_e, "music", 0.88, "music_bed"))
        return events

    def _consolidate_singing_zones(
        self,
        segments: list[tuple[float, float, str, float, str | None]],
        dlg_16k: np.ndarray,
        mus_16k: np.ndarray,
        orig_16k: np.ndarray,
        sr: int,
        yamnet_path: Path | None,
    ) -> tuple[list[tuple[float, float, str, float, str | None]], list[tuple[float, float, float]]]:
        """
        Build contiguous locked singing zones (`zones`) and truncate overlapping dialogue blocks
        cleanly AT the song boundary (preserving pre-song dialogue >= 0.35s while locking songs).
        """
        # Drop isolated short (<1.5s) singing slivers not validated by orig YAMNet or adjacent sustained zones
        merged_sing_bounds: list[tuple[float, float]] = []
        for s_t, e_t, stype, _, reason in sorted(segments, key=lambda x: x[0]):
            if stype != "singing":
                continue
            if merged_sing_bounds and float(s_t) <= merged_sing_bounds[-1][1] + 0.85:
                merged_sing_bounds[-1] = (merged_sing_bounds[-1][0], max(merged_sing_bounds[-1][1], float(e_t)))
            else:
                merged_sing_bounds.append((float(s_t), float(e_t)))
        sustained_bounds = [(a, b) for a, b in merged_sing_bounds if (b - a) >= 1.6]

        cleaned_segments: list[tuple[float, float, str, float, str | None]] = []
        for s_t, e_t, stype, conf, reason in segments:
            if stype == "singing":
                in_sust = any(min(float(e_t), b) - max(float(s_t), a) > 0.0 for a, b in sustained_bounds)
                if not in_sust and (float(e_t) - float(s_t)) < 1.5 and reason != "yamnet_singing":
                    cleaned_segments.append((s_t, e_t, "dialogue", min(0.85, float(conf)), None))
                    continue
            cleaned_segments.append((s_t, e_t, stype, conf, reason))
        segments = cleaned_segments

        sing_idxs = [i for i, item in enumerate(segments) if item[2] == "singing"]
        if not sing_idxs:
            return segments, []

        mutable = [list(x) for x in segments]
        # Walk gaps between consecutive singing anchors; seal interior pockets inside active choruses
        for pos in range(len(sing_idxs) - 1):
            i0 = sing_idxs[pos]
            i1 = sing_idxs[pos + 1]
            span_start = float(mutable[i0][1])
            span_end = float(mutable[i1][0])
            gap_dur = span_end - span_start
            if gap_dur <= 0.45:
                for mid_i in range(i0 + 1, i1):
                    mutable[mid_i][2] = "singing"
                    mutable[mid_i][3] = max(float(mutable[mid_i][3]), self.settings.singing_lock_threshold)
                    mutable[mid_i][4] = "singing_detected"
            elif gap_dur <= 3.60:
                mid_types = {str(mutable[mid_i][2]) for mid_i in range(i0 + 1, i1)}
                sl_dlg = slice_audio(dlg_16k, sr, span_start, span_end)
                sl_mus = slice_audio(mus_16k, sr, span_start, span_end)
                sl_orig = slice_audio(orig_16k, sr, span_start, span_end)
                mus_rms = float(np.sqrt(np.mean(sl_mus * sl_mus) + 1e-12))
                s_prob = self._singing_or_music_vocal_prob(sl_dlg, sr, yamnet_path, orig_16k=sl_orig)
                # Interior bursts (sfx/music or high-energy/music chorus segments) belong to the song wall
                interior_non_dialogue = mid_types.issubset({"music", "sfx", "singing"})
                if interior_non_dialogue or s_prob >= 0.36 or mus_rms >= 0.028:
                    for mid_i in range(i0 + 1, i1):
                        mutable[mid_i][2] = "singing"
                        mutable[mid_i][3] = round(max(float(mutable[mid_i][3]), s_prob, 0.72), 3)
                        mutable[mid_i][4] = "singing_detected"

        # Build sorted merged singing zone intervals [(start, end, max_prob)]
        raw_zones = sorted(
            [(float(x[0]), float(x[1]), float(x[3])) for x in mutable if x[2] == "singing"],
            key=lambda z: z[0],
        )
        zones: list[tuple[float, float, float]] = []
        for zs, ze, zp in raw_zones:
            if zones and zs <= zones[-1][1] + 0.45:
                pz_s, pz_e, pz_p = zones[-1]
                zones[-1] = (pz_s, max(pz_e, ze), max(pz_p, zp))
            else:
                zones.append((zs, ze, zp))

        # Subtract sealed singing zones from overlapping segments: NEVER drop valid pre-song dialogue (>=0.35s)
        healed: list[tuple[float, float, str, float, str | None]] = []
        for zs, ze, zp in zones:
            healed.append((round(zs, 3), round(ze, 3), "singing", round(zp, 3), "singing_detected"))

        for s_t, e_t, stype, conf, reason in mutable:
            if stype == "singing":
                continue
            rem_pieces: list[tuple[float, float]] = [(float(s_t), float(e_t))]
            for zs, ze, _ in zones:
                next_pieces: list[tuple[float, float]] = []
                for ps, pe in rem_pieces:
                    if pe <= zs or ps >= ze:
                        next_pieces.append((ps, pe))
                    else:
                        if zs - ps >= 0.35:
                            next_pieces.append((ps, zs))
                        if pe - ze >= 0.35:
                            next_pieces.append((ze, pe))
                rem_pieces = next_pieces
            for ps, pe in rem_pieces:
                if pe - ps >= 0.22:
                    healed.append((round(ps, 3), round(pe, 3), stype, float(conf), reason))

        healed.sort(key=lambda x: (x[0], 0 if x[2] == "dialogue" else 1))
        return healed, zones

    def _recover_post_sfx_dialogue(
        self,
        dlg_16k: np.ndarray,
        sfx_16k: np.ndarray,
        orig_16k: np.ndarray,
        sr: int,
        segments: list[tuple[float, float, str, float, str | None]],
        locked_singing_zones: list[tuple[float, float, float]] | None = None,
        yamnet_path: Path | None = None,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        After sudden loud SFX bursts (e.g. thunder/impacts at 0:50-0:51), re-scan any following
        gap/music segment up to +4.5s on isolated dialogue.wav with relaxed threshold so calm
        post-SFX/pre-song lines (e.g. 0:52-0:55) are recovered reliably as `dialogue`.
        Strictly rejects candidates inside or overlapping locked singing zones (>= 0.20) or
        windows with YAMNet singing/music-vocal probability >= 0.55.
        """
        zones = locked_singing_zones or [
            (float(s_t), float(e_t), float(conf))
            for s_t, e_t, stype, conf, _ in segments
            if stype == "singing"
        ]
        out: list[tuple[float, float, str, float, str | None]] = []
        sfx_end_limit = -1.0
        for s_t, e_t, stype, conf, reason in segments:
            if stype == "sfx":
                sfx_end_limit = max(sfx_end_limit, e_t + 4.5)
                out.append((s_t, e_t, stype, conf, reason))
                continue
            if stype in ("music",) and s_t <= sfx_end_limit and (e_t - s_t) >= 0.45:
                sub_dlg = slice_audio(dlg_16k, sr, s_t, e_t)
                sub_sfx = slice_audio(sfx_16k, sr, s_t, e_t)
                sub_orig = slice_audio(orig_16k, sr, s_t, e_t)
                d_rms = float(np.sqrt(np.mean(sub_dlg * sub_dlg) + 1e-12))
                x_rms = float(np.sqrt(np.mean(sub_sfx * sub_sfx) + 1e-12))
                if d_rms >= 0.016 and d_rms >= x_rms * 0.85:
                    sing_prob_outer = self._singing_or_music_vocal_prob(sub_dlg, sr, yamnet_path, orig_16k=sub_orig)
                    if sing_prob_outer < self.settings.singing_lock_threshold:
                        # Localized lower-hysteresis DSP scan on isolated dialogue stem
                        sub_ivs, _ = detect_vad_intervals(
                            sub_dlg,
                            sample_rate=sr,
                            silero_onnx_path=None,
                            min_speech_sec=0.22,
                            min_silence_sec=0.22,
                            onset_threshold=0.26,
                            speech_pad_sec=0.04,
                        )
                        if sub_ivs:
                            cur = s_t
                            accepted_any = False
                            for siv in sub_ivs:
                                ds = round(s_t + siv.start_sec, 3)
                                de = round(s_t + siv.end_sec, 3)
                                cand_dur = max(0.05, de - ds)
                                # Guard 1: reject >= 0.20 overlap with any locked singing zone
                                zone_ov = max(
                                    (max(0.0, min(de, ze) - max(ds, zs)) / cand_dur for zs, ze, _ in zones),
                                    default=0.0,
                                )
                                if zone_ov >= 0.20:
                                    continue
                                # Guard 2: reject if YAMNet singing/music-vocal probability >= 0.55
                                cand_sl = slice_audio(dlg_16k, sr, ds, de)
                                cand_orig = slice_audio(orig_16k, sr, ds, de)
                                if self._singing_or_music_vocal_prob(cand_sl, sr, yamnet_path, orig_16k=cand_orig) >= 0.55:
                                    continue
                                accepted_any = True
                                if ds - cur >= 0.25:
                                    out.append((cur, ds, "music", conf, reason))
                                out.append((ds, de, "dialogue", max(0.70, siv.confidence), None))
                                cur = de
                            if accepted_any:
                                if e_t - cur >= 0.25:
                                    out.append((cur, e_t, "music", conf, reason))
                                continue
            out.append((s_t, e_t, stype, conf, reason))
        return out

    def _split_rapid_gender_turns(
        self,
        dlg_16k: np.ndarray,
        sr: int,
        segments: list[tuple[float, float, str, float, str | None]],
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        Guard against rapid <1.5s back-and-forth exchanges (e.g., 0:09 female -> 0:10 male)
        merging inside a single VAD island: split long dialogue segments at formant/gender transitions.
        """
        out: list[tuple[float, float, str, float, str | None]] = []
        win_sec = 0.65
        hop_sec = 0.30
        for s_t, e_t, stype, conf, reason in segments:
            if stype != "dialogue" or (e_t - s_t) < 1.35:
                out.append((s_t, e_t, stype, conf, reason))
                continue

            sub_tags: list[tuple[float, float, str, float, float]] = []
            t = s_t
            while t + 0.45 <= e_t:
                w_e = min(e_t, t + win_sec)
                sl = slice_audio(dlg_16k, sr, t, w_e)
                if len(sl) >= int(0.30 * sr) and float(np.sqrt(np.mean(sl * sl) + 1e-12)) >= 0.012:
                    g, g_conf, _, vtl = analyze_gender_and_formants(sl, sr)
                    sub_tags.append((t, w_e, g, g_conf, vtl))
                if w_e >= e_t:
                    break
                t += hop_sec

            split_points: list[float] = [s_t]
            if len(sub_tags) >= 2:
                prev_t0, prev_t1, prev_g, prev_c, prev_vtl = sub_tags[0]
                for cur_t0, cur_t1, cur_g, cur_c, cur_vtl in sub_tags[1:]:
                    gender_flip = (cur_g != prev_g and prev_c >= 0.62 and cur_c >= 0.62)
                    vtl_jump = abs(cur_vtl - prev_vtl) >= 340.0
                    if (gender_flip or vtl_jump) and (cur_t0 - split_points[-1]) >= 0.55 and (e_t - cur_t0) >= 0.45:
                        # Find local minimum RMS boundary between prev_t0 and cur_t1
                        mid_s = max(split_points[-1] + 0.35, prev_t0 + 0.20)
                        mid_e = min(e_t - 0.35, cur_t1 - 0.15)
                        if mid_e > mid_s + 0.08:
                            cand_sl = slice_audio(dlg_16k, sr, mid_s, mid_e)
                            hop_m = max(1, int(0.02 * sr))
                            n_b = max(1, len(cand_sl) // hop_m)
                            trimmed = cand_sl[: n_b * hop_m].reshape(n_b, hop_m)
                            b_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
                            best_b = int(np.argmin(b_rms))
                            split_t = round(mid_s + (best_b + 0.5) * (hop_m / float(sr)), 3)
                        else:
                            split_t = round(0.5 * (prev_t1 + cur_t0), 3)
                        if split_t - split_points[-1] >= 0.45 and e_t - split_t >= 0.40:
                            split_points.append(split_t)
                    prev_t0, prev_t1, prev_g, prev_c, prev_vtl = cur_t0, cur_t1, cur_g, cur_c, cur_vtl

            split_points.append(e_t)
            for idx in range(len(split_points) - 1):
                p0, p1 = split_points[idx], split_points[idx + 1]
                if p1 - p0 >= 0.20:
                    out.append((round(p0, 3), round(p1, 3), stype, conf, reason))
        return out

    def _trim_singing_boundary_forward(
        self,
        segments: list[tuple[float, float, str, float, str | None]],
        dlg_16k: np.ndarray,
        sr: int,
        max_trim_sec: float = 0.60,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        Trim ONLY up to max_trim_sec (0.60s) off the leading start boundary of a singing zone
        when an immediately preceding dialogue cue ends right as the song begins (protecting
        0:52-0:55 speech before 0:55.5 title song). Never cuts/splits the singing interior
        [start + 0.60s, end].
        """
        if len(segments) <= 1:
            return segments
        cap = min(0.60, max(0.0, float(max_trim_sec)))
        mutable = [list(x) for x in segments]
        for idx in range(len(mutable) - 1):
            cur = mutable[idx]
            nxt = mutable[idx + 1]
            if cur[2] == "dialogue" and nxt[2] == "singing":
                n_s = float(nxt[0])
                n_e = float(nxt[1])
                c_e = float(cur[1])
                # Only probe leading boundary if speech ends immediately adjacent (<= 0.35s)
                if (n_s - c_e) <= 0.35 and (n_e - n_s) > 0.70:
                    shift_to = n_s
                    probe = n_s
                    limit_probe = min(n_e - 0.35, n_s + cap)
                    while probe + 0.30 <= limit_probe and (probe - n_s) < cap:
                        head_sl = slice_audio(dlg_16k, sr, probe, probe + 0.30)
                        feat = self._extract_vocal_acoustics(head_sl, sr)
                        if feat["singing_score"] >= self.settings.singing_lock_threshold * 0.85:
                            break
                        shift_to = min(limit_probe, probe + 0.20)
                        probe += 0.20
                    if shift_to > n_s + 0.04:
                        nxt[0] = round(min(n_s + cap, min(n_e - 0.35, shift_to)), 3)
                        if float(nxt[0]) - float(cur[1]) <= 0.25 and float(cur[1]) < float(nxt[0]):
                            cur[1] = round(min(float(nxt[0]), float(cur[1]) + min(0.14, float(nxt[0]) - float(cur[1]))), 3)
                if float(nxt[0]) < float(cur[1]):
                    cur[1] = round(float(nxt[0]), 3)
        return [
            (round(float(x[0]), 3), round(float(x[1]), 3), str(x[2]), float(x[3]), x[4])
            for x in mutable
            if float(x[1]) > float(x[0]) + 0.05
        ]

    def _enforce_impenetrable_singing_wall(
        self,
        segments: list[tuple[float, float, str, float, str | None]],
        dlg_16k: np.ndarray,
        mus_16k: np.ndarray,
        orig_16k: np.ndarray,
        sr: int,
        yamnet_path: Path | None,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        Seal singing interiors unconditionally while truncating any overlapping dialogue cleanly
        right at the song boundary (`>= 0.35s` non-song dialogue outside the song stays SPEECH).
        """
        sealed, zones = self._consolidate_singing_zones(segments, dlg_16k, mus_16k, orig_16k, sr, yamnet_path)
        return self._merge_adjacent_segments(sealed) if zones else sealed

    @staticmethod
    def _split_long_speech_at_shot_cuts(
        segments: list[tuple[float, float, str, float, str | None]],
        dlg_16k: np.ndarray,
        sr: int,
        video_path: Path,
        chunk_start_sec: float = 0.0,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        Split long (>4.0s) speech blocks at hard video shot cuts (HSV histogram correlation < 0.55)
        aligned to the lowest 40ms RMS dip in stage1_dialogue.wav (+-0.35s, dip >= 8 dB below speech peaks).
        """
        if not video_path.exists():
            return segments
        try:
            import cv2  # type: ignore
        except ImportError:
            return segments

        long_indices = [
            idx
            for idx, (s_t, e_t, stype, _, _) in enumerate(segments)
            if stype == "dialogue" and (float(e_t) - float(s_t)) > 4.0
        ]
        if not long_indices:
            return segments

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return segments

        hop_ms = int(round(0.020 * sr))
        win_40ms = int(round(0.040 * sr))
        out: list[tuple[float, float, str, float, str | None]] = []
        try:
            for s_t, e_t, stype, conf, reason in segments:
                s_f, e_f = float(s_t), float(e_t)
                if stype != "dialogue" or (e_f - s_f) <= 4.0:
                    out.append((s_t, e_t, stype, conf, reason))
                    continue

                scan_a = s_f + 0.50
                scan_b = e_f - 0.50
                if scan_b <= scan_a + 0.25:
                    out.append((s_t, e_t, stype, conf, reason))
                    continue

                prev_hist = None
                cut_candidates: list[tuple[float, float]] = []
                t_sample = scan_a
                while t_sample <= scan_b:
                    abs_ms = max(0.0, (chunk_start_sec + t_sample) * 1000.0)
                    cap.set(cv2.CAP_PROP_POS_MSEC, abs_ms)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        t_sample += 0.12
                        continue
                    small = cv2.resize(frame, (160, 90))
                    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
                    cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)
                    if prev_hist is not None:
                        corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                        if corr < 0.55:
                            if not cut_candidates or (t_sample - cut_candidates[-1][0]) >= 1.0:
                                cut_candidates.append((t_sample, corr))
                            elif corr < cut_candidates[-1][1]:
                                cut_candidates[-1] = (t_sample, corr)
                    prev_hist = hist
                    t_sample += 0.12

                split_points: list[float] = [s_f]
                for cut_t, _ in cut_candidates:
                    w_a = max(split_points[-1] + 0.45, cut_t - 0.35)
                    w_b = min(e_f - 0.45, cut_t + 0.35)
                    if w_b <= w_a + 0.06:
                        continue
                    sl_win = slice_audio(dlg_16k, sr, w_a, w_b)
                    if len(sl_win) < win_40ms:
                        continue
                    n_f = 1 + (len(sl_win) - win_40ms) // hop_ms
                    frames = np.lib.stride_tricks.sliding_window_view(sl_win, win_40ms)[::hop_ms][:n_f]
                    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12) + 1e-9)
                    best_i = int(np.argmin(rms_db))
                    dip_db = float(rms_db[best_i])
                    split_t = round(w_a + best_i * 0.020 + 0.020, 3)

                    # Measure surrounding speech peaks on both sides of the cut
                    l_sl = slice_audio(dlg_16k, sr, max(split_points[-1], cut_t - 1.2), max(split_points[-1] + 0.1, cut_t - 0.12))
                    r_sl = slice_audio(dlg_16k, sr, min(e_f - 0.1, cut_t + 0.12), min(e_f, cut_t + 1.2))
                    peaks_db: list[float] = []
                    for side_sl in (l_sl, r_sl):
                        if len(side_sl) >= win_40ms:
                            nf_s = 1 + (len(side_sl) - win_40ms) // hop_ms
                            fs = np.lib.stride_tricks.sliding_window_view(side_sl, win_40ms)[::hop_ms][:nf_s]
                            rdb = 20.0 * np.log10(np.sqrt(np.mean(fs * fs, axis=1) + 1e-12) + 1e-9)
                            peaks_db.append(float(np.percentile(rdb, 90)))
                    if len(peaks_db) == 2 and (min(peaks_db) - dip_db) >= 8.0:
                        if split_t - split_points[-1] >= 0.45 and (e_f - split_t) >= 0.45:
                            split_points.append(split_t)

                split_points.append(e_f)
                if len(split_points) == 2:
                    out.append((s_t, e_t, stype, conf, reason))
                else:
                    for idx in range(len(split_points) - 1):
                        p0 = split_points[idx]
                        p1 = split_points[idx + 1]
                        sp_s = p0 if idx == 0 else min(p1 - 0.15, p0 + 0.02)
                        sp_e = p1 if idx + 1 == len(split_points) - 1 else max(sp_s + 0.15, p1 - 0.02)
                        if sp_e - sp_s >= 0.22:
                            out.append((round(sp_s, 3), round(sp_e, 3), stype, conf, reason))
        finally:
            cap.release()
        return out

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

    @staticmethod
    def _pad_dialogue_tails(
        segments: list[tuple[float, float, str, float, str | None]],
        total_dur: float,
        pad_sec: float = 0.14,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """Extend ONLY trailing speech tails (never pre-onset start) so trailing syllables never clip."""
        if not segments or pad_sec <= 0.0:
            return segments
        mutable = [list(item) for item in segments]
        for idx, cur in enumerate(mutable):
            if cur[2] != "dialogue":
                continue
            new_e = min(total_dur, float(cur[1]) + pad_sec)
            if idx + 1 < len(mutable):
                nxt = mutable[idx + 1]
                if nxt[2] in ("dialogue", "singing"):
                    new_e = min(new_e, float(nxt[0]))
                else:
                    nxt_len = float(nxt[1]) - float(nxt[0])
                    if new_e > float(nxt[0]):
                        trim = min(pad_sec, max(0.0, nxt_len - 0.12))
                        nxt[0] = min(float(nxt[1]), float(nxt[0]) + trim)
                        new_e = min(new_e, float(nxt[0]))
            cur[1] = round(max(float(cur[0]), new_e), 3)

        return [
            (round(float(s[0]), 3), round(float(s[1]), 3), str(s[2]), float(s[3]), s[4])
            for s in mutable
            if float(s[1]) - float(s[0]) >= 0.08
        ]

    @staticmethod
    def _snap_vocal_onsets(
        segments: list[tuple[float, float, str, float, str | None]],
        dlg_16k: np.ndarray,
        sr: int,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        Zero-lag vocal onset snapping on stage1_dialogue.wav (10ms frames):
        scans backward up to 120ms and trims leading silence padding to locate the exact
        first frame where vocal energy crosses max(peak_db - 30 dB, -42 dBFS), staying
        cleanly after any previous segment or locked singing zone.
        """
        if not segments or dlg_16k.size == 0:
            return segments
        mutable = [list(item) for item in segments]
        hop = max(1, int(round(0.010 * sr)))  # 10ms frame step
        total_dur = len(dlg_16k) / float(sr)

        for idx, cur in enumerate(mutable):
            if cur[2] != "dialogue":
                continue
            orig_s = float(cur[0])
            orig_e = float(cur[1])
            if orig_e - orig_s < 0.15:
                continue

            min_allowed_s = 0.0
            if idx > 0:
                prev = mutable[idx - 1]
                if prev[2] in ("dialogue", "singing"):
                    min_allowed_s = max(0.0, float(prev[1]))
                else:
                    min_allowed_s = max(0.0, float(prev[0]) + 0.05)

            scan_s = max(min_allowed_s, max(0.0, orig_s - 0.12))
            scan_e = min(total_dur, orig_e)
            seg_sl = slice_audio(dlg_16k, sr, orig_s, scan_e)
            if seg_sl.size < hop:
                continue
            seg_peak = float(np.max(np.abs(seg_sl)))
            if seg_peak < 1e-4:
                continue
            peak_db = 20.0 * math.log10(seg_peak + 1e-9)
            thresh_db = max(peak_db - 30.0, -42.0)

            search_limit_e = min(scan_e - 0.10, orig_s + 0.25)
            if search_limit_e <= scan_s + 0.02:
                continue
            win_sl = slice_audio(dlg_16k, sr, scan_s, search_limit_e)
            n_f = len(win_sl) // hop
            if n_f < 2:
                continue
            frames = win_sl[: n_f * hop].reshape(n_f, hop)
            frm_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            frm_db = 20.0 * np.log10(frm_rms + 1e-9)

            above = frm_db >= thresh_db
            onset_idx: int | None = None
            for fi in range(len(above)):
                if above[fi] and (fi + 1 >= len(above) or above[fi + 1] or frm_db[fi] >= thresh_db + 3.0):
                    onset_idx = fi
                    break
            if onset_idx is not None:
                snapped_s = round(min(scan_e - 0.15, scan_s + onset_idx * 0.010), 3)
                snapped_s = max(min_allowed_s, snapped_s)
                if idx > 0 and mutable[idx - 1][2] not in ("dialogue", "singing") and snapped_s < float(mutable[idx - 1][1]):
                    mutable[idx - 1][1] = snapped_s
                cur[0] = snapped_s

        return [
            (round(float(s[0]), 3), round(float(s[1]), 3), str(s[2]), float(s[3]), s[4])
            for s in mutable
            if float(s[1]) - float(s[0]) >= 0.08
        ]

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
            orig_audio_wav=audio_path,
            video_path=Path(chunk.video_path) if chunk.video_path else None,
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

        speech_meta, singing_meta, bgm_meta = self.build_stage2_timeline_payload(
            segments=segments,
            dialogue_wav=dlg_wav,
            vad_source=getattr(self, "_last_vad_backend", "silero_vad"),
        )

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
            "singing_windows": [
                [round(s.chunk_start_sec, 3), round(s.chunk_end_sec, 3)]
                for s in segments
                if s.segment_type == "singing" or s.lock_reason == "singing_detected"
            ],
            "speech_segments": speech_meta,
            "locked_singing_zones": singing_meta,
            "locked_bgm_gaps": bgm_meta,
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
            speech_segments_meta=speech_meta,
            locked_singing_zones=singing_meta,
            locked_bgm_gaps=bgm_meta,
        )

    @staticmethod
    def build_stage2_timeline_payload(
        segments: list[SegmentRecord],
        dialogue_wav: Path,
        vad_source: str = "silero_vad",
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Build human-readable Stage 2 timeline buckets with onset/peak energy metrics."""
        dlg_mono: np.ndarray | None = None
        sr = 16000
        if dialogue_wav.exists():
            try:
                pcm, raw_sr = read_wav_float32(dialogue_wav)
                dlg_mono = resample_mono(to_mono(pcm), raw_sr, sr)
            except Exception:
                dlg_mono = None

        speech_segments: list[dict[str, Any]] = []
        locked_singing_zones: list[dict[str, Any]] = []
        locked_bgm_gaps: list[dict[str, Any]] = []

        for s in sorted(segments, key=lambda x: x.chunk_start_sec):
            s_t = round(float(s.chunk_start_sec), 3)
            e_t = round(float(s.chunk_end_sec), 3)
            if not s.skip_dub and s.segment_type == "dialogue":
                onset_db = -96.0
                peak_db = -96.0
                if dlg_mono is not None and dlg_mono.size > 0:
                    seg_sl = slice_audio(dlg_mono, sr, s_t, e_t)
                    onset_sl = slice_audio(dlg_mono, sr, s_t, min(e_t, s_t + 0.08))
                    if seg_sl.size > 0:
                        pk = float(np.max(np.abs(seg_sl)))
                        peak_db = round(20.0 * math.log10(max(pk, 1e-5)), 2)
                    if onset_sl.size > 0:
                        o_rms = float(np.sqrt(np.mean(onset_sl * onset_sl) + 1e-12))
                        onset_db = round(20.0 * math.log10(max(o_rms, 1e-5)), 2)
                speech_segments.append(
                    {
                        "id": s.id,
                        "start_s": s_t,
                        "end_s": e_t,
                        "onset_rms_db": onset_db,
                        "peak_rms_db": peak_db,
                        "source": vad_source,
                        "confidence": round(float(s.confidence), 3),
                    }
                )
            elif s.segment_type == "singing" or s.lock_reason == "singing_detected":
                locked_singing_zones.append(
                    {
                        "start_s": s_t,
                        "end_s": e_t,
                        "max_singing_prob": round(float(s.confidence), 3),
                        "reason": "LOCKED_SONG",
                    }
                )
            else:
                locked_bgm_gaps.append(
                    {
                        "start_s": s_t,
                        "end_s": e_t,
                        "segment_type": s.segment_type,
                        "reason": s.lock_reason or "music_bed",
                    }
                )
        return speech_segments, locked_singing_zones, locked_bgm_gaps
