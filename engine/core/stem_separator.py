"""3-Gate dialogue-only audio filter:
Gate 1: Clean-speech auto-bypass detector (lectures/podcasts skip separation).
Gate 2: 3-Stem separator (Dialogue vs. Music/Songs vs. Effects/Foley).
Gate 3: Silero VAD + YAMNet/acoustic singing & SFX locker (skip_dub=True).
"""

from __future__ import annotations

import csv
import logging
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
            min_speech_sec=0.25,
            min_silence_sec=0.18,
            onset_threshold=0.30,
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

        # Also scan non-VAD gaps for dominant music/action-SFX events & recover calm post-SFX dialogue
        gap_events = self._detect_non_vocal_events(
            dlg_16k, mus_16k, sfx_16k, 16000, vad_intervals, total_dur
        )
        raw_labeled.extend(gap_events)
        raw_labeled.sort(key=lambda x: x[0])

        raw_labeled = self._recover_post_sfx_dialogue(dlg_16k, sfx_16k, 16000, raw_labeled)
        raw_labeled = self._split_rapid_gender_turns(dlg_16k, 16000, raw_labeled)
        merged = self._merge_adjacent_segments(raw_labeled)
        merged = self._trim_singing_boundary_forward(merged, dlg_16k, 16000)
        merged = self._pad_dialogue_tails(merged, total_dur=total_dur, pad_sec=0.18)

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

    def _recover_post_sfx_dialogue(
        self,
        dlg_16k: np.ndarray,
        sfx_16k: np.ndarray,
        sr: int,
        segments: list[tuple[float, float, str, float, str | None]],
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        After sudden loud SFX bursts (e.g. thunder/impacts at 0:50-0:51), re-scan any following
        gap/music segment up to +4.5s on isolated dialogue.wav with relaxed threshold so calm
        post-SFX/pre-song lines (e.g. 0:52-0:55) are recovered reliably as `dialogue`.
        """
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
                d_rms = float(np.sqrt(np.mean(sub_dlg * sub_dlg) + 1e-12))
                x_rms = float(np.sqrt(np.mean(sub_sfx * sub_sfx) + 1e-12))
                if d_rms >= 0.016 and d_rms >= x_rms * 0.85:
                    feat = self._extract_vocal_acoustics(sub_dlg, sr)
                    if feat["singing_score"] < self.settings.singing_lock_threshold:
                        # Localized lower-hysteresis DSP scan on isolated dialogue stem
                        sub_ivs, _ = detect_vad_intervals(
                            sub_dlg,
                            sample_rate=sr,
                            silero_onnx_path=None,
                            min_speech_sec=0.22,
                            min_silence_sec=0.18,
                            onset_threshold=0.24,
                        )
                        if sub_ivs:
                            cur = s_t
                            for siv in sub_ivs:
                                ds = round(s_t + siv.start_sec, 3)
                                de = round(s_t + siv.end_sec, 3)
                                if ds - cur >= 0.25:
                                    out.append((cur, ds, "music", conf, reason))
                                out.append((ds, de, "dialogue", max(0.70, siv.confidence), None))
                                cur = de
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
    ) -> list[tuple[float, float, str, float, str | None]]:
        """
        Ensure YAMNet/acoustic singing-window edges never bleed backward into preceding spoken
        dialogue cues (e.g., 0:52-0:55 dialogue immediately before a 0:55.5 title song).
        """
        if len(segments) <= 1:
            return segments
        mutable = [list(x) for x in segments]
        for idx in range(len(mutable) - 1):
            cur = mutable[idx]
            nxt = mutable[idx + 1]
            if cur[2] == "dialogue" and nxt[2] == "singing":
                # Probe leading edge of the singing segment in 0.25s steps to avoid swallowing trailing speech
                n_s = float(nxt[0])
                n_e = float(nxt[1])
                if n_e - n_s > 0.70:
                    shift_to = n_s
                    probe = n_s
                    while probe + 0.35 < n_e - 0.35 and (probe - n_s) < 0.75:
                        head_sl = slice_audio(dlg_16k, sr, probe, probe + 0.35)
                        feat = self._extract_vocal_acoustics(head_sl, sr)
                        if feat["singing_score"] >= self.settings.singing_lock_threshold * 0.85:
                            break
                        shift_to = probe + 0.25
                        probe += 0.25
                    if shift_to > n_s + 0.05:
                        nxt[0] = round(min(n_e - 0.35, shift_to), 3)
                        if float(nxt[0]) - float(cur[1]) <= 0.25 and float(cur[1]) < float(nxt[0]):
                            cur[1] = round(min(float(nxt[0]), float(cur[1]) + min(0.18, float(nxt[0]) - float(cur[1]))), 3)
                if float(nxt[0]) < float(cur[1]):
                    cur[1] = round(float(nxt[0]), 3)
        return [
            (round(float(x[0]), 3), round(float(x[1]), 3), str(x[2]), float(x[3]), x[4])
            for x in mutable
            if float(x[1]) > float(x[0]) + 0.05
        ]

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
        pad_sec: float = 0.18,
    ) -> list[tuple[float, float, str, float, str | None]]:
        """Add +180ms speech-tail pre/post padding so trailing shout syllables never bleed back."""
        if not segments or pad_sec <= 0.0:
            return segments
        mutable = [list(item) for item in segments]
        for idx, cur in enumerate(mutable):
            if cur[2] != "dialogue":
                continue
            new_s = max(0.0, float(cur[0]) - pad_sec)
            new_e = min(total_dur, float(cur[1]) + pad_sec)

            if idx > 0:
                prev = mutable[idx - 1]
                if prev[2] == "dialogue":
                    new_s = max(new_s, float(prev[1]))
                elif prev[2] == "singing":
                    # Never overwrite vocal singing verses
                    new_s = max(new_s, float(prev[1]))
                else:
                    # Trim non-singing music/SFX gap boundary cleanly to claim dialogue tail
                    prev_len = float(prev[1]) - float(prev[0])
                    if new_s < float(prev[1]):
                        trim = min(pad_sec, max(0.0, prev_len - 0.12))
                        prev[1] = max(float(prev[0]), float(prev[1]) - trim)
                        new_s = max(new_s, float(prev[1]))

            if idx + 1 < len(mutable):
                nxt = mutable[idx + 1]
                if nxt[2] == "dialogue":
                    new_e = min(new_e, float(nxt[0]))
                elif nxt[2] == "singing":
                    new_e = min(new_e, float(nxt[0]))
                else:
                    nxt_len = float(nxt[1]) - float(nxt[0])
                    if new_e > float(nxt[0]):
                        trim = min(pad_sec, max(0.0, nxt_len - 0.12))
                        nxt[0] = min(float(nxt[1]), float(nxt[0]) + trim)
                        new_e = min(new_e, float(nxt[0]))

            cur[0] = round(new_s, 3)
            cur[1] = round(max(new_s, new_e), 3)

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
            "singing_windows": [
                [round(s.chunk_start_sec, 3), round(s.chunk_end_sec, 3)]
                for s in segments
                if s.segment_type == "singing" or s.lock_reason == "singing_detected"
            ],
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
