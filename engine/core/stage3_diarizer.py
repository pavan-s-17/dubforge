"""DubForge v2.5.1 Stage 3: Neural Speaker Diarization (WeSpeaker), Cross-Speaker Splitting & Cast Engine."""

from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import signal
from scipy.fft import dct

from engine.config import DubForgeSettings
from engine.core.emotion_analyzer import (
    _lpc_coefficients,
    analyze_gender_and_formants,
    estimate_formant_spacing,
)
from engine.core.media_utils import (
    read_wav_float32,
    resample_mono,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.core.visual_cast import ShotCutEvent, VisualCastAnalyzer, VisualCastReport, _cosine_sim
from engine.core.voice_casting import ActorVoiceBank
from engine.settings_store import load_runtime_settings

logger = logging.getLogger(__name__)

try:
    import soundfile as sf  # type: ignore
except ImportError:  # pragma: no cover
    sf = None  # type: ignore

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover
    ort = None  # type: ignore


@dataclass(slots=True)
class Stage3Turn:
    """Ordered speaker-assigned turn emitted by Stage 3."""

    turn_id: str
    start_s: float
    end_s: float
    speaker_id: str
    gender: str
    age_band: str
    is_voiceover: bool
    visual_face_id: str | None
    split_from_segment_id: str | None
    source_text: str
    words: list[dict[str, Any]] = field(default_factory=list)
    language: str = "te"
    snr_db: float = 18.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Stage3Character:
    """Canonical character cast profile with clean reference WAV and locked studio artist."""

    speaker_id: str
    gender: str
    age_band: str
    timbre_profile: str
    visual_face_cluster_id: str | None
    locked_artist_id: str | None
    locked_artist_name: str
    locked_artist_commercial_safe: bool
    ref_wav_path: str
    ref_duration_s: float
    ref_snr_db: float
    ref_text: str
    turn_count: int
    total_speech_s: float
    median_f0_hz: float = 135.0
    vtl_formant_hz: float = 1950.0
    visual_age_est: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_mono_16k_via_soundfile(wav_path: Path) -> np.ndarray:
    """Load clean dialogue WAV strictly via soundfile/scipy (avoids torchcodec DLL crashes on Windows)."""
    if sf is not None:
        pcm, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        arr = np.asarray(pcm, dtype=np.float32)
    else:
        arr, sr = read_wav_float32(wav_path)
    mono = to_mono(arr)
    if int(sr) != 16000:
        mono = resample_mono(mono, int(sr), 16000)
    return mono.astype(np.float32)


def _compute_segment_snr_db(audio_16k: np.ndarray) -> float:
    if audio_16k.size < 160:
        return 0.0
    abs_a = np.abs(audio_16k)
    noise_floor = max(1e-5, float(np.percentile(abs_a, 18)))
    rms_all = float(np.sqrt(np.mean(audio_16k * audio_16k) + 1e-12))
    return round(float(np.clip(20.0 * math.log10(max(rms_all, 1e-5) / noise_floor), 0.0, 40.0)), 2)


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


_MEL_FB_CACHE: dict[int, np.ndarray] = {}


def _mel_filterbank_16k(n_fft: int = 512, n_mels: int = 28) -> np.ndarray:
    if n_mels in _MEL_FB_CACHE:
        return _MEL_FB_CACHE[n_mels]
    sr = 16000
    lo_m = _hz_to_mel(65.0)
    hi_m = _hz_to_mel(7400.0)
    pts = np.linspace(lo_m, hi_m, n_mels + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in pts], dtype=np.float32)
    bins = np.floor((n_fft + 1) * hz_pts / float(sr)).astype(np.int32)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        for k in range(f_l, f_c):
            if f_c > f_l:
                fb[m - 1, k] = float(k - f_l) / float(f_c - f_l)
        for k in range(f_c, f_r):
            if f_r > f_c:
                fb[m - 1, k] = float(f_r - k) / float(f_r - f_c)
    _MEL_FB_CACHE[n_mels] = fb
    return fb


def _is_synthetic_tone(audio_16k: np.ndarray) -> bool:
    """Detect stationary formant-synthesizer waveforms (zero fricative/consonant ZCR variance)."""
    y = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if y.size < 800:
        return False
    fl, hop = 400, 160
    nf = 1 + (len(y) - fl) // hop
    if nf < 3:
        return False
    frames = np.lib.stride_tricks.sliding_window_view(y, fl)[::hop][:nf]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    active = frames[rms >= max(0.008, float(np.max(rms)) * 0.12)]
    if len(active) < 3:
        return False
    zcr = np.mean(np.abs(np.diff(np.signbit(active), axis=1)), axis=1)
    return float(np.std(zcr)) < 0.012


def analyze_shouting_immune_gender(audio_16k: np.ndarray, sr: int = 16000) -> dict[str, Any]:
    """
    Multi-cue shouting-immune gender & biomarker extractor on clean dialogue PCM:
    1) Low-frequency chest resonance ratio (`75-220 Hz` / `75-800 Hz`)
    2) LPC vocal-tract length proxy (`vtl_hz` from F2/F3 formants)
    3) Baseline pitch floor (`f0_p25_hz`) rather than peak/mean shout pitch
    4) Vocal roughness (`jitter`), HNR proxy, and spectral centroid.
    """
    y = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if y.size < int(0.12 * sr):
        return {
            "gender": "male",
            "gender_confidence": 0.50,
            "f0_p25_hz": 130.0,
            "f0_median_hz": 135.0,
            "f0_iqr_hz": 10.0,
            "vtl_hz": 1950.0,
            "low_band_ratio": 0.30,
            "centroid_hz": 450.0,
            "jitter": 0.03,
            "hnr_db": 4.0,
        }

    fl = int(0.030 * sr)
    hop = int(0.010 * sr)
    nf = max(0, 1 + (len(y) - fl) // hop)
    pitches: list[float] = []
    hnrs: list[float] = []
    if nf > 0:
        frames = np.lib.stride_tricks.sliding_window_view(y, fl)[::hop][:nf]
        win = np.hanning(fl).astype(np.float32)
        lmin = max(1, int(sr / 420))
        lmax = min(fl - 1, int(sr / 65))
        for i in range(nf):
            fw = frames[i] * win
            if float(np.sqrt(np.mean(fw * fw) + 1e-12)) < 0.012:
                continue
            ac = np.correlate(fw, fw, mode="full")[fl - 1 :]
            ac0 = float(ac[0]) + 1e-12
            sub = ac[lmin:lmax] / ac0
            if sub.size == 0:
                continue
            b = int(np.argmax(sub))
            pk = float(np.clip(sub[b], 0.01, 0.999))
            if pk >= 0.42:
                pitches.append(float(sr) / float(lmin + b))
                hnrs.append(10.0 * math.log10(pk / max(1.0 - pk, 1e-4)))

    if pitches:
        parr = np.asarray(pitches, dtype=np.float32)
        f0_p25 = float(np.percentile(parr, 25))
        f0_med = float(np.median(parr))
        f0_iqr = float(np.percentile(parr, 75) - f0_p25)
        jitter = (
            float(np.mean(np.abs(np.diff(parr)) / np.maximum(parr[:-1], 1e-6)))
            if parr.size > 2
            else 0.03
        )
    else:
        f0_p25, f0_med, f0_iqr, jitter = 135.0, 140.0, 15.0, 0.03
    hnr_db = float(np.mean(hnrs)) if hnrs else 3.5

    vtl_hz, _ = estimate_formant_spacing(y, sr)

    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2 + 1e-12
    fb = np.fft.rfftfreq(len(y), d=1.0 / float(sr))
    low_e = float(np.sum(spec[(fb >= 75.0) & (fb <= 220.0)]))
    ref_e = float(np.sum(spec[(fb >= 75.0) & (fb <= 800.0)]))
    low_band_ratio = low_e / max(ref_e, 1e-9)

    voice_band = (fb >= 80.0) & (fb <= 5000.0)
    centroid_hz = float(np.sum(fb[voice_band] * spec[voice_band]) / max(float(np.sum(spec[voice_band])), 1e-9))

    # Multi-cue signed gender balance (+ -> female, - -> male)
    score_f = 0.0
    if low_band_ratio >= 0.22:
        score_f -= 0.70
    elif low_band_ratio >= 0.16:
        score_f -= 0.40
    elif low_band_ratio <= 0.08 and f0_p25 >= 210.0:
        score_f += 0.35

    if f0_p25 <= 155.0:
        score_f -= 0.70
    elif f0_p25 <= 172.0:
        score_f -= 0.35
    elif f0_p25 >= 210.0 and vtl_hz >= 2240.0:
        score_f += 0.65
    elif f0_p25 >= 200.0:
        score_f += 0.20

    if vtl_hz <= 2120.0:
        score_f -= 0.65
    elif vtl_hz <= 2210.0:
        score_f -= 0.38
    elif vtl_hz >= 2260.0:
        score_f += 0.60

    gender = "female" if score_f >= 0.20 else "male"
    conf = float(np.clip(0.50 + abs(score_f) * 0.35, 0.50, 0.99))
    # Cap female confidence when VTL remains short of adult female range (shouting male protection)
    if gender == "female" and vtl_hz < 2240.0:
        conf = min(conf, 0.70)

    return {
        "gender": gender,
        "gender_confidence": round(conf, 3),
        "f0_p25_hz": round(f0_p25, 2),
        "f0_median_hz": round(f0_med, 2),
        "f0_iqr_hz": round(f0_iqr, 2),
        "vtl_hz": round(float(vtl_hz), 2),
        "low_band_ratio": round(low_band_ratio, 4),
        "centroid_hz": round(centroid_hz, 2),
        "jitter": round(jitter, 4),
        "hnr_db": round(hnr_db, 3),
    }


def extract_voice_embedding(
    audio_16k: np.ndarray,
    *,
    gender_hint: str | None = None,
    onnx_session: Any | None = None,
) -> tuple[np.ndarray, str, float, float, float]:
    """
    Spectral + LPC formant fallback timbre descriptor (`zcr_std < 0.012` synthetic tones or no Pyannote).
    Returns `(emb_l2, verified_gender, f0_hz, vtl_hz, low_band_ratio)`.
    """
    if audio_16k.size < 400:
        audio_16k = np.pad(audio_16k, (0, 400 - audio_16k.size), mode="constant").astype(np.float32)

    bio = analyze_shouting_immune_gender(audio_16k, 16000)
    _, chest_ratio = estimate_formant_spacing(audio_16k, 16000)
    gender = gender_hint if gender_hint in ("male", "female") else str(bio["gender"])
    f0_hz = float(bio["f0_median_hz"])
    vtl_hz = float(bio["vtl_hz"])

    if onnx_session is not None:
        try:
            inp = onnx_session.get_inputs()[0]
            fb = _mel_filterbank_16k(512, 80) if len(inp.shape) >= 3 and inp.shape[-1] == 80 else None
            if fb is not None:
                n_frames = max(1, (len(audio_16k) - 400) // 160 + 1)
                frames = np.lib.stride_tricks.sliding_window_view(
                    np.pad(audio_16k, (0, max(0, 400 - len(audio_16k)))), 400
                )[::160][:n_frames]
                pow_spec = np.abs(np.fft.rfft(frames * np.hanning(400), n=512, axis=1)) ** 2
                fbank = np.log(np.matmul(pow_spec, fb.T) + 1e-6).astype(np.float32)
                fbank = fbank - np.mean(fbank, axis=0, keepdims=True)
                out = onnx_session.run(None, {inp.name: fbank[np.newaxis, :, :]})[0]
                vec = np.asarray(out, dtype=np.float32).reshape(-1)
                vnorm = float(np.linalg.norm(vec))
                if vnorm > 1e-6:
                    return (vec / vnorm), gender, f0_hz, vtl_hz, float(chest_ratio)
        except Exception as exc:
            logger.debug("WeSpeaker ONNX inference skipped: %s", exc)

    frame_len = 480
    hop = 160
    y = audio_16k.astype(np.float32)
    if y.size < frame_len:
        y = np.pad(y, (0, frame_len - y.size), mode="constant")
    n_f = 1 + (len(y) - frame_len) // hop
    frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop][:n_f]
    rms_f = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thresh = max(0.010, float(np.max(rms_f)) * 0.16)
    voiced = frames[rms_f >= thresh]
    if len(voiced) < 2:
        voiced = frames

    step = max(1, len(voiced) // 80)
    lpc_specs: list[np.ndarray] = []
    for frm in voiced[::step]:
        a = _lpc_coefficients(frm, order=14)
        if a is None:
            continue
        w, h = signal.freqz([1.0], a, worN=128, fs=16000)
        mask = (w >= 380.0) & (w <= 4400.0)
        m = 20.0 * np.log10(np.abs(h[mask]) + 1e-6)
        bins = np.array([np.mean(c) for c in np.array_split(m, 16)], dtype=np.float32)
        bins -= np.mean(bins)
        lpc_specs.append(bins)
    s_env = np.mean(lpc_specs, axis=0) if lpc_specs else np.zeros(16, dtype=np.float32)
    s_n = s_env / max(1e-6, float(np.linalg.norm(s_env)))

    pre = voiced.copy()
    pre[:, 1:] = voiced[:, 1:] - 0.97 * voiced[:, :-1]
    win = np.hanning(frame_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(pre * win, n=512, axis=1)) ** 2 + 1e-12
    fb = _mel_filterbank_16k(512, 28)
    log_mel = np.log(np.matmul(spec, fb.T) + 1e-6)
    log_mel -= np.mean(log_mel, axis=1, keepdims=True)
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, 2:14]
    mf_m = np.mean(mfccs, axis=0)
    mf_n = mf_m / max(1e-6, float(np.linalg.norm(mf_m)))

    vtl_nom = 2350.0 if gender == "female" else 1920.0
    vtl_coord = float(np.clip((vtl_hz - vtl_nom) / 190.0, -2.5, 2.5))

    feat = np.concatenate(
        [
            s_n * 1.35,
            mf_n * 0.65,
            np.array([vtl_coord * 0.90], dtype=np.float32),
        ]
    ).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    emb = (feat / norm) if norm > 1e-8 else np.ones(len(feat), dtype=np.float32)
    return emb, gender, f0_hz, vtl_hz, float(chest_ratio)


def _split_source_text_by_words(
    source_text: str,
    words: list[dict[str, Any]],
    split_idx: int,
) -> tuple[str, str]:
    """
    Split `source_text` cleanly across Stage 4 word index `split_idx`, guaranteeing
    `" ".join([left, right]).split() == source_text.split()` (100% verbatim retention).
    """
    src_tokens = [tok for tok in (source_text or "").strip().split() if tok]
    if not src_tokens:
        w_left = " ".join(str(w.get("word") or "").strip() for w in words[:split_idx]).strip()
        w_right = " ".join(str(w.get("word") or "").strip() for w in words[split_idx:]).strip()
        return w_left, w_right

    if len(src_tokens) == len(words):
        k = max(1, min(len(src_tokens) - 1, split_idx))
        return " ".join(src_tokens[:k]), " ".join(src_tokens[k:])

    left_chars = sum(len(str(w.get("word") or "").strip()) for w in words[:split_idx])
    tot_word_chars = max(1, sum(len(str(w.get("word") or "").strip()) for w in words))
    frac = left_chars / float(tot_word_chars)
    tot_src_chars = sum(len(t) for t in src_tokens)
    acc = 0
    best_k = 1
    best_err = 1e9
    for idx in range(1, len(src_tokens)):
        acc += len(src_tokens[idx - 1])
        err = abs((acc / max(1, tot_src_chars)) - frac)
        if err < best_err:
            best_err = err
            best_k = idx
    return " ".join(src_tokens[:best_k]), " ".join(src_tokens[best_k:])


def _estimate_spectral_age_band(
    *,
    gender: str,
    p25_f0_hz: float,
    median_f0_hz: float,
    vtl_hz: float,
    visual_ages: list[float],
    jitter: float = 0.04,
) -> tuple[str, str]:
    """Classify `(age_band, timbre_profile)` from multi-turn acoustics + optional visual age."""
    g = "female" if gender == "female" else "male"
    mean_vis_age = float(np.mean(visual_ages)) if visual_ages else None

    if g == "female":
        if mean_vis_age is not None:
            if mean_vis_age >= 48.0:
                return "senior", "senior_female"
            if mean_vis_age >= 33.0 and (vtl_hz < 2360.0 or median_f0_hz < 205.0):
                return "mature_adult", "mature_female"
        if jitter >= 0.080 and p25_f0_hz < 195.0:
            return "senior", "senior_female"
        if (0.0 < p25_f0_hz <= 165.0) and (0.0 < vtl_hz <= 2140.0):
            return "senior", "senior_female"
        if (0.0 < p25_f0_hz < 185.0) and (0.0 < vtl_hz < 2240.0):
            return "mature_adult", "mature_female"
        return "young_adult", "youthful_female"

    chest_f0 = p25_f0_hz if p25_f0_hz > 50.0 else median_f0_hz
    if mean_vis_age is not None:
        if mean_vis_age >= 47.0 and (vtl_hz < 2080.0 or chest_f0 < 125.0 or jitter >= 0.065):
            return "senior", "senior_male"
        if mean_vis_age >= 33.0 and (vtl_hz < 2110.0 or chest_f0 < 126.0):
            return "mature_adult", "mature_baritone"
        if mean_vis_age < 32.5 and jitter < 0.070:
            return "young_adult", "young_lead"

    if jitter >= 0.072:
        return "senior", "senior_male"
    if (0.0 < chest_f0 <= 105.0) and (0.0 < vtl_hz <= 1800.0):
        return "senior", "senior_male"
    if (0.0 < chest_f0 <= 116.0) and (0.0 < vtl_hz <= 1890.0):
        return "mature_adult", "mature_baritone"
    return "young_adult", "young_lead"


class Stage3NeuralDiarizer:
    """
    Stage 3 Neural Speaker Diarizer (`pyannote/speaker-diarization-community-1` + `WeSpeaker`),
    Cross-Speaker Splitter, Multi-Cue Gender/Age Consolidator & Clean Reference Builder.
    """

    _PYANNOTE_LOCK = threading.Lock()
    _PYANNOTE_PIPELINE: Any | None = None

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings
        self.visual = VisualCastAnalyzer(settings)

    def _find_speaker_onnx_session(self) -> Any | None:
        if ort is None:
            return None
        sp_dir = self.settings.models_dir / "speakers"
        if sp_dir.exists():
            for cand in sp_dir.glob("*.onnx"):
                try:
                    return ort.InferenceSession(str(cand), providers=["CPUExecutionProvider"])
                except Exception:
                    continue
        return None

    def _get_pyannote_pipeline(self) -> Any | None:
        try:
            from pyannote.audio import Pipeline  # type: ignore
        except ImportError:
            return None

        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        if not hf_token:
            try:
                from huggingface_hub import get_token  # type: ignore

                hf_token = get_token()
            except Exception:
                hf_token = None

        try:
            with self._PYANNOTE_LOCK:
                if Stage3NeuralDiarizer._PYANNOTE_PIPELINE is None:
                    kwargs: dict[str, Any] = {}
                    if hf_token:
                        kwargs["token"] = hf_token
                    Stage3NeuralDiarizer._PYANNOTE_PIPELINE = Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-community-1", **kwargs
                    )
                return Stage3NeuralDiarizer._PYANNOTE_PIPELINE
        except Exception as exc:
            logger.info("pyannote/speaker-diarization-community-1 unavailable (%s); using offline spectral fallback.", exc)
            return None

    def _run_pyannote_turns(
        self,
        dlg_16k: np.ndarray,
        locked_singing_zones: Sequence[dict[str, Any]],
    ) -> tuple[list[tuple[float, float, str]] | None, list[tuple[float, bool]], Any | None, str]:
        """
        Run `pyannote/speaker-diarization-community-1` via tensor dict
        `{"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": 16000}`.
        Returns `(turns, all_breaks, pipeline, backend_name)`.
        """
        pipeline = self._get_pyannote_pipeline()
        if pipeline is None:
            return None, [], None, "offline_spectral_embeddings"
        try:
            import torch  # type: ignore

            waveform = torch.from_numpy(np.asarray(dlg_16k, dtype=np.float32)).unsqueeze(0)
            diarization = pipeline({"waveform": waveform, "sample_rate": 16000})

            annotation = (
                getattr(diarization, "exclusive_speaker_diarization", None)
                or getattr(diarization, "speaker_diarization", None)
                or diarization
            )
            raw_turns: list[tuple[float, float, str]] = []
            for turn, _, label in annotation.itertracks(yield_label=True):
                ts, te = float(turn.start), float(turn.end)
                if te - ts < 0.25:
                    continue
                if self._overlaps_singing(ts, te, locked_singing_zones, thresh=0.55):
                    continue
                raw_turns.append((round(ts, 3), round(te, 3), str(label)))
            raw_turns.sort(key=lambda x: x[0])

            # Collect ALL segmentation turn boundaries (including same-label consecutive breaks!)
            all_breaks: list[tuple[float, bool]] = []
            for i in range(1, len(raw_turns)):
                prev_t, next_t = raw_turns[i - 1], raw_turns[i]
                gap = next_t[0] - prev_t[1]
                if -0.25 <= gap <= 0.65:
                    mid_t = round(0.5 * (prev_t[1] + next_t[0]), 3)
                    all_breaks.append((mid_t, prev_t[2] != next_t[2]))

            if raw_turns:
                return raw_turns, all_breaks, pipeline, "pyannote/speaker-diarization-community-1"
        except Exception as exc:
            logger.info("pyannote execution fallback (%s); using offline spectral embeddings.", exc)

        return None, [], None, "offline_spectral_embeddings"

    @staticmethod
    def _extract_wespeaker_embedding(audio_16k: np.ndarray, pipeline: Any | None) -> np.ndarray | None:
        """
        Extract 256-dim L2-normalized neural WeSpeaker embedding from cached `pipeline._embedding`.
        Gently pads short `< 1.0s` slices only if required for minimum kernel width, never bleeding neighbors.
        """
        if pipeline is None or _is_synthetic_tone(audio_16k):
            return None
        emb_model = getattr(pipeline, "_embedding", None)
        if emb_model is None:
            return None
        try:
            import torch  # type: ignore

            y = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
            min_n = max(480, int(getattr(emb_model, "min_num_samples", 480) or 480))
            if y.size < min_n:
                pad_n = min_n - y.size
                y = np.pad(y, (0, pad_n), mode="reflect" if y.size >= 160 else "constant")
            tensor = torch.from_numpy(y.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            out = emb_model(tensor)
            vec = np.asarray(out, dtype=np.float32).reshape(-1)
            nrm = float(np.linalg.norm(vec))
            if nrm < 1e-8 or not np.all(np.isfinite(vec)):
                return None
            return (vec / nrm).astype(np.float32)
        except Exception as exc:
            logger.debug("WeSpeaker _embedding extraction skipped: %s", exc)
            return None

    @staticmethod
    def _overlaps_singing(
        start_s: float,
        end_s: float,
        singing_zones: Sequence[dict[str, Any]],
        thresh: float = 0.55,
    ) -> bool:
        dur = max(0.05, end_s - start_s)
        for z in singing_zones or []:
            zs = float(z.get("start_s", 0.0))
            ze = float(z.get("end_s", 0.0))
            ov = min(end_s, ze) - max(start_s, zs)
            if ov > 0.0 and (ov / dur) >= thresh:
                return True
        return False

    @staticmethod
    def _snap_target_to_word_idx(
        target_t: float,
        words: list[dict[str, Any]],
        s0: float,
        s1: float,
        min_side_sec: float,
    ) -> tuple[int, float] | None:
        """Snap a candidate split time to the nearest Stage 4 word boundary honoring `min_side_sec` & `>=2` words."""
        if len(words) < 4:
            return None
        best_k: int | None = None
        best_mid = 0.0
        best_dist = 1e9
        for k in range(2, len(words) - 1):
            w_l_end = float(words[k - 1].get("end_s", s0))
            w_r_start = float(words[k].get("start_s", w_l_end))
            mid = round(0.5 * (w_l_end + w_r_start), 3)
            if (mid - s0) >= min_side_sec and (s1 - mid) >= min_side_sec:
                d = abs(mid - target_t)
                if d < best_dist:
                    best_dist = d
                    best_k = k
                    best_mid = mid
        return (best_k, best_mid) if best_k is not None else None

    def _split_cross_speaker_segments(
        self,
        stage4_segments: Sequence[dict[str, Any]],
        dlg_16k: np.ndarray,
        pyannote_turns: list[tuple[float, float, str]] | None,
        pyannote_breaks: list[tuple[float, bool]],
        pipeline: Any | None,
        video_path: Path | None,
        onnx_sess: Any | None,
    ) -> list[dict[str, Any]]:
        """
        v2.5.1 Strict Two-Tier Cross-Speaker Turn Splitter:
        - `dur < 3.50s`: NEVER splits via internal MFCC/shot heuristics. Only splits if pyannote has two
          DIFFERENT speaker labels (`>= 1.10s` per side), WeSpeaker `cos < 0.35`, AND confirmed opposite gender.
        - `dur >= 3.50s`: Collects ALL pyannote breaks (including same-label breaks like `42.30 -> 42.34`),
          video scene cuts (`hsv_corr < 0.50` or `lum_diff >= 22.0`), and word boundaries; snaps cleanly to words
          (`>= 1.00s` & `>= 2` words per side) and splits on `(py_break+cut & cos<0.72)`,
          `(py_diff & cos<0.55)`, or `(pure neural divergence cos<0.38)`.
        """
        resolved_turns: list[dict[str, Any]] = []
        queue: list[tuple[dict[str, Any], str | None, int]] = [
            (dict(s), None, 0) for s in stage4_segments
        ]

        while queue:
            seg, parent_id, depth = queue.pop(0)
            seg_id = str(seg.get("id") or f"seg_{len(resolved_turns)}")
            s0 = float(seg.get("refined_start_s", seg.get("start_s", 0.0)))
            s1 = float(seg.get("refined_end_s", seg.get("end_s", 0.0)))
            src_text = str(seg.get("source_text") or "").strip()
            words = list(seg.get("words") or [])
            dur = max(0.0, s1 - s0)

            chosen_split: tuple[int, float, float] | None = None  # (word_k, mid_bound, priority_score)

            if depth < 2 and len(words) >= 4:
                seg_py_breaks = [
                    (tb, is_diff)
                    for tb, is_diff in pyannote_breaks
                    if (s0 + 0.85) <= tb <= (s1 - 0.85)
                ]

                if dur < 3.50:
                    # Short turns (< 3.50s): strictly block all heuristic splits unless multi-cue opposite-gender pyannote diff!
                    diff_breaks = [(tb, True) for tb, is_diff in seg_py_breaks if is_diff]
                    for tb, _ in diff_breaks:
                        snapped = self._snap_target_to_word_idx(tb, words, s0, s1, min_side_sec=1.10)
                        if snapped is None:
                            continue
                        wk, mid = snapped
                        l_pcm = slice_audio(dlg_16k, 16000, s0, mid)
                        r_pcm = slice_audio(dlg_16k, 16000, mid, s1)
                        wl = self._extract_wespeaker_embedding(l_pcm, pipeline)
                        wr = self._extract_wespeaker_embedding(r_pcm, pipeline)
                        if wl is not None and wr is not None:
                            cos_lr = _cosine_sim(wl, wr)
                        else:
                            el, _, _, _, _ = extract_voice_embedding(l_pcm, onnx_session=onnx_sess)
                            er, _, _, _, _ = extract_voice_embedding(r_pcm, onnx_session=onnx_sess)
                            cos_lr = _cosine_sim(el, er)
                        bl = analyze_shouting_immune_gender(l_pcm, 16000)
                        br = analyze_shouting_immune_gender(r_pcm, 16000)
                        opp_confirmed = (
                            bl["gender"] != br["gender"]
                            and float(bl["gender_confidence"]) >= 0.72
                            and float(br["gender_confidence"]) >= 0.72
                        )
                        if cos_lr < 0.35 and opp_confirmed:
                            prio = 2.0 - cos_lr
                            if chosen_split is None or prio > chosen_split[2]:
                                chosen_split = (wk, mid, prio)
                else:
                    # Long segments (>= 3.50s): evaluate pyannote breaks, video cuts, and word-boundary divergence
                    vid_cuts: list[ShotCutEvent] = (
                        self.visual.detect_shot_cuts_with_face_change(
                            video_path, s0, s1, auto_download=False, hist_threshold=0.50, lum_threshold=22.0
                        )
                        if video_path is not None
                        else []
                    )

                    cand_times: list[float] = [tb for tb, _ in seg_py_breaks]
                    cand_times.extend(cut.cut_time_s for cut in vid_cuts)
                    for k in range(2, len(words) - 1):
                        cand_times.append(
                            round(0.5 * (float(words[k - 1].get("end_s", s0)) + float(words[k].get("start_s", s1))), 3)
                        )

                    seen_wk: set[int] = set()
                    for ct in cand_times:
                        if not ((s0 + 1.00) <= ct <= (s1 - 1.00)):
                            continue
                        snapped = self._snap_target_to_word_idx(ct, words, s0, s1, min_side_sec=1.00)
                        if snapped is None or snapped[0] in seen_wk:
                            continue
                        wk, mid = snapped
                        seen_wk.add(wk)

                        l_pcm = slice_audio(dlg_16k, 16000, s0, mid)
                        r_pcm = slice_audio(dlg_16k, 16000, mid, s1)
                        wl = self._extract_wespeaker_embedding(l_pcm, pipeline)
                        wr = self._extract_wespeaker_embedding(r_pcm, pipeline)
                        using_neural = (wl is not None and wr is not None)
                        if using_neural:
                            cos_lr = _cosine_sim(wl, wr)  # type: ignore[arg-type]
                        else:
                            el, gl, _, vl, _ = extract_voice_embedding(l_pcm, onnx_session=onnx_sess)
                            er, gr, _, vr, _ = extract_voice_embedding(r_pcm, onnx_session=onnx_sess)
                            cos_lr = _cosine_sim(el, er)

                        has_py_brk = any(abs(tb - mid) <= 0.65 for tb, _ in seg_py_breaks)
                        has_diff_py_brk = any(is_d and abs(tb - mid) <= 0.65 for tb, is_d in seg_py_breaks)
                        has_vid_cut = any(abs(c.cut_time_s - mid) <= 0.65 for c in vid_cuts)

                        qualifies = False
                        prio = 1.0 - cos_lr
                        if using_neural:
                            if has_py_brk and has_vid_cut and cos_lr < 0.72:
                                qualifies = True
                                prio += 0.8
                            elif has_diff_py_brk and cos_lr < 0.55:
                                qualifies = True
                                prio += 0.5
                            elif cos_lr < 0.38:
                                qualifies = True
                        else:
                            # Spectral / stationary synthetic buzz fallback
                            dvtl = abs(vl - vr)
                            if (has_py_brk and has_vid_cut and cos_lr < 0.78) or (
                                cos_lr < 0.62 or gl != gr or (cos_lr < 0.72 and dvtl >= 175.0)
                            ):
                                qualifies = True
                                if has_py_brk and has_vid_cut:
                                    prio += 0.8

                        if qualifies and (chosen_split is None or prio > chosen_split[2]):
                            chosen_split = (wk, mid, prio)

            if chosen_split is not None:
                best_k, mid_bound, _ = chosen_split
                left_words = words[:best_k]
                right_words = words[best_k:]
                left_txt, right_txt = _split_source_text_by_words(src_text, words, best_k)
                root_id = parent_id or seg_id
                left_seg = {
                    **seg,
                    "id": f"{root_id}_p{depth}a",
                    "start_s": round(s0, 3),
                    "end_s": mid_bound,
                    "refined_start_s": round(s0, 3),
                    "refined_end_s": mid_bound,
                    "source_text": left_txt,
                    "words": left_words,
                }
                right_seg = {
                    **seg,
                    "id": f"{root_id}_p{depth}b",
                    "start_s": mid_bound,
                    "end_s": round(s1, 3),
                    "refined_start_s": mid_bound,
                    "refined_end_s": round(s1, 3),
                    "source_text": right_txt,
                    "words": right_words,
                }
                queue.insert(0, (right_seg, root_id, depth + 1))
                queue.insert(0, (left_seg, root_id, depth + 1))
            else:
                resolved_turns.append(
                    {
                        "turn_id": seg_id,
                        "start_s": round(s0, 3),
                        "end_s": round(s1, 3),
                        "source_text": src_text,
                        "words": words,
                        "language": str(seg.get("language") or "te"),
                        "split_from_segment_id": parent_id,
                    }
                )

        resolved_turns.sort(key=lambda t: (float(t["start_s"]), float(t["end_s"])))
        for idx, t in enumerate(resolved_turns):
            t["turn_id"] = f"turn_{idx + 1:03d}"
        return resolved_turns

    @staticmethod
    def _cluster_gender(cluster_turns: list[dict[str, Any]]) -> tuple[str, float]:
        """
        Compute duration-weighted signed gender & calibrated confidence across all turns in a cluster
        without artificially saturating single ambiguous turns (`conf=0.53`) to `0.99`.
        """
        signed_sum = 0.0
        tot_w = 0.0
        for ti in cluster_turns:
            dur = max(0.2, float(ti["end_s"]) - float(ti["start_s"]))
            conf = float(ti["gender_confidence"])
            strength = max(0.05, (conf - 0.50) * 2.0)
            sign = 1.0 if ti["turn_gender"] == "female" else -1.0
            signed_sum += dur * sign * strength
            tot_w += dur
        if tot_w <= 1e-6:
            return "male", 0.50
        mean_signed = signed_sum / tot_w
        gender = "female" if mean_signed > 0.0 else "male"
        conf = float(np.clip(0.50 + 0.50 * abs(mean_signed), 0.50, 0.99))
        return gender, round(conf, 3)

    def _cluster_turns_neural(
        self,
        turn_infos: list[dict[str, Any]],
        using_neural: bool,
    ) -> list[list[dict[str, Any]]]:
        """
        Two-stage average-linkage agglomerative clustering on neural `WeSpeaker` embeddings:
        1) Form reliable anchor clusters from turns `>= 1.00s` (average-linkage `cos >= 0.38`
           for WeSpeaker, `>= 0.62` for spectral fallback), guarding confirmed opposite-gender
           pairs (`conf >= 0.78`) and split-parent siblings (`split_from_segment_id` match).
        2) Attach ultra-short `< 1.00s` turns cleanly to their best compatible anchor cluster.
        """
        if not turn_infos:
            return []
        if len(turn_infos) == 1:
            return [[turn_infos[0]]]

        anchor_idxs = [
            i for i, ti in enumerate(turn_infos)
            if (float(ti["end_s"]) - float(ti["start_s"])) >= 1.00
        ]
        short_idxs = [
            i for i, ti in enumerate(turn_infos)
            if (float(ti["end_s"]) - float(ti["start_s"])) < 1.00
        ]
        if not anchor_idxs:
            anchor_idxs = list(range(len(turn_infos)))
            short_idxs = []

        n = len(turn_infos)
        sim_mat = np.eye(n, dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                s = _cosine_sim(turn_infos[i]["emb"], turn_infos[j]["emb"])
                sim_mat[i, j] = s
                sim_mat[j, i] = s

        def _can_merge(idxs_a: list[int], idxs_b: list[int]) -> bool:
            # Never reunite turns explicitly split from the exact same multi-speaker segment
            parents_a = {turn_infos[i].get("split_from_segment_id") for i in idxs_a if turn_infos[i].get("split_from_segment_id")}
            parents_b = {turn_infos[i].get("split_from_segment_id") for i in idxs_b if turn_infos[i].get("split_from_segment_id")}
            if parents_a & parents_b:
                return False

            ga, ca = self._cluster_gender([turn_infos[i] for i in idxs_a])
            gb, cb = self._cluster_gender([turn_infos[i] for i in idxs_b])
            if ga != gb and ca >= 0.78 and cb >= 0.78:
                return False

            if not using_neural:
                if ga != gb:
                    return False
                vtl_a = float(np.mean([turn_infos[i]["vtl_hz"] for i in idxs_a]))
                vtl_b = float(np.mean([turn_infos[i]["vtl_hz"] for i in idxs_b]))
                if abs(vtl_a - vtl_b) >= 240.0:
                    return False
            return True

        clusters: list[list[int]] = [[i] for i in anchor_idxs]
        merge_thresh = 0.38 if using_neural else 0.62

        while len(clusters) > 1:
            best_pair: tuple[int, int] | None = None
            best_avg = -1.0
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    ca, cb = clusters[i], clusters[j]
                    if not _can_merge(ca, cb):
                        continue
                    avg_sim = float(np.mean(sim_mat[np.ix_(ca, cb)]))
                    if avg_sim > best_avg:
                        best_avg = avg_sim
                        best_pair = (i, j)
            if best_pair is None or best_avg < merge_thresh:
                break
            ia, ib = best_pair
            clusters[ia] = clusters[ia] + clusters[ib]
            clusters.pop(ib)

        # Attach ultra-short `< 1.00s` turns to their strongest compatible anchor cluster
        for s_idx in short_idxs:
            st = turn_infos[s_idx]
            best_cl_idx: int | None = None
            best_score = -1.0
            for c_idx, cl_idxs in enumerate(clusters):
                if not _can_merge([s_idx], cl_idxs):
                    continue
                avg_cos = float(np.mean(sim_mat[s_idx, cl_idxs]))
                py_s = st.get("pyannote_spk")
                cl_py = [turn_infos[k].get("pyannote_spk") for k in cl_idxs if turn_infos[k].get("pyannote_spk")]
                py_match = 0.12 if (py_s and py_s in cl_py) else 0.0
                cl_g, cl_gc = self._cluster_gender([turn_infos[k] for k in cl_idxs])
                same_g_bonus = 0.06 if (st["turn_gender"] == cl_g and cl_gc >= 0.72) else 0.0
                score = avg_cos + py_match + same_g_bonus
                if score > best_score:
                    best_score = score
                    best_cl_idx = c_idx

            if best_cl_idx is not None and best_score >= 0.14:
                clusters[best_cl_idx].append(s_idx)
            else:
                clusters.append([s_idx])

        return [[turn_infos[i] for i in cl_idxs] for cl_idxs in clusters]

    @staticmethod
    def _assign_cluster_ages_and_timbres(char_stats: list[dict[str, Any]]) -> None:
        """
        Assign `age_band` and `timbre_profile` per cluster from whole-cluster acoustics + visual
        age estimates, using relative physiological ranking (`vtl_hz`, `jitter`) as a clean tie-breaker
        so multiple distinct males differentiate realistically (Young Lead vs Mature Baritone vs Senior).
        """
        for cs in char_stats:
            age_b, timb = _estimate_spectral_age_band(
                gender=cs["gender"],
                p25_f0_hz=cs["p25_f0_hz"],
                median_f0_hz=cs["med_f0_hz"],
                vtl_hz=cs["med_vtl_hz"],
                visual_ages=cs["vis_ages"],
                jitter=cs["jitter"],
            )
            cs["age_band"] = age_b
            cs["timbre_profile"] = timb

        # Physiological cast-relative tie-breaker among distinct real male clusters
        real_males = [cs for cs in char_stats if cs["gender"] == "male" and not cs.get("is_synthetic")]
        if len(real_males) >= 2 and all(cs["visual_age_est"] is None for cs in real_males):
            def _maturity(cs: dict[str, Any]) -> float:
                return ((2200.0 - float(cs["med_vtl_hz"])) / 140.0) + max(
                    0.0, (float(cs["jitter"]) - 0.038) * 30.0
                )

            ranked_m = sorted(real_males, key=_maturity)
            youngest = ranked_m[0]
            min_mat = _maturity(youngest)
            # Keep lightest/brightest lead young_adult/young_lead unless truly senior by jitter/VTL
            if float(youngest["jitter"]) < 0.070 and float(youngest["med_vtl_hz"]) >= 1880.0:
                youngest["age_band"] = "young_adult"
                youngest["timbre_profile"] = "young_lead"

            for cm in ranked_m[1:]:
                diff = _maturity(cm) - min_mat
                if float(cm["jitter"]) >= 0.070:
                    cm["age_band"] = "senior"
                    cm["timbre_profile"] = "senior_male"
                elif diff >= 0.28 and cm["age_band"] == "young_adult":
                    cm["age_band"] = "mature_adult"
                    cm["timbre_profile"] = "mature_baritone"

    def _build_speaker_ref_wav(
        self,
        speaker_id: str,
        speaker_turns: list[dict[str, Any]],
        dlg_16k: np.ndarray,
        refs_dir: Path,
    ) -> tuple[Path, float, float, str]:
        """
        Stitch cleanly sorted, highest-SNR solo segments from `stage1_dialogue.wav` (target 4-8s)
        with 100ms crossfades into `stage3_refs/<SPEAKER_XX>.wav` + matching `ref_text`.
        """
        refs_dir.mkdir(parents=True, exist_ok=True)
        out_wav = refs_dir / f"{speaker_id}.wav"
        target_sr = 24000
        dlg_24k = resample_mono(dlg_16k, 16000, target_sr)

        ranked = sorted(
            speaker_turns,
            key=lambda t: (
                float(t["snr_db"]) + min(3.0, max(0.0, float(t["end_s"]) - float(t["start_s"]))),
                -abs((float(t["end_s"]) - float(t["start_s"])) - 3.5),
            ),
            reverse=True,
        )

        target_samples = int(8.0 * target_sr)
        min_clip_samples = int(0.15 * target_sr)
        fade_samples = int(0.10 * target_sr)

        pieces: list[np.ndarray] = []
        ref_texts: list[str] = []
        snrs: list[float] = []
        collected = 0

        for item in ranked:
            if collected >= target_samples:
                break
            sl = slice_audio(dlg_24k, target_sr, float(item["start_s"]), float(item["end_s"])).copy()
            if sl.size < min_clip_samples:
                continue
            if pieces and collected + sl.size > target_samples:
                rem = target_samples - collected
                if rem < int(0.8 * target_sr):
                    break
                sl = sl[:rem].copy()
            elif collected == 0 and sl.size > target_samples:
                sl = sl[:target_samples].copy()

            if pieces and len(sl) > fade_samples and len(pieces[-1]) > fade_samples:
                pieces[-1][-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
                sl[:fade_samples] *= np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
            pieces.append(sl)
            collected += len(sl)
            snrs.append(float(item["snr_db"]))
            txt = str(item.get("source_text") or "").strip()
            if txt:
                ref_texts.append(txt)

        combined = np.concatenate(pieces) if pieces else np.zeros(target_sr, dtype=np.float32)
        pk = float(np.max(np.abs(combined))) if combined.size else 0.0
        if pk > 1e-6:
            combined = (combined * (0.707 / pk)).astype(np.float32)
        write_wav_pcm16(out_wav, combined, target_sr)

        ref_dur = round(len(combined) / float(target_sr), 3)
        mean_snr = round(float(np.mean(snrs)) if snrs else 0.0, 2)
        joined_ref_text = " ".join(ref_texts).strip()
        return out_wav, ref_dur, mean_snr, joined_ref_text

    def run(
        self,
        *,
        stage1_stems: dict[str, Any],
        stage2_timeline: dict[str, Any],
        stage4_source_asr: dict[str, Any],
        ckpt_dir: Path,
        video_path: Path | str | None = None,
        target_language: str = "hi",
        commercial_safe_only: bool | None = None,
    ) -> dict[str, Any]:
        """Execute Stage 3 cleanly on cached Stages 1, 2, and 4 checkpoints and persist `stage3_cast.json` data."""
        dlg_wav = Path(str(stage1_stems["stage1_dialogue_wav"]))
        if not dlg_wav.exists():
            raise FileNotFoundError(f"Missing cached stage1_dialogue.wav: {dlg_wav}")

        dlg_16k = _load_mono_16k_via_soundfile(dlg_wav)
        singing_zones = list(stage2_timeline.get("locked_singing_zones") or [])
        s4_segments = list(stage4_source_asr.get("segments") or [])

        eff_comm_safe = (
            bool(commercial_safe_only)
            if commercial_safe_only is not None
            else bool(load_runtime_settings(self.settings).commercial_safe_only)
        )

        # 1) Primary neural diarization (`pyannote/speaker-diarization-community-1`) + cached WeSpeaker model
        py_turns, py_breaks, py_pipeline, diar_backend = self._run_pyannote_turns(dlg_16k, singing_zones)
        onnx_sess = self._find_speaker_onnx_session()
        if onnx_sess is not None and py_turns is None:
            diar_backend = "offline_wespeaker_onnx"

        vpath: Path | None = Path(video_path) if video_path and Path(video_path).exists() else None
        if vpath is None and stage1_stems.get("video_path"):
            cand_v = Path(str(stage1_stems["video_path"]))
            if cand_v.exists():
                vpath = cand_v

        # 2) Strict Two-Tier Cross-Speaker Turn Splitter (zero false <3.5s splits; splits real >=3.5s cuts)
        split_turns = self._split_cross_speaker_segments(
            stage4_segments=s4_segments,
            dlg_16k=dlg_16k,
            pyannote_turns=py_turns,
            pyannote_breaks=py_breaks,
            pipeline=py_pipeline,
            video_path=vpath,
            onnx_sess=onnx_sess,
        )

        # 3) Visual YuNet + SFace clustering & voiceover tagging (strictly for visual/age metadata)
        visual_report: VisualCastReport = self.visual.analyze_turns(
            vpath,
            split_turns,
            commercial_safe_only=eff_comm_safe,
            auto_download=False,
        )

        # 4) Extract 256-d neural WeSpeaker embeddings (or spectral fallback) + multi-cue shouting-immune biomarkers
        turn_infos: list[dict[str, Any]] = []
        neural_count = 0
        for t in split_turns:
            ts, te = float(t["start_s"]), float(t["end_s"])
            sl16 = slice_audio(dlg_16k, 16000, ts, te)
            bio = analyze_shouting_immune_gender(sl16, 16000)
            is_synth = _is_synthetic_tone(sl16)
            we_vec = self._extract_wespeaker_embedding(sl16, py_pipeline)
            if we_vec is not None:
                emb = we_vec
                neural_count += 1
            else:
                emb, _, _, _, _ = extract_voice_embedding(
                    sl16, gender_hint=str(bio["gender"]), onnx_session=onnx_sess
                )
            snr_db = _compute_segment_snr_db(sl16)

            vis_obs = visual_report.turns.get(t["turn_id"])
            on_face = vis_obs.on_screen_face_id if vis_obs else None
            is_vo = bool(vis_obs.is_voiceover) if vis_obs else (vpath is None)
            vis_age = vis_obs.visual_age_est if vis_obs else None

            init_spk = None
            if py_turns:
                best_ov = 0.0
                for ps, pe, plbl in py_turns:
                    ov = min(te, pe) - max(ts, ps)
                    if ov > best_ov:
                        best_ov = ov
                        init_spk = plbl

            turn_infos.append(
                {
                    **t,
                    "emb": emb,
                    "is_synthetic": is_synth,
                    "turn_gender": str(bio["gender"]),
                    "gender_confidence": float(bio["gender_confidence"]),
                    "f0_hz": float(bio["f0_median_hz"]),
                    "p25_f0_hz": float(bio["f0_p25_hz"]),
                    "vtl_hz": float(bio["vtl_hz"]),
                    "low_band_ratio": float(bio["low_band_ratio"]),
                    "centroid_hz": float(bio["centroid_hz"]),
                    "jitter": float(bio["jitter"]),
                    "snr_db": snr_db,
                    "on_screen_face_id": on_face,
                    "is_voiceover": is_vo,
                    "visual_age_est": vis_age,
                    "pyannote_spk": init_spk,
                }
            )

        using_neural = bool(turn_infos and neural_count == len(turn_infos))
        if using_neural:
            diar_backend = "pyannote/speaker-diarization-community-1+wespeaker"

        # 5) Two-stage average-linkage agglomerative neural clustering + whole-cluster gender evaluation
        clusters = self._cluster_turns_neural(turn_infos, using_neural=using_neural)
        clusters.sort(key=lambda c_turns: min(float(x["start_s"]) for x in c_turns))

        # 6) Compute whole-cluster acoustics + final gender + age_band differentiation
        char_stats: list[dict[str, Any]] = []
        for spk_idx, c_turns in enumerate(clusters):
            speaker_id = f"SPEAKER_{spk_idx:02d}"
            c_sorted = sorted(c_turns, key=lambda x: float(x["start_s"]))
            durs = [max(0.2, float(x["end_s"]) - float(x["start_s"])) for x in c_sorted]
            tot_w = sum(durs) or 1.0

            canon_gender, _ = self._cluster_gender(c_sorted)
            med_f0 = float(sum(float(x["f0_hz"]) * w for x, w in zip(c_sorted, durs)) / tot_w)
            p25_f0 = float(sum(float(x["p25_f0_hz"]) * w for x, w in zip(c_sorted, durs)) / tot_w)
            med_vtl = float(sum(float(x["vtl_hz"]) * w for x, w in zip(c_sorted, durs)) / tot_w)
            med_jit = float(sum(float(x["jitter"]) * w for x, w in zip(c_sorted, durs)) / tot_w)
            med_lbr = float(sum(float(x["low_band_ratio"]) * w for x, w in zip(c_sorted, durs)) / tot_w)
            vis_ages = [float(x["visual_age_est"]) for x in c_sorted if x.get("visual_age_est") is not None]

            face_counts: dict[str, int] = {}
            for x in c_sorted:
                fid = x.get("on_screen_face_id")
                if fid:
                    face_counts[str(fid)] = face_counts.get(str(fid), 0) + 1
            dom_face = max(face_counts.items(), key=lambda kv: kv[1])[0] if face_counts else None

            char_stats.append(
                {
                    "speaker_id": speaker_id,
                    "turns": c_sorted,
                    "gender": canon_gender,
                    "med_f0_hz": med_f0,
                    "p25_f0_hz": p25_f0,
                    "med_vtl_hz": med_vtl,
                    "jitter": med_jit,
                    "low_band_ratio": med_lbr,
                    "vis_ages": vis_ages,
                    "visual_age_est": round(float(np.mean(vis_ages)), 1) if vis_ages else None,
                    "dom_face": dom_face,
                    "is_synthetic": any(bool(x.get("is_synthetic")) for x in c_sorted),
                    "age_band": "young_adult",
                    "timbre_profile": "young_lead",
                }
            )

        self._assign_cluster_ages_and_timbres(char_stats)

        # 7) Extract 1 clean `stage3_refs/<SPEAKER_XX>.wav` and lock 1 distinct commercial_safe artist per character
        bank = ActorVoiceBank(self.settings, commercial_safe_only=eff_comm_safe)
        refs_dir = ckpt_dir / "stage3_refs"
        used_artist_ids: set[str] = set()
        characters: list[Stage3Character] = []
        turn_to_char: dict[str, Stage3Character] = {}

        for spk_idx, cs in enumerate(char_stats):
            c_turns = cs["turns"]
            ref_wav_path, ref_dur, ref_snr, ref_text = self._build_speaker_ref_wav(
                speaker_id=cs["speaker_id"],
                speaker_turns=c_turns,
                dlg_16k=dlg_16k,
                refs_dir=refs_dir,
            )

            matched_artist = bank.match_artist_for_character(
                gender=cs["gender"],
                median_f0_hz=cs["med_f0_hz"],
                formant_vtl_hz=cs["med_vtl_hz"],
                target_language=target_language,
                speaker_index=spk_idx,
                used_artist_ids=used_artist_ids,
                age_band=cs["age_band"],
                timbre_profile=cs["timbre_profile"],
                commercial_safe_only=eff_comm_safe,
            )
            if matched_artist is not None:
                used_artist_ids.add(matched_artist.artist_id)

            char = Stage3Character(
                speaker_id=cs["speaker_id"],
                gender=cs["gender"],
                age_band=cs["age_band"],
                timbre_profile=cs["timbre_profile"],
                visual_face_cluster_id=cs["dom_face"],
                locked_artist_id=matched_artist.artist_id if matched_artist else None,
                locked_artist_name=matched_artist.display_name if matched_artist else "On-Screen Actor Clone",
                locked_artist_commercial_safe=bool(matched_artist.commercial_safe) if matched_artist else True,
                ref_wav_path=str(ref_wav_path),
                ref_duration_s=ref_dur,
                ref_snr_db=ref_snr,
                ref_text=ref_text,
                turn_count=len(c_turns),
                total_speech_s=round(sum(max(0.0, float(x["end_s"]) - float(x["start_s"])) for x in c_turns), 3),
                median_f0_hz=round(cs["med_f0_hz"], 2),
                vtl_formant_hz=round(cs["med_vtl_hz"], 2),
                visual_age_est=cs["visual_age_est"],
            )
            characters.append(char)
            for x in c_turns:
                turn_to_char[str(x["turn_id"])] = char

        # 8) Assemble final chronological turn records
        final_turns: list[Stage3Turn] = []
        for ti in sorted(turn_infos, key=lambda x: (float(x["start_s"]), float(x["end_s"]))):
            ch = turn_to_char[str(ti["turn_id"])]
            final_turns.append(
                Stage3Turn(
                    turn_id=str(ti["turn_id"]),
                    start_s=float(ti["start_s"]),
                    end_s=float(ti["end_s"]),
                    speaker_id=ch.speaker_id,
                    gender=ch.gender,
                    age_band=ch.age_band,
                    is_voiceover=bool(ti["is_voiceover"]),
                    visual_face_id=ti.get("on_screen_face_id"),
                    split_from_segment_id=ti.get("split_from_segment_id"),
                    source_text=str(ti["source_text"]),
                    words=list(ti["words"]),
                    language=str(ti.get("language") or "te"),
                    snr_db=float(ti["snr_db"]),
                )
            )

        return {
            "video_hash": stage4_source_asr.get("video_hash") or stage1_stems.get("video_hash"),
            "source_language": stage4_source_asr.get("source_language") or "auto",
            "target_language": target_language,
            "diarization_backend": diar_backend,
            "visual_backend": visual_report.backend,
            "commercial_safe_only": eff_comm_safe,
            "characters": [c.to_dict() for c in characters],
            "turns": [t.to_dict() for t in final_turns],
            "cache_hit": False,
        }
