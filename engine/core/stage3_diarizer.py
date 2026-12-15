"""DubForge v2.5 Stage 3: Neural Speaker Diarization, Cross-Speaker Splitting & Audio-Visual Casting."""

from __future__ import annotations

import logging
import math
import os
import re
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
    estimate_f0_distribution,
    estimate_formant_spacing,
)
from engine.core.license_registry import estimate_age_band
from engine.core.media_utils import (
    read_wav_float32,
    resample_mono,
    slice_audio,
    to_mono,
    write_wav_pcm16,
)
from engine.core.visual_cast import VisualCastAnalyzer, VisualCastReport, _cosine_sim
from engine.core.voice_casting import ActorVoiceBank, classify_timbre_profile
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


def extract_voice_embedding(
    audio_16k: np.ndarray,
    *,
    gender_hint: str | None = None,
    onnx_session: Any | None = None,
) -> tuple[np.ndarray, str, float, float, float]:
    """
    Extract an emotion/loudness-invariant speaker timbre embedding prioritizing vocal-tract
    spectral shape + LPC formants (resisting calm 130Hz VO -> 215Hz angry shout drift)
    while distinguishing distinct actors (`young_lead` vs `senior_baritone`).

    Returns `(emb_l2, verified_gender, f0_hz, vtl_hz, chest_ratio)`.
    """
    if audio_16k.size < 400:
        audio_16k = np.pad(audio_16k, (0, 400 - audio_16k.size), mode="constant").astype(np.float32)

    g_est, _, f0_hz, vtl_hz = analyze_gender_and_formants(audio_16k, 16000)
    _, chest_ratio = estimate_formant_spacing(audio_16k, 16000)
    gender = gender_hint if gender_hint in ("male", "female") else g_est

    # Optional cached WeSpeaker / Speaker ONNX embedding when present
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
                    return (vec / vnorm), gender, float(f0_hz), float(vtl_hz), float(chest_ratio)
        except Exception as exc:
            logger.debug("WeSpeaker ONNX inference skipped: %s", exc)

    # Pure NumPy/SciPy vocal-tract descriptor combining LPC envelope (`lpc_pure`, F0-invariant
    # across calm 130 Hz vs shout 215 Hz) with centered MFCC[2..14] + VTL anchor.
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
    return emb, gender, float(f0_hz), float(vtl_hz), float(chest_ratio)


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

    # Proportional alignment by cumulative character weight of word tokens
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
) -> tuple[str, str]:
    """
    Classify `(age_band, timbre_profile)` from multi-turn acoustics + optional visual age.
    Ensures a young male lead speaking both calm 130 Hz VO and angry 215 Hz shouts maps
    reliably to `(young_adult, young_lead)` instead of `senior_male` / `mature_baritone`.
    """
    g = "female" if gender == "female" else "male"
    mean_vis_age = float(np.mean(visual_ages)) if visual_ages else None

    if g == "female":
        if mean_vis_age is not None:
            if mean_vis_age >= 48.0:
                return "senior", "senior_character"
            if mean_vis_age >= 33.0 and (vtl_hz < 2360.0 or median_f0_hz < 205.0):
                return "mature_adult", "senior_character"
        if (0.0 < p25_f0_hz <= 165.0) and (0.0 < vtl_hz <= 2140.0):
            return "senior", "senior_character"
        if (0.0 < p25_f0_hz < 185.0) and (0.0 < vtl_hz < 2240.0):
            return "mature_adult", "senior_character"
        return "young_adult", "youthful_female"

    # Male age & timbre banding
    chest_f0 = p25_f0_hz if p25_f0_hz > 50.0 else median_f0_hz
    if mean_vis_age is not None:
        if mean_vis_age >= 48.0 and (vtl_hz < 1920.0 or chest_f0 < 122.0):
            return "senior", "senior_character"
        if mean_vis_age >= 33.0 and (vtl_hz < 1940.0 or chest_f0 < 126.0):
            return "mature_adult", "mature_baritone"
        if mean_vis_age < 32.5:
            return "young_adult", "young_lead"

    # Heavy senior / older male character vs mature baritone vs young hero
    if (0.0 < chest_f0 <= 104.0) and (0.0 < vtl_hz <= 1790.0):
        return "senior", "senior_character"
    if (0.0 < chest_f0 <= 118.0) and (0.0 < vtl_hz <= 1875.0):
        return "mature_adult", "mature_baritone"
    return "young_adult", "young_lead"


class Stage3NeuralDiarizer:
    """
    Stage 3 Neural Speaker Diarizer, Cross-Speaker Splitter, Visual Cast Consolidator & Ref Builder.
    Consumes ONLY cached Stage 1 `stage1_dialogue.wav`, Stage 2 `locked_singing_zones`,
    Stage 4 `stage4_source_asr.json`, and source `video_path` without modifying Stages 1, 2, or 4.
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

    def _run_pyannote_turns(
        self,
        dlg_16k: np.ndarray,
        locked_singing_zones: Sequence[dict[str, Any]],
    ) -> tuple[list[tuple[float, float, str]] | None, str]:
        """
        Run `pyannote/speaker-diarization-community-1` via tensor dict
        `{"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": 16000}`
        (never passing raw filepath strings, avoiding torchcodec crashes on Windows).
        """
        try:
            import torch  # type: ignore
            from pyannote.audio import Pipeline  # type: ignore
        except ImportError:
            return None, "offline_spectral_embeddings"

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
                pipeline = Stage3NeuralDiarizer._PYANNOTE_PIPELINE
            waveform = torch.from_numpy(np.asarray(dlg_16k, dtype=np.float32)).unsqueeze(0)
            diarization = pipeline({"waveform": waveform, "sample_rate": 16000})

            annotation = (
                getattr(diarization, "exclusive_speaker_diarization", None)
                or getattr(diarization, "speaker_diarization", None)
                or diarization
            )
            turns: list[tuple[float, float, str]] = []
            for turn, _, label in annotation.itertracks(yield_label=True):
                ts, te = float(turn.start), float(turn.end)
                if te - ts < 0.25:
                    continue
                if self._overlaps_singing(ts, te, locked_singing_zones, thresh=0.55):
                    continue
                turns.append((round(ts, 3), round(te, 3), str(label)))
            if turns:
                return turns, "pyannote/speaker-diarization-community-1"
        except Exception as exc:
            logger.info("pyannote/speaker-diarization-community-1 unavailable (%s); using offline spectral fallback.", exc)

        return None, "offline_spectral_embeddings"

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

    def _find_internal_audio_split(
        self,
        dlg_16k: np.ndarray,
        seg: dict[str, Any],
        onnx_sess: Any | None,
    ) -> float | None:
        """
        Inside an unsplit Stage 4 segment with word timestamps (`words >= 4`, `dur >= 1.8s`),
        find the strongest acoustic speaker-change split timestamp across candidate word gaps.
        """
        words = list(seg.get("words") or [])
        s0 = float(seg.get("refined_start_s", seg.get("start_s", 0.0)))
        s1 = float(seg.get("refined_end_s", seg.get("end_s", 0.0)))
        if len(words) < 4 or (s1 - s0) < 1.80:
            return None

        best_t: float | None = None
        best_score = 0.0
        for k in range(2, len(words) - 1):
            w_prev_e = float(words[k - 1].get("end_s", s0))
            w_next_s = float(words[k].get("start_s", w_prev_e))
            t_mid = 0.5 * (w_prev_e + w_next_s)
            if (t_mid - s0) < 0.78 or (s1 - t_mid) < 0.78:
                continue
            left_pcm = slice_audio(dlg_16k, 16000, s0, t_mid)
            right_pcm = slice_audio(dlg_16k, 16000, t_mid, s1)
            if left_pcm.size < int(0.60 * 16000) or right_pcm.size < int(0.60 * 16000):
                continue
            emb_l, gen_l, _, vtl_l, _ = extract_voice_embedding(left_pcm, onnx_session=onnx_sess)
            emb_r, gen_r, _, vtl_r, _ = extract_voice_embedding(right_pcm, onnx_session=onnx_sess)
            cos = _cosine_sim(emb_l, emb_r)
            vtl_gap = abs(vtl_l - vtl_r)
            gap_dur = max(0.0, w_next_s - w_prev_e)

            distinct = False
            score = 1.0 - cos
            if gen_l != gen_r:
                distinct = True
                score += 1.0
            elif cos < 0.62:
                distinct = True
            elif cos < 0.72 and vtl_gap >= 175.0:
                distinct = True
            elif gap_dur >= 0.25 and cos < 0.74:
                distinct = True

            if distinct and score > best_score:
                best_score = score
                best_t = round(t_mid, 3)

        return best_t

    def _split_cross_speaker_segments(
        self,
        stage4_segments: Sequence[dict[str, Any]],
        dlg_16k: np.ndarray,
        pyannote_turns: list[tuple[float, float, str]] | None,
        video_path: Path | None,
        onnx_sess: Any | None,
    ) -> list[dict[str, Any]]:
        """
        Split any Stage 4 segment containing multiple distinct speakers across either:
        (a) pyannote diarization speaker turns overlapping `>= 0.75s`,
        (b) hard video shot cuts (`corr < 0.55`) with speaker/face change, or
        (c) internal word-boundary acoustic speaker transitions (`>= 0.75s` & `>= 2 words` per side).
        Preserves 100% of `source_text` across the resulting turns.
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

            candidate_splits: list[float] = []
            if depth < 2 and dur >= 1.65 and len(words) >= 4:
                # 1) Pyannote speaker transition boundaries overlapping this segment
                if pyannote_turns:
                    overlapping: list[tuple[float, float, str]] = []
                    for ts, te, spk in pyannote_turns:
                        ov = min(s1, te) - max(s0, ts)
                        if ov >= 0.75:
                            overlapping.append((max(s0, ts), min(s1, te), spk))
                    overlapping.sort(key=lambda x: x[0])
                    for idx in range(1, len(overlapping)):
                        if overlapping[idx][2] != overlapping[idx - 1][2]:
                            mid = 0.5 * (overlapping[idx - 1][1] + overlapping[idx][0])
                            if s0 + 0.75 <= mid <= s1 - 0.75:
                                candidate_splits.append(mid)

                # 2) Video shot cuts inside `[s0 + 0.5, s1 - 0.5]` with face change or voice shift
                if not candidate_splits and video_path is not None and dur >= 2.2:
                    cuts = self.visual.detect_shot_cuts_with_face_change(video_path, s0, s1, auto_download=False)
                    for cut in cuts:
                        if s0 + 0.50 <= cut.cut_time_s <= s1 - 0.50:
                            if cut.face_changed:
                                candidate_splits.append(cut.cut_time_s)
                            else:
                                # Check acoustic speaker continuity across cut even without visible face
                                pl = slice_audio(dlg_16k, 16000, s0, cut.cut_time_s)
                                pr = slice_audio(dlg_16k, 16000, cut.cut_time_s, s1)
                                if pl.size >= 9600 and pr.size >= 9600:
                                    el, gl, _, vl, _ = extract_voice_embedding(pl, onnx_session=onnx_sess)
                                    er, gr, _, vr, _ = extract_voice_embedding(pr, onnx_session=onnx_sess)
                                    if gl != gr or _cosine_sim(el, er) < 0.72 or abs(vl - vr) >= 165.0:
                                        candidate_splits.append(cut.cut_time_s)

                # 3) Word-boundary acoustic speaker-change scan (for offline / synthetic no-cut multi-speaker tracks)
                if not candidate_splits:
                    aud_split = self._find_internal_audio_split(dlg_16k, seg, onnx_sess)
                    if aud_split is not None:
                        candidate_splits.append(aud_split)

            did_split = False
            if candidate_splits and len(words) >= 4:
                target_t = candidate_splits[0]
                best_k: int | None = None
                best_dist = 1e9
                for k in range(2, len(words) - 1):
                    left_end = float(words[k - 1].get("end_s", s0))
                    right_start = float(words[k].get("start_s", left_end))
                    mid = 0.5 * (left_end + right_start)
                    if (mid - s0) >= 0.75 and (s1 - mid) >= 0.75:
                        d = abs(mid - target_t)
                        if d < best_dist:
                            best_dist = d
                            best_k = k

                if best_k is not None:
                    left_words = words[:best_k]
                    right_words = words[best_k:]
                    mid_bound = round(
                        0.5 * (float(left_words[-1].get("end_s", s0)) + float(right_words[0].get("start_s", s1))),
                        3,
                    )
                    mid_bound = max(round(s0 + 0.75, 3), min(round(s1 - 0.75, 3), mid_bound))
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
                    # Push right then left so chronological order stays intact in LIFO/front insert
                    queue.insert(0, (right_seg, root_id, depth + 1))
                    queue.insert(0, (left_seg, root_id, depth + 1))
                    did_split = True

            if not did_split:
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
                # Only append partial remainder cleanly if <= remaining and >= 0.8s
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

        # 1) Primary neural diarization (`pyannote/speaker-diarization-community-1`) w/ offline fallback
        py_turns, diar_backend = self._run_pyannote_turns(dlg_16k, singing_zones)
        onnx_sess = self._find_speaker_onnx_session()
        if onnx_sess is not None and py_turns is None:
            diar_backend = "offline_wespeaker_onnx"

        vpath: Path | None = Path(video_path) if video_path and Path(video_path).exists() else None
        if vpath is None and stage1_stems.get("video_path"):
            cand_v = Path(str(stage1_stems["video_path"]))
            if cand_v.exists():
                vpath = cand_v

        # 2) Cross-speaker segment splitter (fixes merged hero+friend & rapid cuts)
        split_turns = self._split_cross_speaker_segments(
            stage4_segments=s4_segments,
            dlg_16k=dlg_16k,
            pyannote_turns=py_turns,
            video_path=vpath,
            onnx_sess=onnx_sess,
        )

        # 3) Visual YuNet + SFace clustering & mouth-motion voiceover classification
        visual_report: VisualCastReport = self.visual.analyze_turns(
            vpath,
            split_turns,
            commercial_safe_only=eff_comm_safe,
            auto_download=False,
        )

        # 4) Extract turn-level acoustic voice embeddings + gender + SNR
        turn_infos: list[dict[str, Any]] = []
        for t in split_turns:
            ts, te = float(t["start_s"]), float(t["end_s"])
            sl16 = slice_audio(dlg_16k, 16000, ts, te)
            emb, gender, f0_hz, vtl_hz, chest_ratio = extract_voice_embedding(
                sl16, onnx_session=onnx_sess
            )
            _, iqr_hz = estimate_f0_distribution(sl16, 16000)
            snr_db = _compute_segment_snr_db(sl16)

            # Determine 25th-percentile voiced F0 baseline (calm chest pitch)
            p25_f0 = max(65.0, float(f0_hz - 0.35 * iqr_hz)) if f0_hz > 0 else 0.0
            if f0_hz >= 175.0 and gender == "male":
                # Shouting male: do not bias age upward/downward as baritone from shout spike
                p25_f0 = max(125.0, float(p25_f0))

            vis_obs = visual_report.turns.get(t["turn_id"])
            on_face = vis_obs.on_screen_face_id if vis_obs else None
            is_vo = bool(vis_obs.is_voiceover) if vis_obs else (vpath is None)
            vis_age = vis_obs.visual_age_est if vis_obs else None

            # Initial cluster tag: prefer dominant pyannote turn speaker when available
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
                    "gender": gender,
                    "f0_hz": float(f0_hz),
                    "p25_f0_hz": float(p25_f0),
                    "vtl_hz": float(vtl_hz),
                    "chest_ratio": float(chest_ratio),
                    "snr_db": snr_db,
                    "on_screen_face_id": on_face,
                    "is_voiceover": is_vo,
                    "visual_age_est": vis_age,
                    "pyannote_spk": init_spk,
                }
            )

        # 5) Partition into initial clusters respecting pyannote labels, hard gender partitioning,
        #    cross-speaker splits, and acoustic VTL compatibility, then run Anti-Fragmentation Merge Pass.
        clusters: list[dict[str, Any]] = []
        if py_turns and all(ti["pyannote_spk"] is not None for ti in turn_infos):
            by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for ti in turn_infos:
                by_key.setdefault((str(ti["pyannote_spk"]), str(ti["gender"])), []).append(ti)
            for (_, g_val), items in by_key.items():
                sub_clusters: list[dict[str, Any]] = []
                for ti in items:
                    best_sub = None
                    best_sim = -1.0
                    ti_parent = ti.get("split_from_segment_id")
                    for cl in sub_clusters:
                        cl_parents = {x.get("split_from_segment_id") for x in cl["turns"] if x.get("split_from_segment_id")}
                        if ti_parent and ti_parent in cl_parents:
                            continue
                        faces_cl = {x["on_screen_face_id"] for x in cl["turns"] if x["on_screen_face_id"]}
                        same_face = bool(ti["on_screen_face_id"] and ti["on_screen_face_id"] in faces_cl)
                        vtl_mean = float(np.mean([x["vtl_hz"] for x in cl["turns"]]))
                        if not same_face and abs(vtl_mean - ti["vtl_hz"]) >= 240.0:
                            continue
                        sim = _cosine_sim(cl["centroid"], ti["emb"])
                        req = 0.45 if same_face else 0.50
                        if sim >= req and sim > best_sim:
                            best_sim = sim
                            best_sub = cl
                    if best_sub is None:
                        sub_clusters.append(
                            {
                                "gender": g_val,
                                "turns": [ti],
                                "centroid": ti["emb"].copy(),
                            }
                        )
                    else:
                        best_sub["turns"].append(ti)
                        cen = np.mean([x["emb"] for x in best_sub["turns"]], axis=0)
                        cn = float(np.linalg.norm(cen))
                        best_sub["centroid"] = (cen / cn) if cn > 1e-8 else ti["emb"]
                clusters.extend(sub_clusters)
        else:
            for ti in turn_infos:
                best_c = None
                best_sim = -1.0
                ti_parent = ti.get("split_from_segment_id")
                for cl in clusters:
                    if cl["gender"] != ti["gender"]:
                        continue
                    cl_parents = {x.get("split_from_segment_id") for x in cl["turns"] if x.get("split_from_segment_id")}
                    if ti_parent and ti_parent in cl_parents:
                        continue
                    vtl_mean = float(np.mean([x["vtl_hz"] for x in cl["turns"]]))
                    sim = _cosine_sim(cl["centroid"], ti["emb"])
                    same_face = (
                        ti["on_screen_face_id"] is not None
                        and ti["on_screen_face_id"] in {x["on_screen_face_id"] for x in cl["turns"] if x["on_screen_face_id"]}
                    )
                    if not same_face and abs(vtl_mean - ti["vtl_hz"]) >= 240.0:
                        continue
                    req_sim = 0.45 if same_face else 0.62
                    if sim >= req_sim and sim > best_sim:
                        best_sim = sim
                        best_c = cl
                if best_c is None:
                    clusters.append(
                        {
                            "gender": ti["gender"],
                            "turns": [ti],
                            "centroid": ti["emb"].copy(),
                        }
                    )
                else:
                    best_c["turns"].append(ti)
                    cen = np.mean([x["emb"] for x in best_c["turns"]], axis=0)
                    cn = float(np.linalg.norm(cen))
                    best_c["centroid"] = (cen / cn) if cn > 1e-8 else ti["emb"]

        # Iterative Anti-Fragmentation Merge Pass across initial clusters
        merged = True
        while merged and len(clusters) > 1:
            merged = False
            best_pair: tuple[int, int] | None = None
            best_pair_sim = -1.0
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    ca, cb = clusters[i], clusters[j]
                    if ca["gender"] != cb["gender"]:
                        continue
                    faces_a = {x["on_screen_face_id"] for x in ca["turns"] if x["on_screen_face_id"]}
                    faces_b = {x["on_screen_face_id"] for x in cb["turns"] if x["on_screen_face_id"]}
                    shared_face = bool(faces_a & faces_b)
                    parents_a = {x.get("split_from_segment_id") for x in ca["turns"] if x.get("split_from_segment_id")}
                    parents_b = {x.get("split_from_segment_id") for x in cb["turns"] if x.get("split_from_segment_id")}
                    if (parents_a & parents_b) and not shared_face:
                        continue
                    cos_ab = _cosine_sim(ca["centroid"], cb["centroid"])
                    vtl_a = float(np.mean([x["vtl_hz"] for x in ca["turns"]]))
                    vtl_b = float(np.mean([x["vtl_hz"] for x in cb["turns"]]))
                    if not shared_face and abs(vtl_a - vtl_b) >= 240.0:
                        continue
                    can_merge = (cos_ab >= 0.62) or (shared_face and cos_ab >= 0.45)
                    if can_merge and cos_ab > best_pair_sim:
                        best_pair_sim = cos_ab
                        best_pair = (i, j)
            if best_pair is not None:
                ia, ib = best_pair
                ca, cb = clusters[ia], clusters[ib]
                ca["turns"].extend(cb["turns"])
                cen = np.mean([x["emb"] for x in ca["turns"]], axis=0)
                cn = float(np.linalg.norm(cen))
                ca["centroid"] = (cen / cn) if cn > 1e-8 else ca["centroid"]
                clusters.pop(ib)
                merged = True

        # Order canonical speakers chronologically by first onset
        clusters.sort(key=lambda cl: min(float(x["start_s"]) for x in cl["turns"]))

        # 6) Build canonical characters, clean `stage3_refs/SPEAKER_XX.wav`, and lock distinct commercial_safe artists
        bank = ActorVoiceBank(self.settings, commercial_safe_only=eff_comm_safe)
        refs_dir = ckpt_dir / "stage3_refs"
        used_artist_ids: set[str] = set()
        characters: list[Stage3Character] = []
        turn_to_char: dict[str, Stage3Character] = {}

        for spk_idx, cl in enumerate(clusters):
            speaker_id = f"SPEAKER_{spk_idx:02d}"
            c_turns = sorted(cl["turns"], key=lambda x: float(x["start_s"]))
            durs = [max(0.2, float(x["end_s"]) - float(x["start_s"])) for x in c_turns]
            tot_w = sum(durs) or 1.0
            med_f0 = float(sum(float(x["f0_hz"]) * w for x, w in zip(c_turns, durs)) / tot_w)
            p25_f0 = float(sum(float(x["p25_f0_hz"]) * w for x, w in zip(c_turns, durs)) / tot_w)
            med_vtl = float(sum(float(x["vtl_hz"]) * w for x, w in zip(c_turns, durs)) / tot_w)
            vis_ages = [float(x["visual_age_est"]) for x in c_turns if x.get("visual_age_est") is not None]

            face_counts: dict[str, int] = {}
            for x in c_turns:
                fid = x.get("on_screen_face_id")
                if fid:
                    face_counts[str(fid)] = face_counts.get(str(fid), 0) + 1
            dom_face = max(face_counts.items(), key=lambda kv: kv[1])[0] if face_counts else None

            age_band, timbre = _estimate_spectral_age_band(
                gender=cl["gender"],
                p25_f0_hz=p25_f0,
                median_f0_hz=med_f0,
                vtl_hz=med_vtl,
                visual_ages=vis_ages,
            )

            ref_wav_path, ref_dur, ref_snr, ref_text = self._build_speaker_ref_wav(
                speaker_id=speaker_id,
                speaker_turns=c_turns,
                dlg_16k=dlg_16k,
                refs_dir=refs_dir,
            )

            matched_artist = bank.match_artist_for_character(
                gender=cl["gender"],
                median_f0_hz=med_f0,
                formant_vtl_hz=med_vtl,
                target_language=target_language,
                speaker_index=spk_idx,
                used_artist_ids=used_artist_ids,
                age_band=age_band,
                timbre_profile=timbre,
                commercial_safe_only=eff_comm_safe,
            )
            if matched_artist is not None:
                used_artist_ids.add(matched_artist.artist_id)

            char = Stage3Character(
                speaker_id=speaker_id,
                gender=cl["gender"],
                age_band=age_band,
                timbre_profile=timbre,
                visual_face_cluster_id=dom_face,
                locked_artist_id=matched_artist.artist_id if matched_artist else None,
                locked_artist_name=matched_artist.display_name if matched_artist else "On-Screen Actor Clone",
                locked_artist_commercial_safe=bool(matched_artist.commercial_safe) if matched_artist else True,
                ref_wav_path=str(ref_wav_path),
                ref_duration_s=ref_dur,
                ref_snr_db=ref_snr,
                ref_text=ref_text,
                turn_count=len(c_turns),
                total_speech_s=round(sum(max(0.0, float(x["end_s"]) - float(x["start_s"])) for x in c_turns), 3),
                median_f0_hz=round(med_f0, 2),
                vtl_formant_hz=round(med_vtl, 2),
                visual_age_est=round(float(np.mean(vis_ages)), 1) if vis_ages else None,
            )
            characters.append(char)
            for x in c_turns:
                turn_to_char[str(x["turn_id"])] = char

        # 7) Assemble final chronological turn records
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
