"""Cinema Emotion, Prosody, and Formant-Accurate Gender Analyzer (CPU-fast DSP)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

VALID_EMOTIONS: tuple[str, ...] = (
    "angry",
    "shouting",
    "happy",
    "surprised",
    "playful",
    "romantic",
    "pleading",
    "tense",
    "sarcastic",
    "neutral",
)


@dataclass(slots=True)
class EmotionAnalysis:
    """Acoustic prosody, emotion, loudness, and vocal-tract gender summary."""

    gender: str  # "male" | "female"
    gender_confidence: float
    pitch_median_hz: float
    pitch_iqr_hz: float
    vtl_formant_hz: float
    source_rms_db: float
    speaking_rate: float
    emotion: str
    intensity: float  # 0.2 - 2.0
    delivery_style: str
    chatterbox_exaggeration: float
    chatterbox_cfg_weight: float
    target_rms_db: float


def estimate_f0_distribution(audio_16k: np.ndarray, sr: int = 16000) -> tuple[float, float]:
    """Return (median_f0_hz, iqr_f0_hz) using autocorrelation over voiced 30ms windows."""
    frame_len = int(0.030 * sr)
    hop_len = int(0.015 * sr)
    if len(audio_16k) < frame_len:
        return 0.0, 0.0
    n_frames = 1 + (len(audio_16k) - frame_len) // hop_len
    frames = np.lib.stride_tricks.sliding_window_view(audio_16k, frame_len)[::hop_len][:n_frames]
    lag_min = max(1, int(sr / 400))
    lag_max = min(frame_len - 1, int(sr / 70))
    win = np.hanning(frame_len).astype(np.float32)

    pitches: list[float] = []
    for i in range(n_frames):
        f = frames[i] * win
        if float(np.sqrt(np.mean(f * f) + 1e-12)) < 0.012:
            continue
        ac = np.correlate(f, f, mode="full")[frame_len - 1 :]
        ac0 = float(ac[0]) + 1e-12
        sub = ac[lag_min:lag_max] / ac0
        best = int(np.argmax(sub))
        if float(sub[best]) >= 0.45:
            pitches.append(float(sr) / float(lag_min + best))

    if not pitches:
        return 0.0, 0.0
    arr = np.asarray(pitches, dtype=np.float32)
    q25, q75 = np.percentile(arr, [25, 75])
    return float(np.median(arr)), float(q75 - q25)


def _lpc_coefficients(frame: np.ndarray, order: int = 18) -> np.ndarray | None:
    """Levinson-Durbin / autocorrelation LPC coefficients cleanly in pure NumPy."""
    if len(frame) <= order + 2:
        return None
    pre = np.empty_like(frame)
    pre[0] = frame[0]
    pre[1:] = frame[1:] - 0.96 * frame[:-1]
    pre *= np.hanning(len(pre)).astype(np.float32)
    r = np.correlate(pre, pre, mode="full")[len(pre) - 1 : len(pre) + order]
    if r[0] <= 1e-10:
        return None
    toeplitz = np.empty((order, order), dtype=np.float64)
    for i in range(order):
        for j in range(order):
            toeplitz[i, j] = r[abs(i - j)]
    toeplitz += np.eye(order) * (r[0] * 1e-6)
    try:
        coeffs = np.linalg.solve(toeplitz, r[1 : order + 1])
    except np.linalg.LinAlgError:
        return None
    a = np.concatenate([[1.0], -coeffs])
    return a


def estimate_formant_spacing(audio_16k: np.ndarray, sr: int = 16000) -> tuple[float, float]:
    """
    Estimate upper vocal-tract resonance proxy `(f2_f3_mean_hz, chest_to_high_ratio)`
    via LPC magnitude-envelope peak picking (`signal.freqz` + `find_peaks`).

    Why both:
    - A shouting male at F0=210Hz keeps long vocal-tract formants (F2 ~ 1340-1650 Hz,
      F3 ~ 2420-2560 Hz -> mean ~1880-2100 Hz) even at high pitch.
    - A female voice exhibits higher F2/F3 resonance (> 2220 Hz mean; F3 ~ 2850-3150 Hz)
      due to a ~17% shorter vocal tract.
    """
    frame_len = int(0.032 * sr)
    hop_len = int(0.016 * sr)
    if len(audio_16k) < frame_len:
        return 1900.0, 1.0

    n_frames = 1 + (len(audio_16k) - frame_len) // hop_len
    frames = np.lib.stride_tricks.sliding_window_view(audio_16k, frame_len)[::hop_len][:n_frames]
    energies = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thresh = max(0.012, float(np.percentile(energies, 35)))

    f2_list: list[float] = []
    f3_list: list[float] = []
    step = max(1, n_frames // 28)
    for i in range(0, n_frames, step):
        if energies[i] < thresh:
            continue
        a = _lpc_coefficients(frames[i], order=16)
        if a is None:
            continue
        w, h = signal.freqz([1.0], a, worN=512, fs=sr)
        mag = 20.0 * np.log10(np.abs(h) + 1e-9)
        pks, _ = signal.find_peaks(mag, prominence=1.0, distance=3)
        pf = w[pks]
        p2 = pf[(pf >= 1050.0) & (pf <= 2450.0)]
        p3 = pf[(pf >= 2350.0) & (pf <= 3750.0)]
        if len(p2) >= 1:
            f2_list.append(float(p2[0]))
        if len(p3) >= 1:
            # Ensure F3 is strictly separated above selected F2 if both present in overlap
            cands = p3[p3 > (f2_list[-1] + 400.0)] if len(p2) >= 1 else p3
            if len(cands) >= 1:
                f3_list.append(float(cands[0]))

    if f2_list and f3_list:
        vtl_hz = 0.5 * (float(np.median(f2_list)) + float(np.median(f3_list)))
    elif f3_list:
        vtl_hz = float(np.median(f3_list)) * 0.78
    elif f2_list:
        vtl_hz = float(np.median(f2_list)) * 1.32
    else:
        vtl_hz = 1950.0

    # Deep sub-glottal male chest fundamental (75-160 Hz, avoiding female F0 range 185-260 Hz)
    spec = np.abs(np.fft.rfft(audio_16k * np.hanning(len(audio_16k)))) ** 2 + 1e-12
    f_bins = np.fft.rfftfreq(len(audio_16k), d=1.0 / sr)
    chest_e = float(np.sum(spec[(f_bins >= 75.0) & (f_bins <= 160.0)]))
    upper_e = float(np.sum(spec[(f_bins >= 1800.0) & (f_bins <= 3600.0)]))
    chest_ratio = chest_e / (upper_e + 1e-9)
    return vtl_hz, float(chest_ratio)


def analyze_gender_and_formants(
    audio_16k: np.ndarray, sr: int = 16000
) -> tuple[str, float, float, float]:
    """
    Classify speaker gender robustly using BOTH F0 pitch and LPC vocal-tract formants.
    Prevents shouting male actors (>180 Hz F0) with male vocal tract formants from being
    misclassified as female.
    Returns (gender, confidence, pitch_median_hz, vtl_formant_hz).
    """
    if audio_16k.size < int(0.15 * sr):
        return "male", 0.5, 130.0, 1850.0

    pitch_hz, _ = estimate_f0_distribution(audio_16k, sr)
    vtl_hz, chest_ratio = estimate_formant_spacing(audio_16k, sr)

    score_female = 0.0

    # Primary biomechanical cue: vocal-tract length via F2/F3 resonance
    if vtl_hz >= 2240.0:
        score_female += 0.65
    elif vtl_hz >= 2160.0:
        score_female += 0.25
    elif vtl_hz <= 2110.0:
        score_female -= 0.45

    if pitch_hz > 0.0:
        if pitch_hz >= 245.0 and vtl_hz >= 2140.0:
            score_female += 0.35
        elif pitch_hz >= 175.0:
            # Ambiguous pitch zone (female OR shouting male!): gate strictly by formants
            if vtl_hz >= 2200.0:
                score_female += 0.25
            elif vtl_hz <= 2120.0:
                score_female -= 0.15
        elif pitch_hz <= 155.0:
            score_female -= 0.50

    if chest_ratio >= 3.0 and vtl_hz < 2140.0:
        score_female -= 0.25

    gender = "female" if score_female >= 0.20 else "male"
    conf = float(np.clip(0.5 + abs(score_female) * 0.65, 0.5, 0.99))
    return gender, round(conf, 3), round(pitch_hz, 2), round(vtl_hz, 2)


def _estimate_speaking_rate(audio_16k: np.ndarray, sr: int = 16000, text: str = "") -> float:
    dur = max(0.25, len(audio_16k) / float(sr))
    words = len([w for w in text.split() if w.strip()])
    if words >= 2:
        wps = words / dur
        return round(float(np.clip(wps / 2.6, 0.65, 1.5)), 3)

    # Envelope modulation peaks (~syllable nuclei at 2-7 Hz)
    env = np.abs(audio_16k)
    win = max(1, int(0.03 * sr))
    sm = np.convolve(env, np.ones(win, dtype=np.float32) / win, mode="same")[:: int(0.02 * sr)]
    if len(sm) < 5:
        return 1.0
    thr = float(np.mean(sm) + 0.35 * np.std(sm))
    crossings = int(np.sum((sm[1:] >= thr) & (sm[:-1] < thr)))
    syl_rate = crossings / dur
    return round(float(np.clip(syl_rate / 4.2, 0.65, 1.45)), 3)


def map_emotion_to_synthesis_controls(
    emotion: str,
    intensity: float,
    source_rms_db: float,
    source_language: str = "en",
    target_language: str = "hi",
) -> dict[str, float]:
    """Map emotion + source loudness to Chatterbox exaggeration, cfg_weight, and target dBFS."""
    em = (emotion or "neutral").strip().lower()
    inten = float(np.clip(intensity, 0.2, 2.0))

    if em in ("shouting", "angry"):
        exag = float(np.clip(max(1.35, 1.1 + 0.38 * inten), 1.35, 1.85))
    elif em in ("playful", "comedic", "happy", "surprised"):
        exag = float(np.clip(0.82 + 0.22 * inten, 0.85, 1.25))
    elif em in ("romantic", "pleading", "tender"):
        exag = float(np.clip(0.55 + 0.18 * inten, 0.55, 0.88))
    elif em in ("tense", "serious", "sarcastic"):
        exag = float(np.clip(0.68 + 0.22 * inten, 0.70, 1.05))
    else:
        exag = float(np.clip(0.42 + 0.20 * inten, 0.35, 0.80))

    same_lang = (source_language or "")[:2].lower() == (target_language or "")[:2].lower()
    cfg_weight = 0.32 if same_lang else 0.0

    # Safe headroom window [-22 dBFS .. -5.5 dBFS] anchored to source RMS dBFS
    target_rms = float(np.clip(source_rms_db, -22.0, -5.5))
    return {
        "chatterbox_exaggeration": round(exag, 3),
        "chatterbox_cfg_weight": round(cfg_weight, 3),
        "target_rms_db": round(target_rms, 2),
    }


def detect_scene_acoustics(audio_16k: np.ndarray, sr: int = 16000) -> str:
    """
    Classify scene room acoustics ('indoor', 'hall', 'open-air') from decay tail energy,
    crest factor, and high-frequency air absorption so synthesized voices sit naturally in the mix.
    """
    if audio_16k is None or len(audio_16k) < int(0.35 * sr):
        return "indoor"

    win = max(1, int(0.025 * sr))
    n_win = len(audio_16k) // win
    if n_win < 6:
        return "indoor"
    frames = np.abs(audio_16k[: n_win * win].reshape(n_win, win))
    env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_e = float(np.max(env))
    if peak_e < 1e-5:
        return "indoor"
    # Reverb floor between words (25th percentile relative to active 85th percentile)
    p25 = float(np.percentile(env, 25))
    p85 = max(float(np.percentile(env, 85)), 1e-5)
    reverb_tail_ratio = p25 / p85

    spec = np.abs(np.fft.rfft(audio_16k * np.hanning(len(audio_16k)))) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(len(audio_16k), d=1.0 / sr)
    hf_e = float(np.sum(spec[(freqs >= 4000.0) & (freqs <= 7600.0)]))
    mid_e = max(float(np.sum(spec[(freqs >= 300.0) & (freqs <= 2500.0)])), 1e-9)
    air_ratio = hf_e / mid_e

    if reverb_tail_ratio >= 0.20:
        return "hall"
    if reverb_tail_ratio <= 0.055 and air_ratio >= 0.14:
        return "open-air"
    return "indoor"


def map_emotion_to_edge_tts_prosody(emotion: str, intensity: float) -> dict[str, str]:
    """
    Map dubbing emotion + intensity directly to authentic Edge-TTS SSML-safe prosody
    (`rate`, `pitch`, `volume`) so Indian neural voices stay expressive on CPU.
    """
    em = (emotion or "neutral").strip().lower()
    inten = float(np.clip(intensity, 0.2, 2.0))

    if em in ("shouting", "angry"):
        rate_pct = int(round(10 + 4 * min(1.5, inten)))
        pitch_hz = 4 if inten >= 1.2 else 3
        vol_pct = 15
    elif em in ("playful", "comedic", "happy", "surprised"):
        rate_pct = 8 if em != "surprised" else 6
        pitch_hz = 4 if em == "surprised" else 3
        vol_pct = 6
    elif em in ("romantic", "pleading", "tender"):
        rate_pct = -5
        pitch_hz = -2
        vol_pct = -5
    elif em in ("tense", "serious", "sarcastic"):
        rate_pct = 3
        pitch_hz = 1
        vol_pct = 4
    else:
        rate_pct = 0
        pitch_hz = 0
        vol_pct = 0

    return {
        "rate": f"{rate_pct:+d}%",
        "pitch": f"{pitch_hz:+d}Hz",
        "volume": f"{vol_pct:+d}%",
    }


def build_indic_parler_description(
    gender: str,
    emotion: str,
    intensity: float,
    speaker_label: str = "SPEAKER_00",
    speaking_rate: float = 1.0,
) -> str:
    """Build natural-language voice & emotion caption for ai4bharat/indic-parler-tts."""
    name = "Divya" if gender == "female" else "Rohit"
    em = (emotion or "neutral").lower()
    pace = "fast-paced" if speaking_rate > 1.12 else ("measured" if speaking_rate < 0.88 else "moderate-paced")

    if em in ("shouting", "angry") or intensity >= 1.35:
        style = f"furious, shouting, {pace} voice with intense anger and high vocal energy"
    elif em in ("playful", "comedic", "happy"):
        style = f"lively, warm, cheerful, expressive, {pace} tone with engaging animation"
    elif em == "surprised":
        style = f"surprised, animated, lifted-pitch, {pace} reaction tone"
    elif em in ("romantic", "pleading", "tender"):
        style = f"warm, tender, soft-spoken, {pace} intimate tone"
    elif em in ("tense", "sarcastic", "serious"):
        style = f"tense, crisp, dramatic, {pace} controlled delivery"
    else:
        style = f"clear, natural, {pace} conversational tone"

    return (
        f"{name} ({speaker_label}, {gender}) speaks in a {style}, "
        "close high-quality cinema recording with crisp articulation."
    )


def analyze_segment_emotion(
    audio_16k: np.ndarray,
    sr: int = 16000,
    source_text: str = "",
    hint_emotion: str | None = None,
    hint_intensity: float | None = None,
    hint_gender: str | None = None,
    speaker_gender: str | None = None,
    source_language: str = "en",
    target_language: str = "hi",
) -> EmotionAnalysis:
    """Analyze clean dialogue audio slice for emotion, loudness, speaking rate, and gender."""
    if audio_16k.size == 0:
        rms_db = -20.0
        spec_tilt = 0.5
        zcr = 0.05
        pitch_med, pitch_iqr, vtl_hz = 135.0, 15.0, 1850.0
        ac_gender, ac_conf = (speaker_gender if speaker_gender in ("male", "female") else "male"), 0.5
    else:
        rms = float(np.sqrt(np.mean(audio_16k * audio_16k) + 1e-12))
        rms_db = float(np.clip(20.0 * math.log10(max(rms, 1e-5)), -45.0, -3.0))

        # High-to-low spectral energy ratio detects strained shouting vs calm murmur
        spec = np.abs(np.fft.rfft(audio_16k * np.hanning(len(audio_16k)))) ** 2 + 1e-12
        freqs = np.fft.rfftfreq(len(audio_16k), d=1.0 / sr)
        low_e = float(np.sum(spec[(freqs >= 100.0) & (freqs <= 800.0)]))
        high_e = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 4000.0)]))
        spec_tilt = high_e / (low_e + 1e-9)
        zcr = float(np.mean(np.abs(np.diff(np.signbit(audio_16k)))))

        pitch_med, pitch_iqr = estimate_f0_distribution(audio_16k, sr)
        ac_gender, ac_conf, pitch_med, vtl_hz = analyze_gender_and_formants(audio_16k, sr)

    if hint_gender in ("male", "female"):
        # Trust Gemini audio gender unless strong acoustic VTL resonance strongly proves otherwise
        final_gender = hint_gender
        gender_conf = 0.98
        if ac_conf >= 0.92 and ac_gender != hint_gender and (
            (hint_gender == "female" and vtl_hz <= 2050.0)
            or (hint_gender == "male" and vtl_hz >= 2350.0 and pitch_med >= 210.0)
        ):
            final_gender = ac_gender
            gender_conf = ac_conf
    elif speaker_gender in ("male", "female") and ac_conf < 0.62:
        final_gender = speaker_gender
        gender_conf = 0.78
    else:
        final_gender = ac_gender
        gender_conf = ac_conf

    speaking_rate = _estimate_speaking_rate(audio_16k, sr, source_text)
    txt = (source_text or "").strip()

    # Determine emotion from hints -> acoustic prosody + punctuation cues
    if hint_emotion and hint_emotion.lower() in VALID_EMOTIONS:
        emotion = hint_emotion.lower()
    else:
        is_loud = rms_db >= -14.5 or (rms_db >= -17.0 and spec_tilt >= 0.45)
        is_strained = spec_tilt >= 0.65 or zcr >= 0.14 or "!" in txt
        is_soft = rms_db <= -21.5 and spec_tilt < 0.45

        if is_loud and (is_strained or pitch_iqr >= 28.0 or "!" in txt):
            emotion = "shouting" if rms_db >= -12.5 else "angry"
        elif is_soft and ("..." in txt or pitch_iqr < 24.0):
            emotion = "romantic"
        elif "?" in txt and pitch_iqr >= 24.0:
            emotion = "playful" if speaking_rate >= 1.02 else "tense"
        elif is_loud:
            emotion = "tense"
        else:
            emotion = "neutral"

    if hint_intensity is not None and 0.1 <= hint_intensity <= 2.0:
        # Gemini returns 0.1-1.0 or UI sends 0.2-2.0
        intensity = (
            round(float(np.clip(0.35 + 1.45 * hint_intensity, 0.2, 2.0)), 2)
            if hint_intensity <= 1.0 and emotion in ("angry", "shouting")
            else round(float(np.clip(hint_intensity, 0.2, 2.0)), 2)
        )
    else:
        if emotion in ("shouting", "angry"):
            intensity = round(float(np.clip(1.4 + max(0.0, (rms_db + 14.0) / 14.0), 1.4, 1.85)), 2)
        elif emotion == "playful":
            intensity = 1.05
        elif emotion in ("romantic", "pleading"):
            intensity = 0.70
        elif emotion in ("tense", "sarcastic"):
            intensity = 0.85
        else:
            intensity = 0.55

    controls = map_emotion_to_synthesis_controls(
        emotion=emotion,
        intensity=intensity,
        source_rms_db=rms_db,
        source_language=source_language,
        target_language=target_language,
    )
    style_desc = build_indic_parler_description(
        gender=final_gender,
        emotion=emotion,
        intensity=intensity,
        speaking_rate=speaking_rate,
    )
    return EmotionAnalysis(
        gender=final_gender,
        gender_confidence=round(gender_conf, 3),
        pitch_median_hz=round(pitch_med, 2),
        pitch_iqr_hz=round(pitch_iqr, 2),
        vtl_formant_hz=round(vtl_hz, 2),
        source_rms_db=round(rms_db, 2),
        speaking_rate=speaking_rate,
        emotion=emotion,
        intensity=intensity,
        delivery_style=style_desc,
        chatterbox_exaggeration=controls["chatterbox_exaggeration"],
        chatterbox_cfg_weight=controls["chatterbox_cfg_weight"],
        target_rms_db=controls["target_rms_db"],
    )


def infer_turn_emotion_from_audio(
    audio_16k: np.ndarray,
    sr: int = 16000,
    source_text: str = "",
    hint_emotion: str | None = None,
) -> dict[str, Any]:
    """
    Stage 5 acoustic + textual emotion estimator producing:
      emotion: neutral | angry | happy | surprised | sarcastic | pleading
      intensity: normalized scalar in [0.0, 1.0]
    from clean `stage1_dialogue.wav` RMS, peak dB, F0 span, and punctuation cues.
    """
    txt = (source_text or "").strip()
    if audio_16k is None or audio_16k.size < 64:
        return {
            "emotion": (hint_emotion or "neutral").lower(),
            "intensity": 0.45,
            "rms_db": -20.0,
            "peak_db": -12.0,
            "f0_span_hz": 0.0,
        }

    mono = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    peak = float(np.max(np.abs(mono)) + 1e-12)
    rms_db = round(float(np.clip(20.0 * math.log10(max(rms, 1e-5)), -45.0, -2.0)), 2)
    peak_db = round(float(np.clip(20.0 * math.log10(max(peak, 1e-5)), -45.0, 0.0)), 2)
    _, f0_iqr = estimate_f0_distribution(mono, sr)

    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    low_e = float(np.sum(spec[(freqs >= 100.0) & (freqs <= 800.0)]))
    high_e = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 4000.0)]))
    spec_tilt = high_e / (low_e + 1e-9)

    is_loud = rms_db >= -14.5 or peak_db >= -4.5 or (rms_db >= -16.8 and spec_tilt >= 0.48)
    has_q = "?" in txt
    has_exc = "!" in txt

    if hint_emotion and hint_emotion.strip().lower() in (
        "neutral", "angry", "happy", "surprised", "sarcastic", "pleading", "shouting", "playful", "romantic", "tense"
    ):
        em = hint_emotion.strip().lower()
    elif is_loud and (spec_tilt >= 0.52 or f0_iqr >= 26.0 or has_exc):
        em = "angry"
    elif any(k in txt for k in ("పెట్టాలి", "ఉండాలి", "చేయండి", "అండి", "please", "sorry", "प्लीज़", "दया", "ದಯವಿಟ್ಟು")) and not is_loud:
        em = "pleading"
    elif has_q and f0_iqr >= 24.0:
        em = "surprised" if rms_db >= -17.5 else "sarcastic"
    elif has_exc and rms_db >= -18.0:
        em = "happy" if f0_iqr >= 20.0 else "surprised"
    elif rms_db >= -17.0 and f0_iqr >= 30.0:
        em = "angry"
    else:
        em = "neutral"

    # Normalized intensity [0.15 .. 1.0] driven smoothly by active loudness & pitch excursion
    e_norm = float(np.clip((rms_db + 28.0) / 20.0, 0.0, 1.0))
    f_norm = float(np.clip(f0_iqr / 55.0, 0.0, 1.0))
    if em in ("angry", "shouting"):
        inten = 0.62 + 0.36 * max(e_norm, f_norm)
    elif em in ("surprised", "happy", "playful"):
        inten = 0.45 + 0.35 * (0.5 * e_norm + 0.5 * f_norm)
    elif em in ("sarcastic", "tense"):
        inten = 0.42 + 0.30 * e_norm
    elif em == "pleading":
        inten = 0.40 + 0.28 * f_norm
    else:
        inten = 0.25 + 0.30 * e_norm

    return {
        "emotion": em,
        "intensity": round(float(np.clip(inten, 0.15, 1.0)), 3),
        "rms_db": rms_db,
        "peak_db": peak_db,
        "f0_span_hz": round(float(f0_iqr), 2),
    }
