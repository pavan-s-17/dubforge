"""Shared FFmpeg/FFprobe subprocess wrappers, WAV I/O, and Silero/DSP VAD helpers."""

from __future__ import annotations

import json
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import signal

try:
    import soundfile as sf  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dep
    sf = None

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dep
    ort = None


@dataclass(slots=True)
class MediaInfo:
    """Probed media stream properties."""

    duration_sec: float
    width: int
    height: int
    fps: float
    audio_sample_rate: int
    audio_channels: int
    has_video: bool
    has_audio: bool
    video_codec: str
    audio_codec: str


@dataclass(slots=True)
class VadInterval:
    """Speech activity interval in seconds."""

    start_sec: float
    end_sec: float
    confidence: float


def run_media_cmd(
    args: Sequence[str],
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute an external binary (ffmpeg/ffprobe) reliably on Windows with shell=False."""
    cmd = [str(a) for a in args]
    result = subprocess.run(
        cmd,
        shell=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit={result.returncode}): {' '.join(cmd)}\n"
            f"STDERR:\n{result.stderr.strip()}"
        )
    return result


def _parse_rate(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    return float(rate_str)


def probe_media(source_path: Path, ffprobe_bin: str = "ffprobe") -> MediaInfo:
    """Inspect video and audio stream metadata via ffprobe."""
    if not source_path.exists():
        raise FileNotFoundError(f"Media file not found: {source_path}")

    res = run_media_cmd(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(source_path),
        ]
    )
    payload = json.loads(res.stdout or "{}")
    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0.0:
        for stream in (video_stream, audio_stream):
            if stream and stream.get("duration"):
                duration = max(duration, float(stream["duration"]))

    width = int(video_stream.get("width") or 0) if video_stream else 0
    height = int(video_stream.get("height") or 0) if video_stream else 0
    fps = (
        _parse_rate(
            video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
        )
        if video_stream
        else 0.0
    )
    audio_sr = int(audio_stream.get("sample_rate") or 48000) if audio_stream else 48000
    audio_ch = int(audio_stream.get("channels") or 2) if audio_stream else 2

    return MediaInfo(
        duration_sec=duration,
        width=width,
        height=height,
        fps=round(fps, 4),
        audio_sample_rate=audio_sr,
        audio_channels=audio_ch,
        has_video=video_stream is not None,
        has_audio=audio_stream is not None,
        video_codec=str(video_stream.get("codec_name") or "") if video_stream else "",
        audio_codec=str(audio_stream.get("codec_name") or "") if audio_stream else "",
    )


def extract_wav(
    input_path: Path,
    output_wav: Path,
    sample_rate: int = 44100,
    channels: int = 2,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Extract uncompressed PCM 16-bit WAV audio from a video or audio file."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    run_media_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(input_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(output_wav),
        ]
    )
    return output_wav


def read_wav_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read WAV file as float32 array of shape (num_samples, channels) in [-1.0, 1.0]."""
    if sf is not None:
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float32), int(sr)

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        pcm = pcm.reshape(-1, channels)
    else:
        pcm = pcm.reshape(-1, 1)
    return pcm, sr


def write_wav_pcm16(
    wav_path: Path,
    audio: np.ndarray,
    sample_rate: int,
) -> Path:
    """Write float32 or int16 audio array to 16-bit PCM WAV safely."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    if sf is not None:
        sf.write(str(wav_path), pcm16, sample_rate, subtype="PCM_16")
        return wav_path

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(pcm16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return wav_path


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert (N, C) or (N,) audio to 1D float32 mono."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.shape[1] == 1:
        return arr[:, 0]
    return np.mean(arr, axis=1, dtype=np.float32)


def resample_mono(audio_mono: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1D audio deterministically with polyphase filtering."""
    if src_sr == dst_sr or audio_mono.size == 0:
        return audio_mono.astype(np.float32, copy=False)
    gcd = int(np.gcd(src_sr, dst_sr))
    up = dst_sr // gcd
    down = src_sr // gcd
    return signal.resample_poly(audio_mono, up, down).astype(np.float32)


def slice_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
) -> np.ndarray:
    """Return audio slice between start_sec and end_sec clamped to bounds."""
    n_samples = audio.shape[0]
    start_idx = max(0, min(n_samples, int(round(start_sec * sample_rate))))
    end_idx = max(start_idx, min(n_samples, int(round(end_sec * sample_rate))))
    return audio[start_idx:end_idx]


def detect_vad_intervals(
    audio_16k_mono: np.ndarray,
    sample_rate: int = 16000,
    silero_onnx_path: Path | None = None,
    min_speech_sec: float = 0.22,
    min_silence_sec: float = 0.28,
    onset_threshold: float = 0.35,
    speech_pad_sec: float = 0.06,
) -> tuple[list[VadInterval], str]:
    """
    Detect voice activity intervals using Silero VAD ONNX when present,
    or a calibrated multi-band spectral-flux + adaptive RMS VAD fallback.
    Defaults match v2.4 tight Stage 2 sensitivity (threshold=0.35, min_speech=220ms,
    min_silence=280ms, speech_pad=60ms).

    Returns (intervals, backend_name).
    """
    if audio_16k_mono.size == 0:
        return [], "empty"

    if sample_rate != 16000:
        audio_16k = resample_mono(audio_16k_mono, sample_rate, 16000)
        sr = 16000
    else:
        audio_16k = audio_16k_mono
        sr = sample_rate

    cand_onnx = silero_onnx_path
    if cand_onnx is not None and not cand_onnx.exists():
        alt_vad = cand_onnx.parent / "vad" / cand_onnx.name
        if alt_vad.exists():
            cand_onnx = alt_vad

    if cand_onnx is not None and cand_onnx.exists() and ort is not None:
        try:
            intervals = _run_silero_vad_onnx(
                audio_16k,
                sr,
                cand_onnx,
                min_speech_sec,
                min_silence_sec,
                onset_threshold=onset_threshold,
                speech_pad_sec=speech_pad_sec,
            )
            return intervals, "silero_vad_onnx"
        except Exception:
            # Fall back transparently to calibrated multi-band DSP VAD if ONNX graph mismatches.
            pass

    intervals = _run_dsp_vad(
        audio_16k,
        sr,
        min_speech_sec,
        min_silence_sec,
        onset_threshold=onset_threshold,
        speech_pad_sec=speech_pad_sec,
    )
    return intervals, "calibrated_dsp_vad"


_SILERO_SESSION_CACHE: dict[str, "ort.InferenceSession"] = {}


def _get_silero_session(onnx_path: Path) -> "ort.InferenceSession":
    key = str(onnx_path.resolve())
    if key not in _SILERO_SESSION_CACHE:
        _SILERO_SESSION_CACHE[key] = ort.InferenceSession(
            key, providers=["CPUExecutionProvider"]
        )
    return _SILERO_SESSION_CACHE[key]


def _run_silero_vad_onnx(
    audio_16k: np.ndarray,
    sr: int,
    onnx_path: Path,
    min_speech_sec: float,
    min_silence_sec: float,
    onset_threshold: float = 0.35,
    speech_pad_sec: float = 0.06,
) -> list[VadInterval]:
    session = _get_silero_session(onnx_path)
    input_names = {inp.name: inp for inp in session.get_inputs()}

    chunk_size = 512
    probs: list[float] = []

    if "state" in input_names:
        # Silero VAD v5 ONNX signature (input + state + sr)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        sr_arr = np.array(sr, dtype=np.int64)
        for offset in range(0, len(audio_16k), chunk_size):
            win = audio_16k[offset : offset + chunk_size]
            if len(win) < chunk_size:
                win = np.pad(win, (0, chunk_size - len(win)))
            x = np.concatenate([context, win.reshape(1, -1)], axis=1).astype(np.float32)
            out, state = session.run(None, {"input": x, "state": state, "sr": sr_arr})
            context = x[:, -64:]
            probs.append(float(out.squeeze()))
    else:
        # Silero VAD v4 ONNX signature (input + h + c + sr)
        h = np.zeros((2, 1, 64), dtype=np.float32)
        c = np.zeros((2, 1, 64), dtype=np.float32)
        sr_arr = np.array([sr], dtype=np.int64)
        for offset in range(0, len(audio_16k), chunk_size):
            win = audio_16k[offset : offset + chunk_size]
            if len(win) < chunk_size:
                win = np.pad(win, (0, chunk_size - len(win)))
            out, h, c = session.run(
                None, {"input": win.reshape(1, -1), "h": h, "c": c, "sr": sr_arr}
            )
            probs.append(float(out.squeeze()))

    return _probabilities_to_intervals(
        np.asarray(probs, dtype=np.float32),
        frame_hop_sec=chunk_size / float(sr),
        total_duration_sec=len(audio_16k) / float(sr),
        threshold=onset_threshold,
        sustain_threshold=max(0.18, onset_threshold - 0.09),
        min_speech_sec=min_speech_sec,
        min_silence_sec=min_silence_sec,
        speech_pad_sec=speech_pad_sec,
    )


def _run_dsp_vad(
    audio_16k: np.ndarray,
    sr: int,
    min_speech_sec: float,
    min_silence_sec: float,
    onset_threshold: float = 0.35,
    speech_pad_sec: float = 0.06,
) -> list[VadInterval]:
    total_dur = len(audio_16k) / float(sr)
    if total_dur <= 0.05:
        return []

    # Bandpass 200-3800 Hz focuses on vocal fundamental + F1/F2/F3 formants
    sos = signal.butter(4, [200.0, 3800.0], btype="bandpass", fs=sr, output="sos")
    band = signal.sosfiltfilt(sos, audio_16k).astype(np.float32)

    frame_len = int(0.025 * sr)  # 25ms
    hop_len = int(0.010 * sr)    # 10ms
    if len(band) < frame_len:
        rms = float(np.sqrt(np.mean(band * band) + 1e-12))
        if rms > 0.012:
            return [VadInterval(0.0, round(total_dur, 3), 0.75)]
        return []

    n_frames = 1 + (len(band) - frame_len) // hop_len
    frames = np.lib.stride_tricks.sliding_window_view(band, frame_len)[::hop_len][:n_frames]
    raw_frames = np.lib.stride_tricks.sliding_window_view(audio_16k, frame_len)[::hop_len][:n_frames]

    rms_band = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_full = np.sqrt(np.mean(raw_frames * raw_frames, axis=1) + 1e-12)
    band_ratio = rms_band / (rms_full + 1e-9)

    # Multi-band spectral flux across vocal formants catches consonant/vowel articulation
    win = np.hanning(frame_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * win, axis=1)) + 1e-9
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    b_lo = np.sum(mag[:, (freqs >= 200.0) & (freqs < 900.0)], axis=1)
    b_mid = np.sum(mag[:, (freqs >= 900.0) & (freqs < 2400.0)], axis=1)
    b_hi = np.sum(mag[:, (freqs >= 2400.0) & (freqs <= 3800.0)], axis=1)
    mb = np.stack([b_lo, b_mid, b_hi], axis=1)
    mb_norm = mb / (np.linalg.norm(mb, axis=1, keepdims=True) + 1e-8)
    flux = np.zeros(n_frames, dtype=np.float32)
    if n_frames > 1:
        flux[1:] = np.linalg.norm(np.diff(mb_norm, axis=0), axis=1)

    rms_db = 20.0 * np.log10(rms_band + 1e-9)
    # Local baseline resistance: prevent a short thunder/SFX spike from raising threshold chunk-wide
    noise_floor_db = float(np.percentile(rms_db, 15))
    peak_db = float(np.percentile(rms_db, 82))
    dynamic_thresh_db = max(-48.0, min(-26.0, noise_floor_db + max(5.0, 0.30 * (peak_db - noise_floor_db))))

    # Lower post-impact floor: calm speech (>= -38 dB) right after loud SFX bursts stays above threshold
    snr_score = np.clip((rms_db - dynamic_thresh_db + 5.0) / 14.0, 0.0, 1.0)
    band_gate = np.clip((band_ratio - 0.15) / 0.35, 0.0, 1.0)
    flux_score = np.clip((flux - 0.03) / 0.22, 0.0, 1.0)
    probs = (0.62 * snr_score + 0.23 * band_gate + 0.15 * flux_score).astype(np.float32)

    # Smooth over 50ms to preserve rapid back-and-forth exchanges cleanly
    kernel = np.ones(5, dtype=np.float32) / 5.0
    probs_smooth = np.convolve(probs, kernel, mode="same")

    return _probabilities_to_intervals(
        probs_smooth,
        frame_hop_sec=hop_len / float(sr),
        total_duration_sec=total_dur,
        threshold=min(0.42, onset_threshold + 0.04),
        sustain_threshold=max(0.22, onset_threshold - 0.09),
        min_speech_sec=min_speech_sec,
        min_silence_sec=min_silence_sec,
        speech_pad_sec=speech_pad_sec,
    )


def _probabilities_to_intervals(
    probs: np.ndarray,
    frame_hop_sec: float,
    total_duration_sec: float,
    threshold: float,
    min_speech_sec: float,
    min_silence_sec: float,
    sustain_threshold: float | None = None,
    speech_pad_sec: float = 0.06,
) -> list[VadInterval]:
    sust = threshold if sustain_threshold is None else min(threshold, float(sustain_threshold))
    raw_segments: list[tuple[float, float, float]] = []

    in_seg = False
    seg_start_idx = 0
    for idx, p in enumerate(probs):
        if not in_seg and p >= threshold:
            in_seg = True
            seg_start_idx = idx
        elif in_seg and p < sust:
            in_seg = False
            s_t = seg_start_idx * frame_hop_sec
            e_t = min(total_duration_sec, idx * frame_hop_sec)
            conf = float(np.mean(probs[seg_start_idx:idx]))
            raw_segments.append((s_t, e_t, conf))

    if in_seg:
        s_t = seg_start_idx * frame_hop_sec
        e_t = total_duration_sec
        conf = float(np.mean(probs[seg_start_idx:]))
        raw_segments.append((s_t, e_t, conf))

    if not raw_segments:
        return []

    # Bridge gaps shorter than min_silence_sec
    merged: list[tuple[float, float, float]] = [raw_segments[0]]
    for s_t, e_t, conf in raw_segments[1:]:
        prev_s, prev_e, prev_c = merged[-1]
        if (s_t - prev_e) < min_silence_sec:
            dur1 = max(0.01, prev_e - prev_s)
            dur2 = max(0.01, e_t - s_t)
            weighted_c = (prev_c * dur1 + conf * dur2) / (dur1 + dur2)
            merged[-1] = (prev_s, e_t, weighted_c)
        else:
            merged.append((s_t, e_t, conf))

    filtered = [
        (s_t, e_t, conf)
        for s_t, e_t, conf in merged
        if (e_t - s_t) >= min_speech_sec
    ]
    if not filtered:
        return []

    # Apply speech_pad_sec cleanly without crossing adjacent segment midpoints
    pad = max(0.0, float(speech_pad_sec))
    out: list[VadInterval] = []
    for idx, (s_t, e_t, conf) in enumerate(filtered):
        min_s = 0.0 if idx == 0 else max(out[-1].end_sec, 0.5 * (filtered[idx - 1][1] + s_t))
        max_e = (
            total_duration_sec
            if idx + 1 >= len(filtered)
            else min(total_duration_sec, 0.5 * (e_t + filtered[idx + 1][0]))
        )
        ps = max(min_s, s_t - pad)
        pe = min(max_e, e_t + pad)
        out.append(
            VadInterval(
                start_sec=round(ps, 3),
                end_sec=round(max(ps, pe), 3),
                confidence=round(conf, 3),
            )
        )
    return out
