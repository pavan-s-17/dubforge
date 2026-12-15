"""Loop-free ONNX CTC ASR across all 22 scheduled Indian languages using
manasdutta04/indic-conformer-600m-multilingual-onnx (MIT, 8-bit quantized CTC).
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from engine.config import DubForgeSettings

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover
    ort = None

INDIC_CONFORMER_REPO_ID = "manasdutta04/indic-conformer-600m-multilingual-onnx"

INDIC_22_LANGS: frozenset[str] = frozenset(
    {
        "as",
        "bn",
        "brx",
        "doi",
        "gu",
        "hi",
        "kn",
        "kok",
        "ks",
        "mai",
        "ml",
        "mni",
        "mr",
        "ne",
        "or",
        "pa",
        "sa",
        "sat",
        "sd",
        "ta",
        "te",
        "ur",
    }
)

_INDIC_NAME_ALIASES: dict[str, str] = {
    "assamese": "as",
    "bengali": "bn",
    "bodo": "brx",
    "dogri": "doi",
    "gujarati": "gu",
    "hindi": "hi",
    "kannada": "kn",
    "konkani": "kok",
    "kashmiri": "ks",
    "maithili": "mai",
    "malayalam": "ml",
    "manipuri": "mni",
    "marathi": "mr",
    "nepali": "ne",
    "odia": "or",
    "oriya": "or",
    "punjabi": "pa",
    "sanskrit": "sa",
    "santali": "sat",
    "sindhi": "sd",
    "tamil": "ta",
    "telugu": "te",
    "urdu": "ur",
}

_REQUIRED_ASSETS = (
    "encoder.onnx",
    "ctc_decoder.onnx",
    "languages.json",
    "mel_filters.f32",
)


def normalize_indic_language(lang: str | None) -> str:
    """Normalize a 2/3-letter code or name into a canonical INDIC_22_LANGS code if possible."""
    clean = (lang or "").strip().lower()
    if clean in INDIC_22_LANGS:
        return clean
    if clean in _INDIC_NAME_ALIASES:
        return _INDIC_NAME_ALIASES[clean]
    if len(clean) >= 3 and clean[:3] in INDIC_22_LANGS:
        return clean[:3]
    if len(clean) >= 2 and clean[:2] in INDIC_22_LANGS:
        return clean[:2]
    return clean


def is_indic_22_language(lang: str | None) -> bool:
    """Return True if language maps to one of the 22 IndicConformer scheduled languages."""
    return normalize_indic_language(lang) in INDIC_22_LANGS


@dataclass(slots=True)
class IndicASRResult:
    """Decoded CTC output and frame-aligned word timings from IndicConformer ONNX."""

    text: str
    language: str
    words: list[dict[str, Any]] = field(default_factory=list)
    avg_logprob: float = -0.25
    no_speech_prob: float = 0.05
    backend: str = "indic-conformer-600m-onnx"


class IndicConformerASR:
    """Thread-safe local 8-bit ONNX CTC recognizer across 22 Indian languages (zero AR loops)."""

    _LOCK = threading.Lock()
    _CACHE: dict[str, tuple[Any, Any, np.ndarray, dict[str, Any]]] = {}

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings
        self.model_dir = settings.models_dir / "indic_conformer_onnx"

    def is_available_local(self) -> bool:
        return all((self.model_dir / fname).exists() for fname in _REQUIRED_ASSETS)

    def ensure_model_files(self, auto_download: bool = True) -> Path:
        """Ensure all 4 ONNX/vocab/mel assets exist in `models/indic_conformer_onnx/`."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        missing = [fname for fname in _REQUIRED_ASSETS if not (self.model_dir / fname).exists()]
        if missing:
            if not auto_download:
                raise FileNotFoundError(
                    f"IndicConformer ONNX missing files {missing} in {self.model_dir}"
                )
            try:
                from huggingface_hub import hf_hub_download  # type: ignore

                for fname in ("README.md",) + _REQUIRED_ASSETS:
                    target = self.model_dir / fname
                    if not target.exists():
                        logger.info("Downloading %s/%s into %s...", INDIC_CONFORMER_REPO_ID, fname, self.model_dir)
                        hf_hub_download(
                            repo_id=INDIC_CONFORMER_REPO_ID,
                            filename=fname,
                            local_dir=str(self.model_dir),
                        )
            except Exception as exc:
                raise RuntimeError(
                    f"Unable to cache {INDIC_CONFORMER_REPO_ID} in {self.model_dir}: {exc}"
                ) from exc
        return self.model_dir

    def _load_bundle(self, auto_download: bool = True) -> tuple[Any, Any, np.ndarray, dict[str, Any]]:
        if ort is None:
            raise RuntimeError("onnxruntime is required for IndicConformerASR.")
        mdir = self.ensure_model_files(auto_download=auto_download)
        key = str(mdir.resolve())
        with self._LOCK:
            if key not in self._CACHE:
                logger.info("Loading IndicConformer-600M-ONNX (int8 CTC) from %s", mdir)
                enc_sess = ort.InferenceSession(
                    str(mdir / "encoder.onnx"), providers=["CPUExecutionProvider"]
                )
                dec_sess = ort.InferenceSession(
                    str(mdir / "ctc_decoder.onnx"), providers=["CPUExecutionProvider"]
                )
                fb_raw = np.fromfile(mdir / "mel_filters.f32", dtype="<f4")
                if fb_raw.size != 257 * 80:
                    raise ValueError(f"Unexpected mel_filters.f32 element count: {fb_raw.size}")
                # Check orientation (lowest filter bank peaks in lowest FFT bins 0..10)
                cand_257x80 = fb_raw.reshape(257, 80)
                if float(np.sum(cand_257x80[:12, 0])) > 0.0:
                    fb = cand_257x80.T.astype(np.float32)  # (80, 257)
                else:
                    fb = fb_raw.reshape(80, 257).astype(np.float32)
                langs = json.loads((mdir / "languages.json").read_text(encoding="utf-8"))
                self._CACHE[key] = (enc_sess, dec_sess, fb, langs)
            return self._CACHE[key]

    @staticmethod
    def _compute_logmel_features(audio_16k: np.ndarray, filterbank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute [1, 80, T] normalized log-mel spectrogram matching NeMo / Dubhashi preprocessing."""
        y = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if y.size < 400:
            y = np.pad(y, (0, 400 - y.size), mode="constant")
        # Pre-emphasis 0.97
        y_pre = np.empty_like(y)
        y_pre[0] = y[0]
        y_pre[1:] = y[1:] - 0.97 * y[:-1]

        # Reflect pad 256 samples on each side (n_fft=512, hop=160, symmetric 400 Hann centered in 512)
        y_pad = np.pad(y_pre, (256, 256), mode="reflect")
        win = np.zeros(512, dtype=np.float32)
        win[56:456] = np.hanning(400).astype(np.float32)

        n_frames = 1 + (len(y_pad) - 512) // 160
        frames = np.lib.stride_tricks.sliding_window_view(y_pad, 512)[::160][:n_frames]
        spec = np.fft.rfft(frames * win, n=512, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

        mel = np.matmul(filterbank, power.T)  # (80, n_frames)
        log_mel = np.log(mel + np.float32(2.0**-24))
        mean = np.mean(log_mel, axis=1, keepdims=True)
        ddof = 1 if n_frames > 1 else 0
        std = np.std(log_mel, axis=1, keepdims=True, ddof=ddof)
        norm_mel = ((log_mel - mean) / (std + 1e-5))[np.newaxis, :, :].astype(np.float32)
        length = np.array([n_frames], dtype=np.int64)
        return norm_mel, length

    @staticmethod
    def _log_softmax_2d(logits: np.ndarray) -> np.ndarray:
        mx = np.max(logits, axis=1, keepdims=True)
        shifted = logits - mx
        return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True) + 1e-12)

    def transcribe_slice(
        self,
        audio_16k: np.ndarray,
        language: str,
        offset_sec: float = 0.0,
        auto_download: bool = True,
    ) -> IndicASRResult:
        """Run non-autoregressive CTC ASR on 16kHz mono float32 audio for any of 22 Indic languages."""
        lang_code = normalize_indic_language(language)
        if lang_code not in INDIC_22_LANGS:
            raise ValueError(f"Language '{language}' is not supported by IndicConformer-600M-ONNX.")

        enc_sess, dec_sess, fb, langs = self._load_bundle(auto_download=auto_download)
        lang_cfg = langs[lang_code]
        ids: list[int] = lang_cfg["ids"]
        tokens: list[str] = lang_cfg["tokens"]
        blank_local = len(ids) - 1  # position of global blank id 5632

        feat, length = self._compute_logmel_features(audio_16k, fb)
        enc_out, enc_len = enc_sess.run(None, {"audio_signal": feat, "length": length})
        t_enc = int(enc_len[0]) if enc_len.size else enc_out.shape[2]
        enc_trimmed = enc_out[:, :, : max(1, t_enc)]
        raw_logprobs = dec_sess.run(None, {"encoder_output": enc_trimmed})[0][0]  # (T_enc, 5633)

        sub_logits = raw_logprobs[:, ids].astype(np.float32)  # (T_enc, 257)
        lsm = self._log_softmax_2d(sub_logits)
        seq = np.argmax(sub_logits, axis=1)

        # Track blank ratio for silence detection vs token density for authentic no_speech_prob
        blank_probs = np.exp(lsm[:, blank_local])

        frame_dur = 0.080
        piece_events: list[tuple[str, int, int, float]] = []
        tok_lps: list[float] = []
        prev_k = -1
        for t_idx in range(len(seq)):
            k = int(seq[t_idx])
            if k == blank_local:
                prev_k = k
                continue
            lp = float(lsm[t_idx, k])
            if k != prev_k:
                piece = tokens[k]
                if piece != "<unk>":
                    piece_events.append((piece, t_idx, t_idx + 1, lp))
                    tok_lps.append(lp)
            elif piece_events:
                # Extend frame end of repeated CTC token cleanly
                p_txt, s_f, _, p_lp = piece_events[-1]
                piece_events[-1] = (p_txt, s_f, t_idx + 1, max(p_lp, lp))
            prev_k = k

        # Group SentencePiece tokens into word timings cleanly
        words: list[dict[str, Any]] = []
        cur_chars: list[str] = []
        cur_sf = 0
        cur_ef = 0
        cur_lps: list[float] = []

        def _flush_word() -> None:
            w_txt = "".join(cur_chars).strip()
            if w_txt:
                w_prob = float(np.clip(np.exp(float(np.mean(cur_lps))), 0.01, 0.99)) if cur_lps else 0.85
                ws = round(max(0.0, offset_sec + cur_sf * frame_dur), 3)
                we = round(max(ws + 0.04, offset_sec + cur_ef * frame_dur), 3)
                words.append(
                    {
                        "word": w_txt,
                        "start_sec": ws,
                        "end_sec": we,
                        "probability": round(w_prob, 3),
                    }
                )

        for piece, sf, ef, lp in piece_events:
            starts_new = piece.startswith("\u2581")
            clean_piece = piece.replace("\u2581", "")
            if starts_new and cur_chars:
                _flush_word()
                cur_chars = []
                cur_lps = []
            if not cur_chars:
                cur_sf = sf
            cur_ef = ef
            if clean_piece:
                cur_chars.append(clean_piece)
            cur_lps.append(lp)
        if cur_chars:
            _flush_word()

        full_text = " ".join(w["word"] for w in words).strip()
        avg_logprob = round(float(np.mean(tok_lps)), 4) if tok_lps else -1.5
        if full_text and tok_lps:
            peak_tok_prob = float(np.exp(max(tok_lps)))
            density = len(piece_events) / max(1, len(seq))
            no_speech_prob = float(
                np.clip((1.0 - peak_tok_prob * 0.72) * max(0.08, 1.0 - min(0.82, density * 2.5)), 0.01, 0.45)
            )
        else:
            raw_blank = float(np.mean(blank_probs)) if blank_probs.size else 1.0
            no_speech_prob = float(np.clip(max(0.85, raw_blank), 0.0, 1.0))

        return IndicASRResult(
            text=full_text,
            language=lang_code,
            words=words,
            avg_logprob=avg_logprob,
            no_speech_prob=round(no_speech_prob, 4),
            backend=f"indic-conformer-600m-onnx:{lang_code}",
        )
