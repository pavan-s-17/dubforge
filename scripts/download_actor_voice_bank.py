"""Download and acoustically index a ₹0 Multi-Language Dubbing-Artist Voice Bank.

Builds `models/actor_voice_bank/` and `models/actor_voice_bank/actor_bank.json` by
streaming clean studio samples (`48 kHz` mono WAV) from open-license corpora:
- SPRINGLab IndicTTS (hi, te, kn, ta, ml, mr, bn, gu, pa, or, as, en) + optional AI4Bharat Rasa (CC-BY-4.0)
- AbstractTTS / Zenodo RAVDESS (high-intensity acting emotions)
- ylacombe/expresso (expressive acting styles, CC-BY-NC-4.0)
- AbstractTTS/CREMA-D & CLAPv2/EmoV_DB (diverse vocal ages & timbres)

Safe and idempotent: existing verified WAV clips are preserved without re-downloading.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
from huggingface_hub import get_token

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.emotion_analyzer import analyze_gender_and_formants  # noqa: E402
from engine.core.license_registry import enrich_actor_bank_manifest  # noqa: E402
from engine.core.media_utils import read_wav_float32, resample_mono, to_mono  # noqa: E402
from engine.core.voice_casting import classify_timbre_profile  # noqa: E402

HF_DS_SERVER = "https://datasets-server.huggingface.co"

INDIC_TTS_REPOS: dict[str, tuple[str, str]] = {
    "hi": ("SPRINGLab/IndicTTS-Hindi", "Hindi"),
    "te": ("SPRINGLab/IndicTTS_Telugu", "Telugu"),
    "kn": ("SPRINGLab/IndicTTS_Kannada", "Kannada"),
    "ta": ("SPRINGLab/IndicTTS_Tamil", "Tamil"),
    "ml": ("SPRINGLab/IndicTTS_Malayalam", "Malayalam"),
    "mr": ("SPRINGLab/IndicTTS_Marathi", "Marathi"),
    "bn": ("SPRINGLab/IndicTTS_Bengali", "Bengali"),
    "gu": ("SPRINGLab/IndicTTS_Gujarati", "Gujarati"),
    "pa": ("SPRINGLab/IndicTTS_Punjabi", "Punjabi"),
    "or": ("SPRINGLab/IndicTTS_Odia", "Odia"),
    "as": ("SPRINGLab/IndicTTS_Assamese", "Assamese"),
    "en": ("SPRINGLab/IndicTTS-English", "Indian English"),
}

_EMOTION_MAP: dict[str, str] = {
    "angry": "angry",
    "anger": "angry",
    "shouting": "shouting",
    "happy": "playful",
    "laugh": "playful",
    "laughing": "playful",
    "excited": "playful",
    "calm": "romantic",
    "sad": "pleading",
    "sleepy": "romantic",
    "fear": "tense",
    "fearful": "tense",
    "surprised": "sarcastic",
    "surprise": "sarcastic",
    "confused": "sarcastic",
    "disgust": "tense",
    "disgusted": "tense",
    "whisper": "romantic",
    "enunciated": "neutral",
    "emphasis": "angry",
    "neutral": "neutral",
    "amused": "playful",
}


def _hf_headers() -> dict[str, str]:
    tok = os.environ.get("HF_TOKEN") or get_token()
    hdrs = {"User-Agent": "DubForge-VoiceBank/2.2"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    return hdrs


def _get_json_retry(
    client: httpx2.Client,
    url: str,
    params: dict[str, Any] | None = None,
    *,
    retries: int = 3,
) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params, headers=_hf_headers(), timeout=20.0)
            if resp.status_code in (401, 403, 404, 501):
                return None
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return dict(resp.json())
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    return None


def _decode_to_48k_wav(
    audio_bytes: bytes,
    src_ext: str,
    dest_wav: Path,
    ffmpeg_bin: str,
    max_sec: float = 8.0,
) -> tuple[float, float, str, float, float] | None:
    """Decode remote compressed audio to clean 48 kHz mono PCM16 WAV and extract acoustics."""
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_in = Path(tempfile.mktemp(suffix=src_ext or ".wav"))
    try:
        tmp_in.write_bytes(audio_bytes)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(tmp_in),
            "-t",
            f"{max_sec:.2f}",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "1",
            str(dest_wav),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        if not dest_wav.exists() or dest_wav.stat().st_size < 16_000:
            dest_wav.unlink(missing_ok=True)
            return None

        pcm, sr = read_wav_float32(dest_wav)
        mono = to_mono(pcm)
        dur = len(mono) / float(sr)
        if dur < 1.6:
            dest_wav.unlink(missing_ok=True)
            return None

        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        rms_db = round(float(np.clip(20.0 * math.log10(max(rms, 1e-5)), -45.0, -3.0)), 2)
        m16 = resample_mono(mono, sr, 16000)
        ac_gender, _, f0_hz, vtl_hz = analyze_gender_and_formants(m16, 16000)
        return round(dur, 2), rms_db, ac_gender, round(f0_hz, 2), round(vtl_hz, 2)
    except Exception:
        dest_wav.unlink(missing_ok=True)
        return None
    finally:
        tmp_in.unlink(missing_ok=True)


def _download_audio_src(client: httpx2.Client, row: dict[str, Any]) -> tuple[bytes, str] | None:
    audio_field = row.get("audio")
    item = audio_field[0] if isinstance(audio_field, list) and audio_field else audio_field
    if not isinstance(item, dict) or not item.get("src"):
        return None
    src_url = str(item["src"])
    for attempt in range(3):
        try:
            r = client.get(src_url, headers=_hf_headers(), follow_redirects=True, timeout=25.0)
            r.raise_for_status()
            if len(r.content) > 2000:
                ext = ".flac" if ".flac" in src_url.lower() else (".mp3" if ".mp3" in src_url.lower() else ".wav")
                return r.content, ext
        except Exception:
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))
    return None


def _clip_entry(
    *,
    clip_id: str,
    artist_id: str,
    display_name: str,
    dataset_source: str,
    language: str,
    gender: str,
    emotion: str,
    f0_hz: float,
    vtl_hz: float,
    rms_db: float,
    dur_s: float,
    wav_abs: Path,
    repo_root: Path,
    transcript: str,
) -> dict[str, Any]:
    g = gender if gender in ("male", "female") else "male"
    timbre = classify_timbre_profile(g, f0_hz, vtl_hz)
    try:
        rel_path = wav_abs.relative_to(repo_root).as_posix()
    except ValueError:
        rel_path = str(wav_abs)
    return {
        "clip_id": clip_id,
        "artist_id": artist_id,
        "display_name": display_name,
        "dataset_source": dataset_source,
        "language": language,
        "gender": g,
        "timbre_profile": timbre,
        "emotion": emotion,
        "median_f0_hz": f0_hz,
        "formant_vtl_hz": vtl_hz,
        "rms_db": rms_db,
        "duration_s": dur_s,
        "wav_path": rel_path,
        "ref_transcript": transcript.strip(),
    }


def _collect_indictts_language(
    client: httpx2.Client,
    lang: str,
    repo_id: str,
    label: str,
    clips_dir: Path,
    repo_root: Path,
    ffmpeg_bin: str,
    per_gender: int = 2,
    force: bool = False,
) -> list[dict[str, Any]]:
    size_meta = _get_json_retry(client, f"{HF_DS_SERVER}/size", {"dataset": repo_id})
    total_rows = 2000
    if size_meta and isinstance(size_meta.get("size"), dict):
        splits = size_meta["size"].get("splits") or []
        if splits:
            total_rows = max(40, int(splits[0].get("num_rows", 2000)))

    # Probe spread offsets across the split to capture distinct male and female studio artists
    probe_fractions = (0.0, 0.25, 0.50, 0.72, 0.90)
    female_clips: list[dict[str, Any]] = []
    male_clips: list[dict[str, Any]] = []

    for frac in probe_fractions:
        if len(female_clips) >= per_gender and len(male_clips) >= per_gender:
            break
        offset = max(0, min(total_rows - 15, int(total_rows * frac)))
        data = _get_json_retry(
            client,
            f"{HF_DS_SERVER}/rows",
            {"dataset": repo_id, "config": "default", "split": "train", "offset": offset, "length": 15},
        )
        if not data:
            continue
        features = {f["name"]: f for f in (data.get("features") or [])}
        g_names = ["female", "male"]
        if "gender" in features and isinstance(features["gender"].get("type"), dict):
            g_names = features["gender"]["type"].get("names") or g_names

        for row_wrap in data.get("rows") or []:
            row = row_wrap.get("row") or {}
            raw_g = row.get("gender")
            if isinstance(raw_g, int) and 0 <= raw_g < len(g_names):
                g_str = str(g_names[raw_g]).lower()
            elif isinstance(raw_g, str):
                g_str = raw_g.lower()
            else:
                g_str = ""
            if "female" in g_str:
                g_norm = "female"
                target_list = female_clips
            elif "male" in g_str:
                g_norm = "male"
                target_list = male_clips
            else:
                continue

            if len(target_list) >= per_gender:
                continue

            idx_slot = len(target_list) + 1
            clip_id = f"indictts_{lang}_{g_norm}_{idx_slot:02d}"
            artist_id = f"indictts_{lang}_{g_norm}_{idx_slot:02d}"
            wav_dest = clips_dir / f"{clip_id}.wav"
            text = str(row.get("text") or "").strip()

            if wav_dest.exists() and not force and wav_dest.stat().st_size > 16_000:
                pcm, sr = read_wav_float32(wav_dest)
                mono = to_mono(pcm)
                dur = round(len(mono) / float(sr), 2)
                rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
                rms_db = round(float(np.clip(20.0 * math.log10(max(rms, 1e-5)), -45.0, -3.0)), 2)
                _, _, f0_hz, vtl_hz = analyze_gender_and_formants(resample_mono(mono, sr, 16000), 16000)
                stats = (dur, rms_db, g_norm, round(f0_hz, 2), round(vtl_hz, 2))
            else:
                downloaded = _download_audio_src(client, row)
                if not downloaded:
                    continue
                audio_bytes, ext = downloaded
                stats = _decode_to_48k_wav(audio_bytes, ext, wav_dest, ffmpeg_bin)
                if stats is None:
                    continue

            dur_s, rms_db, _, f0_hz, vtl_hz = stats
            disp_gender = "Female" if g_norm == "female" else "Male"
            target_list.append(
                _clip_entry(
                    clip_id=clip_id,
                    artist_id=artist_id,
                    display_name=f"{label} Studio {disp_gender} #{idx_slot}",
                    dataset_source="indictts",
                    language=lang,
                    gender=g_norm,
                    emotion="neutral",
                    f0_hz=f0_hz,
                    vtl_hz=vtl_hz,
                    rms_db=rms_db,
                    dur_s=dur_s,
                    wav_abs=wav_dest,
                    repo_root=repo_root,
                    transcript=text,
                )
            )

    return female_clips + male_clips


def _collect_ravdess_acting(
    client: httpx2.Client,
    clips_dir: Path,
    repo_root: Path,
    ffmpeg_bin: str,
    max_actors_per_gender: int = 3,
    force: bool = False,
) -> list[dict[str, Any]]:
    repo_id = "AbstractTTS/RAVDESS"
    size_meta = _get_json_retry(client, f"{HF_DS_SERVER}/size", {"dataset": repo_id})
    total_rows = 1440
    if size_meta and isinstance(size_meta.get("size"), dict):
        splits = size_meta["size"].get("splits") or []
        if splits:
            total_rows = max(60, int(splits[0].get("num_rows", 1440)))

    # Sample evenly across Actors 01..24 so multiple male & female actors are captured with diverse emotions
    want_emotions = ("angry", "calm", "happy", "sad", "fearful", "surprised", "neutral")
    selected: list[dict[str, Any]] = []
    actor_emotions: dict[str, set[str]] = {}
    male_actors: set[str] = set()
    female_actors: set[str] = set()

    for frac in (0.0, 0.05, 0.11, 0.18, 0.25, 0.34, 0.42, 0.52, 0.62, 0.72, 0.85):
        if len(male_actors) >= max_actors_per_gender and len(female_actors) >= max_actors_per_gender:
            if all(len(actor_emotions.get(a, set())) >= 4 for a in list(male_actors) + list(female_actors)):
                break
        offset = max(0, min(total_rows - 20, int(total_rows * frac)))
        data = _get_json_retry(
            client,
            f"{HF_DS_SERVER}/rows",
            {"dataset": repo_id, "config": "default", "split": "train", "offset": offset, "length": 20},
        )
        if not data:
            continue
        for row_wrap in data.get("rows") or []:
            row = row_wrap.get("row") or {}
            fname = str(row.get("file") or "")
            m_act = re.search(r"Actor(\d+)", fname, flags=re.IGNORECASE)
            actor_num = m_act.group(1) if m_act else "01"
            gender = "female" if str(row.get("gender") or "").lower().startswith("f") else "male"
            raw_emo = str(row.get("emotion") or "neutral").lower()
            raw_inten = str(row.get("intensity") or "normal").lower()
            if raw_emo not in want_emotions:
                continue

            if gender == "male" and actor_num not in male_actors:
                if len(male_actors) >= max_actors_per_gender:
                    continue
                male_actors.add(actor_num)
            if gender == "female" and actor_num not in female_actors:
                if len(female_actors) >= max_actors_per_gender:
                    continue
                female_actors.add(actor_num)

            mapped_emo = "shouting" if (raw_emo == "angry" and raw_inten == "strong") else _EMOTION_MAP.get(raw_emo, "neutral")
            artist_id = f"ravdess_actor_{actor_num}"
            seen_e = actor_emotions.setdefault(artist_id, set())
            if mapped_emo in seen_e:
                continue

            clip_id = f"{artist_id}_{mapped_emo}"
            wav_dest = clips_dir / f"{clip_id}.wav"
            if wav_dest.exists() and not force and wav_dest.stat().st_size > 16_000:
                pcm, sr = read_wav_float32(wav_dest)
                mono = to_mono(pcm)
                dur = round(len(mono) / float(sr), 2)
                rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
                rms_db = round(float(np.clip(20.0 * math.log10(max(rms, 1e-5)), -45.0, -3.0)), 2)
                _, _, f0_hz, vtl_hz = analyze_gender_and_formants(resample_mono(mono, sr, 16000), 16000)
                stats = (dur, rms_db, gender, round(f0_hz, 2), round(vtl_hz, 2))
            else:
                downloaded = _download_audio_src(client, row)
                if not downloaded:
                    continue
                audio_bytes, ext = downloaded
                stats = _decode_to_48k_wav(audio_bytes, ext, wav_dest, ffmpeg_bin)
                if stats is None:
                    continue

            dur_s, rms_db, _, f0_hz, vtl_hz = stats
            seen_e.add(mapped_emo)
            disp_g = "Female" if gender == "female" else "Male"
            selected.append(
                _clip_entry(
                    clip_id=clip_id,
                    artist_id=artist_id,
                    display_name=f"RAVDESS Cinema {disp_g} Actor {actor_num}",
                    dataset_source="ravdess",
                    language="en",
                    gender=gender,
                    emotion=mapped_emo,
                    f0_hz=f0_hz,
                    vtl_hz=vtl_hz,
                    rms_db=rms_db,
                    dur_s=dur_s,
                    wav_abs=wav_dest,
                    repo_root=repo_root,
                    transcript=str(row.get("transcription") or "Kids are talking by the door."),
                )
            )
    return selected


def _collect_expresso_acting(
    client: httpx2.Client,
    clips_dir: Path,
    repo_root: Path,
    ffmpeg_bin: str,
    max_clips: int = 8,
    force: bool = False,
) -> list[dict[str, Any]]:
    repo_id = "ylacombe/expresso"
    splits_meta = _get_json_retry(client, f"{HF_DS_SERVER}/splits", {"dataset": repo_id})
    configs = [("read", "train")]
    if splits_meta and splits_meta.get("splits"):
        configs = [(s["config"], s["split"]) for s in splits_meta["splits"][:2]]

    # Expresso speakers: ex01 (F), ex02 (M), ex03 (M/F checked via acoustics), ex04 (F)
    speaker_genders = {"ex01": "female", "ex02": "male", "ex03": "male", "ex04": "female"}
    collected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for cfg, split in configs:
        for offset in (0, 600, 1400, 2200, 3000):
            if len(collected) >= max_clips:
                break
            data = _get_json_retry(
                client,
                f"{HF_DS_SERVER}/rows",
                {"dataset": repo_id, "config": cfg, "split": split, "offset": offset, "length": 15},
            )
            if not data:
                continue
            for row_wrap in data.get("rows") or []:
                if len(collected) >= max_clips:
                    break
                row = row_wrap.get("row") or {}
                spk = str(row.get("speaker_id") or "ex01").lower()
                style = str(row.get("style") or "neutral").lower()
                mapped_emo = _EMOTION_MAP.get(style, "neutral")
                if (spk, mapped_emo) in seen_pairs:
                    continue

                clip_id = f"expresso_{spk}_{mapped_emo}"
                artist_id = f"expresso_{spk}"
                wav_dest = clips_dir / f"{clip_id}.wav"
                if wav_dest.exists() and not force and wav_dest.stat().st_size > 16_000:
                    pcm, sr = read_wav_float32(wav_dest)
                    mono = to_mono(pcm)
                    dur_s = round(len(mono) / float(sr), 2)
                    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
                    rms_db = round(float(np.clip(20.0 * math.log10(max(rms, 1e-5)), -45.0, -3.0)), 2)
                    ac_g, _, f0_hz, vtl_hz = analyze_gender_and_formants(resample_mono(mono, sr, 16000), 16000)
                else:
                    downloaded = _download_audio_src(client, row)
                    if not downloaded:
                        continue
                    stats = _decode_to_48k_wav(downloaded[0], downloaded[1], wav_dest, ffmpeg_bin)
                    if stats is None:
                        continue
                    dur_s, rms_db, ac_g, f0_hz, vtl_hz = stats

                seen_pairs.add((spk, mapped_emo))
                gender = speaker_genders.get(spk, ac_g)
                collected.append(
                    _clip_entry(
                        clip_id=clip_id,
                        artist_id=artist_id,
                        display_name=f"Expresso Studio {spk.upper()} ({gender.title()})",
                        dataset_source="expresso",
                        language="en",
                        gender=gender,
                        emotion=mapped_emo,
                        f0_hz=f0_hz,
                        vtl_hz=vtl_hz,
                        rms_db=rms_db,
                        dur_s=dur_s,
                        wav_abs=wav_dest,
                        repo_root=repo_root,
                        transcript=str(row.get("text") or ""),
                    )
                )
    return collected


def _collect_cremad_and_emov(
    client: httpx2.Client,
    clips_dir: Path,
    repo_root: Path,
    ffmpeg_bin: str,
    force: bool = False,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []

    # 1. AbstractTTS/CREMA-D (diverse age & baritone/senior voices)
    for offset in (0, 800, 1600):
        data = _get_json_retry(
            client,
            f"{HF_DS_SERVER}/rows",
            {"dataset": "AbstractTTS/CREMA-D", "config": "default", "split": "train", "offset": offset, "length": 12},
        )
        if not data:
            continue
        seen_c: set[str] = set()
        for row_wrap in data.get("rows") or []:
            row = row_wrap.get("row") or {}
            fname = str(row.get("file") or "1001.wav")
            actor_code = fname.split("_")[0]
            gender = "female" if str(row.get("gender") or "").lower().startswith("f") else "male"
            raw_emo = str(row.get("major_emotion") or "neutral").lower()
            mapped_emo = _EMOTION_MAP.get(raw_emo, "neutral")
            key = f"{actor_code}_{mapped_emo}"
            if key in seen_c:
                continue
            seen_c.add(key)
            clip_id = f"cremad_{actor_code}_{mapped_emo}"
            wav_dest = clips_dir / f"{clip_id}.wav"
            if wav_dest.exists() and not force and wav_dest.stat().st_size > 16_000:
                pcm, sr = read_wav_float32(wav_dest)
                mono = to_mono(pcm)
                dur_s = round(len(mono) / float(sr), 2)
                rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
                rms_db = round(float(np.clip(20.0 * math.log10(max(rms, 1e-5)), -45.0, -3.0)), 2)
                _, _, f0_hz, vtl_hz = analyze_gender_and_formants(resample_mono(mono, sr, 16000), 16000)
            else:
                downloaded = _download_audio_src(client, row)
                if not downloaded:
                    continue
                stats = _decode_to_48k_wav(downloaded[0], downloaded[1], wav_dest, ffmpeg_bin)
                if stats is None:
                    continue
                dur_s, rms_db, _, f0_hz, vtl_hz = stats
            collected.append(
                _clip_entry(
                    clip_id=clip_id,
                    artist_id=f"cremad_actor_{actor_code}",
                    display_name=f"CREMA-D Character {actor_code} ({gender.title()})",
                    dataset_source="crema_d",
                    language="en",
                    gender=gender,
                    emotion=mapped_emo,
                    f0_hz=f0_hz,
                    vtl_hz=vtl_hz,
                    rms_db=rms_db,
                    dur_s=dur_s,
                    wav_abs=wav_dest,
                    repo_root=repo_root,
                    transcript=str(row.get("transcription") or ""),
                )
            )
            if len([x for x in collected if x["dataset_source"] == "crema_d"]) >= 6:
                break

    # 2. CLAPv2/EmoV_DB
    for offset in (0, 120):
        data = _get_json_retry(
            client,
            f"{HF_DS_SERVER}/rows",
            {"dataset": "CLAPv2/EmoV_DB", "config": "default", "split": "train", "offset": offset, "length": 10},
        )
        if not data:
            continue
        for row_wrap in data.get("rows") or []:
            row = row_wrap.get("row") or {}
            raw_meta = " | ".join(str(x) for x in (row.get("raw_text") or []))
            gender = "female" if "female" in raw_meta.lower() else "male"
            m_e = re.search(r"Emotion:\s*([A-Za-z]+)", raw_meta)
            m_t = re.search(r"Text:\s*(.+)$", raw_meta)
            emo_raw = m_e.group(1).lower() if m_e else "neutral"
            mapped_emo = _EMOTION_MAP.get(emo_raw, "neutral")
            idx_tag = re.sub(r"[^a-zA-Z0-9]+", "_", str(row.get("index") or offset))[-16:]
            clip_id = f"emovdb_{gender}_{mapped_emo}_{idx_tag}"
            wav_dest = clips_dir / f"{clip_id}.wav"
            if wav_dest.exists() and not force and wav_dest.stat().st_size > 16_000:
                pcm, sr = read_wav_float32(wav_dest)
                mono = to_mono(pcm)
                dur_s = round(len(mono) / float(sr), 2)
                rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
                rms_db = round(float(np.clip(20.0 * math.log10(max(rms, 1e-5)), -45.0, -3.0)), 2)
                _, _, f0_hz, vtl_hz = analyze_gender_and_formants(resample_mono(mono, sr, 16000), 16000)
            else:
                downloaded = _download_audio_src(client, row)
                if not downloaded:
                    continue
                stats = _decode_to_48k_wav(downloaded[0], downloaded[1], wav_dest, ffmpeg_bin)
                if stats is None:
                    continue
                dur_s, rms_db, _, f0_hz, vtl_hz = stats
            collected.append(
                _clip_entry(
                    clip_id=clip_id,
                    artist_id=f"emovdb_{gender}",
                    display_name=f"EmoV-DB Actor ({gender.title()})",
                    dataset_source="emov_db",
                    language="en",
                    gender=gender,
                    emotion=mapped_emo,
                    f0_hz=f0_hz,
                    vtl_hz=vtl_hz,
                    rms_db=rms_db,
                    dur_s=dur_s,
                    wav_abs=wav_dest,
                    repo_root=repo_root,
                    transcript=(m_t.group(1).strip() if m_t else str(row.get("text") or "")),
                )
            )
            if len([x for x in collected if x["dataset_source"] == "emov_db"]) >= 4:
                break

    return collected


def _collect_ai4bharat_rasa_if_authorized(
    client: httpx2.Client,
    langs: list[str],
    clips_dir: Path,
    repo_root: Path,
    ffmpeg_bin: str,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Stream ai4bharat/Rasa (CC-BY-4.0) if an HF_TOKEN with access is present."""
    if not (os.environ.get("HF_TOKEN") or get_token()):
        return []
    splits_meta = _get_json_retry(client, f"{HF_DS_SERVER}/splits", {"dataset": "ai4bharat/Rasa"})
    if not splits_meta or not splits_meta.get("splits"):
        return []
    out: list[dict[str, Any]] = []
    for sp in splits_meta["splits"][:8]:
        cfg = str(sp.get("config") or "default")
        split_name = str(sp.get("split") or "train")
        short_lang = cfg.lower()[:2]
        if langs and short_lang not in langs:
            continue
        data = _get_json_retry(
            client,
            f"{HF_DS_SERVER}/rows",
            {"dataset": "ai4bharat/Rasa", "config": cfg, "split": split_name, "offset": 0, "length": 10},
        )
        if not data:
            continue
        for i, row_wrap in enumerate(data.get("rows") or []):
            row = row_wrap.get("row") or {}
            gender = "female" if str(row.get("gender") or "").lower().startswith("f") else "male"
            raw_emo = str(row.get("style") or row.get("emotion") or "neutral").lower()
            mapped_emo = _EMOTION_MAP.get(raw_emo, "neutral")
            clip_id = f"rasa_{short_lang}_{gender}_{mapped_emo}_{i:02d}"
            wav_dest = clips_dir / f"{clip_id}.wav"
            downloaded = _download_audio_src(client, row)
            if not downloaded:
                continue
            stats = _decode_to_48k_wav(downloaded[0], downloaded[1], wav_dest, ffmpeg_bin)
            if stats is None:
                continue
            dur_s, rms_db, _, f0_hz, vtl_hz = stats
            out.append(
                _clip_entry(
                    clip_id=clip_id,
                    artist_id=f"rasa_{short_lang}_{gender}",
                    display_name=f"AI4Bharat Rasa {short_lang.upper()} ({gender.title()})",
                    dataset_source="rasa",
                    language=short_lang,
                    gender=gender,
                    emotion=mapped_emo,
                    f0_hz=f0_hz,
                    vtl_hz=vtl_hz,
                    rms_db=rms_db,
                    dur_s=dur_s,
                    wav_abs=wav_dest,
                    repo_root=repo_root,
                    transcript=str(row.get("text") or ""),
                )
            )
    return out


def download_actor_voice_bank(
    models_dir: Path | None = None,
    *,
    langs: list[str] | None = None,
    per_lang: int = 4,
    force: bool = False,
) -> Path:
    """Download, resample, acoustically index, and write `actor_bank.json`."""
    settings = DubForgeSettings(models_dir=(models_dir or (REPO_ROOT / "models")).resolve())
    bank_dir = settings.models_dir / "actor_voice_bank"
    clips_dir = bank_dir / "clips"
    manifest_path = bank_dir / "actor_bank.json"
    bank_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    target_langs = [l.strip().lower()[:2] for l in (langs or list(INDIC_TTS_REPOS.keys())) if l.strip()]
    print(f"=== DubForge Actor Voice Bank Builder (langs={','.join(target_langs)}) ===")

    all_clips: list[dict[str, Any]] = []
    per_gender = max(1, per_lang // 2)

    with httpx2.Client(follow_redirects=True) as client:
        for lang in target_langs:
            if lang in INDIC_TTS_REPOS:
                repo_id, label = INDIC_TTS_REPOS[lang]
                try:
                    c_list = _collect_indictts_language(
                        client, lang, repo_id, label, clips_dir, settings.repo_root,
                        settings.ffmpeg_bin, per_gender=per_gender, force=force,
                    )
                    print(f"  [IndicTTS:{lang}] indexed {len(c_list)} studio voice clip(s)")
                    all_clips.extend(c_list)
                except Exception as exc:
                    print(f"  [IndicTTS:{lang}] warning: {exc}")

        rasa_clips = _collect_ai4bharat_rasa_if_authorized(
            client, target_langs, clips_dir, settings.repo_root, settings.ffmpeg_bin, force=force
        )
        if rasa_clips:
            print(f"  [Rasa] indexed {len(rasa_clips)} emotional clip(s)")
            all_clips.extend(rasa_clips)

        rav_clips = _collect_ravdess_acting(
            client, clips_dir, settings.repo_root, settings.ffmpeg_bin, force=force
        )
        print(f"  [RAVDESS] indexed {len(rav_clips)} high-intensity acting clip(s)")
        all_clips.extend(rav_clips)

        exp_clips = _collect_expresso_acting(
            client, clips_dir, settings.repo_root, settings.ffmpeg_bin, force=force
        )
        print(f"  [Expresso] indexed {len(exp_clips)} expressive style clip(s)")
        all_clips.extend(exp_clips)

        ce_clips = _collect_cremad_and_emov(
            client, clips_dir, settings.repo_root, settings.ffmpeg_bin, force=force
        )
        print(f"  [CREMA-D + EmoV-DB] indexed {len(ce_clips)} timbre clip(s)")
        all_clips.extend(ce_clips)

    # Deduplicate by clip_id keeping latest verified entry
    by_id: dict[str, dict[str, Any]] = {}
    for c in all_clips:
        by_id[c["clip_id"]] = c
    deduped = list(by_id.values())

    artists_summary: dict[str, dict[str, Any]] = {}
    for c in deduped:
        aid = c["artist_id"]
        entry = artists_summary.setdefault(
            aid,
            {
                "artist_id": aid,
                "display_name": c["display_name"],
                "dataset_source": c["dataset_source"],
                "language": c["language"],
                "gender": c["gender"],
                "timbre_profile": c["timbre_profile"],
                "emotions": [],
            },
        )
        if c["emotion"] not in entry["emotions"]:
            entry["emotions"].append(c["emotion"])

    manifest = {
        "version": "2.5",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_clips": len(deduped),
        "total_artists": len(artists_summary),
        "artists": list(artists_summary.values()),
        "clips": deduped,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    enrich_actor_bank_manifest(manifest_path)
    print(f"=== Indexed {len(deduped)} clips across {len(artists_summary)} artists -> {manifest_path} ===")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public dubbing-artist voice bank.")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument(
        "--langs",
        type=str,
        default=",".join(INDIC_TTS_REPOS.keys()),
        help="Comma-separated language codes (default: all Indic + English)",
    )
    parser.add_argument("--per-lang", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    download_actor_voice_bank(
        models_dir=args.models_dir,
        langs=langs,
        per_lang=args.per_lang,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
