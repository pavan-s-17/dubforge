"""DubForge v2.2: Per-Character Acoustic Voice Casting & Studio Dubbing-Artist Voice Bank."""

from __future__ import annotations

import json
import logging
import math
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from engine.config import DubForgeSettings
from engine.core.license_registry import classify_dataset_license, estimate_age_band
from engine.db.database import SegmentRecord, SpeakerRecord
from engine.settings_store import load_runtime_settings

logger = logging.getLogger(__name__)

VALID_TIMBRE_PROFILES: tuple[str, ...] = (
    "young_lead",
    "mature_baritone",
    "youthful_female",
    "senior_character",
)

EMOTION_FALLBACK_MAP: dict[str, tuple[str, ...]] = {
    "shouting": ("shouting", "angry", "tense", "neutral"),
    "angry": ("angry", "shouting", "tense", "neutral"),
    "playful": ("playful", "happy", "sarcastic", "neutral"),
    "romantic": ("romantic", "calm", "pleading", "neutral"),
    "pleading": ("pleading", "sad", "romantic", "neutral"),
    "tense": ("tense", "fear", "angry", "neutral"),
    "sarcastic": ("sarcastic", "surprise", "playful", "neutral"),
    "neutral": ("neutral", "calm", "romantic", "tense"),
}


def classify_timbre_profile(
    gender: str,
    median_f0_hz: float,
    formant_vtl_hz: float,
) -> str:
    """
    Classify canonical vocal timbre profile from verified gender, median F0, and LPC formant VTL.
    Used both when indexing studio dubbing artists and when casting on-screen characters.
    """
    g = (gender or "male").strip().lower()
    f0 = float(median_f0_hz or (210.0 if g == "female" else 130.0))
    vtl = float(formant_vtl_hz or (2350.0 if g == "female" else 1920.0))

    if g == "female":
        if f0 >= 198.0 or vtl >= 2340.0:
            return "youthful_female"
        return "senior_character"

    if (f0 > 0.0 and f0 < 124.0) or vtl < 1920.0:
        return "mature_baritone"
    if f0 >= 124.0 and vtl >= 1940.0:
        return "young_lead"
    return "senior_character"


@dataclass(slots=True)
class VoiceBankClip:
    """Single indexed emotional studio vocal clip in `models/actor_voice_bank/actor_bank.json`."""

    clip_id: str
    artist_id: str
    display_name: str
    dataset_source: str
    language: str
    gender: str
    timbre_profile: str
    emotion: str
    median_f0_hz: float
    formant_vtl_hz: float
    rms_db: float
    duration_s: float
    wav_path: str
    ref_transcript: str = ""
    license_spdx: str = "Unknown"
    commercial_safe: bool = True
    age_band: str = "young_adult"
    attribution_text: str = ""

    def resolved_path(self, repo_root: Path) -> Path:
        p = Path(self.wav_path)
        return p if p.is_absolute() else (repo_root / p)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DubbingArtistProfile:
    """Aggregated dubbing-artist entry with multi-emotion clips."""

    artist_id: str
    display_name: str
    dataset_source: str
    language: str
    gender: str
    timbre_profile: str
    median_f0_hz: float
    formant_vtl_hz: float
    license_spdx: str = "Unknown"
    commercial_safe: bool = True
    age_band: str = "young_adult"
    attribution_text: str = ""
    clips: list[VoiceBankClip] = field(default_factory=list)

    @property
    def emotions(self) -> list[str]:
        seen: list[str] = []
        for c in self.clips:
            if c.emotion not in seen:
                seen.append(c.emotion)
        return seen

    @property
    def preview_clip(self) -> VoiceBankClip | None:
        for pref in ("neutral", "shouting", "angry", "playful", "romantic"):
            found = next((c for c in self.clips if c.emotion == pref), None)
            if found is not None:
                return found
        return self.clips[0] if self.clips else None


@dataclass(slots=True)
class CharacterCastAssignment:
    """Locked casting decision for one screen character across a dubbing job."""

    speaker_label: str
    casting_mode: str  # "actor_clone" | "dubbing_artist_bank"
    gender: str
    timbre_profile: str
    median_f0_hz: float
    artist_id: str | None = None
    artist_name: str = "On-Screen Actor Clone"


class ActorVoiceBank:
    """
    Loads `models/actor_voice_bank/actor_bank.json` and performs acoustic
    character-to-dubbing-artist matching and emotional clip lookup.
    """

    _CACHE_LOCK = threading.Lock()
    _CACHE: dict[tuple[str, float], tuple[list[VoiceBankClip], dict[str, DubbingArtistProfile]]] = {}

    def __init__(
        self,
        settings: DubForgeSettings,
        commercial_safe_only: bool | None = None,
    ) -> None:
        self.settings = settings
        self._explicit_commercial_safe_only = commercial_safe_only
        self.bank_dir = settings.models_dir / "actor_voice_bank"
        self.manifest_path = self.bank_dir / "actor_bank.json"

    def _effective_commercial_safe_only(self, override: bool | None = None) -> bool:
        if override is not None:
            return bool(override)
        if self._explicit_commercial_safe_only is not None:
            return bool(self._explicit_commercial_safe_only)
        try:
            return bool(load_runtime_settings(self.settings).commercial_safe_only)
        except Exception:
            return False

    def is_ready(self) -> bool:
        return self.manifest_path.exists() and self.manifest_path.stat().st_size > 20

    def _load(self) -> tuple[list[VoiceBankClip], dict[str, DubbingArtistProfile]]:
        if not self.manifest_path.exists():
            return [], {}
        mtime = float(self.manifest_path.stat().st_mtime)
        key = (str(self.manifest_path.resolve()), mtime)
        with self._CACHE_LOCK:
            if key in self._CACHE:
                return self._CACHE[key]

            try:
                raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", self.manifest_path, exc)
                return [], {}

            raw_clips = raw.get("clips") if isinstance(raw, dict) else []
            clips: list[VoiceBankClip] = []
            by_artist: dict[str, list[VoiceBankClip]] = {}
            for entry in raw_clips or []:
                if not isinstance(entry, dict):
                    continue
                try:
                    ds_src = str(entry.get("dataset_source") or "public")
                    lic_info = classify_dataset_license(ds_src)
                    comm_safe = (
                        bool(entry["commercial_safe"])
                        if "commercial_safe" in entry
                        else bool(lic_info.commercial_safe)
                    )
                    lic_spdx = str(entry.get("license_spdx") or lic_info.license_spdx)
                    attr_txt = str(entry.get("attribution_text") or lic_info.attribution_text)
                    t_prof = str(entry.get("timbre_profile") or "young_lead")
                    f0_val = float(entry.get("median_f0_hz") or 140.0)
                    vtl_val = float(entry.get("formant_vtl_hz") or 1950.0)
                    g_val = str(entry.get("gender") or "male").lower()
                    age_b = str(
                        entry.get("age_band")
                        or estimate_age_band(
                            timbre_profile=t_prof,
                            median_f0_hz=f0_val,
                            formant_vtl_hz=vtl_val,
                            gender=g_val,
                        )
                    )
                    clip = VoiceBankClip(
                        clip_id=str(entry["clip_id"]),
                        artist_id=str(entry["artist_id"]),
                        display_name=str(entry.get("display_name") or entry["artist_id"]),
                        dataset_source=ds_src,
                        language=str(entry.get("language") or "en").lower()[:2],
                        gender=g_val,
                        timbre_profile=t_prof,
                        emotion=str(entry.get("emotion") or "neutral").lower(),
                        median_f0_hz=f0_val,
                        formant_vtl_hz=vtl_val,
                        rms_db=float(entry.get("rms_db") or -18.0),
                        duration_s=float(entry.get("duration_s") or 4.0),
                        wav_path=str(entry["wav_path"]),
                        ref_transcript=str(entry.get("ref_transcript") or ""),
                        license_spdx=lic_spdx,
                        commercial_safe=comm_safe,
                        age_band=age_b,
                        attribution_text=attr_txt,
                    )
                except KeyError:
                    continue
                wav_abs = clip.resolved_path(self.settings.repo_root)
                if not wav_abs.exists():
                    # Also resolve relative to models_dir parent if moved
                    alt = self.settings.models_dir.parent / clip.wav_path
                    if not alt.exists():
                        continue
                clips.append(clip)
                by_artist.setdefault(clip.artist_id, []).append(clip)

            artists: dict[str, DubbingArtistProfile] = {}
            for aid, aclips in by_artist.items():
                f0s = sorted(c.median_f0_hz for c in aclips if c.median_f0_hz > 0)
                vtls = sorted(c.formant_vtl_hz for c in aclips if c.formant_vtl_hz > 0)
                first = aclips[0]
                med_f0 = f0s[len(f0s) // 2] if f0s else first.median_f0_hz
                med_vtl = vtls[len(vtls) // 2] if vtls else first.formant_vtl_hz
                t_prof = first.timbre_profile or classify_timbre_profile(first.gender, med_f0, med_vtl)
                artists[aid] = DubbingArtistProfile(
                    artist_id=aid,
                    display_name=first.display_name,
                    dataset_source=first.dataset_source,
                    language=first.language,
                    gender=first.gender,
                    timbre_profile=t_prof,
                    median_f0_hz=round(med_f0, 2),
                    formant_vtl_hz=round(med_vtl, 2),
                    license_spdx=first.license_spdx,
                    commercial_safe=all(c.commercial_safe for c in aclips),
                    age_band=first.age_band or estimate_age_band(t_prof, med_f0, med_vtl, first.gender),
                    attribution_text=first.attribution_text,
                    clips=aclips,
                )

            self._CACHE.clear()
            self._CACHE[key] = (clips, artists)
            return clips, artists

    def resolve_clip_path(self, clip: VoiceBankClip) -> Path:
        """Resolve absolute filesystem Path for a `VoiceBankClip` WAV."""
        return clip.resolved_path(self.settings.repo_root)

    def get_clip(
        self,
        clip_id: str,
        *,
        commercial_safe_only: bool | None = None,
    ) -> VoiceBankClip | None:
        clips, _ = self._load()
        enforce = self._effective_commercial_safe_only(commercial_safe_only)
        clip = next((c for c in clips if c.clip_id == clip_id), None)
        if clip is not None and enforce and not clip.commercial_safe:
            return None
        return clip

    def get_artist(
        self,
        artist_id: str,
        *,
        commercial_safe_only: bool | None = None,
    ) -> DubbingArtistProfile | None:
        _, artists = self._load()
        enforce = self._effective_commercial_safe_only(commercial_safe_only)
        art = artists.get(artist_id)
        if art is not None and enforce and not art.commercial_safe:
            return None
        return art

    def list_artists(
        self,
        *,
        target_language: str | None = None,
        gender: str | None = None,
        commercial_safe_only: bool | None = None,
    ) -> list[dict[str, Any]]:
        _, artists = self._load()
        enforce = self._effective_commercial_safe_only(commercial_safe_only)
        short_lang = (target_language or "").strip().lower()[:2]
        out: list[dict[str, Any]] = []
        for prof in artists.values():
            if enforce and not prof.commercial_safe:
                continue
            if gender in ("male", "female") and prof.gender != gender:
                continue
            prev = prof.preview_clip
            out.append(
                {
                    "artist_id": prof.artist_id,
                    "display_name": prof.display_name,
                    "dataset_source": prof.dataset_source,
                    "language": prof.language,
                    "gender": prof.gender,
                    "timbre_profile": prof.timbre_profile,
                    "age_band": prof.age_band,
                    "license_spdx": prof.license_spdx,
                    "commercial_safe": prof.commercial_safe,
                    "attribution_text": prof.attribution_text,
                    "emotions": prof.emotions,
                    "median_f0_hz": prof.median_f0_hz,
                    "formant_vtl_hz": prof.formant_vtl_hz,
                    "preview_clip_id": prev.clip_id if prev else None,
                    "preview_url": f"/voice-bank/clips/{prev.clip_id}/audio" if prev else None,
                    "clip_count": len(prof.clips),
                    "lang_match": bool(short_lang and prof.language == short_lang),
                }
            )
        out.sort(
            key=lambda x: (
                0 if x["lang_match"] else 1,
                0 if x["gender"] == "male" else 1,
                -int(x["clip_count"]),
                str(x["display_name"]),
            )
        )
        return out

    def match_artist_for_character(
        self,
        *,
        gender: str,
        median_f0_hz: float,
        formant_vtl_hz: float,
        target_language: str = "hi",
        speaker_index: int = 0,
        used_artist_ids: set[str] | None = None,
        age_band: str | None = None,
        timbre_profile: str | None = None,
        commercial_safe_only: bool | None = None,
    ) -> DubbingArtistProfile | None:
        """
        Deterministically match a screen character to the closest acoustic studio dubbing
        artist of verified `gender` + `age_band` + `timbre_profile` in `actor_bank.json`,
        strictly honoring `commercial_safe_only`.
        """
        _, artists = self._load()
        if not artists:
            return None
        enforce = self._effective_commercial_safe_only(commercial_safe_only)
        eff_artists = [a for a in artists.values() if not (enforce and not a.commercial_safe)]
        if not eff_artists:
            return None

        eff_gender = gender if gender in ("male", "female") else "male"
        short_lang = (target_language or "hi").strip().lower()[:2]
        raw_timbre = (timbre_profile or "").strip().lower()
        timbre_alias = {
            "senior_male": "senior_character",
            "senior_female": "senior_character",
            "mature_authoritative": "mature_baritone",
            "mature_female": "senior_character",
        }
        canon_timbre = timbre_alias.get(raw_timbre, raw_timbre)
        target_timbre = canon_timbre or classify_timbre_profile(eff_gender, median_f0_hz, formant_vtl_hz)
        target_age = age_band or estimate_age_band(target_timbre, median_f0_hz, formant_vtl_hz, eff_gender)

        # Strict gender lock first: NEVER cast female voice to a verified male character!
        gender_pool = [a for a in eff_artists if a.gender == eff_gender]
        if not gender_pool:
            gender_pool = eff_artists

        _indic_pool = {"hi", "mr", "gu", "pa", "bn", "te", "kn", "ta", "ml", "or", "as"}

        def _score(artist: DubbingArtistProfile) -> tuple[float, str]:
            cost = 0.0
            if artist.language != short_lang:
                # Strongly prefer exact target_language first; allow Indic fallback only after target-lang voices
                cost += 4.5 if artist.language in _indic_pool else 6.5
            a_timbre = timbre_alias.get(artist.timbre_profile, artist.timbre_profile)
            if a_timbre != target_timbre:
                cost += 1.4
            if target_age and artist.age_band != target_age:
                # Strongly penalize pairing a young lead with a senior artist or vice versa
                cost += 2.6 if {artist.age_band, target_age} == {"young_adult", "senior"} else 1.5
            if used_artist_ids and artist.artist_id in used_artist_ids:
                # Strictly prioritize unused artists for distinct multi-character voices
                cost += 25.0
            f0_ref = median_f0_hz if median_f0_hz > 50 else (205.0 if eff_gender == "female" else 130.0)
            vtl_ref = formant_vtl_hz if formant_vtl_hz > 500 else (2350.0 if eff_gender == "female" else 1920.0)
            cost += abs(artist.median_f0_hz - f0_ref) / 85.0
            cost += abs(artist.formant_vtl_hz - vtl_ref) / 420.0
            # Reward multi-emotion artists so dynamic rage/soft switching works natively
            cost -= min(0.8, 0.12 * len(artist.emotions))
            return cost, artist.artist_id

        ranked = sorted(gender_pool, key=_score)
        if not used_artist_ids and len(ranked) > 1:
            return ranked[speaker_index % min(len(ranked), 2)]
        return ranked[0]

    def select_emotional_clip(
        self,
        artist_id: str,
        emotion: str,
        target_language: str = "hi",
        prefer_gender: str | None = None,
        commercial_safe_only: bool | None = None,
    ) -> VoiceBankClip | None:
        """
        Fetch this locked artist's reference WAV matching the scene's emotion
        (switching cleanly from shouting/angry clips to soft/romantic clips while keeping voice identity).
        """
        clips, artists = self._load()
        enforce = self._effective_commercial_safe_only(commercial_safe_only)
        prof = artists.get(artist_id)
        if prof is not None and not (enforce and not prof.commercial_safe):
            valid_prof_clips = [c for c in prof.clips if not (enforce and not c.commercial_safe)]
            order = EMOTION_FALLBACK_MAP.get((emotion or "neutral").lower(), ("neutral", "tense", "angry"))
            short_lang = (target_language or "hi").strip().lower()[:2]

            for em in order:
                cands = [c for c in valid_prof_clips if c.emotion == em]
                if cands:
                    same_lang = [c for c in cands if c.language == short_lang]
                    return same_lang[0] if same_lang else cands[0]

            if valid_prof_clips:
                return valid_prof_clips[0]

        safe_clips = [c for c in clips if not (enforce and not c.commercial_safe)]
        if prefer_gender in ("male", "female"):
            for c in safe_clips:
                if c.gender == prefer_gender:
                    return c
        return safe_clips[0] if safe_clips else None

    def cast_speakers_for_job(
        self,
        speakers: Sequence[SpeakerRecord],
        segments: Sequence[SegmentRecord],
        target_language: str,
        casting_mode: str = "actor_clone",
        commercial_safe_only: bool | None = None,
    ) -> list[SpeakerRecord]:
        """
        Compute canonical character gender + timbre_profile from dialogue segments and
        assign/lock each character's studio `casting_artist_id` from `actor_bank.json`.
        """
        by_spk_segs: dict[str, list[SegmentRecord]] = {}
        for seg in segments:
            if not seg.skip_dub and seg.speaker_label and seg.speaker_label != "LOCKED":
                by_spk_segs.setdefault(seg.speaker_label, []).append(seg)

        used_artists: set[str] = set()
        for idx, spk in enumerate(speakers):
            spk_segs = by_spk_segs.get(spk.speaker_label, [])
            # Majority vote from verified segment genders (resisting pitched-up raw speaker clustering)
            m_dur = sum(
                max(0.1, s.chunk_end_sec - s.chunk_start_sec)
                for s in spk_segs
                if s.gender == "male"
            )
            f_dur = sum(
                max(0.1, s.chunk_end_sec - s.chunk_start_sec)
                for s in spk_segs
                if s.gender == "female"
            )
            if m_dur > f_dur:
                canon_gender = "male"
            elif f_dur > m_dur:
                canon_gender = "female"
            elif spk.gender in ("male", "female"):
                canon_gender = spk.gender
            else:
                canon_gender = "female" if spk.pitch_median_hz >= 175.0 else "male"

            spk.gender = canon_gender
            vtl_est = 2340.0 if canon_gender == "female" else 1920.0
            timbre = classify_timbre_profile(canon_gender, spk.pitch_median_hz, vtl_est)
            spk.timbre_profile = timbre
            spk.age_band = estimate_age_band(timbre, spk.pitch_median_hz, vtl_est, canon_gender)

            # Respect explicit user reassignment if already locked to a studio artist or manual actor_clone lock
            if spk.casting_artist_id == "actor_clone" and spk.casting_mode == "actor_clone":
                spk.casting_artist_name = spk.casting_artist_name or "On-Screen Actor Clone"
                spk.commercial_safe = True
                continue
            if spk.casting_artist_id and spk.casting_artist_id != "actor_clone":
                art = self.get_artist(
                    spk.casting_artist_id,
                    commercial_safe_only=commercial_safe_only,
                )
                if art is not None and art.gender == canon_gender:
                    spk.casting_mode = "dubbing_artist_bank"
                    spk.casting_artist_name = art.display_name
                    spk.commercial_safe = bool(art.commercial_safe)
                    used_artists.add(art.artist_id)
                    continue

            eff_mode = casting_mode or spk.casting_mode
            if eff_mode == "dubbing_artist_bank":
                matched = self.match_artist_for_character(
                    gender=canon_gender,
                    median_f0_hz=spk.pitch_median_hz,
                    formant_vtl_hz=2350.0 if canon_gender == "female" else 1920.0,
                    target_language=target_language,
                    speaker_index=idx,
                    used_artist_ids=used_artists,
                    timbre_profile=timbre,
                    commercial_safe_only=commercial_safe_only,
                )
                if matched is not None:
                    spk.casting_mode = "dubbing_artist_bank"
                    spk.casting_artist_id = matched.artist_id
                    spk.casting_artist_name = matched.display_name
                    spk.commercial_safe = bool(matched.commercial_safe)
                    used_artists.add(matched.artist_id)
                else:
                    spk.casting_mode = "actor_clone"
                    spk.casting_artist_id = None
                    spk.casting_artist_name = "On-Screen Actor Clone"
                    spk.commercial_safe = True
            else:
                spk.casting_mode = "actor_clone"
                spk.casting_artist_id = None
                spk.casting_artist_name = "On-Screen Actor Clone"
                spk.commercial_safe = True

        return list(speakers)
