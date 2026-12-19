"""DubForge v2.5 License Governance, `commercial_safe` Model Registry, and Dataset Classifier."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ModelLicenseEntry:
    """Single model entry inside `models/model_registry.json`."""

    model_id: str
    stage: str
    license_spdx: str
    commercial_safe: bool
    gated_hf: bool = False
    attribution_required: bool = False
    attribution_text: str = ""
    commercial_safe_fallback: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DatasetLicenseInfo:
    """Dataset license metadata for actor_voice_bank sources."""

    dataset_source: str
    license_spdx: str
    commercial_safe: bool
    attribution_text: str


DATASET_LICENSE_MAP: dict[str, DatasetLicenseInfo] = {
    "rasa": DatasetLicenseInfo(
        dataset_source="rasa",
        license_spdx="CC-BY-4.0",
        commercial_safe=True,
        attribution_text="AI4Bharat Rasa studio acting corpus (CC-BY-4.0; commercial use permitted with attribution).",
    ),
    "ai4bharat_rasa": DatasetLicenseInfo(
        dataset_source="ai4bharat_rasa",
        license_spdx="CC-BY-4.0",
        commercial_safe=True,
        attribution_text="AI4Bharat Rasa studio acting corpus (CC-BY-4.0; commercial use permitted with attribution).",
    ),
    "indictts": DatasetLicenseInfo(
        dataset_source="indictts",
        license_spdx="IITM-IndicTTS-Permissive",
        commercial_safe=True,
        attribution_text="SPRINGLab IITM IndicTTS open multi-speaker studio corpus.",
    ),
    "crema_d": DatasetLicenseInfo(
        dataset_source="crema_d",
        license_spdx="ODC-By-1.0 / CC-BY-4.0",
        commercial_safe=True,
        attribution_text="CREMA-D crowd-sourced emotional speech corpus (ODC-By-1.0).",
    ),
    "syspin": DatasetLicenseInfo(
        dataset_source="syspin",
        license_spdx="CC-BY-4.0",
        commercial_safe=True,
        attribution_text="SYSPIN / SPICOR Indian speech corpus (CC-BY-4.0).",
    ),
    "spicor": DatasetLicenseInfo(
        dataset_source="spicor",
        license_spdx="CC-BY-4.0",
        commercial_safe=True,
        attribution_text="SYSPIN / SPICOR Indian speech corpus (CC-BY-4.0).",
    ),
    "ravdess": DatasetLicenseInfo(
        dataset_source="ravdess",
        license_spdx="CC-BY-NC-SA-4.0",
        commercial_safe=False,
        attribution_text="RAVDESS emotional speech corpus (CC-BY-NC-SA-4.0; non-commercial only).",
    ),
    "expresso": DatasetLicenseInfo(
        dataset_source="expresso",
        license_spdx="CC-BY-NC-4.0",
        commercial_safe=False,
        attribution_text="Expresso expressive speech benchmark (CC-BY-NC-4.0; non-commercial only).",
    ),
    "emov_db": DatasetLicenseInfo(
        dataset_source="emov_db",
        license_spdx="Non-Commercial",
        commercial_safe=False,
        attribution_text="EmoV-DB emotional voices database (non-commercial research only).",
    ),
}


def classify_dataset_license(dataset_source: str | None) -> DatasetLicenseInfo:
    """Resolve canonical SPDX license & commercial safety flag for an audio dataset source."""
    key = (dataset_source or "").strip().lower().replace("-", "_")
    if key in DATASET_LICENSE_MAP:
        return DATASET_LICENSE_MAP[key]
    if "rasa" in key:
        return DATASET_LICENSE_MAP["rasa"]
    if "indic" in key:
        return DATASET_LICENSE_MAP["indictts"]
    if "crema" in key:
        return DATASET_LICENSE_MAP["crema_d"]
    if "syspin" in key or "spicor" in key:
        return DATASET_LICENSE_MAP["syspin"]
    if "ravdess" in key:
        return DATASET_LICENSE_MAP["ravdess"]
    if "expresso" in key:
        return DATASET_LICENSE_MAP["expresso"]
    if "emov" in key:
        return DATASET_LICENSE_MAP["emov_db"]
    return DatasetLicenseInfo(
        dataset_source=key or "unknown",
        license_spdx="Unknown-Review-Required",
        commercial_safe=False,
        attribution_text="Unverified third-party dataset source; excluded under commercial_safe_only.",
    )


def estimate_age_band(
    timbre_profile: str | None = None,
    median_f0_hz: float = 0.0,
    formant_vtl_hz: float = 0.0,
    gender: str = "male",
) -> str:
    """Map acoustic timbre/F0/VTL conservatively into `young_adult` | `mature_adult` | `senior`."""
    prof = (timbre_profile or "").strip().lower()
    if prof in ("young_lead", "youthful_female"):
        return "young_adult"
    if prof == "mature_baritone":
        return "mature_adult"
    if prof == "senior_character":
        return "senior"

    g = (gender or "male").strip().lower()
    if g == "female":
        if (median_f0_hz > 0 and median_f0_hz < 175.0) or (formant_vtl_hz > 0 and formant_vtl_hz < 2160.0):
            return "senior"
        if median_f0_hz >= 198.0 or formant_vtl_hz >= 2320.0:
            return "young_adult"
        return "mature_adult"

    if (0.0 < median_f0_hz <= 106.0) and (0.0 < formant_vtl_hz <= 1790.0):
        return "senior"
    if (0.0 < median_f0_hz < 120.0) and (0.0 < formant_vtl_hz < 1890.0):
        return "mature_adult"
    return "young_adult"


class ModelRegistry:
    """Loads `models/model_registry.json` and enforces `commercial_safe_only` policies."""

    def __init__(self, entries: list[ModelLicenseEntry], manifest_path: Path | None = None) -> None:
        self.manifest_path = manifest_path
        self.entries = entries
        self._by_id: dict[str, ModelLicenseEntry] = {e.model_id: e for e in entries}

    def get(self, model_id: str) -> ModelLicenseEntry | None:
        if model_id in self._by_id:
            return self._by_id[model_id]
        low = (model_id or "").strip().lower()
        for k, entry in self._by_id.items():
            if k.lower() == low:
                return entry
        return None

    def is_commercial_safe(self, model_id: str) -> bool:
        entry = self.get(model_id)
        return bool(entry.commercial_safe) if entry is not None else False

    def get_commercial_safe_fallback(self, model_id: str) -> str | None:
        entry = self.get(model_id)
        return entry.commercial_safe_fallback if entry is not None else None

    def filter_models(
        self,
        *,
        commercial_safe_only: bool = False,
        stage: str | None = None,
    ) -> list[ModelLicenseEntry]:
        out: list[ModelLicenseEntry] = []
        for entry in self.entries:
            if stage and entry.stage != stage:
                continue
            if commercial_safe_only and not entry.commercial_safe:
                continue
            out.append(entry)
        return out

    def check_model_allowed(
        self,
        model_id: str,
        *,
        commercial_safe_only: bool = False,
    ) -> tuple[bool, str | None]:
        """Return `(allowed, fallback_model_id)` under `commercial_safe_only`."""
        entry = self.get(model_id)
        if entry is None:
            return (not commercial_safe_only), None
        if commercial_safe_only and not entry.commercial_safe:
            return False, entry.commercial_safe_fallback
        return True, entry.model_id


def load_model_registry(models_dir: Path | None = None) -> ModelRegistry:
    """Load `models/model_registry.json` cleanly from disk."""
    if models_dir is None:
        models_dir = Path(__file__).resolve().parents[2] / "models"
    reg_path = Path(models_dir) / "model_registry.json"
    if not reg_path.exists():
        logger.warning("Model registry not found at %s; returning empty registry.", reg_path)
        return ModelRegistry([], manifest_path=reg_path)

    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    raw_models = raw.get("models") if isinstance(raw, dict) else []
    entries: list[ModelLicenseEntry] = []
    for item in raw_models or []:
        if not isinstance(item, dict) or "model_id" not in item:
            continue
        entries.append(
            ModelLicenseEntry(
                model_id=str(item["model_id"]),
                stage=str(item.get("stage") or "unknown"),
                license_spdx=str(item.get("license_spdx") or "Unknown"),
                commercial_safe=bool(item.get("commercial_safe", False)),
                gated_hf=bool(item.get("gated_hf", False)),
                attribution_required=bool(item.get("attribution_required", False)),
                attribution_text=str(item.get("attribution_text") or ""),
                commercial_safe_fallback=(
                    str(item["commercial_safe_fallback"])
                    if item.get("commercial_safe_fallback")
                    else None
                ),
            )
        )
    return ModelRegistry(entries, manifest_path=reg_path)


def enrich_actor_bank_manifest(manifest_path: Path) -> dict[str, Any]:
    """
    Idempotently enrich every artist and clip entry inside `actor_bank.json` with
    `dataset_source`, `license_spdx`, `commercial_safe`, `age_band`, and `attribution_text`.
    Preserves all existing acoustic telemetry and paths cleanly.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Actor bank manifest not found: {manifest_path}")

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid actor_bank.json payload in {manifest_path}")

    for section_key in ("artists", "clips"):
        items = data.get(section_key) or []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            ds = str(entry.get("dataset_source") or "unknown")
            lic = classify_dataset_license(ds)
            entry["dataset_source"] = ds
            entry["license_spdx"] = lic.license_spdx
            entry["commercial_safe"] = bool(lic.commercial_safe)
            entry["age_band"] = estimate_age_band(
                timbre_profile=entry.get("timbre_profile"),
                median_f0_hz=float(entry.get("median_f0_hz") or 0.0),
                formant_vtl_hz=float(entry.get("formant_vtl_hz") or 0.0),
                gender=str(entry.get("gender") or "male"),
            )
            entry["attribution_text"] = lic.attribution_text

    data["version"] = "2.5"
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(manifest_path)
    return data


def get_musetalk_compliance_summary(models_dir: Path | None = None) -> dict[str, Any]:
    """Return license & commercial-inference metadata for MuseTalk 1.5 Stage 8 lip-sync."""
    reg = load_model_registry(models_dir)
    entry = reg.get("musetalk-1.5")
    return {
        "model_id": "musetalk-1.5",
        "stage": entry.stage if entry else "stage8_lipsync",
        "code_license": "MIT",
        "license_spdx": entry.license_spdx if entry else "MIT (Code); HDTF & Sub-Components",
        "commercial_safe": bool(entry.commercial_safe) if entry else True,
        "commercial_inference_allowed": True,
        "attribution_required": bool(entry.attribution_required) if entry else True,
        "attribution_text": (
            entry.attribution_text
            if entry
            else "MuseTalk 1.5 MIT code; commercial inference allowed per TMElyralab FAQ subject to HDTF & sub-component compliance."
        ),
        "subcomponents": [
            {"id": "stabilityai/sd-vae-ft-mse", "license": "MIT"},
            {"id": "openai/whisper-tiny", "license": "MIT"},
            {"id": "face-parse-bisent", "license": "MIT"},
            {"id": "HDTF-training-dataset", "note": "Observe upstream dataset terms"},
        ],
    }
