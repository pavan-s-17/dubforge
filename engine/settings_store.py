"""Local runtime settings store persisted under workspace/settings.json (never committed)."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from engine.config import DubForgeSettings

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
AVAILABLE_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

_SETTINGS_LOCK = threading.Lock()


@dataclass(slots=True)
class RuntimeAISettings:
    """Optional cloud enhancements layered on top of DubForge's 100% offline core."""

    gemini_api_key: str = ""
    ai_studio_polish: bool = False
    gemini_model: str = DEFAULT_GEMINI_MODEL
    remote_worker_url: str = ""

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key.strip())

    def masked_key_preview(self) -> str:
        key = self.gemini_api_key.strip()
        if not key:
            return ""
        if len(key) <= 8:
            return "*" * len(key)
        return f"{key[:4]}…{key[-4:]}"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "has_api_key": self.has_api_key,
            "api_key_preview": self.masked_key_preview(),
            "ai_studio_polish": bool(self.ai_studio_polish),
            "gemini_model": self.gemini_model or DEFAULT_GEMINI_MODEL,
            "available_models": list(AVAILABLE_GEMINI_MODELS),
            "remote_worker_url": self.remote_worker_url,
        }


def settings_json_path(settings: DubForgeSettings) -> Path:
    return settings.workspace_dir / "settings.json"


def load_runtime_settings(settings: DubForgeSettings) -> RuntimeAISettings:
    """Load workspace/settings.json safely, returning defaults if absent or malformed."""
    path = settings_json_path(settings)
    with _SETTINGS_LOCK:
        if not path.exists():
            return RuntimeAISettings(remote_worker_url=settings.remote_worker_url or "")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return RuntimeAISettings(remote_worker_url=settings.remote_worker_url or "")
        except Exception:
            return RuntimeAISettings(remote_worker_url=settings.remote_worker_url or "")

    model = str(raw.get("gemini_model") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    remote_url = str(raw.get("remote_worker_url") or settings.remote_worker_url or "").strip()
    return RuntimeAISettings(
        gemini_api_key=str(raw.get("gemini_api_key") or "").strip(),
        ai_studio_polish=bool(raw.get("ai_studio_polish", False)),
        gemini_model=model,
        remote_worker_url=remote_url,
    )


def save_runtime_settings(
    settings: DubForgeSettings,
    *,
    gemini_api_key: str | None = None,
    ai_studio_polish: bool | None = None,
    gemini_model: str | None = None,
    remote_worker_url: str | None = None,
) -> RuntimeAISettings:
    """Persist runtime AI Studio and T4 worker preferences into workspace/settings.json."""
    settings.ensure_directories()
    current = load_runtime_settings(settings)

    if gemini_api_key is not None:
        current.gemini_api_key = gemini_api_key.strip()
    if ai_studio_polish is not None:
        current.ai_studio_polish = bool(ai_studio_polish)
    if gemini_model is not None and gemini_model.strip():
        current.gemini_model = gemini_model.strip()
    if remote_worker_url is not None:
        current.remote_worker_url = remote_worker_url.strip()

    path = settings_json_path(settings)
    with _SETTINGS_LOCK:
        path.write_text(json.dumps(asdict(current), indent=2), encoding="utf-8")
    return current


def verify_gemini_api_key(api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> tuple[bool, str]:
    """Verify a Google AI Studio API key using the Current google-genai SDK."""
    key = api_key.strip()
    if not key:
        return False, "No Gemini API key provided."
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        return False, f"google-genai SDK is not installed: {exc}"

    chosen_model = (model or DEFAULT_GEMINI_MODEL).strip()
    try:
        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=8000),
        )
        response = client.models.generate_content(
            model=chosen_model,
            contents="Reply with OK.",
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=8,
            ),
        )
        text = (response.text or "").strip()
        return True, f"Connected to Google AI Studio ({chosen_model}): {text or 'OK'}"
    except Exception as exc:
        return False, f"AI Studio verification failed: {exc}"

