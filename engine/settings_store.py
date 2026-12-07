"""Local runtime settings store persisted under workspace/settings.json (never committed)."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

from engine.config import DubForgeSettings

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
AVAILABLE_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

_SETTINGS_LOCK = threading.Lock()
_TESTED_VERTEXAI_CACHE: dict[str, bool] = {}


def clean_gemini_api_key(api_key: str | None) -> str:
    """Strip surrounding whitespace and quotes from a pasted Gemini API key."""
    return (api_key or "").strip().strip('"').strip("'")


def _is_vertex_express_fallback_error(exc: Exception) -> bool:
    """Return True if an SDK/HTTP exception represents 400 INVALID_ARGUMENT or 401."""
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    msg = str(exc).upper()
    if code in (400, 401) or status_code in (400, 401):
        return True
    if "INVALID_ARGUMENT" in status or "INVALID_ARGUMENT" in msg:
        return True
    if "400" in msg and ("API_KEY" in msg or "API KEY" in msg or "INVALID" in msg):
        return True
    if "401" in msg or "UNAUTHENTICATED" in msg or "UNAUTHORIZED" in msg:
        return True
    return False


@dataclass(slots=True)
class RuntimeAISettings:
    """Optional cloud enhancements layered on top of DubForge's 100% offline core."""

    gemini_api_key: str = ""
    ai_studio_polish: bool = False
    gemini_model: str = DEFAULT_GEMINI_MODEL
    remote_worker_url: str = ""
    use_vertexai: bool = False

    @property
    def has_api_key(self) -> bool:
        return bool(clean_gemini_api_key(self.gemini_api_key))

    def masked_key_preview(self) -> str:
        key = clean_gemini_api_key(self.gemini_api_key)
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
            "use_vertexai": bool(self.use_vertexai),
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
        gemini_api_key=clean_gemini_api_key(str(raw.get("gemini_api_key") or "")),
        ai_studio_polish=bool(raw.get("ai_studio_polish", False)),
        gemini_model=model,
        remote_worker_url=remote_url,
        use_vertexai=bool(raw.get("use_vertexai", False)),
    )


def save_runtime_settings(
    settings: DubForgeSettings,
    *,
    gemini_api_key: str | None = None,
    ai_studio_polish: bool | None = None,
    gemini_model: str | None = None,
    remote_worker_url: str | None = None,
    use_vertexai: bool | None = None,
) -> RuntimeAISettings:
    """Persist runtime AI Studio / Vertex Express and T4 worker preferences into workspace/settings.json."""
    settings.ensure_directories()
    current = load_runtime_settings(settings)
    prev_key = current.gemini_api_key

    if gemini_api_key is not None:
        clean_key = clean_gemini_api_key(gemini_api_key)
        current.gemini_api_key = clean_key
        if not clean_key:
            current.use_vertexai = False
        elif use_vertexai is None and clean_key != prev_key:
            current.use_vertexai = bool(_TESTED_VERTEXAI_CACHE.get(clean_key, False))
    if ai_studio_polish is not None:
        current.ai_studio_polish = bool(ai_studio_polish)
    if gemini_model is not None and gemini_model.strip():
        current.gemini_model = gemini_model.strip()
    if remote_worker_url is not None:
        current.remote_worker_url = remote_worker_url.strip()
    if use_vertexai is not None:
        current.use_vertexai = bool(use_vertexai)

    path = settings_json_path(settings)
    with _SETTINGS_LOCK:
        path.write_text(json.dumps(asdict(current), indent=2), encoding="utf-8")
    return current


def create_gemini_client(
    api_key: str,
    *,
    vertexai: bool = False,
    timeout_ms: int | None = None,
) -> Any:
    """
    Create a Current `google.genai.Client` after stripping whitespace/quotes from `api_key`.
    Defaults to standard Google AI Studio (`vertexai=False`) unless `vertexai=True` is requested.
    """
    clean_key = clean_gemini_api_key(api_key)
    if not clean_key:
        raise ValueError("No Gemini API key provided.")
    from google import genai
    from google.genai import types

    kwargs: dict[str, Any] = {"api_key": clean_key}
    if vertexai:
        kwargs["vertexai"] = True
    if timeout_ms is not None:
        kwargs["http_options"] = types.HttpOptions(timeout=timeout_ms)
    return genai.Client(**kwargs)


def execute_gemini_with_fallback(
    api_key: str,
    operation: Callable[[Any], _T],
    *,
    settings: DubForgeSettings | None = None,
    use_vertexai: bool | None = None,
    timeout_ms: int | None = None,
) -> tuple[_T, bool]:
    """
    Run `operation(client)` using `create_gemini_client(api_key)`.

    If `api_key` starts with `AQ.` and the standard AI Studio endpoint returns `400 INVALID_ARGUMENT`
    or `401`, automatically retries with `genai.Client(vertexai=True, api_key=api_key)` (Vertex AI
    Express Mode) and persists `use_vertexai` in `workspace/settings.json`.
    """
    clean_key = clean_gemini_api_key(api_key)
    runtime_cfg = load_runtime_settings(settings) if settings is not None else None
    prefer_vertex = (
        bool(use_vertexai)
        if use_vertexai is not None
        else bool(
            runtime_cfg is not None
            and clean_key.startswith("AQ.")
            and runtime_cfg.use_vertexai
            and runtime_cfg.gemini_api_key == clean_key
        )
    )

    try:
        client = create_gemini_client(clean_key, vertexai=prefer_vertex, timeout_ms=timeout_ms)
        result = operation(client)
        _TESTED_VERTEXAI_CACHE[clean_key] = prefer_vertex
        if settings is not None and runtime_cfg is not None and runtime_cfg.use_vertexai != prefer_vertex:
            save_runtime_settings(settings, use_vertexai=prefer_vertex)
        return result, prefer_vertex
    except Exception as exc:
        if (
            not prefer_vertex
            and clean_key.startswith("AQ.")
            and _is_vertex_express_fallback_error(exc)
        ):
            logger.info(
                "AI Studio returned %s for AQ. key; retrying with Vertex AI Express Mode.",
                exc,
            )
            vertex_client = create_gemini_client(clean_key, vertexai=True, timeout_ms=timeout_ms)
            result = operation(vertex_client)
            _TESTED_VERTEXAI_CACHE[clean_key] = True
            if settings is not None:
                save_runtime_settings(settings, use_vertexai=True)
            return result, True
        raise


def verify_gemini_api_key(
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    *,
    settings: DubForgeSettings | None = None,
) -> tuple[bool, str]:
    """Verify a Gemini Developer (AI Studio) or Vertex AI Express (`AQ.`) API key."""
    key = clean_gemini_api_key(api_key)
    if not key:
        return False, "No Gemini API key provided."
    try:
        from google import genai  # noqa: F401
        from google.genai import types
    except ImportError as exc:
        return False, f"google-genai SDK is not installed: {exc}"

    chosen_model = (model or DEFAULT_GEMINI_MODEL).strip()

    def _probe(client: Any) -> str:
        response = client.models.generate_content(
            model=chosen_model,
            contents="Reply with OK.",
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=8,
            ),
        )
        return (getattr(response, "text", None) or "").strip()

    try:
        # Force fresh auto-detection when verifying a key explicitly
        text, used_vertex = execute_gemini_with_fallback(
            key,
            _probe,
            settings=settings,
            use_vertexai=False,
            timeout_ms=8000,
        )
        if settings is not None:
            save_runtime_settings(settings, use_vertexai=used_vertex)
        label = "Vertex AI Express Mode" if used_vertex else "Google AI Studio"
        return True, f"Connected to {label} ({chosen_model}): {text or 'OK'}"
    except Exception as exc:
        prefix = "Vertex AI Express" if key.startswith("AQ.") else "AI Studio"
        return False, f"{prefix} verification failed: {exc}"

