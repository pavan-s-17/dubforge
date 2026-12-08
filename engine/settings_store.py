"""Local runtime settings store persisted under workspace/settings.json (never committed)."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

from engine.config import DubForgeSettings

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
AVAILABLE_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]
FALLBACK_FLASH_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
)
DEFAULT_RETRY_BACKOFFS: tuple[float, ...] = (1.5, 3.0)
MIN_GEMINI_TIMEOUT_MS = 15_000

_SETTINGS_LOCK = threading.Lock()
_TESTED_VERTEXAI_CACHE: dict[str, bool] = {}


def clean_gemini_api_key(api_key: str | None) -> str:
    """Strip surrounding whitespace and quotes from a pasted Gemini API key."""
    return (api_key or "").strip().strip('"').strip("'")


def _err_meta(exc: Exception) -> tuple[int | None, str, str]:
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    try:
        num_code = int(code) if code is not None else None
    except (TypeError, ValueError):
        num_code = None
    status = str(getattr(exc, "status", "") or "").upper()
    msg = str(exc).upper()
    return num_code, status, msg


def _has_http_code(num_code: int | None, msg: str, target: int) -> bool:
    if num_code == target:
        return True
    return bool(re.search(rf"(?<![\d.]){target}(?![\d.])", msg))


def _is_deadline_or_timeout_error(exc: Exception) -> bool:
    """Return True for 504 DEADLINE_EXCEEDED, DEADLINE_EXCEEDED, TimeoutError, or httpx.TimeoutException."""
    try:
        import httpx
        timeout_types: tuple[type[BaseException], ...] = (TimeoutError, httpx.TimeoutException)
    except Exception:
        timeout_types = (TimeoutError,)

    cur: BaseException | None = exc
    for _ in range(3):
        if cur is None:
            break
        if isinstance(cur, timeout_types):
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)

    num_code, status, msg = _err_meta(exc)
    if num_code == 504 or "DEADLINE_EXCEEDED" in status or "DEADLINE_EXCEEDED" in msg:
        return True
    if _has_http_code(num_code, msg, 504):
        return True
    return False


def _is_transient_gemini_error(exc: Exception) -> bool:
    """
    Return True for transient Gemini service/network failures (503 UNAVAILABLE,
    504 DEADLINE_EXCEEDED, DEADLINE_EXCEEDED, TimeoutError, httpx.TimeoutException).
    """
    if _is_deadline_or_timeout_error(exc):
        return True
    num_code, status, msg = _err_meta(exc)
    if num_code == 503 or "UNAVAILABLE" in status or "UNAVAILABLE" in msg:
        return True
    if _has_http_code(num_code, msg, 503) and (
        "DEMAND" in msg or "OVERLOAD" in msg or "UNAVAILABLE" in msg or "503" in msg
    ):
        return True
    return False


def _is_transient_overload_error(exc: Exception) -> bool:
    """Backward-compatible alias delegating to `_is_transient_gemini_error`."""
    return _is_transient_gemini_error(exc)


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True for 429 RESOURCE_EXHAUSTED quota errors."""
    num_code, status, msg = _err_meta(exc)
    return (
        num_code == 429
        or "RESOURCE_EXHAUSTED" in status
        or "RESOURCE_EXHAUSTED" in msg
        or _has_http_code(num_code, msg, 429)
    )


def _is_permission_denied_error(exc: Exception) -> bool:
    """Return True for 403 PERMISSION_DENIED errors."""
    num_code, status, msg = _err_meta(exc)
    return (
        num_code == 403
        or "PERMISSION_DENIED" in status
        or "PERMISSION_DENIED" in msg
        or _has_http_code(num_code, msg, 403)
    )


def _is_model_not_found_error(exc: Exception) -> bool:
    """Return True for 404 NOT_FOUND (retired or unavailable model ID)."""
    num_code, status, msg = _err_meta(exc)
    return (
        num_code == 404
        or "NOT_FOUND" in status
        or "NOT_FOUND" in msg
        or "NO LONGER AVAILABLE" in msg
        or _has_http_code(num_code, msg, 404)
    )


def _is_vertex_express_fallback_error(exc: Exception) -> bool:
    """
    Return True ONLY when standard AI Studio rejected the key itself with
    400 INVALID_ARGUMENT (API_KEY_INVALID) or 401 UNAUTHENTICATED.
    Never returns True on 503 UNAVAILABLE, 504 DEADLINE_EXCEEDED, TimeoutError,
    httpx.TimeoutException, 429 RESOURCE_EXHAUSTED, 403 PERMISSION_DENIED, or 404 NOT_FOUND.
    """
    if (
        _is_transient_gemini_error(exc)
        or _is_rate_limit_error(exc)
        or _is_permission_denied_error(exc)
        or _is_model_not_found_error(exc)
    ):
        return False

    num_code, status, msg = _err_meta(exc)
    if "DEADLINE" in msg and "API_KEY" not in msg and "API KEY" not in msg:
        return False
    is_400_invalid_key = _has_http_code(num_code, msg, 400) and (
        "INVALID_ARGUMENT" in status
        or "INVALID_ARGUMENT" in msg
        or "API_KEY_INVALID" in msg
        or "API KEY NOT VALID" in msg
    )
    is_401_unauth = _has_http_code(num_code, msg, 401) or "UNAUTHENTICATED" in status or "UNAUTHENTICATED" in msg
    return is_400_invalid_key or is_401_unauth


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
    retry_attempts: int | None = None,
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
    http_opts_kwargs: dict[str, Any] = {}
    if timeout_ms is not None:
        http_opts_kwargs["timeout"] = max(int(timeout_ms), MIN_GEMINI_TIMEOUT_MS)
    if retry_attempts is not None and hasattr(types, "HttpRetryOptions"):
        http_opts_kwargs["retry_options"] = types.HttpRetryOptions(
            attempts=max(1, int(retry_attempts))
        )
    if http_opts_kwargs:
        kwargs["http_options"] = types.HttpOptions(**http_opts_kwargs)
    return genai.Client(**kwargs)


def _normalize_gemini_model_id(raw_name: str | None) -> str:
    """Normalize resource paths like 'models/gemini-3.8-flash' -> 'gemini-3.8-flash'."""
    name = str(raw_name or "").strip()
    if "/" in name:
        name = name.rsplit("/", 1)[-1].strip()
    return name


def list_gemini_models_from_client(client: Any, *, raise_on_error: bool = False) -> list[str]:
    """List usable generateContent gemini-* models from an initialized google-genai Client."""
    try:
        pager = client.models.list()
    except Exception as exc:
        if _is_transient_gemini_error(exc):
            logger.warning("Gemini [models.list] hit transient timeout/overload (%s).", exc)
        if raise_on_error:
            raise
        return []

    found: list[str] = []
    seen: set[str] = set()
    try:
        items = list(pager or [])
    except Exception as exc:
        if _is_transient_gemini_error(exc):
            logger.warning("Gemini [models.list] iteration hit transient error (%s).", exc)
        if raise_on_error:
            raise
        return []

    for item in items:
        short = _normalize_gemini_model_id(getattr(item, "name", None))
        low = short.lower()
        if not low.startswith("gemini-"):
            continue
        if any(skip in low for skip in ("embedding", "aqa", "imagen", "veo", "-tts", "-image")):
            continue
        actions = getattr(item, "supported_actions", None)
        if actions and isinstance(actions, (list, tuple, set)):
            act_set = {str(a) for a in actions}
            if "generateContent" not in act_set and "generate_content" not in act_set:
                continue
        if short not in seen:
            seen.add(short)
            found.append(short)

    # Sort known active 3.x/4.x Flash/Lite models toward the top for UX clarity
    pref_rank = {m: idx for idx, m in enumerate(AVAILABLE_GEMINI_MODELS + list(FALLBACK_FLASH_MODELS))}
    found.sort(key=lambda m: (0 if m in pref_rank else (1 if ("flash" in m or "lite" in m) else 2), pref_rank.get(m, 999), m))
    return found


def _iter_failover_models(client: Any, primary_model: str):
    """
    Yield failover candidates in strict latency-first order:
    1. Immediately try active static `gemini-3.x` Flash/Lite fallbacks (`gemini-3.5-flash-lite`,
       `gemini-3.8-flash`) BEFORE issuing a potentially slow `client.models.list()` roundtrip.
    2. Only if those fast fallbacks fail, query `list_gemini_models_from_client(client)` (wrapped in
       transient error handling) for remaining Flash/Lite models, then remaining live models.
    Never includes deprecated 2.x models in static fallbacks.
    """
    seen: set[str] = {primary_model}
    for m in FALLBACK_FLASH_MODELS:
        if m not in seen:
            seen.add(m)
            yield m

    try:
        live = list_gemini_models_from_client(client, raise_on_error=False)
    except Exception as exc:
        if _is_transient_gemini_error(exc):
            logger.warning("Gemini [_select_failover_models] transient error in models.list(): %s", exc)
        live = []

    for m in live:
        if m not in seen and ("flash" in m.lower() or "lite" in m.lower()):
            seen.add(m)
            yield m
    for m in live:
        if m not in seen:
            seen.add(m)
            yield m


def _select_failover_models(client: Any, primary_model: str) -> list[str]:
    """
    Return the ordered list of failover candidates (fast active `3.x` Flash/Lite models first,
    followed by live Flash/Lite and other live models from `list_gemini_models_from_client`).
    """
    return list(_iter_failover_models(client, primary_model))


def execute_gemini_with_fallback(
    api_key: str,
    operation: Callable[[Any], _T],
    *,
    settings: DubForgeSettings | None = None,
    use_vertexai: bool | None = None,
    timeout_ms: int | None = None,
    retry_attempts: int | None = None,
) -> tuple[_T, bool]:
    """
    Run `operation(client)` using `create_gemini_client(api_key)`.

    ONLY retries with `genai.Client(vertexai=True, api_key=api_key)` if `api_key` starts with
    `AQ.` AND standard AI Studio fails with `400 INVALID_ARGUMENT` (`API_KEY_INVALID`) or
    `401 UNAUTHENTICATED`. Never routes `503`/`429`/`403` into Vertex AI, and if the Vertex
    fallback itself fails with `403 PERMISSION_DENIED`, raises the original AI Studio error.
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
        client = create_gemini_client(
            clean_key,
            vertexai=prefer_vertex,
            timeout_ms=timeout_ms,
            retry_attempts=retry_attempts,
        )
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
                "AI Studio rejected AQ. key (%s); retrying with Vertex AI Express Mode.",
                exc,
            )
            vertex_client = create_gemini_client(
                clean_key,
                vertexai=True,
                timeout_ms=timeout_ms,
                retry_attempts=retry_attempts,
            )
            try:
                result = operation(vertex_client)
            except Exception as vertex_exc:
                if _is_permission_denied_error(vertex_exc):
                    logger.warning(
                        "Vertex AI Express returned 403 PERMISSION_DENIED (%s); surfacing original AI Studio error (%s).",
                        vertex_exc,
                        exc,
                    )
                    raise exc from vertex_exc
                raise
            _TESTED_VERTEXAI_CACHE[clean_key] = True
            if settings is not None:
                save_runtime_settings(settings, use_vertexai=True)
            return result, True
        raise


def execute_gemini_generation(
    api_key: str,
    model: str,
    call_for_model: Callable[[Any, str], _T],
    *,
    settings: DubForgeSettings | None = None,
    use_vertexai: bool | None = None,
    timeout_ms: int | None = None,
    retry_attempts: int | None = None,
    backoff_seconds: Sequence[float] = DEFAULT_RETRY_BACKOFFS,
    enable_model_failover: bool = True,
) -> tuple[_T, str, bool]:
    """
    Execute a `generate_content` call with:
    1. Strict `AQ.` Vertex Express auto-routing ONLY on `400 INVALID_ARGUMENT` / `401 UNAUTHENTICATED`.
    2. Automatic retries (`1.5s`, `3s`) on `503 UNAVAILABLE` and single quick retry (`1.5s`)
       before immediate Flash/Lite failover on `504 DEADLINE_EXCEEDED` / network timeouts.
    3. Automatic skipping of retired `404 NOT_FOUND` candidates.
    Returns `(result, actual_model_used, used_vertexai)`.
    """
    primary_model = (model or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    def _run_with_transient_failover(client: Any) -> tuple[_T, str]:
        last_exc: Exception | None = None
        total_attempts = 1 + len(backoff_seconds)
        for attempt_idx in range(total_attempts):
            try:
                return call_for_model(client, primary_model), primary_model
            except Exception as exc:
                last_exc = exc
                if _is_model_not_found_error(exc):
                    logger.warning(
                        "Gemini model %s returned 404 NOT_FOUND; skipping directly to next available model.",
                        primary_model,
                    )
                    break
                if not _is_transient_gemini_error(exc):
                    raise
                retry_limit = 1 if _is_deadline_or_timeout_error(exc) else len(backoff_seconds)
                if attempt_idx < retry_limit and attempt_idx < len(backoff_seconds):
                    delay = float(backoff_seconds[attempt_idx])
                    logger.warning(
                        "Gemini model %s hit transient error (%s, attempt %d/%d); retrying in %.1fs.",
                        primary_model,
                        type(exc).__name__,
                        attempt_idx + 1,
                        retry_limit + 1,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    break

        if enable_model_failover:
            for fb_model in _iter_failover_models(client, primary_model):
                try:
                    logger.warning(
                        "Gemini failover trying %s (primary=%s).",
                        fb_model,
                        primary_model,
                    )
                    return call_for_model(client, fb_model), fb_model
                except Exception as fb_exc:
                    last_exc = fb_exc
                    if _is_model_not_found_error(fb_exc):
                        logger.warning(
                            "Gemini failover model %s returned 404 NOT_FOUND; skipping to next candidate.",
                            fb_model,
                        )
                        continue
                    if _is_transient_gemini_error(fb_exc):
                        logger.warning(
                            "Gemini failover model %s hit transient error (%s); skipping to next candidate.",
                            fb_model,
                            fb_exc,
                        )
                        continue
                    raise

        assert last_exc is not None
        raise last_exc

    (res, used_model), used_vertex = execute_gemini_with_fallback(
        api_key,
        _run_with_transient_failover,
        settings=settings,
        use_vertexai=use_vertexai,
        timeout_ms=timeout_ms,
        retry_attempts=retry_attempts,
    )
    return res, used_model, used_vertex


def fetch_live_gemini_models(
    api_key: str,
    *,
    settings: DubForgeSettings | None = None,
) -> tuple[list[str], str, bool, str | None]:
    """List live `gemini-*` models available to the supplied key, falling back to defaults."""
    clean_key = clean_gemini_api_key(api_key)
    if not clean_key:
        return list(AVAILABLE_GEMINI_MODELS), "defaults", False, None
    try:
        models, used_vertex = execute_gemini_with_fallback(
            clean_key,
            lambda client: list_gemini_models_from_client(client, raise_on_error=True),
            settings=settings,
            timeout_ms=60_000,
            retry_attempts=1,
        )
        if models:
            return models, "live", used_vertex, None
        return list(AVAILABLE_GEMINI_MODELS), "defaults", used_vertex, None
    except Exception as exc:
        logger.warning("Failed to fetch live Gemini models (%s); returning default presets.", exc)
        return list(AVAILABLE_GEMINI_MODELS), "defaults", False, str(exc)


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

    def _probe_model(client: Any, target_model: str) -> str:
        cfg_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "max_output_tokens": 16,
        }
        if hasattr(types, "ThinkingConfig"):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        try:
            response = client.models.generate_content(
                model=target_model,
                contents="Reply OK.",
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        except Exception as cfg_exc:
            if "thinking" in str(cfg_exc).lower() and "thinking_config" in cfg_kwargs:
                fallback_kwargs = {k: v for k, v in cfg_kwargs.items() if k != "thinking_config"}
                response = client.models.generate_content(
                    model=target_model,
                    contents="Reply OK.",
                    config=types.GenerateContentConfig(**fallback_kwargs),
                )
            else:
                raise
        return (getattr(response, "text", None) or "").strip()

    try:
        text, used_model, used_vertex = execute_gemini_generation(
            key,
            chosen_model,
            _probe_model,
            settings=settings,
            use_vertexai=False,
            timeout_ms=60_000,
            retry_attempts=1,
            backoff_seconds=(1.5,),
        )
        if settings is not None:
            save_runtime_settings(settings, use_vertexai=used_vertex)
        label = "Vertex AI Express Mode" if used_vertex else "Google AI Studio"
        if used_model != chosen_model:
            return (
                True,
                f"Key valid — {chosen_model} temporarily overloaded; switched/fallback ready ({used_model} via {label}): {text or 'OK'}",
            )
        return True, f"Connected to {label} ({chosen_model}): {text or 'OK'}"
    except Exception as exc:
        if _is_transient_gemini_error(exc) or _is_model_not_found_error(exc):
            is_deadline = _is_deadline_or_timeout_error(exc)
            is_missing = _is_model_not_found_error(exc)
            logger.warning(
                "Gemini verify [probe] failed across candidates (%s); verifying auth via [models.list].",
                exc,
            )
            # Chosen + failover generate_content hit 503/504/404; confirm key auth via models.list()
            list_attempt_exc: Exception | None = None
            for attempt_i in range(2):
                try:
                    live_models, used_vertex = execute_gemini_with_fallback(
                        key,
                        lambda client: list_gemini_models_from_client(client, raise_on_error=True),
                        settings=settings,
                        use_vertexai=False,
                        timeout_ms=60_000,
                        retry_attempts=1,
                    )
                    if settings is not None:
                        save_runtime_settings(settings, use_vertexai=used_vertex)
                    preview = ", ".join(live_models[:3]) if live_models else "models verified"
                    if is_deadline:
                        return (
                            True,
                            f"Key valid — selected model timed out (504); fallback ready ({preview})",
                        )
                    reason_note = "unavailable (404)" if is_missing else "temporarily overloaded (503)"
                    return (
                        True,
                        f"Key valid — selected model ({chosen_model}) {reason_note}; fallback ready ({preview})",
                    )
                except Exception as l_exc:
                    list_attempt_exc = l_exc
                    logger.warning(
                        "Gemini verify [models.list] attempt %d failed (%s).",
                        attempt_i + 1,
                        l_exc,
                    )
                    if _is_transient_gemini_error(l_exc) and attempt_i == 0:
                        time.sleep(1.5)
                        continue
                    break
            if list_attempt_exc is not None:
                if _is_transient_gemini_error(list_attempt_exc):
                    return (
                        False,
                        f"AI Studio verification timed out at [models.list] after [probe] failure ({list_attempt_exc})",
                    )
                return False, f"AI Studio verification failed at [models.list]: {list_attempt_exc}"
        logger.warning("Gemini verify [probe] failed cleanly (%s).", exc)
        prefix = "AI Studio"
        return False, f"{prefix} verification failed at [probe]: {exc}"

