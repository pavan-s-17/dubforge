"""Verify optional Google AI Studio settings endpoints and offline IndicTrans2 fallback."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.asr_engine import (  # noqa: E402
    ASREngine,
    _GeminiCinemaChunkResponse,
    _GeminiCinemaLine,
)
from engine.core.media_utils import write_wav_pcm16  # noqa: E402
from engine.core.translator import IsochronousTranslator, create_gemini_client  # noqa: E402
from engine.db.database import SegmentRecord  # noqa: E402
from engine.main import create_app  # noqa: E402
from engine.settings_store import load_runtime_settings  # noqa: E402


def main() -> None:
    tmp_ws = Path(tempfile.mkdtemp(prefix="dubforge_ai_settings_"))
    try:
        settings = DubForgeSettings(
            workspace_dir=tmp_ws,
            db_path=tmp_ws / "test.sqlite",
            models_dir=REPO_ROOT / "models",
        )
        app = create_app(settings)

        with TestClient(app) as client:
            r0 = client.get("/settings/ai-studio")
            assert r0.status_code == 200, r0.text
            d0 = r0.json()
            assert d0["has_api_key"] is False
            assert d0["ai_studio_polish"] is False
            assert d0["gemini_model"] == "gemini-3.8-flash"

            # Save masked key & T4 worker URL
            r1 = client.post(
                "/settings/ai-studio",
                json={
                    "gemini_api_key": "AIzaSyTestSecretKey1234",
                    "ai_studio_polish": True,
                    "gemini_model": "gemini-3.8-flash",
                    "remote_worker_url": "https://demo-worker.trycloudflare.com",
                },
            )
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert d1["has_api_key"] is True
            assert "AIza" in d1["api_key_preview"] and "1234" in d1["api_key_preview"]
            assert "AIzaSyTestSecretKey1234" not in str(d1)
            assert (tmp_ws / "settings.json").exists()

            # Health reflects configured status safely
            rh = client.get("/health")
            assert rh.status_code == 200
            dh = rh.json()
            assert dh["ai_studio_configured"] is True
            assert dh["ai_studio_polish"] is True

            # Invalid remote worker fails gracefully without HTTP 500
            rw = client.post(
                "/settings/remote-worker/test",
                json={"remote_worker_url": "not-a-valid-url"},
            )
            assert rw.status_code == 200
            assert rw.json()["ok"] is False

        # Verify IsochronousTranslator falls back cleanly to IndicTrans2 when Gemini fails
        translator = IsochronousTranslator(settings)
        seg = SegmentRecord(
            id="seg_fallback_01",
            job_id="job_test",
            chunk_index=0,
            segment_index=0,
            speaker_label="SPEAKER_00",
            start_sec=0.0,
            end_sec=2.6,
            chunk_start_sec=0.0,
            chunk_end_sec=2.6,
            segment_type="dialogue",
            skip_dub=False,
            source_text="Welcome back to the studio.",
        )

        # Simulated Gemini SDK exception should keep IndicTrans2 translation intact
        with patch.object(
            translator,
            "refine_batch_with_gemini",
            wraps=translator.refine_batch_with_gemini,
        ):
            with patch("google.genai.Client", side_effect=RuntimeError("Simulated offline")):
                results = translator.translate_segments(
                    [seg],
                    source_language="en",
                    target_language="hi",
                    gemini_api_key="AIzaFakeKey",
                    ai_studio_polish=True,
                )
        assert len(results) == 1
        assert results[0].translated_text.strip() != ""
        assert "+gemini" not in results[0].backend

        # Simulated Gemini success refines output and enforces syllable budget
        with patch.object(
            translator,
            "refine_batch_with_gemini",
            return_value={"seg_fallback_01": "स्टूडियो में स्वागत है।"},
        ):
            results_ok = translator.translate_segments(
                [seg],
                source_language="en",
                target_language="hi",
                gemini_api_key="AIzaFakeKey",
                ai_studio_polish=True,
            )
        assert results_ok[0].translated_text == "स्टूडियो में स्वागत है।"
        assert results_ok[0].backend.endswith("+gemini")

        # 3. Verify AQ. Vertex AI Express auto-detection, quote/whitespace stripping & >=15s timeout guard
        with patch("google.genai.Client") as mock_cli:
            c0 = create_gemini_client('  "AQ.Ab8QuotedExpressKey1234"  ')
            assert c0 is not None
            mock_cli.assert_called_once_with(api_key="AQ.Ab8QuotedExpressKey1234")
            mock_cli.reset_mock()
            c_clamp = create_gemini_client("AQ.Ab8ShortTimeoutKey", timeout_ms=8000)
            assert c_clamp is not None
            passed_opts = mock_cli.call_args.kwargs.get("http_options")
            assert passed_opts is not None and passed_opts.timeout == 15_000 and passed_opts.timeout >= 10_000, passed_opts

        with TestClient(app) as client:
            # Simulate AI Studio rejecting AQ. key with 400 INVALID_ARGUMENT, Vertex Express succeeding
            call_log: list[dict] = []

            class _FakeClient:
                def __init__(self, **kwargs):
                    call_log.append(kwargs)
                    self.vertexai = bool(kwargs.get("vertexai", False))
                    self.models = self

                def generate_content(self, **kwargs):
                    if not self.vertexai:
                        raise RuntimeError("400 INVALID_ARGUMENT: API key not valid. Please pass a valid API key.")
                    return SimpleNamespace(
                        text=json.dumps({"lines": [{"segment_id": "seg_fallback_01", "polished_text": "स्टूडियो में आपका स्वागत है!"}]})
                    )

            with patch("google.genai.Client", side_effect=lambda **kw: _FakeClient(**kw)):
                rt = client.post(
                    "/settings/ai-studio/test",
                    json={"gemini_api_key": '  "AQ.Ab8ExpressKey9999"  ', "gemini_model": "gemini-3.8-flash"},
                )
                assert rt.status_code == 200, rt.text
                td = rt.json()
                assert td["ok"] is True, td
                assert td["use_vertexai"] is True
                assert "Vertex AI Express Mode" in td["message"]
                assert any(not c.get("vertexai") for c in call_log)
                assert any(c.get("vertexai") is True and c.get("api_key") == "AQ.Ab8ExpressKey9999" for c in call_log)
                assert all(
                    c.get("http_options") is not None
                    and c["http_options"].timeout == 60_000
                    and c["http_options"].retry_options is not None
                    and c["http_options"].retry_options.attempts == 1
                    for c in call_log
                ), call_log

                saved_json = json.loads((tmp_ws / "settings.json").read_text(encoding="utf-8"))
                assert saved_json["use_vertexai"] is True

                # Save AQ. key (verifies stripping + preserved use_vertexai in workspace/settings.json)
                rs = client.post(
                    "/settings/ai-studio",
                    json={"gemini_api_key": ' "AQ.Ab8ExpressKey9999" ', "ai_studio_polish": True},
                )
                assert rs.status_code == 200, rs.text
                assert rs.json()["use_vertexai"] is True
                saved_after = load_runtime_settings(settings)
                assert saved_after.gemini_api_key == "AQ.Ab8ExpressKey9999"
                assert saved_after.use_vertexai is True

                # refine_batch_with_gemini uses saved use_vertexai=True directly without failing standard call
                call_log.clear()
                polished = translator.refine_batch_with_gemini(
                    [
                        {
                            "segment_id": "seg_fallback_01",
                            "speaker_label": "SPEAKER_00",
                            "source_text": "Welcome back to the studio.",
                            "draft_text": "स्टूडियो में स्वागत है।",
                            "syllable_budget": 10,
                            "duration_sec": 2.6,
                        }
                    ],
                    source_language="en",
                    target_language="hi",
                    api_key="AQ.Ab8ExpressKey9999",
                )
                assert polished == {"seg_fallback_01": "स्टूडियो में आपका स्वागत है!"}
                assert len(call_log) == 1 and call_log[0].get("vertexai") is True

                # analyze_chunk_cinema_gemini auto-retries AQ. on 401 and persists use_vertexai=True
                fresh_ws = tmp_ws / "ws_asr_aq"
                asr_settings = DubForgeSettings(
                    workspace_dir=fresh_ws,
                    db_path=fresh_ws / "asr.sqlite",
                    models_dir=REPO_ROOT / "models",
                )
                asr_settings.ensure_directories()
                dlg_wav = fresh_ws / "dialogue.wav"
                write_wav_pcm16(dlg_wav, np.zeros(16000, dtype=np.float32), 16000)

                asr_calls: list[dict] = []

                class _FakeAsrClient:
                    def __init__(self, **kwargs):
                        asr_calls.append(kwargs)
                        self.vertexai = bool(kwargs.get("vertexai", False))
                        self.models = self

                    def generate_content(self, **kwargs):
                        if not self.vertexai:
                            raise RuntimeError("401 UNAUTHENTICATED: Request had invalid authentication credentials.")
                        return SimpleNamespace(
                            parsed=_GeminiCinemaChunkResponse(
                                segments=[
                                    _GeminiCinemaLine(
                                        segment_id="seg_fallback_01",
                                        source_text="Welcome back!",
                                        translated_text="वापस स्वागत है!",
                                        detected_lang="en",
                                        speaker_id="SPEAKER_00",
                                        gender="male",
                                        emotion="neutral",
                                        intensity=0.5,
                                    )
                                ]
                            )
                        )

                with patch("google.genai.Client", side_effect=lambda **kw: _FakeAsrClient(**kw)):
                    asr_out = ASREngine(asr_settings).analyze_chunk_cinema_gemini(
                        dlg_wav, [seg], "en", "hi", api_key='"AQ.Ab8FreshCinemaKey"'
                    )
                assert "seg_fallback_01" in asr_out
                assert load_runtime_settings(asr_settings).use_vertexai is True
                assert all(
                    c.get("http_options") is not None and c["http_options"].timeout == 180_000
                    for c in asr_calls
                ), asr_calls

                # 4. NEVER misroute 503 / 429 to Vertex AI + auto-retry (1.5s, 3.0s) & failover model
                from engine.settings_store import (
                    _EXHAUSTED_MODEL_UNTIL,
                    _is_quota_exhausted_error,
                    clear_exhausted_model_cooldowns,
                    execute_gemini_generation,
                    verify_gemini_api_key,
                )

                clear_exhausted_model_cooldowns()
                misroute_calls: list[dict] = []

                class _Fake503And429Client:
                    def __init__(self, **kwargs):
                        misroute_calls.append(kwargs)
                        self.vertexai = bool(kwargs.get("vertexai", False))
                        self.models = self

                    def list(self):
                        return [
                            SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
                            SimpleNamespace(name="models/gemini-4-hydrogen", supported_actions=["generateContent"]),
                            SimpleNamespace(name="models/text-embedding-004", supported_actions=["embedContent"]),
                        ]

                    def generate_content(self, **kwargs):
                        if self.vertexai:
                            raise AssertionError("MUST NOT route 503/429 into vertexai=True!")
                        model_name = kwargs.get("model", "")
                        if model_name == "gemini-4-rate-limit":
                            raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded.")
                        if model_name == "gemini-3.8-flash":
                            raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
                        # Failover Flash/Lite model succeeds
                        return SimpleNamespace(
                            text=json.dumps({"lines": [{"segment_id": "seg_fallback_01", "polished_text": "स्टूडियो में जल्दी स्वागत है!"}]})
                        )

                sleep_delays: list[float] = []
                with patch("engine.settings_store.time.sleep", side_effect=lambda s: sleep_delays.append(s)):
                    with patch("google.genai.Client", side_effect=lambda **kw: _Fake503And429Client(**kw)):
                        # 4a. 429 never invokes vertexai=True and never retries when failover disabled
                        try:
                            execute_gemini_generation(
                                "AQ.Ab8StandardKey429",
                                "gemini-4-rate-limit",
                                lambda cli, m: cli.models.generate_content(model=m),
                                enable_model_failover=False,
                            )
                            raise AssertionError("Expected 429 error to propagate when failover disabled")
                        except RuntimeError as r_exc:
                            assert "429" in str(r_exc)
                        assert all(not c.get("vertexai") for c in misroute_calls)
                        assert sleep_delays == [], f"429 MUST NOT sleep-retry same model, got {sleep_delays}"
                        clear_exhausted_model_cooldowns()

                        # 4b. 503 retries twice (1.5s, 3.0s) and fails over to Flash/Lite without vertexai=True
                        failover_ws = tmp_ws / "ws_503"
                        failover_settings = DubForgeSettings(
                            workspace_dir=failover_ws,
                            db_path=failover_ws / "f503.sqlite",
                            models_dir=REPO_ROOT / "models",
                        )
                        sleep_delays.clear()
                        misroute_calls.clear()
                        tr_failover = IsochronousTranslator(failover_settings)
                        res_503 = tr_failover.refine_batch_with_gemini(
                            [
                                {
                                    "segment_id": "seg_fallback_01",
                                    "speaker_label": "SPEAKER_00",
                                    "source_text": "Welcome back to the studio.",
                                    "draft_text": "स्टूडियो में स्वागत है।",
                                    "syllable_budget": 10,
                                    "duration_sec": 2.6,
                                }
                            ],
                            source_language="en",
                            target_language="hi",
                            api_key="AQ.Ab8Standard503Key",
                            model="gemini-3.8-flash",
                        )
                        assert res_503 == {"seg_fallback_01": "स्टूडियो में जल्दी स्वागत है!"}
                        assert sleep_delays == [1.5, 3.0], f"Expected [1.5, 3.0] backoff, got {sleep_delays}"
                        assert all(not c.get("vertexai") for c in misroute_calls)
                        assert all(
                            c.get("http_options") is not None and c["http_options"].timeout >= 10_000
                            for c in misroute_calls
                        ), f"Found timeout < 10_000 ms in {misroute_calls}"
                        assert misroute_calls[0]["http_options"].timeout == 90_000

                # 5. If Vertex fallback returns 403 PERMISSION_DENIED, surface ORIGINAL AI Studio error
                class _FakeVertex403Client:
                    def __init__(self, **kwargs):
                        self.vertexai = bool(kwargs.get("vertexai", False))
                        self.models = self

                    def generate_content(self, **kwargs):
                        if not self.vertexai:
                            raise RuntimeError("400 INVALID_ARGUMENT: API_KEY_INVALID_ORIGINAL")
                        raise RuntimeError("403 PERMISSION_DENIED: Vertex AI Express permission denied.")

                with patch("google.genai.Client", side_effect=lambda **kw: _FakeVertex403Client(**kw)):
                    ok_403, msg_403 = verify_gemini_api_key("AQ.Ab8Vertex403Key", settings=failover_settings)
                assert ok_403 is False
                assert "API_KEY_INVALID_ORIGINAL" in msg_403, msg_403
                assert "403" not in msg_403, msg_403

                # 6. verify_gemini_api_key succeeds via models.list() if all models return 503
                class _FakeGlobal503Client:
                    def __init__(self, **kwargs):
                        self.vertexai = bool(kwargs.get("vertexai", False))
                        self.models = self

                    def generate_content(self, **kwargs):
                        if self.vertexai:
                            raise AssertionError("503 verify MUST NOT fall back to vertexai=True!")
                        raise RuntimeError("503 UNAVAILABLE: High demand spike.")

                    def list(self):
                        return [
                            SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
                            SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
                        ]

                sleep_delays.clear()
                with patch("engine.settings_store.time.sleep", side_effect=lambda s: sleep_delays.append(s)):
                    with patch("google.genai.Client", side_effect=lambda **kw: _FakeGlobal503Client(**kw)):
                        ok_503, msg_503 = verify_gemini_api_key(
                            "AQ.Ab8ValidOverloadedKey", settings=failover_settings, run_generate_probe=True
                        )
                        assert ok_503 is True, msg_503
                        assert "temporarily overloaded" in msg_503 and "fallback ready" in msg_503

                        # 7. GET /settings/ai-studio/models lists live gemini-* models for saved key
                        client.post(
                            "/settings/ai-studio",
                            json={"gemini_api_key": "AIzaLiveModelsKey", "use_vertexai": False},
                        )
                        rm = client.get("/settings/ai-studio/models")
                        assert rm.status_code == 200, rm.text
                        md = rm.json()
                        assert md["source"] == "live"
                        assert "gemini-3.5-flash-lite" in md["models"]
                        assert "gemini-3.8-flash" in md["models"]
                        assert "text-embedding-004" not in md["models"]

                # 8. Assert zero deprecated 2.x models in static fallbacks AND 404 NOT_FOUND skipping
                from engine.settings_store import FALLBACK_FLASH_MODELS, _select_failover_models

                assert all(not m.startswith("gemini-2.") for m in FALLBACK_FLASH_MODELS), FALLBACK_FLASH_MODELS
                assert set(FALLBACK_FLASH_MODELS) <= {"gemini-3.5-flash-lite", "gemini-3.8-flash"}

                class _Fake404SkipClient:
                    def __init__(self, **kwargs):
                        self.vertexai = bool(kwargs.get("vertexai", False))
                        self.tried_models: list[str] = []
                        self.models = self

                    def list(self):
                        # First live candidate also returns 404 NOT_FOUND; next live Flash candidate succeeds!
                        return [
                            SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
                            SimpleNamespace(name="models/gemini-3.6-flash", supported_actions=["generateContent"]),
                        ]

                    def generate_content(self, **kwargs):
                        if self.vertexai:
                            raise AssertionError("404 NOT_FOUND MUST NOT trigger vertexai=True!")
                        model_name = kwargs.get("model", "")
                        tried_404_models.append(model_name)
                        if model_name in ("gemini-3.8-flash", "gemini-3.5-flash-lite"):
                            raise RuntimeError(
                                f"404 NOT_FOUND: models/{model_name} is no longer available for new users."
                            )
                        return SimpleNamespace(
                            text=json.dumps({"lines": [{"segment_id": "seg_fallback_01", "polished_text": "स्टूडियो में स्वागत है!"}]}),
                        )

                tried_404_models: list[str] = []
                static_cands = _select_failover_models(SimpleNamespace(models=SimpleNamespace(list=lambda: [])), "gemini-3.8-flash")
                assert static_cands == ["gemini-3.5-flash-lite"], f"Expected only active 3.x fallback, got {static_cands}"

                with patch("engine.settings_store.time.sleep", side_effect=lambda s: sleep_delays.append(s)):
                    with patch("google.genai.Client", side_effect=lambda **kw: _Fake404SkipClient(**kw)):
                        ok_404, msg_404 = verify_gemini_api_key(
                            "AIzaKeyWith404Candidate", settings=failover_settings, run_generate_probe=True
                        )
                        assert ok_404 is True, msg_404
                        assert "gemini-3.6-flash" in msg_404, msg_404
                        assert "gemini-3.5-flash-lite" in tried_404_models and "gemini-3.6-flash" in tried_404_models

                        tried_404_models.clear()
                        polished_404 = tr_failover.refine_batch_with_gemini(
                            [
                                {
                                    "segment_id": "seg_fallback_01",
                                    "speaker_label": "SPEAKER_00",
                                    "source_text": "Welcome back to the studio.",
                                    "draft_text": "स्टूडियो में स्वागत है।",
                                    "syllable_budget": 10,
                                    "duration_sec": 2.6,
                                }
                            ],
                            source_language="en",
                            target_language="hi",
                            api_key="AIzaKeyWith404Candidate",
                            model="gemini-3.8-flash",
                        )
                        assert polished_404 == {"seg_fallback_01": "स्टूडियो में स्वागत है!"}, polished_404
                        assert tried_404_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash"]

                # 9. Verify 504 DEADLINE_EXCEEDED, TimeoutError, and httpx.TimeoutException failover + congestion verify
                import httpx as _httpx
                from engine.settings_store import _is_transient_gemini_error

                assert _is_transient_gemini_error(RuntimeError("503 UNAVAILABLE: Busy")) is True
                assert _is_transient_gemini_error(RuntimeError("504 DEADLINE_EXCEEDED: Server timed out")) is True
                assert _is_transient_gemini_error(RuntimeError("DEADLINE_EXCEEDED")) is True
                assert _is_transient_gemini_error(TimeoutError("socket timed out")) is True
                assert _is_transient_gemini_error(_httpx.ReadTimeout("read timed out")) is True

                class _Fake504FailoverClient:
                    def __init__(self, **kwargs):
                        self.vertexai = bool(kwargs.get("vertexai", False))
                        self.http_options = kwargs.get("http_options")
                        self.models = self

                    def list(self):
                        seen_504_order.append("list")
                        # Even if list() itself raises 504 on failover, fast 3.x fallback runs BEFORE list()
                        raise RuntimeError("504 DEADLINE_EXCEEDED: models.list() slow!")

                    def generate_content(self, **kwargs):
                        if self.vertexai:
                            raise AssertionError("504 / Timeout MUST NOT route into vertexai=True!")
                        model_name = kwargs.get("model", "")
                        seen_504_order.append(f"gen:{model_name}")
                        seen_504_attempts.append((model_name, kwargs.get("config"), self.http_options))
                        if model_name == "gemini-3.8-flash":
                            raise RuntimeError("504 DEADLINE_EXCEEDED: Request timed out on upstream.")
                        if model_name == "gemini-4-retired":
                            raise RuntimeError("404 NOT_FOUND: models/gemini-4-retired is no longer available.")
                        if model_name == "gemini-timeout-test":
                            raise _httpx.ReadTimeout("simulated httpx timeout")
                        return SimpleNamespace(
                            text=json.dumps({"lines": [{"segment_id": "seg_fallback_01", "polished_text": "स्टूडियो में तेज़ स्वागत है!"}]}),
                        )

                seen_504_attempts: list[tuple[str, object, object]] = []
                seen_504_order: list[str] = []
                with patch("engine.settings_store.time.sleep", side_effect=lambda s: sleep_delays.append(s)):
                    with patch("google.genai.Client", side_effect=lambda **kw: _Fake504FailoverClient(**kw)):
                        # 9a. 504 retries ONCE (1.5s) then fails over immediately to gemini-3.5-flash-lite BEFORE models.list()
                        sleep_delays.clear()
                        seen_504_order.clear()
                        res_504 = tr_failover.refine_batch_with_gemini(
                            [
                                {
                                    "segment_id": "seg_fallback_01",
                                    "speaker_label": "SPEAKER_00",
                                    "source_text": "Welcome back to the studio.",
                                    "draft_text": "स्टूडियो में स्वागत है।",
                                    "syllable_budget": 10,
                                    "duration_sec": 2.6,
                                }
                            ],
                            source_language="en",
                            target_language="hi",
                            api_key="AQ.Ab8Standard504Key",
                            model="gemini-3.8-flash",
                        )
                        assert res_504 == {"seg_fallback_01": "स्टूडियो में तेज़ स्वागत है!"}
                        assert sleep_delays == [1.5], f"Expected single [1.5] backoff on 504, got {sleep_delays}"
                        assert [m for m, _, _ in seen_504_attempts] == [
                            "gemini-3.8-flash",
                            "gemini-3.8-flash",
                            "gemini-3.5-flash-lite",
                        ]
                        assert "list" not in seen_504_order, f"gemini-3.5-flash-lite should succeed BEFORE slow models.list()! order={seen_504_order}"

                        # 9b. httpx.TimeoutException also retries once [1.5] and skips 404/timeout candidates cleanly
                        sleep_delays.clear()
                        seen_504_attempts.clear()
                        res_httpx, used_m_httpx, used_vx_httpx = execute_gemini_generation(
                            "AQ.Ab8TimeoutKey",
                            "gemini-timeout-test",
                            lambda cli, m: cli.models.generate_content(model=m),
                            settings=failover_settings,
                        )
                        assert used_vx_httpx is False
                        assert used_m_httpx == "gemini-3.5-flash-lite"
                        assert sleep_delays == [1.5]

                        # 9c. verify_gemini_api_key with run_generate_probe=True uses timeout=60_000, retry_attempts=1, max_output_tokens=16, thinking_budget=0 + fast failover
                        sleep_delays.clear()
                        seen_504_attempts.clear()
                        seen_504_order.clear()
                        ok_504_v, msg_504_v = verify_gemini_api_key(
                            "AQ.Ab8Verify504Key", settings=failover_settings, run_generate_probe=True
                        )
                        assert ok_504_v is True, msg_504_v
                        assert "gemini-3.5-flash-lite" in msg_504_v
                        assert "list" not in seen_504_order
                        probe_cfg = seen_504_attempts[0][1]
                        probe_http = seen_504_attempts[0][2]
                        assert probe_cfg is not None and getattr(probe_cfg, "max_output_tokens", None) == 16
                        assert probe_http is not None and probe_http.timeout == 60_000
                        assert getattr(getattr(probe_http, "retry_options", None), "attempts", None) == 1
                        t_cfg = getattr(probe_cfg, "thinking_config", None)
                        assert t_cfg is None or getattr(t_cfg, "thinking_budget", None) == 0

                        # 9d. POST /settings/ai-studio/test uses requested payload.gemini_model (not stale saved model)
                        client.post(
                            "/settings/ai-studio",
                            json={"gemini_api_key": "AQ.Ab8SavedKey", "gemini_model": "gemini-3.8-flash"},
                        )
                        seen_504_attempts.clear()
                        r_sel = client.post(
                            "/settings/ai-studio/test",
                            json={
                                "gemini_api_key": "AQ.Ab8SavedKey",
                                "gemini_model": "gemini-4-custom-selected",
                                "run_generate_probe": True,
                            },
                        )
                        assert r_sel.status_code == 200 and r_sel.json()["ok"] is True
                        assert r_sel.json()["model"] == "gemini-4-custom-selected"
                        assert seen_504_attempts[0][0] == "gemini-4-custom-selected"

                # 10. Global 504 DEADLINE_EXCEEDED on every generate_content candidate -> models.list() fallback retries transient 504 once & succeeds!
                list_attempt_counter = {"n": 0}

                class _FakeGlobal504Client:
                    def __init__(self, **kwargs):
                        self.vertexai = bool(kwargs.get("vertexai", False))
                        self.models = self

                    def generate_content(self, **kwargs):
                        if self.vertexai:
                            raise AssertionError("Global 504 verify MUST NOT route into vertexai=True!")
                        raise RuntimeError("504 DEADLINE_EXCEEDED: Deadline exceeded.")

                    def list(self):
                        list_attempt_counter["n"] += 1
                        if list_attempt_counter["n"] == 1:
                            raise RuntimeError("504 DEADLINE_EXCEEDED: Transient models.list timeout")
                        return [
                            SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
                            SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
                        ]

                with patch("engine.settings_store.time.sleep", side_effect=lambda s: sleep_delays.append(s)):
                    with patch("google.genai.Client", side_effect=lambda **kw: _FakeGlobal504Client(**kw)):
                        ok_g504, msg_g504 = verify_gemini_api_key(
                            "AQ.Ab8Global504Key", settings=failover_settings, run_generate_probe=True
                        )
                        assert ok_g504 is True, msg_g504
                        assert list_attempt_counter["n"] == 2
                        assert "Key valid — selected model timed out (504); fallback ready" in msg_g504, msg_g504

                        # 10b. If both probe AND models.list() stay transiently timed out after retry, fail clearly with [models.list]
                        class _FakeTotalTimeoutClient(_FakeGlobal504Client):
                            def list(self):
                                raise _httpx.ReadTimeout("models.list read timeout")

                        with patch("google.genai.Client", side_effect=lambda **kw: _FakeTotalTimeoutClient(**kw)):
                            ok_tot, msg_tot = verify_gemini_api_key(
                                "AQ.Ab8TotalTimeoutKey", settings=failover_settings, run_generate_probe=True
                            )
                            assert ok_tot is False
                            assert "[models.list]" in msg_tot, msg_tot

                # 11. FreeTier per-model 429 RESOURCE_EXHAUSTED immediate failover, cooldown tracking & zero-RPD verification
                clear_exhausted_model_cooldowns()
                quota_gen_calls: list[str] = []
                quota_list_calls = {"n": 0}

                class _Fake429FreeTierClient:
                    def __init__(self, **kwargs):
                        self.vertexai = bool(kwargs.get("vertexai", False))
                        self.models = self

                    def list(self):
                        quota_list_calls["n"] += 1
                        return [
                            SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
                            SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
                        ]

                    def generate_content(self, **kwargs):
                        if self.vertexai:
                            raise AssertionError("429 Quota MUST NOT route into vertexai=True!")
                        model_name = kwargs.get("model", "")
                        quota_gen_calls.append(model_name)
                        if model_name == "gemini-3.8-flash":
                            raise RuntimeError(
                                "429 RESOURCE_EXHAUSTED: {'error': {'code': 429, 'message': 'Quota exceeded for quota metric "
                                "GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'details': [{'retryDelay': '23s'}]}}"
                            )
                        return SimpleNamespace(
                            text=json.dumps({"lines": [{"segment_id": "seg_fallback_01", "polished_text": "स्टूडियो में फ्री कोटा फॉलबैक!"}]})
                        )

                daily_exc = RuntimeError(
                    "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier retryDelay: '23s'"
                )
                assert _is_quota_exhausted_error(daily_exc) is True

                with patch("engine.settings_store.time.sleep", side_effect=lambda s: sleep_delays.append(s)):
                    with patch("google.genai.Client", side_effect=lambda **kw: _Fake429FreeTierClient(**kw)):
                        # 11a. Default Test AI Studio Key verifies auth via models.list() with ZERO generate_content RPD calls
                        sleep_delays.clear()
                        quota_gen_calls.clear()
                        quota_list_calls["n"] = 0
                        r_zero = client.post(
                            "/settings/ai-studio/test",
                            json={"gemini_api_key": "AIzaZeroRpdFreeTierKey", "gemini_model": "gemini-3.8-flash"},
                        )
                        assert r_zero.status_code == 200 and r_zero.json()["ok"] is True
                        assert "0 RPD used" in r_zero.json()["message"], r_zero.json()
                        assert quota_gen_calls == [], f"Key test MUST NOT burn generate_content RPD! got {quota_gen_calls}"
                        assert quota_list_calls["n"] >= 1

                        # 11b. 429 on gemini-3.8-flash NEVER retries 3.8-flash; fails over immediately to 3.5-flash-lite & records cooldown
                        sleep_delays.clear()
                        quota_gen_calls.clear()
                        res_429_1 = tr_failover.refine_batch_with_gemini(
                            [
                                {
                                    "segment_id": "seg_fallback_01",
                                    "speaker_label": "SPEAKER_00",
                                    "source_text": "Welcome back to the studio.",
                                    "draft_text": "स्टूडियो में स्वागत है।",
                                    "syllable_budget": 10,
                                    "duration_sec": 2.6,
                                }
                            ],
                            source_language="en",
                            target_language="hi",
                            api_key="AIzaZeroRpdFreeTierKey",
                            model="gemini-3.8-flash",
                        )
                        assert res_429_1 == {"seg_fallback_01": "स्टूडियो में फ्री कोटा फॉलबैक!"}
                        assert sleep_delays == [], f"429 MUST NOT sleep-retry same model, got {sleep_delays}"
                        assert quota_gen_calls == ["gemini-3.8-flash", "gemini-3.5-flash-lite"], quota_gen_calls
                        assert "gemini-3.8-flash" in _EXHAUSTED_MODEL_UNTIL

                        # 11c. Next chunk skips cooled-down gemini-3.8-flash completely without burning extra request
                        quota_gen_calls.clear()
                        res_429_2 = tr_failover.refine_batch_with_gemini(
                            [
                                {
                                    "segment_id": "seg_fallback_01",
                                    "speaker_label": "SPEAKER_00",
                                    "source_text": "Next chunk line.",
                                    "draft_text": "अगली पंक्ति।",
                                    "syllable_budget": 10,
                                    "duration_sec": 2.6,
                                }
                            ],
                            source_language="en",
                            target_language="hi",
                            api_key="AIzaZeroRpdFreeTierKey",
                            model="gemini-3.8-flash",
                        )
                        assert res_429_2 == {"seg_fallback_01": "स्टूडियो में फ्री कोटा फॉलबैक!"}
                        assert quota_gen_calls == ["gemini-3.5-flash-lite"], (
                            f"Depleted gemini-3.8-flash should be skipped immediately via cooldown! got {quota_gen_calls}"
                        )

                        # 11d. verify_gemini_api_key reports clean human quota message (no raw JSON dump) when model is exhausted
                        ok_q, msg_q = verify_gemini_api_key("AIzaZeroRpdFreeTierKey", "gemini-3.8-flash", settings=failover_settings)
                        assert ok_q is True, msg_q
                        assert "daily free quota reached" in msg_q and "gemini-3.5-flash-lite" in msg_q, msg_q
                        assert "quotaMetrics" not in msg_q

                        # 11e. Global 429 across all generate_content models returns clean daily-quota message instead of raw JSON
                        class _FakeAll429Client(_Fake429FreeTierClient):
                            def generate_content(self, **kwargs):
                                raise daily_exc

                        clear_exhausted_model_cooldowns()
                        with patch("google.genai.Client", side_effect=lambda **kw: _FakeAll429Client(**kw)):
                            ok_all429, msg_all429 = verify_gemini_api_key(
                                "AIzaAll429Key", "gemini-3.8-flash", settings=failover_settings, run_generate_probe=True
                            )
                            assert ok_all429 is True, msg_all429
                            assert "daily free quota reached" in msg_all429 and "local IndicTrans2 ready" in msg_all429, msg_all429
                            assert "quotaMetrics" not in msg_all429

                clear_exhausted_model_cooldowns()

        print("ALL AI STUDIO & VERTEX EXPRESS SETTINGS CHECKS PASSED!")
    finally:
        shutil.rmtree(tmp_ws, ignore_errors=True)


if __name__ == "__main__":
    main()
