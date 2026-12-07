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

        # 3. Verify AQ. Vertex AI Express auto-detection, quote/whitespace stripping & persistence
        with patch("google.genai.Client") as mock_cli:
            c0 = create_gemini_client('  "AQ.Ab8QuotedExpressKey1234"  ')
            assert c0 is not None
            mock_cli.assert_called_once_with(api_key="AQ.Ab8QuotedExpressKey1234")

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

                class _FakeAsrClient:
                    def __init__(self, **kwargs):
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

        print("ALL AI STUDIO & VERTEX EXPRESS SETTINGS CHECKS PASSED!")
    finally:
        shutil.rmtree(tmp_ws, ignore_errors=True)


if __name__ == "__main__":
    main()
