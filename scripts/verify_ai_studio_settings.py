"""Verify optional Google AI Studio settings endpoints and offline IndicTrans2 fallback."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from engine.config import DubForgeSettings  # noqa: E402
from engine.core.translator import IsochronousTranslator  # noqa: E402
from engine.db.database import SegmentRecord  # noqa: E402
from engine.main import create_app  # noqa: E402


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

        print("ALL AI STUDIO SETTINGS & FALLBACK CHECKS PASSED!")
    finally:
        shutil.rmtree(tmp_ws, ignore_errors=True)


if __name__ == "__main__":
    main()
