"""Download open-source, commercial-safe ONNX and CTranslate2 weights into models/.

Supports:
  --preset minimal  CPU-fast stack (Silero VAD, YAMNet, UVR-MDX-NET-Voc_FT ONNX,
                    faster-whisper-small, IndicTrans2 CT2 en-indic + indic-en,
                    Kokoro INT8 + voices)
  --preset full     Minimal stack + faster-whisper-large-v3 + whisper-large-v3-turbo +
                    Qwen3-TTS-12Hz-0.6B-Base (if desired for full local cloning)
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx2
from huggingface_hub import HfApi, hf_hub_url, snapshot_download
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


@dataclass(frozen=True, slots=True)
class DownloadItem:
    """Single model artifact download specification."""

    name: str
    url: str
    dest_rel: str
    min_bytes: int = 1024


def _build_minimal_manifest() -> list[DownloadItem]:
    items: list[DownloadItem] = [
        DownloadItem(
            name="Silero VAD ONNX",
            url=hf_hub_url("onnx-community/silero-vad", "onnx/model.onnx"),
            dest_rel="silero_vad.onnx",
            min_bytes=500_000,
        ),
        DownloadItem(
            name="YAMNet ONNX",
            url=hf_hub_url("audiomagic/yamnet-onnx", "yamnet.onnx"),
            dest_rel="yamnet.onnx",
            min_bytes=5_000_000,
        ),
        DownloadItem(
            name="YAMNet Class Map",
            url=hf_hub_url("audiomagic/yamnet-onnx", "yamnet_class_map.csv"),
            dest_rel="yamnet_class_map.csv",
            min_bytes=5_000,
        ),
        DownloadItem(
            name="MediaPipe FaceLandmarker",
            url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            dest_rel="face_landmarker.task",
            min_bytes=1_000_000,
        ),
        # Neural Vocal/Dialogue Separation: UVR-MDX-NET-Voc_FT ONNX (MIT)
        DownloadItem(
            name="UVR MDX-Net Vocals FT ONNX",
            url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx",
            dest_rel="stems/UVR-MDX-NET-Voc_FT.onnx",
            min_bytes=50_000_000,
        ),
        # Kokoro-82M INT8 ONNX + voice pack (Apache-2.0 / MIT)
        DownloadItem(
            name="Kokoro v1.0 INT8 ONNX",
            url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
            dest_rel="kokoro/kokoro-v1.0.int8.onnx",
            min_bytes=50_000_000,
        ),
        DownloadItem(
            name="Kokoro v1.0 Voices",
            url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
            dest_rel="kokoro/voices-v1.0.bin",
            min_bytes=10_000_000,
        ),
    ]

    # faster-whisper-small (BSD-4 / MIT CTranslate2 INT8)
    for fname, min_b in (
        ("config.json", 100),
        ("model.bin", 100_000_000),
        ("tokenizer.json", 100_000),
        ("vocabulary.txt", 50_000),
    ):
        items.append(
            DownloadItem(
                name=f"Whisper small ({fname})",
                url=hf_hub_url("Systran/faster-whisper-small", fname),
                dest_rel=f"whisper/{fname}",
                min_bytes=min_b,
            )
        )

    # IndicTrans2 CT2 en->indic & indic->en (MIT)
    for direction, repo_id, prefix in (
        (
            "en-indic",
            "adalat-ai/ct2-rotary-indictrans2-en-indic-dist-200M",
            "en-indic-200m-ct2/ctranslate2_model",
        ),
        (
            "indic-en",
            "adalat-ai/ct2-rotary-indictrans2-indic-en-dist-200M",
            "indic-en-200m-ct2/ctranslate2_model",
        ),
    ):
        for rel_file, min_b in (
            ("config.json", 50),
            ("model.bin", 100_000_000),
            ("source_vocabulary.json", 100_000),
            ("target_vocabulary.json", 100_000),
            ("vocab/model.SRC", 100_000),
            ("vocab/model.TGT", 100_000),
        ):
            items.append(
                DownloadItem(
                    name=f"IndicTrans2 {direction} ({rel_file})",
                    url=hf_hub_url(repo_id, f"{prefix}/{rel_file}"),
                    dest_rel=f"indictrans2/{direction}/{rel_file}",
                    min_bytes=min_b,
                )
            )

    return items


def _download_with_resume(
    client: httpx2.Client,
    item: DownloadItem,
    dest_path: Path,
    force: bool = False,
) -> int:
    """Download file via HTTPS streaming with Range resume and byte-size validation."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    # Probe expected remote size via HEAD (follow redirects on HF/GitHub CDN)
    expected_total: int | None = None
    try:
        head = client.head(item.url, follow_redirects=True, timeout=30.0)
        if head.status_code < 400 and head.headers.get("content-length"):
            expected_total = int(head.headers["content-length"])
    except Exception:
        expected_total = None

    if not force and dest_path.exists():
        existing_size = dest_path.stat().st_size
        if existing_size >= item.min_bytes and (
            expected_total is None or existing_size == expected_total
        ):
            print(f"[skip] {item.dest_rel} already verified ({existing_size / 1e6:.2f} MB)")
            return existing_size

    max_attempts = 4
    for attempt in range(1, max_attempts + 1):
        resume_pos = part_path.stat().st_size if part_path.exists() and not force else 0
        if expected_total is not None and resume_pos > expected_total:
            resume_pos = 0
            part_path.unlink(missing_ok=True)

        headers = {"Range": f"bytes={resume_pos}-"} if resume_pos > 0 else {}
        try:
            with client.stream(
                "GET",
                item.url,
                headers=headers,
                follow_redirects=True,
                timeout=httpx2.Timeout(30.0, read=120.0),
            ) as resp:
                if resp.status_code == 416 and expected_total and resume_pos == expected_total:
                    part_path.replace(dest_path)
                    return dest_path.stat().st_size

                if resp.status_code not in (200, 206):
                    resp.raise_for_status()

                is_resumed = resp.status_code == 206 and resume_pos > 0
                mode = "ab" if is_resumed else "wb"
                initial = resume_pos if is_resumed else 0

                content_len = resp.headers.get("content-length")
                total_bytes = (
                    (initial + int(content_len))
                    if content_len is not None
                    else expected_total
                )

                with (
                    open(part_path, mode) as fp,
                    tqdm(
                        total=total_bytes,
                        initial=initial,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=item.dest_rel[:42],
                        leave=True,
                    ) as bar,
                ):
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fp.write(chunk)
                            bar.update(len(chunk))

            final_size = part_path.stat().st_size
            if final_size < item.min_bytes:
                raise RuntimeError(
                    f"Downloaded file {item.dest_rel} too small ({final_size} < {item.min_bytes})"
                )
            if expected_total is not None and final_size != expected_total:
                raise RuntimeError(
                    f"Size mismatch for {item.dest_rel}: got {final_size}, expected {expected_total}"
                )
            part_path.replace(dest_path)
            return final_size
        except Exception as exc:
            if attempt == max_attempts:
                raise RuntimeError(f"Failed downloading {item.name}: {exc}") from exc
            wait_sec = 2 * attempt
            print(f"[retry {attempt}/{max_attempts}] {item.dest_rel}: {exc} (waiting {wait_sec}s)")
            time.sleep(wait_sec)

    raise RuntimeError(f"Unreachable failure downloading {item.name}")


def _download_full_extras(models_dir: Path) -> None:
    """Download optional large models for --preset full."""
    api = HfApi()
    optional_repos = [
        ("Systran/faster-whisper-large-v3", models_dir / "whisper-large-v3"),
        ("deepdml/faster-whisper-large-v3-turbo-ct2", models_dir / "whisper-turbo"),
        ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", models_dir / "qwen3-tts"),
    ]
    for repo_id, target_dir in optional_repos:
        print(f"[full] Checking {repo_id} -> {target_dir}")
        api.repo_info(repo_id)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
            resume_download=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download DubForge local AI weights.")
    parser.add_argument(
        "--preset",
        choices=("minimal", "full"),
        default="minimal",
        help="minimal = CPU-fast Milestone 1+2 stack; full = adds Whisper turbo & Qwen3-TTS",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Destination directory for downloaded weights",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present and verified",
    )
    parser.add_argument(
        "--skip-voice-bank",
        action="store_true",
        help="Skip downloading the public dubbing-artist voice bank",
    )
    args = parser.parse_args()

    models_dir: Path = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest = _build_minimal_manifest()

    print(f"=== DubForge Model Downloader (preset={args.preset}) ===")
    print(f"Destination: {models_dir}")

    total_bytes = 0
    with httpx2.Client(headers={"User-Agent": "DubForge-ModelDownloader/0.2"}) as client:
        for item in manifest:
            dest = models_dir / item.dest_rel
            size = _download_with_resume(client, item, dest, force=args.force)
            total_bytes += size

    if args.preset == "full":
        _download_full_extras(models_dir)

    if not args.skip_voice_bank:
        from scripts.download_actor_voice_bank import download_actor_voice_bank

        download_actor_voice_bank(models_dir=models_dir, force=args.force)

    print(f"\n=== Verified {len(manifest)} minimal artifacts ({total_bytes / 1e6:.1f} MB) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
