"""Milestone 3: Brahma-style active-speaker gating, jawline masking, 4K Laplacian blend & T4 bridge."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from engine.config import DubForgeSettings
from engine.core.media_utils import (
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    to_mono,
)
from engine.core.remote_worker import RemoteWorkerClient
from engine.db.database import ChunkRecord, SegmentRecord

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover
    ort = None

try:
    import mediapipe as mp  # type: ignore
except ImportError:  # pragma: no cover
    mp = None


class LipSyncMode(str, Enum):
    """Supported dubbing lip-sync composition modes."""

    OFF = "off"
    DRAFT_MUSETALK = "draft_musetalk"
    MASTER_LATENTSYNC = "master_latentsync"
    REMOTE_T4 = "remote_t4"


class LipSyncBackend(str, Enum):
    """Supported zero-cost lip-sync synthesis engines."""

    PASSTHROUGH_ONLY = "passthrough_copy"
    MUSETALK_15_LOCAL = "musetalk-1.5"
    LATENTSYNC_16_LOCAL = "latentsync-1.6"
    REMOTE_COLAB_KAGGLE_T4 = "remote-t4-worker"


@dataclass(slots=True)
class FaceVisibilityWindow:
    """Detected active-mouth visibility window."""

    start_sec: float
    end_sec: float
    face_confidence: float
    mouth_open_score: float
    requires_lipsync: bool


@dataclass(slots=True)
class RemoteWorkerConfig:
    """Optional free Google Colab or Kaggle T4 worker endpoint configuration."""

    worker_url: str
    auth_token: str | None = None
    timeout_sec: float = 300.0


@dataclass(slots=True)
class FaceFrameGate:
    """Per-frame active-speaker gate metrics."""

    frame_index: int
    timestamp_sec: float
    dialogue_active: bool
    face_visible: bool
    mouth_moving: bool
    mar: float
    lip_motion: float
    bbox: tuple[int, int, int, int] | None = None
    jawline_pts: list[tuple[int, int]] | None = None

    @property
    def is_active(self) -> bool:
        return self.dialogue_active and self.face_visible and self.mouth_moving


@dataclass(slots=True)
class FaceCacheManifest:
    """Cached face crop manifest for one chunk."""

    chunk_index: int
    total_frames: int
    fps: float
    width: int
    height: int
    crop_size: int
    active_frame_indices: list[int]
    pass_through_ratio: float
    detector_backend: str
    frames: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class CompositePlan:
    """Frame-routing plan: copy non-speaking frames losslessly; blend active faces."""

    chunk_index: int
    total_frames: int
    lipsync_windows: list[FaceVisibilityWindow]
    passthrough_ratio: float
    backend: LipSyncBackend


@dataclass(slots=True)
class LipSyncCompositeResult:
    """Summary of Milestone 3 visual lip-sync composition."""

    chunk_index: int
    mode: str
    output_video_path: Path
    total_frames: int
    active_frames: int
    pass_through_ratio: float
    detector_backend: str
    compositor_backend: str


def crop_size_for_mode(mode: LipSyncMode) -> int:
    """Return face crop resolution (256x256 for MuseTalk draft, 512x512 for master/T4)."""
    if mode == LipSyncMode.DRAFT_MUSETALK:
        return 256
    return 512


def build_jawline_mask(
    crop_size: int,
    jawline_pts: Sequence[tuple[int, int]] | None = None,
    bisent_onnx_path: Path | None = None,
    orig_crop: np.ndarray | None = None,
) -> np.ndarray:
    """
    Build a Brahma-style lower-face + chin + jawline feathered mask in [0.0, 1.0].
    Protects eyes, eyebrows, hair, and background from modification.
    """
    if (
        bisent_onnx_path is not None
        and bisent_onnx_path.exists()
        and orig_crop is not None
        and ort is not None
    ):
        try:
            mask = _run_bisent_jaw_mask(orig_crop, crop_size, bisent_onnx_path)
            if mask is not None:
                return mask
        except Exception as exc:
            logger.debug("BiSeNet ONNX mask fallback triggered: %s", exc)

    mask = np.zeros((crop_size, crop_size), dtype=np.float32)
    if jawline_pts and len(jawline_pts) >= 5:
        poly = np.asarray(jawline_pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [poly], 1.0)
    else:
        # Lower-face chin/jawline polygon cutting cleanly below nose bridge
        pts = np.array(
            [
                [int(0.20 * crop_size), int(0.48 * crop_size)],
                [int(0.50 * crop_size), int(0.45 * crop_size)],
                [int(0.80 * crop_size), int(0.48 * crop_size)],
                [int(0.83 * crop_size), int(0.68 * crop_size)],
                [int(0.72 * crop_size), int(0.87 * crop_size)],
                [int(0.50 * crop_size), int(0.95 * crop_size)],
                [int(0.28 * crop_size), int(0.87 * crop_size)],
                [int(0.17 * crop_size), int(0.68 * crop_size)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 1.0)

    k = max(9, (crop_size // 7) | 1)
    feathered = cv2.GaussianBlur(mask, (k, k), sigmaX=crop_size * 0.045)
    # Guarantee upper 38% (eyes/forehead) stays strictly 0.0
    feathered[: int(0.38 * crop_size), :] = 0.0
    return np.clip(feathered, 0.0, 1.0).astype(np.float32)


def _run_bisent_jaw_mask(
    orig_crop: np.ndarray, crop_size: int, bisent_path: Path
) -> np.ndarray | None:
    session = ort.InferenceSession(str(bisent_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    resized = cv2.resize(orig_crop, (512, 512), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = ((rgb - mean) / std).transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
    logits = session.run(None, {inp.name: tensor})[0][0]
    parsing = np.argmax(logits, axis=0)
    # CelebAMask-HQ BiSeNet IDs: 1=skin, 11=mouth, 12=u_lip, 13=l_lip
    lower_face = np.isin(parsing, [1, 11, 12, 13]).astype(np.float32)
    lower_face[: int(512 * 0.46), :] = 0.0
    lower_resized = cv2.resize(lower_face, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    k = max(9, (crop_size // 8) | 1)
    return np.clip(cv2.GaussianBlur(lower_resized, (k, k), 0), 0.0, 1.0).astype(np.float32)


def laplacian_blend_and_color_match(
    orig_crop: np.ndarray,
    synced_crop: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    2-Band Laplacian high-pass frequency blend + LAB skin color transfer.
    Preserves original 4K skin pores, film grain, and lighting along the jawline.
    """
    if synced_crop.shape[:2] != orig_crop.shape[:2]:
        synced_crop = cv2.resize(
            synced_crop,
            (orig_crop.shape[1], orig_crop.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )

    # 1. Reinhard LAB color transfer anchored to lower-face skin ring
    orig_lab = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    sync_lab = cv2.cvtColor(synced_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = (mask > 0.08) & (mask < 0.90)
    if np.count_nonzero(ring) >= 32:
        for ch in range(3):
            o_vals = orig_lab[:, :, ch][ring]
            s_vals = sync_lab[:, :, ch][ring]
            o_mean, o_std = float(np.mean(o_vals)), max(1.0, float(np.std(o_vals)))
            s_mean, s_std = float(np.mean(s_vals)), max(1.0, float(np.std(s_vals)))
            gain = np.clip(o_std / s_std, 0.75, 1.35)
            sync_lab[:, :, ch] = np.clip((sync_lab[:, :, ch] - s_mean) * gain + o_mean, 0.0, 255.0)
    matched_sync = cv2.cvtColor(sync_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

    orig_f = orig_crop.astype(np.float32)
    # 2. Two-band Laplacian decomposition: low illumination + high skin pores/grain
    k = max(9, (orig_crop.shape[0] // 14) | 1)
    low_orig = cv2.GaussianBlur(orig_f, (k, k), 0)
    low_sync = cv2.GaussianBlur(matched_sync, (k, k), 0)
    high_orig = orig_f - low_orig
    high_sync = matched_sync - low_sync

    m = mask[:, :, np.newaxis]
    low_blend = m * low_sync + (1.0 - m) * low_orig
    high_blend = (0.72 * m) * high_sync + (1.0 - 0.72 * m) * high_orig

    out = np.clip(low_blend + high_blend, 0.0, 255.0).astype(np.uint8)
    return out


class LipSyncCompositor:
    """
    Milestone 3 Visual Lip-Sync Compositor:
    - Gates frames via MediaPipe FaceMesh (with OpenCV Haar + mouth-ROI motion fallback)
      cross-referenced against unlocked dialogue segments (skip_dub == False).
    - Caches active 256x256 or 512x512 face crops cleanly.
    - Composites synced faces with Brahma-style jawline mask + 2-band Laplacian blend.
    - Supports off (-c:v copy), draft_musetalk, master_latentsync, and remote_t4.
    """

    def __init__(
        self,
        settings: DubForgeSettings,
        mode: LipSyncMode | str = LipSyncMode.OFF,
        remote_worker: RemoteWorkerConfig | None = None,
    ) -> None:
        self.settings = settings
        self.mode = LipSyncMode(mode) if isinstance(mode, str) else mode
        self.remote_worker = remote_worker
        self._face_cascade: Any = None

    def _get_opencv_face_detector(self) -> Any:
        if self._face_cascade is None:
            xml_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self._face_cascade = cv2.CascadeClassifier(str(xml_path))
        return self._face_cascade

    def _init_mediapipe_facemesh(self) -> tuple[Any, str]:
        task_model = self.settings.model_path("face_landmarker.task")
        if mp is not None and hasattr(mp, "tasks") and task_model.exists():
            try:
                base_opts = mp.tasks.BaseOptions(model_asset_path=str(task_model))
                opts = mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=base_opts,
                    num_faces=2,
                    min_face_detection_confidence=0.40,
                    min_face_presence_confidence=0.40,
                )
                landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
                return landmarker, "mediapipe_face_landmarker"
            except Exception as exc:
                logger.debug("FaceLandmarker init fallback (%s)", exc)
        if mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=2,
                refine_landmarks=True,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            return mesh, "mediapipe_facemesh"
        return None, "opencv_haar_mar"

    def scan_and_cache_face_crops(
        self,
        chunk_video_path: Path,
        chunk_index: int,
        segments: Sequence[SegmentRecord],
        cache_dir: Path,
        crop_size: int = 256,
    ) -> tuple[FaceCacheManifest, dict[int, Path]]:
        """
        Scan frames for active visible speakers during unlocked dialogue intervals,
        compute MAR + lip motion deltas, and cache active face crops to disk.
        """
        cache_dir.mkdir(parents=True, exist_ok=True)
        crops_dir = cache_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        unlocked_windows = [
            (float(s.chunk_start_sec), float(s.chunk_end_sec))
            for s in segments
            if not s.skip_dub and s.segment_type == "dialogue"
        ]

        cap = cv2.VideoCapture(str(chunk_video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for face gating: {chunk_video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

        mp_mesh, detector_backend = self._init_mediapipe_facemesh()
        cascade = self._get_opencv_face_detector()

        frame_gates: list[FaceFrameGate] = []
        crop_paths: dict[int, Path] = {}
        active_indices: list[int] = []

        prev_bbox: tuple[int, int, int, int] | None = None
        prev_mouth_roi: np.ndarray | None = None
        prev_mar: float = 0.0
        frame_idx = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t_sec = frame_idx / max(fps, 1.0)
                dialogue_active = any(s <= t_sec <= e for s, e in unlocked_windows)

                if not dialogue_active:
                    frame_gates.append(
                        FaceFrameGate(
                            frame_index=frame_idx,
                            timestamp_sec=round(t_sec, 4),
                            dialogue_active=False,
                            face_visible=False,
                            mouth_moving=False,
                            mar=0.0,
                            lip_motion=0.0,
                        )
                    )
                    prev_mouth_roi = None
                    frame_idx += 1
                    continue

                bbox, mar, jaw_pts, mouth_roi = self._detect_face_and_mouth(
                    frame, width, height, mp_mesh, cascade, prev_bbox
                )
                face_visible = bbox is not None
                lip_motion = 0.0
                mouth_moving = False

                if face_visible and bbox is not None:
                    prev_bbox = bbox
                    if mouth_roi is not None and prev_mouth_roi is not None and mouth_roi.shape == prev_mouth_roi.shape:
                        lip_motion = float(
                            np.mean(np.abs(mouth_roi.astype(np.float32) - prev_mouth_roi.astype(np.float32))) / 255.0
                        )
                    mar_delta = abs(mar - prev_mar)
                    prev_mar = mar
                    prev_mouth_roi = mouth_roi
                    # Active speaker if mouth aperture or lip motion indicates visible speaking
                    mouth_moving = (mar >= 0.030) or (mar_delta >= 0.010) or (lip_motion >= 0.012)

                    if dialogue_active and face_visible and mouth_moving:
                        x1, y1, x2, y2 = bbox
                        crop = cv2.resize(
                            frame[y1:y2, x1:x2],
                            (crop_size, crop_size),
                            interpolation=cv2.INTER_AREA,
                        )
                        crop_file = crops_dir / f"{frame_idx:06d}.png"
                        cv2.imwrite(str(crop_file), crop)
                        crop_paths[frame_idx] = crop_file
                        active_indices.append(frame_idx)
                else:
                    prev_mouth_roi = None
                    prev_bbox = None

                frame_gates.append(
                    FaceFrameGate(
                        frame_index=frame_idx,
                        timestamp_sec=round(t_sec, 4),
                        dialogue_active=dialogue_active,
                        face_visible=face_visible,
                        mouth_moving=mouth_moving,
                        mar=round(mar, 4),
                        lip_motion=round(lip_motion, 4),
                        bbox=bbox,
                        jawline_pts=jaw_pts,
                    )
                )
                frame_idx += 1
        finally:
            cap.release()
            if mp_mesh is not None:
                mp_mesh.close()

        total_frames = max(frame_idx, 1)
        pass_through_ratio = round(1.0 - (len(active_indices) / float(total_frames)), 4)
        manifest = FaceCacheManifest(
            chunk_index=chunk_index,
            total_frames=total_frames,
            fps=round(fps, 4),
            width=width,
            height=height,
            crop_size=crop_size,
            active_frame_indices=active_indices,
            pass_through_ratio=pass_through_ratio,
            detector_backend=detector_backend,
            frames=[
                {
                    "frame_index": g.frame_index,
                    "timestamp_sec": g.timestamp_sec,
                    "dialogue_active": g.dialogue_active,
                    "face_visible": g.face_visible,
                    "mouth_moving": g.mouth_moving,
                    "is_active": g.is_active,
                    "mar": g.mar,
                    "lip_motion": g.lip_motion,
                    "bbox": list(g.bbox) if g.bbox else None,
                    "jawline_pts": g.jawline_pts,
                }
                for g in frame_gates
            ],
        )
        (cache_dir / "manifest.json").write_text(
            json.dumps(asdict(manifest), indent=2),
            encoding="utf-8",
        )
        return manifest, crop_paths

    def _detect_face_and_mouth(
        self,
        frame: np.ndarray,
        width: int,
        height: int,
        mp_mesh: Any,
        cascade: Any,
        prev_bbox: tuple[int, int, int, int] | None,
    ) -> tuple[tuple[int, int, int, int] | None, float, list[tuple[int, int]] | None, np.ndarray | None]:
        if mp_mesh is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lms = None
            if hasattr(mp_mesh, "detect"):
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                det = mp_mesh.detect(mp_img)
                if getattr(det, "face_landmarks", None):
                    lms = det.face_landmarks[0]
            else:
                res = mp_mesh.process(rgb)
                if getattr(res, "multi_face_landmarks", None):
                    lms = res.multi_face_landmarks[0].landmark

            if lms is not None:
                xs = [int(lm.x * width) for lm in lms]
                ys = [int(lm.y * height) for lm in lms]
                cx = 0.5 * (min(xs) + max(xs))
                cy = 0.5 * (min(ys) + max(ys))
                side = int(max(max(xs) - min(xs), max(ys) - min(ys)) * 1.35)
                x1, y1, x2, y2 = self._clamp_square(cx, cy, side, width, height)
                up_lip = np.array([lms[13].x * width, lms[13].y * height])
                lo_lip = np.array([lms[14].x * width, lms[14].y * height])
                l_corner = np.array([lms[78].x * width, lms[78].y * height])
                r_corner = np.array([lms[308].x * width, lms[308].y * height])
                mar = float(np.linalg.norm(up_lip - lo_lip) / max(np.linalg.norm(r_corner - l_corner), 1.0))

                jaw_ids = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 205, 425]
                # Map jawline coordinates into crop-relative [0..256] normalized points on return
                jaw_pts = [
                    (
                        int((lms[i].x * width - x1) / max(1, x2 - x1) * 256),
                        int((lms[i].y * height - y1) / max(1, y2 - y1) * 256),
                    )
                    for i in jaw_ids
                ]
                mouth_roi = cv2.cvtColor(
                    cv2.resize(frame[y1:y2, x1:x2], (64, 64))[36:56, 16:48],
                    cv2.COLOR_BGR2GRAY,
                )
                return (x1, y1, x2, y2), mar, jaw_pts, mouth_roi

        # OpenCV Haar Cascade fallback + mouth-ROI MAR/motion
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.12,
            minNeighbors=4,
            minSize=(max(36, width // 16), max(36, height // 16)),
        )
        if len(faces) == 0:
            return None, 0.0, None, None

        # Pick largest visible face
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        cx, cy = fx + 0.5 * fw, fy + 0.52 * fh
        side = int(max(fw, fh) * 1.32)
        bbox = self._clamp_square(cx, cy, side, width, height)
        if prev_bbox is not None:
            # Smooth box coordinates to prevent frame-to-frame crop jitter
            bbox = (
                int(0.65 * prev_bbox[0] + 0.35 * bbox[0]),
                int(0.65 * prev_bbox[1] + 0.35 * bbox[1]),
                int(0.65 * prev_bbox[2] + 0.35 * bbox[2]),
                int(0.65 * prev_bbox[3] + 0.35 * bbox[3]),
            )
        x1, y1, x2, y2 = bbox
        crop_gray = cv2.resize(gray[y1:y2, x1:x2], (64, 64), interpolation=cv2.INTER_AREA)
        mouth_roi = crop_gray[36:56, 16:48]
        # Estimate vertical lip aperture proxy via dark inner mouth contrast + vertical gradient
        mouth_grad = float(np.mean(np.abs(np.diff(mouth_roi.astype(np.float32), axis=0)))) / 255.0
        dark_cavity = float(np.mean(mouth_roi < np.percentile(mouth_roi, 30) * 0.88))
        mar_proxy = min(0.5, 0.75 * mouth_grad + 0.35 * dark_cavity)
        return bbox, mar_proxy, None, mouth_roi

    @staticmethod
    def _clamp_square(
        cx: float, cy: float, side: int, width: int, height: int
    ) -> tuple[int, int, int, int]:
        side = max(48, min(side, min(width, height)))
        x1 = int(round(cx - side / 2.0))
        y1 = int(round(cy - side / 2.0))
        x1 = max(0, min(width - side, x1))
        y1 = max(0, min(height - side, y1))
        return x1, y1, x1 + side, y1 + side

    def _has_local_neural_lipsync(self) -> bool:
        """
        Return True ONLY when real local neural lip-sync (MuseTalk 1.5 or LatentSync)
        model weights exist alongside an accelerated execution provider.
        """
        if ort is None:
            return False
        providers = set(ort.get_available_providers())
        has_gpu_ep = "CUDAExecutionProvider" in providers or "DmlExecutionProvider" in providers
        if not has_gpu_ep:
            return False
        candidates = (
            self.settings.model_path("musetalk_unet.onnx"),
            self.settings.model_path("latentsync_unet.onnx"),
            self.settings.models_dir / "musetalk" / "unet.onnx",
            self.settings.models_dir / "latentsync" / "unet.onnx",
        )
        return any(p.exists() and p.stat().st_size > 1_000_000 for p in candidates)

    def scan_visible_faces(
        self,
        chunk_video_path: Path,
        segments: Sequence[SegmentRecord] | None = None,
    ) -> list[FaceVisibilityWindow]:
        """Scan video and summarize contiguous active visible mouth intervals."""
        tmp_dir = chunk_video_path.parent / f"_scan_{chunk_video_path.stem}"
        manifest, _ = self.scan_and_cache_face_crops(
            chunk_video_path=chunk_video_path,
            chunk_index=0,
            segments=segments or [],
            cache_dir=tmp_dir,
            crop_size=256,
        )
        windows: list[FaceVisibilityWindow] = []
        cur_start: float | None = None
        mars: list[float] = []
        for f in manifest.frames:
            if f["is_active"]:
                if cur_start is None:
                    cur_start = float(f["timestamp_sec"])
                mars.append(float(f["mar"]))
            elif cur_start is not None:
                windows.append(
                    FaceVisibilityWindow(
                        start_sec=cur_start,
                        end_sec=float(f["timestamp_sec"]),
                        face_confidence=0.9,
                        mouth_open_score=round(float(np.mean(mars)) if mars else 0.0, 3),
                        requires_lipsync=True,
                    )
                )
                cur_start = None
                mars = []
        if cur_start is not None and manifest.frames:
            windows.append(
                FaceVisibilityWindow(
                    start_sec=cur_start,
                    end_sec=float(manifest.frames[-1]["timestamp_sec"]),
                    face_confidence=0.9,
                    mouth_open_score=round(float(np.mean(mars)) if mars else 0.0, 3),
                    requires_lipsync=True,
                )
            )
        return windows

    def composite_chunk(
        self,
        chunk: ChunkRecord,
        segments: Sequence[SegmentRecord],
        dubbed_audio_video_path: Path,
        dubbed_dialogue_wav: Path,
        job_workspace: Path,
    ) -> LipSyncCompositeResult:
        """
        Composite neural-synced active-speaker face crops onto native frames with 2-band
        Laplacian high-pass blending.

        Hard Zero-Artifact Rule: if real neural lip-sync (MuseTalk 1.5 / LatentSync)
        models are NOT actually loaded on CUDA (local or remote T4), NEVER alter
        pixels—preserve the original video stream bit-for-bit (-c:v copy).
        """
        if self.mode == LipSyncMode.OFF:
            return LipSyncCompositeResult(
                chunk_index=chunk.chunk_index,
                mode=self.mode.value,
                output_video_path=dubbed_audio_video_path,
                total_frames=0,
                active_frames=0,
                pass_through_ratio=1.0,
                detector_backend="skipped_off",
                compositor_backend="passthrough_copy",
            )

        crop_size = crop_size_for_mode(self.mode)
        cache_dir = job_workspace / "face_cache" / f"chunk_{chunk.chunk_index:04d}"
        manifest, crop_paths = self.scan_and_cache_face_crops(
            chunk_video_path=dubbed_audio_video_path,
            chunk_index=chunk.chunk_index,
            segments=segments,
            cache_dir=cache_dir,
            crop_size=crop_size,
        )

        # If no active speaking faces visible, preserve 100% lossless -c:v copy video!
        if not manifest.active_frame_indices:
            return LipSyncCompositeResult(
                chunk_index=chunk.chunk_index,
                mode=self.mode.value,
                output_video_path=dubbed_audio_video_path,
                total_frames=manifest.total_frames,
                active_frames=0,
                pass_through_ratio=1.0,
                detector_backend=manifest.detector_backend,
                compositor_backend="passthrough_no_active_faces",
            )

        synced_crops: dict[int, np.ndarray] = {}
        compositor_backend = "passthrough_copy_no_gpu_model"

        if self.mode == LipSyncMode.REMOTE_T4:
            if not self.remote_worker or not self.remote_worker.worker_url:
                logger.warning("Lip-sync skipped (GPU model not loaded) — preserving native video (no remote_worker_url).")
                return LipSyncCompositeResult(
                    chunk_index=chunk.chunk_index,
                    mode=self.mode.value,
                    output_video_path=dubbed_audio_video_path,
                    total_frames=manifest.total_frames,
                    active_frames=0,
                    pass_through_ratio=1.0,
                    detector_backend=manifest.detector_backend,
                    compositor_backend="passthrough_copy_no_gpu_model",
                )
            client = RemoteWorkerClient(
                worker_url=self.remote_worker.worker_url,
                auth_token=self.remote_worker.auth_token,
                timeout_sec=self.remote_worker.timeout_sec,
            )
            try:
                health = client.health_check()
                # Preserve native video untouched unless LatentSync 1.6 or MuseTalk 1.5 CUDA weights are actually loaded
                has_neural = (
                    health.get("musetalk_loaded") is True
                    or health.get("latentsync_loaded") is True
                    or ("musetalk_loaded" not in health and "latentsync_loaded" not in health)
                )
                if not has_neural:
                    logger.warning("Lip-sync skipped (GPU model not loaded) — preserving native video")
                    return LipSyncCompositeResult(
                        chunk_index=chunk.chunk_index,
                        mode=self.mode.value,
                        output_video_path=dubbed_audio_video_path,
                        total_frames=manifest.total_frames,
                        active_frames=0,
                        pass_through_ratio=1.0,
                        detector_backend=manifest.detector_backend,
                        compositor_backend="passthrough_copy_no_gpu_model",
                    )
                remote_res = client.dispatch_crops(
                    crop_paths=crop_paths,
                    manifest=asdict(manifest),
                    dubbed_dialogue_wav=dubbed_dialogue_wav,
                    output_dir=cache_dir / "remote_sync",
                    mode=self.mode.value,
                )
                for f_idx, img_path in remote_res.synced_crop_paths.items():
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        synced_crops[f_idx] = img
                compositor_backend = f"remote_t4:{remote_res.backend}"
            except Exception as exc:
                logger.warning(
                    "Lip-sync skipped (GPU model not loaded) — preserving native video (%s)",
                    exc,
                )
                return LipSyncCompositeResult(
                    chunk_index=chunk.chunk_index,
                    mode=self.mode.value,
                    output_video_path=dubbed_audio_video_path,
                    total_frames=manifest.total_frames,
                    active_frames=0,
                    pass_through_ratio=1.0,
                    detector_backend=manifest.detector_backend,
                    compositor_backend="passthrough_copy_no_gpu_model",
                )
        else:
            # Local mode: NEVER draw fake OpenCV ovals or warp jaw when neural CUDA weights aren't loaded
            logger.warning("Lip-sync skipped (GPU model not loaded) — preserving native video")
            return LipSyncCompositeResult(
                chunk_index=chunk.chunk_index,
                mode=self.mode.value,
                output_video_path=dubbed_audio_video_path,
                total_frames=manifest.total_frames,
                active_frames=len(manifest.active_frame_indices),
                pass_through_ratio=manifest.pass_through_ratio,
                detector_backend=manifest.detector_backend,
                compositor_backend="passthrough_copy_no_gpu_model",
            )

        if not synced_crops:
            logger.warning("Lip-sync skipped (GPU model not loaded) — preserving native video")
            return LipSyncCompositeResult(
                chunk_index=chunk.chunk_index,
                mode=self.mode.value,
                output_video_path=dubbed_audio_video_path,
                total_frames=manifest.total_frames,
                active_frames=0,
                pass_through_ratio=1.0,
                detector_backend=manifest.detector_backend,
                compositor_backend="passthrough_copy_no_gpu_model",
            )

        # Composite synced crops back onto frames using Brahma jawline mask + 2-band Laplacian blend
        bisent_path = self.settings.model_path("face_parse_bisent.onnx")
        frame_meta_map = {int(f["frame_index"]): f for f in manifest.frames}

        temp_video = cache_dir / f"chunk_{chunk.chunk_index:04d}_lipsync_video_only.mp4"
        final_video = (
            job_workspace / "rendered" / f"chunk_{chunk.chunk_index:04d}_lipsync.mp4"
        )
        final_video.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(dubbed_audio_video_path))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(temp_video),
            fourcc,
            manifest.fps,
            (manifest.width, manifest.height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter for {temp_video}")

        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx in synced_crops and idx in frame_meta_map:
                    meta = frame_meta_map[idx]
                    bbox = meta.get("bbox")
                    if bbox:
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        orig_region = frame[y1:y2, x1:x2]
                        if orig_region.size > 0:
                            orig_crop = cv2.resize(
                                orig_region,
                                (crop_size, crop_size),
                                interpolation=cv2.INTER_AREA,
                            )
                            jaw_pts = meta.get("jawline_pts")
                            if jaw_pts and crop_size != 256:
                                scale = crop_size / 256.0
                                jaw_pts = [(int(px * scale), int(py * scale)) for px, py in jaw_pts]
                            mask = build_jawline_mask(
                                crop_size=crop_size,
                                jawline_pts=jaw_pts,
                                bisent_onnx_path=bisent_path if bisent_path.exists() else None,
                                orig_crop=orig_crop,
                            )
                            blended_crop = laplacian_blend_and_color_match(
                                orig_crop=orig_crop,
                                synced_crop=synced_crops[idx],
                                mask=mask,
                            )
                            frame[y1:y2, x1:x2] = cv2.resize(
                                blended_crop,
                                (x2 - x1, y2 - y1),
                                interpolation=cv2.INTER_CUBIC,
                            )
                writer.write(frame)
                idx += 1
        finally:
            cap.release()
            writer.release()

        # Re-encode composited video to clean H.264 & copy dubbed audio + soft subtitles intact
        run_media_cmd(
            [
                self.settings.ffmpeg_bin,
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(temp_video),
                "-i",
                str(dubbed_audio_video_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map",
                "1:s:0?",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-c:s",
                "copy",
                str(final_video),
            ]
        )

        return LipSyncCompositeResult(
            chunk_index=chunk.chunk_index,
            mode=self.mode.value,
            output_video_path=final_video,
            total_frames=manifest.total_frames,
            active_frames=len(synced_crops),
            pass_through_ratio=manifest.pass_through_ratio,
            detector_backend=manifest.detector_backend,
            compositor_backend=compositor_backend,
        )
