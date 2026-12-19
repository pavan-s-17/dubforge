"""Milestone 3: Brahma-style active-speaker gating, jawline masking, 4K Laplacian blend & T4 bridge."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from engine.config import DubForgeSettings
from engine.core.media_utils import (
    probe_media,
    read_wav_float32,
    resample_mono,
    run_media_cmd,
    slice_audio,
    to_mono,
    write_wav_pcm16,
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


def smooth_bbox_sequence(
    bboxes: Sequence[Sequence[float | int] | None],
    *,
    alpha: float = 0.35,
    max_gap: int = 3,
    frame_size: tuple[int, int] | None = None,
) -> list[list[int] | None]:
    """
    Apply EMA temporal smoothing over per-frame face bounding boxes `[x1, y1, x2, y2]`
    to suppress frame-to-frame crop jitter while bridging tiny <=max_gap dropouts.
    """
    n = len(bboxes)
    if n == 0:
        return []
    filled: list[np.ndarray | None] = [
        np.asarray(b[:4], dtype=np.float32) if (b is not None and len(b) >= 4) else None
        for b in bboxes
    ]
    # Forward/nearest bridge for short gaps <= max_gap frames
    last_idx: int | None = None
    for i in range(n):
        if filled[i] is not None:
            if last_idx is not None and 1 < (i - last_idx) <= (max_gap + 1):
                span = float(i - last_idx)
                for g in range(last_idx + 1, i):
                    frac = float(g - last_idx) / span
                    filled[g] = (1.0 - frac) * filled[last_idx] + frac * filled[i]  # type: ignore[operator]
            last_idx = i

    eff_alpha = float(np.clip(alpha, 0.05, 1.0))
    smoothed: list[list[int] | None] = []
    ema_box: np.ndarray | None = None
    gap_run = 0
    max_w = int(frame_size[0]) if frame_size else None
    max_h = int(frame_size[1]) if frame_size else None

    for box in filled:
        if box is None:
            gap_run += 1
            if gap_run > max_gap:
                ema_box = None
            smoothed.append(None)
            continue
        gap_run = 0
        if ema_box is None:
            ema_box = box.copy()
        else:
            ema_box = eff_alpha * box + (1.0 - eff_alpha) * ema_box
        x1, y1, x2, y2 = [int(round(float(v))) for v in ema_box]
        if max_w is not None and max_h is not None:
            x1 = max(0, min(max_w - 2, x1))
            y1 = max(0, min(max_h - 2, y1))
            x2 = max(x1 + 2, min(max_w, x2))
            y2 = max(y1 + 2, min(max_h, y2))
        smoothed.append([x1, y1, x2, y2])
    return smoothed


def build_lower_face_blend_mask(
    crop_size: int,
    jawline_pts: Sequence[tuple[int, int]] | None = None,
    bisent_onnx_path: Path | None = None,
    orig_crop: np.ndarray | None = None,
) -> np.ndarray:
    """
    Build a lower-face / mouth-to-chin feathered mask in [0.0, 1.0].
    Strictly enforces alpha == 0.0 over eyes, eyebrows, forehead, and upper hair (y < 42%).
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
                mask[: int(0.42 * crop_size), :] = 0.0
                return np.clip(mask, 0.0, 1.0).astype(np.float32)
        except Exception as exc:
            logger.debug("BiSeNet ONNX mask fallback triggered: %s", exc)

    mask = np.zeros((crop_size, crop_size), dtype=np.float32)
    if jawline_pts and len(jawline_pts) >= 5:
        poly = np.asarray(jawline_pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [poly], 1.0)
    else:
        # Elliptical lower-face chin/jawline region sitting below nose bridge / upper eye line
        center = (int(0.50 * crop_size), int(0.69 * crop_size))
        axes = (max(4, int(0.30 * crop_size)), max(4, int(0.24 * crop_size)))
        cv2.ellipse(mask, center, axes, 0.0, 0.0, 360.0, 1.0, thickness=-1)

    k = max(9, (crop_size // 7) | 1)
    feathered = cv2.GaussianBlur(mask, (k, k), sigmaX=crop_size * 0.045)
    # Guarantee upper 42% (eyes/brows/forehead/hair) stays strictly 0.0
    feathered[: int(0.42 * crop_size), :] = 0.0
    return np.clip(feathered, 0.0, 1.0).astype(np.float32)


def build_jawline_mask(
    crop_size: int,
    jawline_pts: Sequence[tuple[int, int]] | None = None,
    bisent_onnx_path: Path | None = None,
    orig_crop: np.ndarray | None = None,
) -> np.ndarray:
    """Compatibility alias delegating to `build_lower_face_blend_mask`."""
    return build_lower_face_blend_mask(
        crop_size=crop_size,
        jawline_pts=jawline_pts,
        bisent_onnx_path=bisent_onnx_path,
        orig_crop=orig_crop,
    )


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


def match_patch_color_tone(
    orig_crop: np.ndarray,
    synced_crop: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Reinhard LAB color/luminance transfer anchored to the original skin border ring
    so spliced mouth patches match surrounding skin lighting without box seams.
    """
    if synced_crop.shape[:2] != orig_crop.shape[:2]:
        synced_crop = cv2.resize(
            synced_crop,
            (orig_crop.shape[1], orig_crop.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )
    orig_lab = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    sync_lab = cv2.cvtColor(synced_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = (mask > 0.05) & (mask < 0.90)
    if np.count_nonzero(ring) < 32:
        ring = mask <= 0.25
    if np.count_nonzero(ring) >= 32:
        for ch in range(3):
            o_vals = orig_lab[:, :, ch][ring]
            s_vals = sync_lab[:, :, ch][ring]
            o_mean, o_std = float(np.mean(o_vals)), max(1.0, float(np.std(o_vals)))
            s_mean, s_std = float(np.mean(s_vals)), max(1.0, float(np.std(s_vals)))
            gain = np.clip(o_std / s_std, 0.75, 1.35)
            sync_lab[:, :, ch] = np.clip((sync_lab[:, :, ch] - s_mean) * gain + o_mean, 0.0, 255.0)
    return cv2.cvtColor(sync_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def laplacian_blend_and_color_match(
    orig_crop: np.ndarray,
    synced_crop: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    2-Band Laplacian high-pass frequency blend + LAB skin color transfer.
    Preserves original 4K skin pores, film grain, and lighting along the jawline.
    """
    matched_sync = match_patch_color_tone(orig_crop, synced_crop, mask).astype(np.float32)

    orig_f = orig_crop.astype(np.float32)
    # Two-band Laplacian decomposition: low illumination + high skin pores/grain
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


def compute_25fps_frame_mapping(
    orig_frame_count: int,
    src_fps: float,
    work_fps: float = 25.0,
) -> dict[str, Any]:
    """
    Compute deterministic nearest-time frame indices for normalizing arbitrary/VFR FPS
    slices to 25 FPS CFR and conforming rendered frames back to exact `orig_frame_count`.
    """
    n_in = max(1, int(orig_frame_count))
    fps_in = max(1.0, float(src_fps or 25.0))
    fps_work = max(1.0, float(work_fps or 25.0))
    n_work = max(1, int(round(float(n_in) * fps_work / fps_in)))
    if abs(fps_in - fps_work) < 0.05:
        n_work = n_in
    to_work_indices = [
        min(n_in - 1, int(round(float(i) * (n_in - 1) / max(1, n_work - 1)))) if n_work > 1 else 0
        for i in range(n_work)
    ]
    back_to_orig_indices = [
        min(n_work - 1, int(round(float(i) * (n_work - 1) / max(1, n_in - 1)))) if n_in > 1 else 0
        for i in range(n_in)
    ]
    return {
        "orig_frame_count": n_in,
        "work_frame_count": n_work,
        "src_fps": round(fps_in, 4),
        "work_fps": round(fps_work, 4),
        "to_work_indices": to_work_indices,
        "back_to_orig_indices": back_to_orig_indices,
    }


def resample_frames_exact_count(
    frames: Sequence[np.ndarray],
    target_count: int,
) -> list[np.ndarray]:
    """Conform rendered frame list back to exact `target_count` (`frames_out == frames_in`)."""
    n_tgt = max(1, int(target_count))
    if not frames:
        return []
    if len(frames) == n_tgt:
        return list(frames)
    src_n = len(frames)
    out: list[np.ndarray] = []
    for i in range(n_tgt):
        idx = min(src_n - 1, int(round(float(i) * (src_n - 1) / max(1, n_tgt - 1)))) if n_tgt > 1 else 0
        out.append(frames[idx])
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


def _count_exact_video_frames(video_path: Path) -> tuple[int, float, int, int]:
    """Return `(frame_count, fps, width, height)` cleanly via OpenCV + ffprobe fallback."""
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        n = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            n += 1
        cap.release()
        if n > 0 and w > 0 and h > 0:
            return n, fps, w, h
    info = probe_media(video_path, ffprobe_bin="ffprobe")
    fps = float(getattr(info, "fps", 25.0) or 25.0)
    w = int(getattr(info, "width", 1280) or 1280)
    h = int(getattr(info, "height", 720) or 720)
    dur = float(getattr(info, "duration_sec", 0.0) or 0.0)
    return max(1, int(round(dur * fps))), fps, w, h


def _default_opencv_face_detector(settings: DubForgeSettings | None = None):
    """Build a commercial-safe Python 3.13 OpenCV YuNet (or Haar fallback) face detector."""
    yunet_det = None
    if settings is not None and hasattr(cv2, "FaceDetectorYN"):
        yunet_path = settings.models_dir / "face_cast" / "face_detection_yunet_2023mar.onnx"
        if yunet_path.exists() and yunet_path.stat().st_size > 10_000:
            try:
                yunet_det = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (640, 360), score_threshold=0.55, nms_threshold=0.30, top_k=8
                )
            except Exception:
                yunet_det = None

    xml_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(xml_path))

    def _detect(frame_bgr: np.ndarray, _turn: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        fh, fw = frame_bgr.shape[:2]
        out: list[dict[str, Any]] = []
        if yunet_det is not None:
            try:
                yunet_det.setInputSize((fw, fh))
                _, faces = yunet_det.detect(frame_bgr)
                if faces is not None:
                    for row in faces:
                        x, y, bw, bh = [float(v) for v in row[:4]]
                        yaw_asym = 0.0
                        if len(row) >= 10:
                            re_x, le_x, nose_x = float(row[4]), float(row[6]), float(row[8])
                            inter = abs(le_x - re_x)
                            if inter > 2.0:
                                yaw_asym = abs(abs(nose_x - re_x) - abs(le_x - nose_x)) / inter
                        out.append(
                            {
                                "bbox": [int(round(x)), int(round(y)), int(round(x + bw)), int(round(y + bh))],
                                "confidence": float(row[14]) if len(row) > 14 else 0.9,
                                "yaw_asymmetry": float(yaw_asym),
                                "face_id": None,
                                "mouth_motion": 0.5,
                            }
                        )
                    return out
            except Exception:
                pass
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rects = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(40, 40))
        for rx, ry, rw, rh in rects:
            out.append(
                {
                    "bbox": [int(rx), int(ry), int(rx + rw), int(ry + rh)],
                    "confidence": 0.75,
                    "yaw_asymmetry": 0.15,
                    "face_id": None,
                    "mouth_motion": 0.5,
                }
            )
        return out

    return _detect


def plan_selective_lipsync_segments(
    *,
    video_path: Path,
    stage2_timeline: dict[str, Any] | None = None,
    stage3_cast: dict[str, Any] | None = None,
    stage5_payload: dict[str, Any] | None = None,
    stage6_payload: dict[str, Any] | None = None,
    settings: DubForgeSettings | None = None,
    detector: Any | None = None,
    min_face_height_px: int = 64,
    min_face_coverage: float = 0.40,
    max_yaw_asymmetry: float = 0.62,
    sample_max_frames: int = 16,
) -> dict[str, Any]:
    """
    Video-agnostic Stage 8 selective lip-sync router.
    Inspects turns against LOCKED_SONG zones, BGM/SFX gaps, dubbed clip energy,
    minimum face height (>=64px), yaw/aspect bounds, and speaker face disambiguation,
    producing EMA-smoothed per-frame bounding boxes for eligible turns only.
    """
    src = Path(video_path)
    total_frames, fps, width, height = _count_exact_video_frames(src)

    raw_turns: list[dict[str, Any]] = []
    if stage5_payload and stage5_payload.get("turns"):
        raw_turns = list(stage5_payload["turns"])
    elif stage3_cast and stage3_cast.get("turns"):
        raw_turns = list(stage3_cast["turns"])
    elif stage2_timeline and stage2_timeline.get("speech_segments"):
        raw_turns = list(stage2_timeline["speech_segments"])

    chars_by_id = {
        str(c.get("speaker_id") or ""): c
        for c in ((stage3_cast or {}).get("characters") or [])
    }
    sing_zones = list((stage2_timeline or {}).get("locked_singing_zones") or [])
    clips_by_id = {
        str(c.get("turn_id") or ""): c
        for c in ((stage6_payload or {}).get("clips") or [])
    }

    det_fn = detector if detector is not None else _default_opencv_face_detector(settings)
    cap = cv2.VideoCapture(str(src))
    planned_turns: list[dict[str, Any]] = []

    try:
        for idx, t in enumerate(raw_turns):
            tid = str(t.get("turn_id") or t.get("id") or f"turn_{idx + 1:03d}")
            sid = str(t.get("speaker_id") or "SPEAKER_00")
            s_sec = max(0.0, float(t.get("start_s", t.get("start_sec", 0.0))))
            e_sec = max(s_sec, float(t.get("end_s", t.get("end_sec", s_sec + 0.5))))
            seg_type = str(t.get("segment_type") or "dialogue").strip().lower()
            s_frame = max(0, min(total_frames - 1, int(round(s_sec * fps))))
            e_frame = max(s_frame + 1, min(total_frames, int(round(e_sec * fps))))
            expected_frames = max(1, e_frame - s_frame)

            base_entry: dict[str, Any] = {
                "turn_id": tid,
                "speaker_id": sid,
                "start_sec": round(s_sec, 3),
                "end_sec": round(e_sec, 3),
                "start_frame": s_frame,
                "end_frame": e_frame,
                "expected_frames": expected_frames,
                "fps": round(fps, 4),
                "eligible": False,
                "skip_reason": None,
                "face_coverage": 0.0,
                "frame_boxes": [],
            }

            # 1. Skip LOCKED_SONG overlaps
            song_overlap = any(
                max(0.0, min(e_sec, float(z["end_s"])) - max(s_sec, float(z["start_s"])))
                >= min(0.25, 0.25 * max(0.1, e_sec - s_sec))
                for z in sing_zones
            )
            if seg_type == "singing" or song_overlap:
                base_entry["skip_reason"] = "locked_song_overlap"
                planned_turns.append(base_entry)
                continue

            # 2. Skip pure BGM/SFX or locked segments
            if seg_type in ("music", "sfx", "silence") or bool(t.get("skip_dub", False)):
                base_entry["skip_reason"] = "bgm_or_locked_gap"
                planned_turns.append(base_entry)
                continue

            # 3. Skip missing or silent Stage 6 dubbed clips when Stage 6 metadata is present
            if clips_by_id:
                c_meta = clips_by_id.get(tid)
                c_wav = Path(str(c_meta.get("wav_path") or "")) if c_meta else None
                if c_meta is None or c_wav is None or not c_wav.exists():
                    base_entry["skip_reason"] = "missing_or_silent_dub_clip"
                    planned_turns.append(base_entry)
                    continue
                try:
                    cpcm, csr = read_wav_float32(c_wav)
                    cm = to_mono(cpcm)
                    if cm.size < int(0.08 * csr) or float(np.max(np.abs(cm))) < 1e-4:
                        base_entry["skip_reason"] = "missing_or_silent_dub_clip"
                        planned_turns.append(base_entry)
                        continue
                except Exception:
                    base_entry["skip_reason"] = "missing_or_silent_dub_clip"
                    planned_turns.append(base_entry)
                    continue

            # 4. Sample frames across [s_frame, e_frame) for face visibility, size, yaw & speaker match
            if expected_frames <= sample_max_frames:
                sample_indices = list(range(s_frame, e_frame))
            else:
                sample_indices = sorted(
                    set(
                        int(round(v))
                        for v in np.linspace(s_frame, e_frame - 1, num=sample_max_frames)
                    )
                )

            char_meta = chars_by_id.get(sid) or {}
            expected_face_id = t.get("visual_face_id") or char_meta.get("visual_face_cluster_id")
            is_vo_hint = bool(t.get("is_voiceover", False))

            sampled_boxes: dict[int, list[int] | None] = {}
            reject_counts: dict[str, int] = {}
            matched_n = 0

            for f_idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    sampled_boxes[f_idx] = None
                    continue

                dets = list(det_fn(frame_bgr, t) or [])
                usable: list[dict[str, Any]] = []
                for d in dets:
                    raw_b = d.get("bbox")
                    if not raw_b or len(raw_b) < 4:
                        continue
                    x1, y1, x2, y2 = [int(round(float(v))) for v in raw_b[:4]]
                    bw = max(0, x2 - x1)
                    bh = max(0, y2 - y1)
                    if bh < int(min_face_height_px):
                        reject_counts["face_too_small"] = reject_counts.get("face_too_small", 0) + 1
                        continue
                    aspect = float(bw) / float(max(1, bh))
                    yaw = float(d.get("yaw_asymmetry", 0.0))
                    if aspect < 0.45 or aspect > 1.80 or yaw > float(max_yaw_asymmetry):
                        reject_counts["extreme_yaw"] = reject_counts.get("extreme_yaw", 0) + 1
                        continue
                    usable.append({**d, "bbox": [x1, y1, x2, y2]})

                if not usable:
                    sampled_boxes[f_idx] = None
                    continue

                chosen_box: list[int] | None = None
                if expected_face_id is not None:
                    exact = [u for u in usable if u.get("face_id") == expected_face_id]
                    if exact:
                        exact.sort(key=lambda u: (float(u.get("mouth_motion", 0.0)), float(u.get("confidence", 0.0))), reverse=True)
                        chosen_box = exact[0]["bbox"]
                    elif any(u.get("face_id") is not None for u in usable):
                        reject_counts["wrong_speaker_on_camera"] = reject_counts.get("wrong_speaker_on_camera", 0) + 1
                    elif is_vo_hint:
                        reject_counts["off_camera_voiceover"] = reject_counts.get("off_camera_voiceover", 0) + 1
                    elif len(usable) == 1:
                        chosen_box = usable[0]["bbox"]
                    else:
                        usable.sort(key=lambda u: float(u.get("mouth_motion", 0.0)), reverse=True)
                        if (float(usable[0].get("mouth_motion", 0.0)) - float(usable[1].get("mouth_motion", 0.0))) >= 0.12:
                            chosen_box = usable[0]["bbox"]
                        else:
                            reject_counts["ambiguous_multi_face"] = reject_counts.get("ambiguous_multi_face", 0) + 1
                else:
                    if len(usable) == 1:
                        chosen_box = None if is_vo_hint else usable[0]["bbox"]
                        if is_vo_hint:
                            reject_counts["off_camera_voiceover"] = reject_counts.get("off_camera_voiceover", 0) + 1
                    else:
                        usable.sort(key=lambda u: float(u.get("mouth_motion", 0.0)), reverse=True)
                        if (float(usable[0].get("mouth_motion", 0.0)) - float(usable[1].get("mouth_motion", 0.0))) >= 0.12:
                            chosen_box = usable[0]["bbox"]
                        else:
                            reject_counts["ambiguous_multi_face"] = reject_counts.get("ambiguous_multi_face", 0) + 1

                sampled_boxes[f_idx] = chosen_box
                if chosen_box is not None:
                    matched_n += 1

            coverage = float(matched_n) / float(max(1, len(sample_indices)))
            base_entry["face_coverage"] = round(coverage, 3)

            if coverage < float(min_face_coverage):
                if reject_counts:
                    base_entry["skip_reason"] = max(reject_counts.items(), key=lambda kv: kv[1])[0]
                else:
                    base_entry["skip_reason"] = "off_camera_voiceover"
                planned_turns.append(base_entry)
                continue

            # Expand & EMA-smooth per-frame bboxes across [s_frame, e_frame)
            known_pts = [(fi, bx) for fi, bx in sorted(sampled_boxes.items()) if bx is not None]
            dense_boxes: list[list[int] | None] = []
            for fi in range(s_frame, e_frame):
                if fi in sampled_boxes and sampled_boxes[fi] is not None:
                    dense_boxes.append(sampled_boxes[fi])
                else:
                    # Linear interpolation between nearest known keyframes
                    prev_p = max((p for p in known_pts if p[0] <= fi), default=known_pts[0])
                    next_p = min((p for p in known_pts if p[0] >= fi), default=known_pts[-1])
                    if next_p[0] == prev_p[0]:
                        dense_boxes.append(list(prev_p[1]))
                    else:
                        w_t = float(fi - prev_p[0]) / float(next_p[0] - prev_p[0])
                        dense_boxes.append(
                            [
                                int(round((1.0 - w_t) * prev_p[1][k] + w_t * next_p[1][k]))
                                for k in range(4)
                            ]
                        )

            smoothed_boxes = smooth_bbox_sequence(
                dense_boxes,
                alpha=0.35,
                max_gap=3,
                frame_size=(width, height),
            )
            base_entry["eligible"] = True
            base_entry["skip_reason"] = None
            base_entry["frame_boxes"] = [
                {"frame_offset": off, "bbox": bx}
                for off, bx in enumerate(smoothed_boxes)
                if bx is not None
            ]
            planned_turns.append(base_entry)
    finally:
        cap.release()

    eligible_n = sum(1 for x in planned_turns if x["eligible"])
    return {
        "video_path": str(src),
        "width": width,
        "height": height,
        "fps": round(fps, 4),
        "total_frames": total_frames,
        "eligible_count": eligible_n,
        "skipped_count": len(planned_turns) - eligible_n,
        "turns": planned_turns,
    }


def _extract_16k_audio_wav(ffmpeg_bin: str, media_path: Path, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    run_media_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
            str(out_wav),
        ]
    )
    return out_wav


def compose_stage8_selective_lipsync(
    *,
    settings: DubForgeSettings,
    stage7_master_mp4: Path,
    ckpt_dir: Path,
    target_language: str,
    stage2_timeline: dict[str, Any] | None = None,
    stage3_cast: dict[str, Any] | None = None,
    stage5_payload: dict[str, Any] | None = None,
    stage6_payload: dict[str, Any] | None = None,
    enable_lipsync: bool = False,
    remote_worker_url: str | None = None,
    worker_health: dict[str, Any] | None = None,
    detector: Any | None = None,
    min_face_height_px: int = 64,
    min_face_coverage: float = 0.40,
) -> dict[str, Any]:
    """
    Execute Stage 8 Selective GPU Lip-Sync (MuseTalk 1.5) over eligible on-camera turns,
    per-turn caching rendered clips and preserving Stage 7's exact frame count, audio stream,
    and soft subtitles. Gracefully copies Stage 7 master with status='skipped' when disabled
    or when no GPU lip-sync worker is loaded.
    """
    t0 = time.perf_counter()
    tgt = (target_language or "hi").strip().lower()[:2]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = ckpt_dir / f"stage8_lipsync_clips_{tgt}"
    clips_dir.mkdir(parents=True, exist_ok=True)
    plan_path = ckpt_dir / f"stage8_lipsync_plan_{tgt}.json"
    master_out = ckpt_dir / f"stage8_lipsync_master_{tgt}.mp4"

    plan = plan_selective_lipsync_segments(
        video_path=stage7_master_mp4,
        stage2_timeline=stage2_timeline,
        stage3_cast=stage3_cast,
        stage5_payload=stage5_payload,
        stage6_payload=stage6_payload,
        settings=settings,
        detector=detector,
        min_face_height_px=min_face_height_px,
        min_face_coverage=min_face_coverage,
    )
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    frames_in = int(plan["total_frames"])
    fps = float(plan["fps"] or 25.0)
    width = int(plan["width"])
    height = int(plan["height"])

    def _finish_passthrough(skip_reason: str, device_str: str | None = None) -> dict[str, Any]:
        if stage7_master_mp4.resolve() != master_out.resolve():
            shutil.copy2(str(stage7_master_mp4), str(master_out))
        out_frames, _, _, _ = _count_exact_video_frames(master_out)
        p_out = probe_media(master_out, ffprobe_bin=settings.ffprobe_bin)
        return {
            "status": "skipped",
            "skip_reason": skip_reason,
            "target_language": tgt,
            "master_mp4_path": str(master_out),
            "plan_path": str(plan_path),
            "clips_dir": str(clips_dir),
            "device": device_str,
            "backend": "passthrough_copy",
            "eligible_turns": int(plan["eligible_count"]),
            "skipped_turns": int(plan["skipped_count"]) + int(plan["eligible_count"]),
            "rendered_turns": 0,
            "cache_hits": 0,
            "frames_in": frames_in,
            "frames_out": out_frames,
            "audio_stream_preserved": bool(getattr(p_out, "has_audio", True)),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "turns": plan["turns"],
        }

    if not enable_lipsync:
        return _finish_passthrough("lipsync_disabled")

    clean_url = (remote_worker_url or "").strip().rstrip("/")
    if not clean_url:
        logger.warning("Stage 8 lip-sync skipped (worker_not_configured) — preserving Stage 7 master.")
        return _finish_passthrough("worker_not_configured")

    eff_health = worker_health
    rw_client = RemoteWorkerClient(clean_url)
    if eff_health is None:
        try:
            eff_health = rw_client.health_check()
        except Exception as exc:
            logger.warning("Stage 8 remote T4 worker unreachable (%s); preserving Stage 7 master.", exc)
            return _finish_passthrough("worker_offline")

    if not bool((eff_health or {}).get("musetalk_loaded")):
        logger.warning("Stage 8 lip-sync skipped (musetalk_not_loaded on T4 worker) — preserving Stage 7 master.")
        return _finish_passthrough("musetalk_not_loaded", device_str=(eff_health or {}).get("musetalk_device"))

    eligible_turns = [t for t in plan["turns"] if t.get("eligible")]
    if not eligible_turns:
        return _finish_passthrough("no_eligible_on_camera_turns", device_str=(eff_health or {}).get("musetalk_device"))

    audio_16k_wav = clips_dir / "_stage7_audio_16k.wav"
    _extract_16k_audio_wav(settings.ffmpeg_bin, stage7_master_mp4, audio_16k_wav)
    a_pcm, a_sr = read_wav_float32(audio_16k_wav)
    a_mono = to_mono(a_pcm)

    # Render or reuse per-turn MuseTalk 1.5 clips
    frame_overrides: dict[int, tuple[np.ndarray, list[int]]] = {}
    rendered_n = 0
    cache_hits = 0
    backend_used = "t4:musetalk-1.5"

    cap_src = cv2.VideoCapture(str(stage7_master_mp4))
    try:
        for turn in eligible_turns:
            tid = str(turn["turn_id"])
            sf = int(turn["start_frame"])
            ef = int(turn["end_frame"])
            expected_n = int(turn["expected_frames"])
            s_sec = float(turn["start_sec"])
            e_sec = float(turn["end_sec"])
            fboxes = list(turn.get("frame_boxes") or [])
            box_map = {int(b["frame_offset"]): b["bbox"] for b in fboxes if b.get("bbox")}

            seg_audio = slice_audio(a_mono, a_sr, s_sec, e_sec)
            if seg_audio.size < int(0.08 * a_sr):
                continue
            seg_wav = clips_dir / f"{tid}_16k.wav"
            write_wav_pcm16(seg_wav, seg_audio, a_sr)

            key_hash = hashlib.sha256(
                seg_wav.read_bytes() + json.dumps(fboxes, sort_keys=True).encode("utf-8") + f"{sf}:{ef}".encode("utf-8")
            ).hexdigest()[:16]
            cached_mp4 = clips_dir / f"{tid}.mp4"
            meta_p = clips_dir / f"{tid}.meta.json"

            use_cached = False
            if cached_mp4.exists() and meta_p.exists():
                try:
                    m_obj = json.loads(meta_p.read_text(encoding="utf-8"))
                    if m_obj.get("cache_hash") == key_hash and int(m_obj.get("expected_frames", -1)) == expected_n:
                        use_cached = True
                except Exception:
                    use_cached = False

            if not use_cached:
                seg_src_mp4 = clips_dir / f"{tid}_src.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                vw = cv2.VideoWriter(str(seg_src_mp4), fourcc, fps, (width, height))
                cap_src.set(cv2.CAP_PROP_POS_FRAMES, sf)
                for _ in range(expected_n):
                    ok_f, fr = cap_src.read()
                    if not ok_f or fr is None:
                        break
                    vw.write(fr)
                vw.release()

                res_t4 = rw_client.call_remote_lipsync_segment(
                    turn_id=tid,
                    video_file=seg_src_mp4,
                    audio_file=seg_wav,
                    output_mp4=cached_mp4,
                    bboxes=fboxes,
                    target_fps=fps,
                )
                backend_used = str(res_t4.get("backend") or backend_used)
                meta_p.write_text(
                    json.dumps({"cache_hash": key_hash, "expected_frames": expected_n, "backend": backend_used}),
                    encoding="utf-8",
                )
                seg_src_mp4.unlink(missing_ok=True)
            else:
                cache_hits += 1

            # Load rendered clip frames & conform strictly to expected_n (frames_out == frames_in)
            cap_clip = cv2.VideoCapture(str(cached_mp4))
            clip_frames: list[np.ndarray] = []
            while True:
                ok_c, fr_c = cap_clip.read()
                if not ok_c or fr_c is None:
                    break
                clip_frames.append(fr_c)
            cap_clip.release()
            conformed = resample_frames_exact_count(clip_frames, expected_n)
            if conformed:
                rendered_n += 1
                for off, fr_c in enumerate(conformed):
                    bx = box_map.get(off) or (box_map.get(min(box_map.keys())) if box_map else None)
                    if bx is not None:
                        frame_overrides[sf + off] = (fr_c, bx)
    finally:
        cap_src.release()

    if not frame_overrides:
        return _finish_passthrough("no_synced_frames_produced", device_str=(eff_health or {}).get("musetalk_device"))

    # Seamless lower-face splice back into Stage 7 master (eyes/background untouched)
    bisent_path = settings.model_path("face_parse_bisent.onnx")
    bisent_arg = bisent_path if bisent_path.exists() else None
    temp_vid = ckpt_dir / f"_stage8_splice_{tgt}.mp4"
    cap_master = cv2.VideoCapture(str(stage7_master_mp4))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(temp_vid), fourcc, fps, (width, height))
    try:
        f_idx = 0
        while True:
            ok_m, frame_m = cap_master.read()
            if not ok_m or frame_m is None:
                break
            ov_item = frame_overrides.get(f_idx)
            if ov_item is not None:
                sync_fr, bx = ov_item
                x1 = max(0, min(width - 2, int(bx[0])))
                y1 = max(0, min(height - 2, int(bx[1])))
                x2 = max(x1 + 2, min(width, int(bx[2])))
                y2 = max(y1 + 2, min(height, int(bx[3])))
                orig_roi = frame_m[y1:y2, x1:x2]
                sync_roi = sync_fr[y1:y2, x1:x2]
                if orig_roi.size > 0 and sync_roi.size > 0:
                    orig_256 = cv2.resize(orig_roi, (256, 256), interpolation=cv2.INTER_AREA)
                    sync_256 = cv2.resize(sync_roi, (256, 256), interpolation=cv2.INTER_CUBIC)
                    mask_256 = build_lower_face_blend_mask(256, bisent_onnx_path=bisent_arg, orig_crop=orig_256)
                    blended_256 = laplacian_blend_and_color_match(orig_256, sync_256, mask_256)
                    frame_m[y1:y2, x1:x2] = cv2.resize(
                        blended_256, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC
                    )
            writer.write(frame_m)
            f_idx += 1
    finally:
        cap_master.release()
        writer.release()

    run_media_cmd(
        [
            settings.ffmpeg_bin,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(temp_vid),
            "-i",
            str(stage7_master_mp4),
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
            str(master_out),
        ]
    )
    temp_vid.unlink(missing_ok=True)
    frames_out, _, _, _ = _count_exact_video_frames(master_out)
    p_out = probe_media(master_out, ffprobe_bin=settings.ffprobe_bin)

    return {
        "status": "completed",
        "skip_reason": None,
        "target_language": tgt,
        "master_mp4_path": str(master_out),
        "plan_path": str(plan_path),
        "clips_dir": str(clips_dir),
        "device": (eff_health or {}).get("musetalk_device"),
        "backend": backend_used,
        "eligible_turns": len(eligible_turns),
        "skipped_turns": int(plan["skipped_count"]),
        "rendered_turns": rendered_n,
        "cache_hits": cache_hits,
        "frames_in": frames_in,
        "frames_out": frames_out,
        "audio_stream_preserved": bool(getattr(p_out, "has_audio", True)),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "turns": plan["turns"],
    }
