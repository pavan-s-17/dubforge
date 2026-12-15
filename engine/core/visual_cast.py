"""DubForge v2.5 Commercial-Safe Visual Face Clustering, Mouth-Motion Active Speaker Scoring & Age/Shot-Cut Analysis.

Uses OpenCV Zoo YuNet (MIT) + SFace (Apache-2.0) via `cv2.FaceDetectorYN` and `cv2.FaceRecognizerSF`
(with zero MSVC compilation on Windows and safe offline fallback). Optional InsightFace enrichment is
strictly disabled whenever `commercial_safe_only=True`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from engine.config import DubForgeSettings

logger = logging.getLogger(__name__)

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore
    HAS_CV2 = False

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover
    ort = None  # type: ignore

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
AGE_GENDER_ONNX_FILENAME = "age_gender.onnx"

_MODEL_MIRRORS: dict[str, tuple[str, ...]] = {
    YUNET_FILENAME: (
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    SFACE_FILENAME: (
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ),
}


@dataclass(slots=True)
class ShotCutEvent:
    """Hard HSV/luminance scene cut inside an ASR segment paired with face-identity check."""

    cut_time_s: float
    hist_corr: float
    face_changed: bool
    lum_diff: float = 0.0


@dataclass(slots=True)
class VisualTurnObservation:
    """Visual face/mouth/voiceover observation for a single Stage 3 speech turn."""

    turn_id: str
    start_s: float
    end_s: float
    on_screen_face_id: str | None = None
    is_voiceover: bool = True
    face_confidence: float = 0.0
    mouth_motion_score: float = 0.0
    visual_age_est: float | None = None
    visual_gender_est: str | None = None
    face_embedding: list[float] = field(default_factory=list)


@dataclass(slots=True)
class VisualCastReport:
    """Global face clusters and per-turn observations returned by VisualCastAnalyzer."""

    backend: str
    turns: dict[str, VisualTurnObservation] = field(default_factory=dict)
    face_clusters: dict[str, dict[str, Any]] = field(default_factory=dict)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class VisualCastAnalyzer:
    """
    Commercial-safe face detector + SFace embedder + mouth-motion active-speaker scorer.
    """

    def __init__(self, settings: DubForgeSettings) -> None:
        self.settings = settings
        self.face_dir = settings.models_dir / "face_cast"
        self.yunet_path = self.face_dir / YUNET_FILENAME
        self.sface_path = self.face_dir / SFACE_FILENAME
        self.age_onnx_path = self.face_dir / AGE_GENDER_ONNX_FILENAME

    def is_yunet_sface_ready(self) -> bool:
        return (
            HAS_CV2
            and hasattr(cv2, "FaceDetectorYN")
            and hasattr(cv2, "FaceRecognizerSF")
            and self.yunet_path.exists()
            and self.yunet_path.stat().st_size > 10_000
            and self.sface_path.exists()
            and self.sface_path.stat().st_size > 1_000_000
        )

    def ensure_models(self, auto_download: bool = False) -> bool:
        """Return True if OpenCV YuNet + SFace ONNX weights are ready on disk."""
        if self.is_yunet_sface_ready():
            return True
        if not auto_download:
            return False
        try:
            import httpx2

            self.face_dir.mkdir(parents=True, exist_ok=True)
            with httpx2.Client(follow_redirects=True, timeout=60.0) as client:
                for fname, urls in _MODEL_MIRRORS.items():
                    dest = self.face_dir / fname
                    if dest.exists() and dest.stat().st_size > 10_000:
                        continue
                    for url in urls:
                        try:
                            resp = client.get(url)
                            resp.raise_for_status()
                            dest.write_bytes(resp.content)
                            break
                        except Exception as dl_exc:
                            logger.debug("Mirror %s failed for %s: %s", url, fname, dl_exc)
        except Exception as exc:
            logger.debug("Auto-download of YuNet/SFace failed: %s", exc)
        return self.is_yunet_sface_ready()

    def _create_yunet_sface(self, width: int, height: int) -> tuple[Any, Any] | tuple[None, None]:
        if not self.is_yunet_sface_ready():
            return None, None
        det = cv2.FaceDetectorYN.create(
            str(self.yunet_path),
            "",
            (max(64, int(width)), max(64, int(height))),
            score_threshold=0.58,
            nms_threshold=0.30,
            top_k=12,
        )
        rec = cv2.FaceRecognizerSF.create(str(self.sface_path), "")
        return det, rec

    @staticmethod
    def _resize_for_det(frame_bgr: np.ndarray, max_side: int = 640) -> tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        m = max(h, w)
        if m <= max_side or m == 0:
            return frame_bgr, 1.0
        scale = float(max_side) / float(m)
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))
        return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA), scale

    @staticmethod
    def _mouth_patch(frame_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray | None:
        """Extract normalized 32x24 grayscale mouth ROI using YuNet mouth landmarks or lower face box."""
        fh, fw = frame_bgr.shape[:2]
        x, y, w, h = float(face_row[0]), float(face_row[1]), float(face_row[2]), float(face_row[3])
        if w < 16 or h < 16:
            return None
        if len(face_row) >= 14:
            rmx, rmy = float(face_row[10]), float(face_row[11])
            lmx, lmy = float(face_row[12]), float(face_row[13])
            mx = 0.5 * (rmx + lmx)
            my = 0.5 * (rmy + lmy)
            if mx > 0 and my > 0:
                mw = max(16.0, abs(lmx - rmx) * 1.65, w * 0.34)
                mh = max(12.0, h * 0.22)
                x0 = int(max(0, round(mx - 0.5 * mw)))
                y0 = int(max(0, round(my - 0.5 * mh)))
                x1 = int(min(fw, round(mx + 0.5 * mw)))
                y1 = int(min(fh, round(my + 0.5 * mh)))
            else:
                x0 = int(max(0, round(x + 0.22 * w)))
                x1 = int(min(fw, round(x + 0.78 * w)))
                y0 = int(max(0, round(y + 0.62 * h)))
                y1 = int(min(fh, round(y + 0.94 * h)))
        else:
            x0 = int(max(0, round(x + 0.22 * w)))
            x1 = int(min(fw, round(x + 0.78 * w)))
            y0 = int(max(0, round(y + 0.62 * h)))
            y1 = int(min(fh, round(y + 0.94 * h)))
        if x1 - x0 < 8 or y1 - y0 < 6:
            return None
        crop = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        patch = cv2.resize(crop, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        std = float(np.std(patch))
        if std < 1e-4:
            return np.zeros((24, 32), dtype=np.float32)
        return (patch - float(np.mean(patch))) / std

    def _estimate_visual_age_gender(
        self,
        aligned_bgr: np.ndarray | None,
        *,
        commercial_safe_only: bool,
    ) -> tuple[float | None, str | None]:
        """
        Optional visual age/gender estimation:
        1) Pure-ONNX `models/face_cast/age_gender.onnx` if cached (`commercial_safe=True`),
        2) Optional `insightface` strictly when `commercial_safe_only=False` and installed,
        3) Returns (None, None) cleanly so multi-turn acoustic casting handles offline fallback.
        """
        if aligned_bgr is None or aligned_bgr.size == 0:
            return None, None

        if ort is not None and self.age_onnx_path.exists():
            try:
                sess = ort.InferenceSession(str(self.age_onnx_path), providers=["CPUExecutionProvider"])
                inp = sess.get_inputs()[0]
                shape = inp.shape
                h_in = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 96
                w_in = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 96
                rgb = cv2.cvtColor(cv2.resize(aligned_bgr, (w_in, h_in)), cv2.COLOR_BGR2RGB).astype(np.float32)
                blob = np.transpose(rgb / 255.0, (2, 0, 1))[np.newaxis, :, :, :]
                outs = sess.run(None, {inp.name: blob})
                if len(outs) >= 2:
                    g_vec = np.asarray(outs[0]).reshape(-1)
                    age_val = float(np.asarray(outs[1]).reshape(-1)[0])
                    if 0.5 < age_val <= 1.2:
                        age_val *= 100.0
                    g_est = "female" if (len(g_vec) >= 2 and g_vec[0] > g_vec[1]) else "male"
                    if 12.0 <= age_val <= 90.0:
                        return round(age_val, 1), g_est
            except Exception as exc:
                logger.debug("Optional ONNX age_gender inference skipped: %s", exc)

        if not commercial_safe_only:
            try:  # pragma: no cover - optional non-commercial dep
                import insightface  # noqa: F401
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
                app.prepare(ctx_id=-1, det_size=(320, 320))
                faces = app.get(aligned_bgr)
                if faces:
                    f0 = faces[0]
                    age = getattr(f0, "age", None)
                    sex = getattr(f0, "sex", None)
                    g_est = "female" if sex == "F" else ("male" if sex == "M" else None)
                    return (float(age) if age is not None else None), g_est
            except Exception:
                pass

        return None, None

    @staticmethod
    def _sample_frame_at(cap: Any, ts_sec: float) -> np.ndarray | None:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(ts_sec) * 1000.0))
        ok, frm = cap.read()
        return frm if ok and frm is not None and frm.size > 0 else None

    def detect_shot_cuts_with_face_change(
        self,
        video_path: Path | str | None,
        start_s: float,
        end_s: float,
        *,
        auto_download: bool = False,
        hist_threshold: float = 0.50,
        lum_threshold: float = 22.0,
    ) -> list[ShotCutEvent]:
        """
        Inspect `[start_s + 0.35, end_s - 0.35]` at 10 fps for hard scene cuts
        (HSV histogram correlation < 0.50 OR LAB luminance jump >= 22.0) and check
        whether the active face identity changes across each cut.
        """
        if not HAS_CV2 or not video_path:
            return []
        vpath = Path(video_path)
        if not vpath.exists():
            return []
        if end_s - start_s < 1.6:
            return []

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            return []

        events: list[ShotCutEvent] = []
        try:
            step = 0.10
            scan_start = start_s + 0.35
            scan_end = end_s - 0.35
            times = np.arange(scan_start, scan_end + 1e-4, step)
            if len(times) < 2:
                return []

            frames_meta: list[tuple[float, np.ndarray, float]] = []
            for t in times:
                frm = self._sample_frame_at(cap, float(t))
                if frm is None:
                    continue
                small = cv2.resize(frm, (160, 90), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(h, h, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
                lum = float(np.mean(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0]))
                frames_meta.append((float(t), h, lum))

            raw_cuts: list[tuple[float, float, float]] = []
            for i in range(1, len(frames_meta)):
                corr = float(cv2.compareHist(frames_meta[i - 1][1], frames_meta[i][1], cv2.HISTCMP_CORREL))
                dlum = abs(frames_meta[i][2] - frames_meta[i - 1][2])
                if corr < hist_threshold or dlum >= lum_threshold:
                    cut_t = 0.5 * (frames_meta[i - 1][0] + frames_meta[i][0])
                    if not raw_cuts or cut_t - raw_cuts[-1][0] >= 0.55:
                        raw_cuts.append((cut_t, corr, dlum))

            if not raw_cuts:
                return []

            has_sface = self.ensure_models(auto_download=auto_download)
            det = rec = None
            for cut_t, corr, dlum in raw_cuts:
                face_changed = False
                if has_sface:
                    f_before = self._sample_frame_at(cap, max(start_s + 0.05, cut_t - 0.20))
                    f_after = self._sample_frame_at(cap, min(end_s - 0.05, cut_t + 0.20))
                    emb_a = self._dominant_face_embedding(f_before, det, rec) if f_before is not None else None
                    emb_b = self._dominant_face_embedding(f_after, det, rec) if f_after is not None else None
                    if emb_a is not None and emb_b is not None:
                        face_changed = _cosine_sim(emb_a, emb_b) < 0.38
                    elif (emb_a is None) != (emb_b is None):
                        face_changed = True
                events.append(
                    ShotCutEvent(
                        cut_time_s=round(cut_t, 3),
                        hist_corr=round(corr, 3),
                        face_changed=face_changed,
                        lum_diff=round(dlum, 2),
                    )
                )
            return events
        finally:
            cap.release()

    def _dominant_face_embedding(self, frame_bgr: np.ndarray, det: Any, rec: Any) -> np.ndarray | None:
        rs, _ = self._resize_for_det(frame_bgr, max_side=640)
        rh, rw = rs.shape[:2]
        d_cur, r_cur = (det, rec)
        if d_cur is None or r_cur is None:
            d_cur, r_cur = self._create_yunet_sface(rw, rh)
        if d_cur is None or r_cur is None:
            return None
        d_cur.setInputSize((rw, rh))
        _, faces = d_cur.detect(rs)
        if faces is None or len(faces) == 0:
            return None
        best = max(faces, key=lambda row: float(row[2]) * float(row[3]) * float(row[-1]))
        if float(best[-1]) < 0.58:
            return None
        aligned = r_cur.alignCrop(rs, best)
        feat = r_cur.feature(aligned).reshape(-1).astype(np.float32)
        nrm = float(np.linalg.norm(feat))
        return (feat / nrm) if nrm > 1e-8 else None

    def analyze_turns(
        self,
        video_path: Path | str | None,
        turns: Sequence[dict[str, Any]],
        *,
        commercial_safe_only: bool = False,
        auto_download: bool = False,
        cosine_threshold: float = 0.40,
    ) -> VisualCastReport:
        """
        Sample 3-5 frames per turn from `video_path`, cluster active speaking faces via OpenCV
        YuNet + SFace, distinguish voiceover from on-screen speaking, and aggregate face clusters.
        """
        if not turns:
            return VisualCastReport(backend="none")
        if not HAS_CV2 or not video_path or not Path(video_path).exists():
            return VisualCastReport(
                backend="none",
                turns={
                    str(t["turn_id"]): VisualTurnObservation(
                        turn_id=str(t["turn_id"]),
                        start_s=float(t["start_s"]),
                        end_s=float(t["end_s"]),
                        is_voiceover=True,
                    )
                    for t in turns
                },
            )

        has_yunet = self.ensure_models(auto_download=auto_download)
        if not has_yunet:
            return VisualCastReport(
                backend="opencv_unavailable_fallback",
                turns={
                    str(t["turn_id"]): VisualTurnObservation(
                        turn_id=str(t["turn_id"]),
                        start_s=float(t["start_s"]),
                        end_s=float(t["end_s"]),
                        is_voiceover=True,
                    )
                    for t in turns
                },
            )

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return VisualCastReport(backend="none")

        det = rec = None
        last_wh: tuple[int, int] | None = None
        obs_by_turn: dict[str, VisualTurnObservation] = {}
        turn_embs: list[tuple[str, np.ndarray, float | None, str | None]] = []

        try:
            for t in turns:
                tid = str(t["turn_id"])
                ts = float(t["start_s"])
                te = float(t["end_s"])
                dur = max(0.15, te - ts)
                n_samples = 4 if dur >= 1.2 else 3
                sample_times = np.linspace(ts + 0.08 * dur, te - 0.08 * dur, n_samples)

                tracks: list[dict[str, Any]] = []
                for st in sample_times:
                    frm = self._sample_frame_at(cap, float(st))
                    if frm is None:
                        continue
                    rs, _ = self._resize_for_det(frm, max_side=640)
                    rh, rw = rs.shape[:2]
                    if det is None or rec is None:
                        det, rec = self._create_yunet_sface(rw, rh)
                        last_wh = (rw, rh)
                    elif last_wh != (rw, rh):
                        det.setInputSize((rw, rh))
                        last_wh = (rw, rh)
                    if det is None or rec is None:
                        continue

                    _, faces = det.detect(rs)
                    if faces is None or len(faces) == 0:
                        continue
                    frame_area = float(max(1, rw * rh))
                    for row in faces:
                        score = float(row[-1])
                        area_frac = (float(row[2]) * float(row[3])) / frame_area
                        if score < 0.58 or area_frac < 0.004:
                            continue
                        aligned = rec.alignCrop(rs, row)
                        feat = rec.feature(aligned).reshape(-1).astype(np.float32)
                        fnorm = float(np.linalg.norm(feat))
                        if fnorm < 1e-8:
                            continue
                        feat /= fnorm
                        mouth = self._mouth_patch(rs, row)

                        matched_tr = None
                        best_sim = -1.0
                        for tr in tracks:
                            sim = _cosine_sim(tr["mean_emb"], feat)
                            if sim >= 0.42 and sim > best_sim:
                                best_sim = sim
                                matched_tr = tr
                        if matched_tr is None:
                            tracks.append(
                                {
                                    "embs": [feat],
                                    "mean_emb": feat.copy(),
                                    "mouths": [mouth] if mouth is not None else [],
                                    "areas": [area_frac],
                                    "scores": [score],
                                    "best_score": score * math_area_bonus(area_frac),
                                    "best_aligned": aligned,
                                }
                            )
                        else:
                            matched_tr["embs"].append(feat)
                            m_emb = np.mean(matched_tr["embs"], axis=0)
                            mn = float(np.linalg.norm(m_emb))
                            matched_tr["mean_emb"] = (m_emb / mn) if mn > 1e-8 else feat
                            if mouth is not None:
                                matched_tr["mouths"].append(mouth)
                            matched_tr["areas"].append(area_frac)
                            matched_tr["scores"].append(score)
                            cand_q = score * math_area_bonus(area_frac)
                            if cand_q > matched_tr["best_score"]:
                                matched_tr["best_score"] = cand_q
                                matched_tr["best_aligned"] = aligned

                if not tracks:
                    obs_by_turn[tid] = VisualTurnObservation(
                        turn_id=tid, start_s=ts, end_s=te, is_voiceover=True
                    )
                    continue

                # Score active-speaker mouth motion + face prominence cleanly
                max_motion = 1e-6
                max_area = 1e-6
                for tr in tracks:
                    ms = tr["mouths"]
                    diffs = [
                        float(np.mean(np.abs(ms[j] - ms[j - 1])))
                        for j in range(1, len(ms))
                    ]
                    tr["motion"] = float(np.mean(diffs)) if diffs else 0.0
                    tr["mean_area"] = float(np.mean(tr["areas"]))
                    max_motion = max(max_motion, tr["motion"])
                    max_area = max(max_area, tr["mean_area"])

                active_tr = max(
                    tracks,
                    key=lambda tr: 0.65 * (tr["motion"] / max_motion) + 0.35 * (tr["mean_area"] / max_area),
                )
                # Voiceover heuristic: distant background face without active close-up / lip movement
                is_vo = bool(active_tr["mean_area"] < 0.012 and active_tr["motion"] < 0.14)
                if is_vo:
                    obs_by_turn[tid] = VisualTurnObservation(
                        turn_id=tid,
                        start_s=ts,
                        end_s=te,
                        is_voiceover=True,
                        face_confidence=round(float(np.mean(active_tr["scores"])), 3),
                        mouth_motion_score=round(float(active_tr["motion"]), 4),
                    )
                    continue

                vis_age, vis_gender = self._estimate_visual_age_gender(
                    active_tr["best_aligned"],
                    commercial_safe_only=commercial_safe_only,
                )
                mean_emb = active_tr["mean_emb"].astype(np.float32)
                obs = VisualTurnObservation(
                    turn_id=tid,
                    start_s=ts,
                    end_s=te,
                    on_screen_face_id=None,
                    is_voiceover=False,
                    face_confidence=round(float(np.mean(active_tr["scores"])), 3),
                    mouth_motion_score=round(float(active_tr["motion"]), 4),
                    visual_age_est=vis_age,
                    visual_gender_est=vis_gender,
                    face_embedding=[round(float(v), 5) for v in mean_emb],
                )
                obs_by_turn[tid] = obs
                turn_embs.append((tid, mean_emb, vis_age, vis_gender))
        finally:
            cap.release()

        # Global SFace identity clustering across on-screen turns
        clusters: list[dict[str, Any]] = []
        for tid, emb, vis_age, vis_gender in turn_embs:
            best_cl = None
            best_sim = -1.0
            for cl in clusters:
                sim = _cosine_sim(cl["centroid"], emb)
                if sim >= cosine_threshold and sim > best_sim:
                    best_sim = sim
                    best_cl = cl
            if best_cl is None:
                fid = f"FACE_{len(clusters):02d}"
                best_cl = {
                    "face_id": fid,
                    "embs": [emb],
                    "centroid": emb.copy(),
                    "ages": [vis_age] if vis_age is not None else [],
                    "genders": [vis_gender] if vis_gender else [],
                    "turn_ids": [tid],
                }
                clusters.append(best_cl)
            else:
                best_cl["embs"].append(emb)
                cen = np.mean(best_cl["embs"], axis=0)
                cn = float(np.linalg.norm(cen))
                best_cl["centroid"] = (cen / cn) if cn > 1e-8 else emb
                if vis_age is not None:
                    best_cl["ages"].append(vis_age)
                if vis_gender:
                    best_cl["genders"].append(vis_gender)
                best_cl["turn_ids"].append(tid)

            obs_by_turn[tid].on_screen_face_id = best_cl["face_id"]

        face_summary: dict[str, dict[str, Any]] = {}
        for cl in clusters:
            ages = cl["ages"]
            face_summary[cl["face_id"]] = {
                "face_id": cl["face_id"],
                "turn_count": len(cl["turn_ids"]),
                "mean_visual_age": round(float(np.mean(ages)), 1) if ages else None,
            }

        return VisualCastReport(
            backend="opencv_yunet_sface",
            turns=obs_by_turn,
            face_clusters=face_summary,
        )


def math_area_bonus(area_frac: float) -> float:
    return min(2.0, max(0.25, float(area_frac) * 18.0))
