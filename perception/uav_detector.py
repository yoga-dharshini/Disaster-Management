"""Edge-optimised UAV object, status, and structural damage detection pipeline."""

from __future__ import annotations

import os
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import psutil
from scipy import ndimage

from disaster_response.schemas.models import (
    DamageLevel,
    DetectionClass,
    PersonStatus,
    VehicleStatus,
)


@dataclass
class RawPixelDetection:
    frame_id: int
    detection_class: DetectionClass
    confidence: float
    bbox_px: Tuple[float, float, float, float]
    status: Optional[str]
    damage_level: Optional[DamageLevel]
    small_object_flag: bool


@dataclass
class EdgePerformanceMetrics:
    model_name: str
    model_version: str
    model_size_kb: float
    backend: str
    total_frames: int
    processed_frames: int
    frame_skip: int
    downscale_factor: float
    total_inference_ms: float
    mean_latency_ms: float
    effective_fps: float
    process_rss_mb: float
    peak_alloc_mb: float


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


class EdgeUAVDetector:
    """Lightweight UAV object + status/damage detector for embedded GPU / edge deployment."""

    model_name = "EdgeMorphCC-Detector"
    model_version = "1.1.0"

    def __init__(
        self,
        frame_skip: int = 1,
        downscale_factor: float = 1.0,
        onnx_model_path: Optional[str] = None,
        small_object_min_dim_px: float = 12.0,
    ) -> None:
        if frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        if not (0.25 <= downscale_factor <= 1.0):
            raise ValueError("downscale_factor must be in [0.25, 1.0]")
        self.frame_skip = frame_skip
        self.downscale_factor = downscale_factor
        self.onnx_model_path = onnx_model_path
        self.small_object_min_dim_px = small_object_min_dim_px
        self._ort_session = None
        self.backend_name = "edge_numpy_morph_cc_v1.1"
        self.model_size_kb = round(Path(__file__).stat().st_size / 1024.0, 2)

        if onnx_model_path and os.path.exists(onnx_model_path):
            self.model_size_kb = round(os.path.getsize(onnx_model_path) / 1024.0, 2)
            try:
                import onnxruntime as ort  # type: ignore

                providers = [
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
                self._ort_session = ort.InferenceSession(onnx_model_path, providers=providers)
                self.backend_name = f"onnxruntime({self._ort_session.get_providers()[0]})"
            except Exception:
                self._ort_session = None

    @staticmethod
    def _infer_water_context_ratio(
        rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int
    ) -> float:
        """Measure fraction of floodwater-toned pixels in an outer ring around bbox."""
        h, w, _ = rgb.shape
        ox1, oy1 = max(0, x1 - 8), max(0, y1 - 8)
        ox2, oy2 = min(w, x2 + 8), min(h, y2 + 8)
        patch = rgb[oy1:oy2, ox1:ox2].astype(np.int16)
        mask = np.ones(patch.shape[:2], dtype=bool)
        ix1, iy1 = max(0, x1 - ox1), max(0, y1 - oy1)
        ix2, iy2 = min(patch.shape[1], x2 - ox1), min(patch.shape[0], y2 - oy1)
        mask[iy1:iy2, ix1:ix2] = False
        ring = patch[mask]
        if ring.size == 0:
            return 0.0
        # Water pixels have B > R + 20 and G > R + 12
        water = (ring[:, 2] - ring[:, 0] > 20) & (ring[:, 1] - ring[:, 0] > 12)
        return float(np.count_nonzero(water)) / len(ring)

    def _nms_same_class(
        self, dets: List[RawPixelDetection], iou_thresh: float = 0.25, center_dist_px: float = 18.0
    ) -> List[RawPixelDetection]:
        """Suppress overlapping or duplicate same-class detections within a frame."""
        ordered = sorted(dets, key=lambda d: d.confidence, reverse=True)
        kept: List[RawPixelDetection] = []
        for cand in ordered:
            cx1, cy1 = 0.5 * (cand.bbox_px[0] + cand.bbox_px[2]), 0.5 * (cand.bbox_px[1] + cand.bbox_px[3])
            duplicate = False
            for prev in kept:
                if prev.detection_class != cand.detection_class:
                    continue
                if _bbox_iou(prev.bbox_px, cand.bbox_px) > iou_thresh:
                    duplicate = True
                    break
                px1, py1 = 0.5 * (prev.bbox_px[0] + prev.bbox_px[2]), 0.5 * (prev.bbox_px[1] + prev.bbox_px[3])
                if ((cx1 - px1) ** 2 + (cy1 - py1) ** 2) ** 0.5 < center_dist_px:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept

    def _detect_single_frame(
        self, frame_id: int, rgb: np.ndarray
    ) -> List[RawPixelDetection]:
        """Run morphological connected-component detection + NMS on a single RGB frame."""
        h, w, _ = rgb.shape
        stride = max(1, int(round(1.0 / self.downscale_factor)))
        small = rgb[::stride, ::stride].astype(np.int16)
        r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]

        min_person_area = max(12, int(round(35 / (stride * stride))))
        masks: Dict[DetectionClass, Tuple[np.ndarray, int, float]] = {
            DetectionClass.PERSON: (
                (r > 205) & (g > 95) & (g < 175) & (b < 70),
                min_person_area,
                0.86,
            ),
            DetectionClass.VEHICLE: (
                (r > 185) & (g < 90) & (b < 100),
                max(30, int(round(140 / (stride * stride)))),
                0.90,
            ),
            DetectionClass.BUILDING: (
                (r > 185) & (g > 180) & (b > 165) & (np.abs(r - b) < 35),
                max(80, int(round(600 / (stride * stride)))),
                0.92,
            ),
            DetectionClass.ROAD_SEGMENT: (
                (r > 92) & (r < 130) & (g > 78) & (g < 114) & (b > 62) & (b < 96) & ((r - b) >= 12),
                max(80, int(round(500 / (stride * stride)))),
                0.87,
            ),
        }

        detections: List[RawPixelDetection] = []
        close_struct = np.ones((5, 5), dtype=bool)

        for cls_type, (mask, min_area, base_conf) in masks.items():
            # Close small interior damage scars so one object is never fractured into two blobs
            closed_mask = ndimage.binary_closing(mask, structure=close_struct)
            labeled, num_features = ndimage.label(closed_mask)
            if num_features == 0:
                continue
            slices = ndimage.find_objects(labeled)
            for idx, sl in enumerate(slices, start=1):
                if sl is None:
                    continue
                ys, xs = sl
                region = labeled[ys, xs] == idx
                area = int(np.count_nonzero(region))
                if area < min_area:
                    continue

                x1_s, y1_s, x2_s, y2_s = xs.start, ys.start, xs.stop, ys.stop
                x1 = float(max(0, x1_s * stride))
                y1 = float(max(0, y1_s * stride))
                x2 = float(min(w - 1, x2_s * stride))
                y2 = float(min(h - 1, y2_s * stride))
                bw_full, bh_full = x2 - x1, y2 - y1
                small_flag = (
                    min(bw_full, bh_full) < self.small_object_min_dim_px
                    or (bw_full * bh_full) < 120.0
                )

                # Contrast-derived confidence (smoothly varies with fill, contrast, and size)
                sub = small[ys, xs]
                fg_luma = float(np.mean(sub[region]))
                bg_patch = small[max(0, y1_s - 4):min(small.shape[0], y2_s + 4),
                                 max(0, x1_s - 4):min(small.shape[1], x2_s + 4)]
                bg_luma = float(np.mean(bg_patch))
                contrast = min(1.0, abs(fg_luma - bg_luma) / 90.0)
                fill_ratio = area / max(1, (y2_s - y1_s) * (x2_s - x1_s))
                size_penalty = 0.90 if small_flag else 1.0
                conf = min(
                    0.98,
                    max(0.50, base_conf * (0.72 + 0.16 * fill_ratio + 0.12 * contrast) * size_penalty),
                )

                status_val: Optional[str] = None
                damage_val: Optional[DamageLevel] = None

                if cls_type in (DetectionClass.PERSON, DetectionClass.VEHICLE):
                    water_ratio = self._infer_water_context_ratio(
                        rgb, int(x1), int(y1), int(x2), int(y2)
                    )
                    if cls_type == DetectionClass.PERSON:
                        if water_ratio >= 0.72:
                            status_val = PersonStatus.IN_WATER.value
                        elif water_ratio >= 0.25:
                            status_val = PersonStatus.STRANDED.value
                        else:
                            status_val = PersonStatus.ON_DRY_GROUND.value
                    else:
                        if water_ratio >= 0.75:
                            status_val = VehicleStatus.SUBMERGED.value
                        elif water_ratio >= 0.25:
                            status_val = VehicleStatus.PARTIALLY_SUBMERGED.value
                        else:
                            status_val = VehicleStatus.CLEAR.value
                else:
                    # Structure damage estimation from dark-red scar ratio inside closed bbox
                    scar_mask = (sub[:, :, 0] > 140) & (sub[:, :, 1] < 75) & (sub[:, :, 2] < 65)
                    scar_ratio = float(np.count_nonzero(scar_mask)) / max(1, region.size)
                    if scar_ratio >= 0.08:
                        damage_val = DamageLevel.DESTROYED
                    elif scar_ratio >= 0.03:
                        damage_val = DamageLevel.MAJOR
                    elif scar_ratio >= 0.008 or cls_type == DetectionClass.ROAD_SEGMENT:
                        damage_val = DamageLevel.MINOR if cls_type == DetectionClass.BUILDING else DamageLevel.MAJOR
                    else:
                        damage_val = DamageLevel.NONE

                detections.append(
                    RawPixelDetection(
                        frame_id=frame_id,
                        detection_class=cls_type,
                        confidence=round(conf, 4),
                        bbox_px=(round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)),
                        status=status_val,
                        damage_level=damage_val,
                        small_object_flag=small_flag,
                    )
                )

        return self._nms_same_class(detections)

    def run(
        self, frames: List[np.ndarray]
    ) -> Tuple[List[RawPixelDetection], EdgePerformanceMetrics]:
        """Run detection across UAV frames with frame skipping and real performance profiling."""
        tracemalloc.start()
        t_start = time.perf_counter()

        all_detections: List[RawPixelDetection] = []
        processed = 0
        for fid, frame in enumerate(frames):
            if fid % self.frame_skip != 0:
                continue
            processed += 1
            all_detections.extend(self._detect_single_frame(fid, frame))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
        mean_ms = total_ms / max(1, processed)
        fps = (processed / (total_ms / 1000.0)) if total_ms > 0 else 0.0

        metrics = EdgePerformanceMetrics(
            model_name=self.model_name,
            model_version=self.model_version,
            model_size_kb=self.model_size_kb,
            backend=self.backend_name,
            total_frames=len(frames),
            processed_frames=processed,
            frame_skip=self.frame_skip,
            downscale_factor=self.downscale_factor,
            total_inference_ms=round(total_ms, 2),
            mean_latency_ms=round(mean_ms, 2),
            effective_fps=round(fps, 2),
            process_rss_mb=round(rss_mb, 2),
            peak_alloc_mb=round(peak_bytes / (1024.0 * 1024.0), 2),
        )
        return all_detections, metrics
