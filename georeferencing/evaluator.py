"""Ground-control point (GCP) accuracy evaluator split by nav_source vs <= 10 m target."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np

from disaster_response.georeferencing.transform import (
    georeference_pixel,
    horizontal_distance_m,
)
from disaster_response.schemas.models import (
    CameraIntrinsics,
    FrameTelemetry,
    GeorefEvaluationSummary,
    GroundControlPoint,
    NavSourceAccuracy,
)


def _compute_stats(errors: List[float], target_threshold_m: float) -> dict:
    arr = np.asarray(errors, dtype=np.float64)
    mean_err = float(np.mean(arr))
    return {
        "num_gcps": len(errors),
        "mean_error_m": round(mean_err, 4),
        "median_error_m": round(float(np.median(arr)), 4),
        "rmse_m": round(float(np.sqrt(np.mean(arr * arr))), 4),
        "p90_error_m": round(float(np.percentile(arr, 90)), 4),
        "p95_error_m": round(float(np.percentile(arr, 95)), 4),
        "max_error_m": round(float(np.max(arr)), 4),
        "passes_target": mean_err <= target_threshold_m,
    }


def evaluate_georeferencing(
    gcps: Iterable[GroundControlPoint],
    telemetry_by_frame: Dict[int, FrameTelemetry],
    intrinsics: CameraIntrinsics,
    dem_sampler: Optional[Callable[[float, float], float]] = None,
    target_threshold_m: float = 10.0,
) -> GeorefEvaluationSummary:
    """Evaluate predicted pixel -> (lat, lon) accuracy overall and split by nav_source."""
    per_gcp_errors: Dict[str, float] = {}
    errors: List[float] = []
    errors_by_nav: Dict[str, List[float]] = defaultdict(list)

    for gcp in gcps:
        if gcp.frame_id not in telemetry_by_frame:
            raise KeyError(f"Missing telemetry for frame_id={gcp.frame_id} (GCP {gcp.gcp_id})")
        telem = telemetry_by_frame[gcp.frame_id]
        if gcp.true_elevation_m is not None and dem_sampler is None:
            telem = telem.model_copy(update={"ground_elevation_m": gcp.true_elevation_m})

        pred_lat, pred_lon, _ = georeference_pixel(
            gcp.pixel_x, gcp.pixel_y, telem, intrinsics, dem_sampler=dem_sampler
        )
        err_m = horizontal_distance_m(pred_lat, pred_lon, gcp.true_lat, gcp.true_lon)
        per_gcp_errors[gcp.gcp_id] = round(err_m, 4)
        errors.append(err_m)
        ns = (gcp.nav_source or telem.nav_source).value
        errors_by_nav[ns].append(err_m)

    if not errors:
        raise ValueError("Cannot evaluate georeferencing on an empty GCP collection.")

    overall = _compute_stats(errors, target_threshold_m)
    by_nav_source: Dict[str, NavSourceAccuracy] = {}
    for ns, ns_errs in sorted(errors_by_nav.items()):
        s = _compute_stats(ns_errs, target_threshold_m)
        by_nav_source[ns] = NavSourceAccuracy(
            nav_source=ns,
            num_gcps=s["num_gcps"],
            mean_error_m=s["mean_error_m"],
            median_error_m=s["median_error_m"],
            rmse_m=s["rmse_m"],
            p90_error_m=s["p90_error_m"],
            max_error_m=s["max_error_m"],
            passes_target=s["passes_target"],
        )

    return GeorefEvaluationSummary(
        num_gcps=overall["num_gcps"],
        mean_error_m=overall["mean_error_m"],
        median_error_m=overall["median_error_m"],
        rmse_m=overall["rmse_m"],
        p90_error_m=overall["p90_error_m"],
        p95_error_m=overall["p95_error_m"],
        max_error_m=overall["max_error_m"],
        target_threshold_m=target_threshold_m,
        passes_target=overall["passes_target"],
        by_nav_source=by_nav_source,
        per_gcp_errors_m=per_gcp_errors,
    )
