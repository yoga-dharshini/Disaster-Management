"""Unit tests for the UAV georeferencing module (pixel -> undistort -> ray -> lat/lon)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from disaster_response.georeferencing import (
    RayHorizonError,
    distort_normalized,
    enu_to_latlon,
    evaluate_georeferencing,
    georeference_bbox,
    georeference_frame_footprint,
    georeference_pixel,
    horizontal_distance_m,
    latlon_to_utm44n,
    normalized_to_pixel,
    project_ground_to_pixel,
    undistort_pixel,
)
from disaster_response.schemas.models import (
    CameraIntrinsics,
    FrameTelemetry,
    GroundControlPoint,
)


def _sample_intrinsics(with_distortion: bool = True) -> CameraIntrinsics:
    return CameraIntrinsics.from_sensor_specs(
        image_width=1920,
        image_height=1080,
        focal_length_mm=4.5,
        sensor_width_mm=6.4,
        k1=-0.12 if with_distortion else 0.0,
        k2=0.03 if with_distortion else 0.0,
        p1=0.0015 if with_distortion else 0.0,
        p2=-0.001 if with_distortion else 0.0,
    )


def _sample_telemetry(
    frame_id: int = 0,
    lat: float = 12.9785,  # Chennai flood demo region
    lon: float = 80.2215,
    altitude_m: float = 120.0,
    ground_elevation_m: float = 0.0,
    yaw_deg: float = 0.0,
    pitch_deg: float = -90.0,
    roll_deg: float = 0.0,
) -> FrameTelemetry:
    return FrameTelemetry(
        frame_id=frame_id,
        timestamp=datetime(2026, 7, 15, 8, 30, 0, tzinfo=timezone.utc),
        lat=lat,
        lon=lon,
        altitude_m=altitude_m,
        ground_elevation_m=ground_elevation_m,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
    )


def test_undistort_pixel_roundtrip() -> None:
    intr = _sample_intrinsics(with_distortion=True)
    for x_u, y_u in [(0.0, 0.0), (0.35, -0.22), (-0.5, 0.28), (0.6, 0.35)]:
        u, v = normalized_to_pixel(x_u, y_u, intr)
        rec_x, rec_y = undistort_pixel(u, v, intr)
        assert rec_x == pytest.approx(x_u, abs=1e-7)
        assert rec_y == pytest.approx(y_u, abs=1e-7)
        # Forward re-distortion matches original pixel
        x_d, y_d = distort_normalized(rec_x, rec_y, intr)
        assert intr.fx * x_d + intr.cx == pytest.approx(u, abs=1e-5)
        assert intr.fy * y_d + intr.cy == pytest.approx(v, abs=1e-5)


def test_utm44n_rejects_coordinates_outside_its_area_of_use() -> None:
    with pytest.raises(ValueError, match="outside the UTM Zone 44N area of use"):
        latlon_to_utm44n(26.1445, 91.7362)


def test_nadir_principal_point_projects_to_uav_gnss() -> None:
    intr = _sample_intrinsics(with_distortion=True)
    telem = _sample_telemetry(pitch_deg=-90.0, yaw_deg=42.0, roll_deg=0.0)
    lat, lon, elev = georeference_pixel(intr.cx, intr.cy, telem, intr)
    assert elev == pytest.approx(0.0)
    assert horizontal_distance_m(lat, lon, telem.lat, telem.lon) < 1e-4


def test_nadir_orientation_cardinal_directions() -> None:
    intr = _sample_intrinsics(with_distortion=False)
    alt = 100.0

    # yaw=0 (facing North): top of image (v < cy) is North, right of image (u > cx) is East
    telem_n = _sample_telemetry(altitude_m=alt, yaw_deg=0.0, pitch_deg=-90.0)
    lat_top, lon_top, _ = georeference_pixel(intr.cx, intr.cy - 200.0, telem_n, intr)
    assert lat_top > telem_n.lat
    assert abs(lon_top - telem_n.lon) < 1e-8

    lat_right, lon_right, _ = georeference_pixel(intr.cx + 200.0, intr.cy, telem_n, intr)
    assert lon_right > telem_n.lon
    assert abs(lat_right - telem_n.lat) < 1e-8
    expected_offset_m = alt * (200.0 / intr.fx)
    assert horizontal_distance_m(telem_n.lat, telem_n.lon, lat_right, lon_right) == pytest.approx(
        expected_offset_m, rel=1e-4
    )

    # yaw=90 (facing East): top of image (v < cy) is East
    telem_e = _sample_telemetry(altitude_m=alt, yaw_deg=90.0, pitch_deg=-90.0)
    lat_e_top, lon_e_top, _ = georeference_pixel(intr.cx, intr.cy - 200.0, telem_e, intr)
    assert lon_e_top > telem_e.lon
    assert abs(lat_e_top - telem_e.lat) < 1e-8


def test_oblique_distorted_camera_roundtrip() -> None:
    intr = _sample_intrinsics(with_distortion=True)
    telem = _sample_telemetry(
        altitude_m=150.0,
        ground_elevation_m=52.0,  # e.g., Brahmaputra valley ~52 m MSL
        yaw_deg=128.0,
        pitch_deg=-42.0,
        roll_deg=6.5,
    )
    # Place ground targets relative to UAV
    for d_e, d_n in [(40.0, -60.0), (85.0, -35.0), (15.0, -110.0)]:
        true_lat, true_lon = enu_to_latlon(d_e, d_n, telem.lat, telem.lon)
        px = project_ground_to_pixel(true_lat, true_lon, telem.ground_elevation_m, telem, intr)
        assert px is not None
        u, v = px
        pred_lat, pred_lon, pred_elev = georeference_pixel(u, v, telem, intr)
        assert pred_elev == pytest.approx(52.0)
        assert horizontal_distance_m(pred_lat, pred_lon, true_lat, true_lon) < 0.01


def test_dem_terrain_intersection() -> None:
    intr = _sample_intrinsics(with_distortion=False)
    telem = _sample_telemetry(altitude_m=200.0, ground_elevation_m=0.0, yaw_deg=90.0, pitch_deg=-45.0)

    # Sloped terrain rising to the East from 50 m
    def sloped_dem(lat: float, lon: float) -> float:
        d_e = (lon - telem.lon) * 108_400.0  # approx m/deg longitude near Chennai
        return 50.0 + 0.05 * d_e

    pred_lat, pred_lon, pred_elev = georeference_pixel(
        intr.cx + 150.0, intr.cy - 80.0, telem, intr, dem_sampler=sloped_dem
    )
    assert pred_elev == pytest.approx(sloped_dem(pred_lat, pred_lon), abs=0.05)


def test_above_horizon_ray_raises() -> None:
    intr = _sample_intrinsics(with_distortion=False)
    telem = _sample_telemetry(pitch_deg=0.0, yaw_deg=0.0)  # level forward
    with pytest.raises(RayHorizonError):
        georeference_pixel(intr.cx, 100.0, telem, intr)  # top half looks above horizon


def test_bbox_and_footprint_helpers() -> None:
    intr = _sample_intrinsics(with_distortion=True)
    telem = _sample_telemetry(altitude_m=100.0, pitch_deg=-60.0, yaw_deg=20.0)
    footprint = georeference_frame_footprint(telem, intr)
    assert footprint is not None and len(footprint) == 4

    lat_b, lon_b = georeference_bbox((900.0, 480.0, 960.0, 560.0), telem, intr, anchor="bottom_center")
    lat_p, lon_p, _ = georeference_pixel(930.0, 560.0, telem, intr)
    assert horizontal_distance_m(lat_b, lon_b, lat_p, lon_p) < 1e-4


def test_gcp_evaluation_meets_10m_target_under_realistic_sensor_noise() -> None:
    """Simulate realistic UAV RTK/GNSS (+/-1.5 m) & IMU (+/-0.6 deg) noise and verify <= 10 m target."""
    rng = np.random.default_rng(42)
    intr = _sample_intrinsics(with_distortion=True)

    true_telem = _sample_telemetry(
        frame_id=10,
        altitude_m=120.0,
        ground_elevation_m=50.0,
        yaw_deg=45.0,
        pitch_deg=-70.0,
        roll_deg=2.0,
    )

    # Create 8 Ground Control Points visible in the frame
    gcps = []
    for idx, (u, v) in enumerate(
        [
            (400, 300),
            (960, 300),
            (1500, 300),
            (500, 540),
            (1400, 540),
            (450, 820),
            (960, 820),
            (1480, 820),
        ]
    ):
        true_lat, true_lon, _ = georeference_pixel(float(u), float(v), true_telem, intr)
        gcps.append(
            GroundControlPoint(
                gcp_id=f"GCP-{idx+1}",
                frame_id=10,
                pixel_x=float(u) + float(rng.normal(0.0, 1.5)),  # 1.5 px detection jitter
                pixel_y=float(v) + float(rng.normal(0.0, 1.5)),
                true_lat=true_lat,
                true_lon=true_lon,
                true_elevation_m=50.0,
            )
        )

    # Perturb telemetry with realistic GNSS + attitude sensor noise
    d_lat_noise, d_lon_noise = enu_to_latlon(
        float(rng.normal(0.0, 1.2)), float(rng.normal(0.0, 1.2)), true_telem.lat, true_telem.lon
    )
    noisy_telem = true_telem.model_copy(
        update={
            "lat": d_lat_noise,
            "lon": d_lon_noise,
            "altitude_m": true_telem.altitude_m + float(rng.normal(0.0, 1.0)),
            "yaw_deg": true_telem.yaw_deg + float(rng.normal(0.0, 0.5)),
            "pitch_deg": true_telem.pitch_deg + float(rng.normal(0.0, 0.5)),
            "roll_deg": true_telem.roll_deg + float(rng.normal(0.0, 0.5)),
        }
    )

    summary = evaluate_georeferencing(gcps, {10: noisy_telem}, intr, target_threshold_m=10.0)
    assert summary.num_gcps == 8
    assert summary.passes_target is True
    assert summary.mean_error_m <= 10.0
