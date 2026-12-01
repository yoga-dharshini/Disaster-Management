"""UAV attitude rotation, ray-ground/DEM intersection, and UTM Zone 44N (EPSG:32644) <-> WGS84 transforms."""

from __future__ import annotations

import math
from typing import Callable, List, Literal, Optional, Tuple

import numpy as np

from disaster_response.georeferencing.camera import normalized_to_pixel, pixel_to_camera_ray
from disaster_response.schemas.models import CameraIntrinsics, FrameTelemetry, NavSource

# WGS84 ellipsoid & UTM Zone 44N (EPSG:32644) constants for Chennai (central meridian 81E)
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_EP2 = WGS84_E2 / (1.0 - WGS84_E2)
UTM44N_LON0_DEG = 81.0
UTM_K0 = 0.9996
UTM_FE = 500000.0
UTM_FN = 0.0

_R_BODY_CAM = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# Simulated 1-sigma UERE (m) per positioning mode (used only when real receiver error is absent)
_SIM_UERE_M = {
    NavSource.NAVIC: 1.6,
    NavSource.NAVIC_GPS: 1.1,
    NavSource.MULTI_GNSS: 1.4,
    NavSource.GPS: 2.0,
}


class RayHorizonError(ValueError):
    """Raised when a camera ray points at or above the horizon and cannot intersect the ground."""


def _meridional_arc_m(lat_rad: float) -> float:
    e2 = WGS84_E2
    e4 = e2 * e2
    e6 = e4 * e2
    return WGS84_A * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat_rad
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * math.sin(2.0 * lat_rad)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * math.sin(4.0 * lat_rad)
        - (35.0 * e6 / 3072.0) * math.sin(6.0 * lat_rad)
    )


def latlon_to_utm44n(lat_deg: float, lon_deg: float) -> Tuple[float, float]:
    """Convert WGS84 (EPSG:4326) lat/lon to UTM Zone 44N (EPSG:32644) Easting, Northing (m)."""
    if not (0.0 <= lat_deg <= 84.0 and 78.0 <= lon_deg <= 84.0):
        raise ValueError(
            f"Coordinate ({lat_deg}, {lon_deg}) is outside the UTM Zone 44N area of use."
        )
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    lam0 = math.radians(UTM44N_LON0_DEG)

    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    tan_p = math.tan(phi)

    n_rad = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_p * sin_p)
    t_val = tan_p * tan_p
    c_val = WGS84_EP2 * cos_p * cos_p
    a_val = cos_p * (lam - lam0)
    m_arc = _meridional_arc_m(phi)

    easting = UTM_FE + UTM_K0 * n_rad * (
        a_val
        + (1.0 - t_val + c_val) * (a_val ** 3) / 6.0
        + (5.0 - 18.0 * t_val + t_val * t_val + 72.0 * c_val - 58.0 * WGS84_EP2)
        * (a_val ** 5)
        / 120.0
    )
    northing = UTM_FN + UTM_K0 * (
        m_arc
        + n_rad
        * tan_p
        * (
            (a_val * a_val) / 2.0
            + (5.0 - t_val + 9.0 * c_val + 4.0 * c_val * c_val) * (a_val ** 4) / 24.0
            + (61.0 - 58.0 * t_val + t_val * t_val + 600.0 * c_val - 330.0 * WGS84_EP2)
            * (a_val ** 6)
            / 720.0
        )
    )
    return easting, northing


def utm44n_to_latlon(easting_m: float, northing_m: float) -> Tuple[float, float]:
    """Convert UTM Zone 44N (EPSG:32644) Easting, Northing (m) to WGS84 (EPSG:4326) lat/lon."""
    x = easting_m - UTM_FE
    y = northing_m - UTM_FN

    e1 = (1.0 - math.sqrt(1.0 - WGS84_E2)) / (1.0 + math.sqrt(1.0 - WGS84_E2))
    m_arc = y / UTM_K0
    mu = m_arc / (
        WGS84_A
        * (1.0 - WGS84_E2 / 4.0 - 3.0 * (WGS84_E2 ** 2) / 64.0 - 5.0 * (WGS84_E2 ** 3) / 256.0)
    )

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * (e1 ** 3) / 32.0) * math.sin(2.0 * mu)
        + (21.0 * (e1 ** 2) / 16.0 - 55.0 * (e1 ** 4) / 32.0) * math.sin(4.0 * mu)
        + (151.0 * (e1 ** 3) / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * (e1 ** 4) / 512.0) * math.sin(8.0 * mu)
    )

    sin_p1 = math.sin(phi1)
    cos_p1 = math.cos(phi1)
    tan_p1 = math.tan(phi1)

    c1 = WGS84_EP2 * cos_p1 * cos_p1
    t1 = tan_p1 * tan_p1
    n1 = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_p1 * sin_p1)
    r1 = WGS84_A * (1.0 - WGS84_E2) / ((1.0 - WGS84_E2 * sin_p1 * sin_p1) ** 1.5)
    d = x / (n1 * UTM_K0)

    lat_rad = phi1 - (n1 * tan_p1 / r1) * (
        (d * d) / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 * c1 - 9.0 * WGS84_EP2) * (d ** 4) / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 * t1 - 252.0 * WGS84_EP2 - 3.0 * c1 * c1)
        * (d ** 6)
        / 720.0
    )
    lon_rad = math.radians(UTM44N_LON0_DEG) + (
        d
        - (1.0 + 2.0 * t1 + c1) * (d ** 3) / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 * c1 + 8.0 * WGS84_EP2 + 24.0 * t1 * t1)
        * (d ** 5)
        / 120.0
    ) / cos_p1

    return math.degrees(lat_rad), math.degrees(lon_rad)


def _utm44n_point_scale(lat_deg: float, lon_deg: float) -> float:
    """Local UTM grid scale factor k near Chennai (~0.9996)."""
    phi = math.radians(lat_deg)
    d_lam = math.radians(lon_deg - UTM44N_LON0_DEG)
    cos_p = math.cos(phi)
    return UTM_K0 * (1.0 + 0.5 * (cos_p * d_lam) ** 2 * (1.0 + WGS84_EP2 * cos_p * cos_p))


def wgs84_radii_of_curvature(lat_deg: float) -> Tuple[float, float]:
    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    denom = 1.0 - WGS84_E2 * sin_lat * sin_lat
    sqrt_denom = math.sqrt(denom)
    r_n = WGS84_A / sqrt_denom
    r_m = WGS84_A * (1.0 - WGS84_E2) / (denom * sqrt_denom)
    return r_m, r_n


def enu_to_latlon(
    d_east_m: float, d_north_m: float, ref_lat: float, ref_lon: float
) -> Tuple[float, float]:
    """Convert local true-ENU offsets to WGS84; UTM is reserved for metric distance calculations."""
    d_lat_rad = 0.0
    for _ in range(3):
        mid_lat = ref_lat + math.degrees(d_lat_rad) / 2.0
        r_meridional, _ = wgs84_radii_of_curvature(mid_lat)
        d_lat_rad = d_north_m / r_meridional
    lat = ref_lat + math.degrees(d_lat_rad)

    mid_lat_rad = math.radians(0.5 * (ref_lat + lat))
    _, r_prime_vertical = wgs84_radii_of_curvature(math.degrees(mid_lat_rad))
    east_scale = r_prime_vertical * math.cos(mid_lat_rad)
    if abs(east_scale) < 1e-9:
        raise ValueError("Eastward ENU offset is undefined at the poles.")
    lon = ref_lon + math.degrees(d_east_m / east_scale)
    return lat, lon


def latlon_to_enu(
    lat: float, lon: float, ref_lat: float, ref_lon: float
) -> Tuple[float, float]:
    """Convert nearby WGS84 coordinates to local true-ENU offsets in meters."""
    mid_lat = 0.5 * (lat + ref_lat)
    r_meridional, r_prime_vertical = wgs84_radii_of_curvature(mid_lat)
    d_north = math.radians(lat - ref_lat) * r_meridional
    d_east = (
        math.radians(lon - ref_lon)
        * r_prime_vertical
        * math.cos(math.radians(mid_lat))
    )
    return d_east, d_north


def horizontal_distance_m(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Compute horizontal ground distance in meters via UTM Zone 44N (EPSG:32644)."""
    e1, n1 = latlon_to_utm44n(lat1, lon1)
    e2, n2 = latlon_to_utm44n(lat2, lon2)
    scale = _utm44n_point_scale(0.5 * (lat1 + lat2), 0.5 * (lon1 + lon2))
    return math.hypot(e2 - e1, n2 - n1) / scale


def camera_to_ned_rotation(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Compute 3x3 rotation matrix R_ned_cam mapping camera vectors to NED vectors."""
    psi = math.radians(yaw_deg)
    theta = math.radians(pitch_deg)
    phi = math.radians(roll_deg)

    c_psi, s_psi = math.cos(psi), math.sin(psi)
    c_th, s_th = math.cos(theta), math.sin(theta)
    c_phi, s_phi = math.cos(phi), math.sin(phi)

    r_z = np.array(
        [[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    r_y = np.array(
        [[c_th, 0.0, s_th], [0.0, 1.0, 0.0], [-s_th, 0.0, c_th]], dtype=np.float64
    )
    r_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, c_phi, -s_phi], [0.0, s_phi, c_phi]], dtype=np.float64
    )
    return (r_z @ r_y @ r_x) @ _R_BODY_CAM


def georeference_pixel(
    u: float,
    v: float,
    telemetry: FrameTelemetry,
    intrinsics: CameraIntrinsics,
    dem_sampler: Optional[Callable[[float, float], float]] = None,
    dem_iters: int = 5,
) -> Tuple[float, float, float]:
    """Project an image pixel (u, v) to WGS84 (lat, lon, ground_elevation_m) using UTM 44N."""
    ray_cam = pixel_to_camera_ray(u, v, intrinsics)
    r_ned_cam = camera_to_ned_rotation(
        telemetry.yaw_deg, telemetry.pitch_deg, telemetry.roll_deg
    )
    ray_ned = r_ned_cam @ ray_cam
    v_n, v_e, v_d = float(ray_ned[0]), float(ray_ned[1]), float(ray_ned[2])

    if v_d <= 1e-4:
        raise RayHorizonError(
            f"Ray for pixel ({u:.1f}, {v:.1f}) does not point downward (v_D={v_d:.5f})."
        )

    ground_elev = telemetry.ground_elevation_m
    lat, lon = telemetry.lat, telemetry.lon

    iters = dem_iters if dem_sampler is not None else 1
    for _ in range(iters):
        alt_agl = telemetry.altitude_m - ground_elev
        if alt_agl <= 0.0:
            raise ValueError(
                f"UAV altitude ({telemetry.altitude_m} m) must exceed ground elevation ({ground_elev} m)."
            )
        t = alt_agl / v_d
        d_north = t * v_n
        d_east = t * v_e
        lat, lon = enu_to_latlon(d_east, d_north, telemetry.lat, telemetry.lon)
        if dem_sampler is not None:
            new_elev = float(dem_sampler(lat, lon))
            if abs(new_elev - ground_elev) < 0.01:
                ground_elev = new_elev
                break
            ground_elev = new_elev

    return lat, lon, ground_elev


def georeference_bbox(
    bbox_px: Tuple[float, float, float, float],
    telemetry: FrameTelemetry,
    intrinsics: CameraIntrinsics,
    anchor: Literal["bottom_center", "center"] = "bottom_center",
    dem_sampler: Optional[Callable[[float, float], float]] = None,
) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox_px
    u = 0.5 * (x1 + x2)
    v = y2 if anchor == "bottom_center" else 0.5 * (y1 + y2)
    lat, lon, _ = georeference_pixel(u, v, telemetry, intrinsics, dem_sampler=dem_sampler)
    return lat, lon


def georeference_frame_footprint(
    telemetry: FrameTelemetry,
    intrinsics: CameraIntrinsics,
    dem_sampler: Optional[Callable[[float, float], float]] = None,
) -> Optional[List[Tuple[float, float]]]:
    w = float(intrinsics.image_width)
    h = float(intrinsics.image_height)
    corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    try:
        return [
            georeference_pixel(u, v, telemetry, intrinsics, dem_sampler=dem_sampler)[:2]
            for u, v in corners
        ]
    except RayHorizonError:
        return None


def project_ground_to_pixel(
    lat: float,
    lon: float,
    ground_elevation_m: float,
    telemetry: FrameTelemetry,
    intrinsics: CameraIntrinsics,
) -> Optional[Tuple[float, float]]:
    d_east, d_north = latlon_to_enu(lat, lon, telemetry.lat, telemetry.lon)
    d_down = telemetry.altitude_m - ground_elevation_m
    vec_ned = np.array([d_north, d_east, d_down], dtype=np.float64)

    r_ned_cam = camera_to_ned_rotation(
        telemetry.yaw_deg, telemetry.pitch_deg, telemetry.roll_deg
    )
    vec_cam = r_ned_cam.T @ vec_ned
    if vec_cam[2] <= 1e-6:
        return None

    x_u = float(vec_cam[0] / vec_cam[2])
    y_u = float(vec_cam[1] / vec_cam[2])
    return normalized_to_pixel(x_u, y_u, intrinsics)


def estimate_position_uncertainty_m(
    u: float,
    v: float,
    telemetry: FrameTelemetry,
    intrinsics: CameraIntrinsics,
    attitude_sigma_deg: float = 0.5,
    altitude_sigma_m: float = 0.8,
    pixel_sigma_px: float = 1.5,
) -> Tuple[float, float]:
    """Estimate 1-sigma horizontal position error (m) and GSD (cm/px) from fix HDOP/nav_source, attitude, altitude, and GSD."""
    ray_cam = pixel_to_camera_ray(u, v, intrinsics)
    r_ned_cam = camera_to_ned_rotation(
        telemetry.yaw_deg, telemetry.pitch_deg, telemetry.roll_deg
    )
    ray_ned = r_ned_cam @ ray_cam
    v_d = float(ray_ned[2])
    if v_d <= 1e-4:
        raise RayHorizonError(f"Ray for pixel ({u:.1f}, {v:.1f}) does not point downward.")

    alt_agl = max(1.0, telemetry.altitude_m - telemetry.ground_elevation_m)
    slant_range_m = alt_agl / v_d
    cos_off_nadir = min(1.0, max(1e-4, v_d))
    tan_off_nadir = math.sqrt(max(0.0, 1.0 - cos_off_nadir * cos_off_nadir)) / cos_off_nadir

    f_mean_px = 0.5 * (intrinsics.fx + intrinsics.fy)
    gsd_m = slant_range_m / f_mean_px

    base_uere = _SIM_UERE_M.get(telemetry.nav_source, 1.6)
    if telemetry.fix_quality >= 4:  # RTK / precision
        base_uere *= 0.35
    elif telemetry.fix_quality == 2:  # GAGAN / SBAS / DGPS
        base_uere *= 0.85
    sigma_gnss_m = telemetry.hdop * base_uere

    sigma_att_m = slant_range_m * math.radians(attitude_sigma_deg) / cos_off_nadir
    sigma_alt_m = altitude_sigma_m * tan_off_nadir
    sigma_px_m = pixel_sigma_px * gsd_m

    total_sigma_m = math.sqrt(
        sigma_gnss_m ** 2 + sigma_att_m ** 2 + sigma_alt_m ** 2 + sigma_px_m ** 2
    )
    return round(total_sigma_m, 2), round(gsd_m * 100.0, 2)
