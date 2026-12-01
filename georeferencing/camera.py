"""Camera intrinsics, Brown-Conrady distortion/undistortion, and ray generation."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from disaster_response.schemas.models import CameraIntrinsics


def distort_normalized(
    x_u: float, y_u: float, intrinsics: CameraIntrinsics
) -> Tuple[float, float]:
    """Apply forward Brown-Conrady radial + tangential distortion to normalized coords."""
    r2 = x_u * x_u + y_u * y_u
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + intrinsics.k1 * r2 + intrinsics.k2 * r4 + intrinsics.k3 * r6

    dx_tan = 2.0 * intrinsics.p1 * x_u * y_u + intrinsics.p2 * (r2 + 2.0 * x_u * x_u)
    dy_tan = intrinsics.p1 * (r2 + 2.0 * y_u * y_u) + 2.0 * intrinsics.p2 * x_u * y_u

    x_d = x_u * radial + dx_tan
    y_d = y_u * radial + dy_tan
    return x_d, y_d


def undistort_pixel(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    max_iters: int = 20,
    tol: float = 1e-10,
) -> Tuple[float, float]:
    """Invert Brown-Conrady distortion to recover normalized undistorted image plane coords (x_u, y_u).

    Uses damped fixed-point / Newton iteration on the forward distortion residual.
    """
    x_d = (u - intrinsics.cx) / intrinsics.fx
    y_d = (v - intrinsics.cy) / intrinsics.fy

    if (
        intrinsics.k1 == 0.0
        and intrinsics.k2 == 0.0
        and intrinsics.k3 == 0.0
        and intrinsics.p1 == 0.0
        and intrinsics.p2 == 0.0
    ):
        return float(x_d), float(y_d)

    x_u, y_u = x_d, y_d
    for _ in range(max_iters):
        fx_eval, fy_eval = distort_normalized(x_u, y_u, intrinsics)
        err_x = x_d - fx_eval
        err_y = y_d - fy_eval
        if err_x * err_x + err_y * err_y < tol * tol:
            break
        # Fixed-point update using radial factor + residual step
        r2 = x_u * x_u + y_u * y_u
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + intrinsics.k1 * r2 + intrinsics.k2 * r4 + intrinsics.k3 * r6
        dx_tan = 2.0 * intrinsics.p1 * x_u * y_u + intrinsics.p2 * (r2 + 2.0 * x_u * x_u)
        dy_tan = intrinsics.p1 * (r2 + 2.0 * y_u * y_u) + 2.0 * intrinsics.p2 * x_u * y_u
        x_next = (x_d - dx_tan) / radial
        y_next = (y_d - dy_tan) / radial
        if (x_next - x_u) ** 2 + (y_next - y_u) ** 2 < tol * tol:
            x_u, y_u = x_next, y_next
            break
        x_u, y_u = x_next, y_next

    return float(x_u), float(y_u)


def pixel_to_camera_ray(u: float, v: float, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Return unit direction vector [x, y, z] in OpenCV camera frame (+X right, +Y down, +Z forward)."""
    x_u, y_u = undistort_pixel(u, v, intrinsics)
    ray = np.array([x_u, y_u, 1.0], dtype=np.float64)
    return ray / np.linalg.norm(ray)


def normalized_to_pixel(
    x_u: float, y_u: float, intrinsics: CameraIntrinsics
) -> Tuple[float, float]:
    """Project undistorted normalized camera coordinates back to distorted pixel coordinates."""
    x_d, y_d = distort_normalized(x_u, y_u, intrinsics)
    u = intrinsics.fx * x_d + intrinsics.cx
    v = intrinsics.fy * y_d + intrinsics.cy
    return float(u), float(v)
