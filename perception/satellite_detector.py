"""Multisource satellite flood detection (Sentinel-1 SAR primary under monsoon cloud + urban SAR limits)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy import ndimage

from disaster_response.georeferencing.transform import horizontal_distance_m


@dataclass
class SatelliteFloodResult:
    source_label: str
    bounds: Dict[str, float]
    sar_flood_mask: np.ndarray
    optical_flood_mask: np.ndarray
    fused_new_flood_mask: np.ndarray
    low_confidence_sar_mask: np.ndarray
    cloud_cover_fraction: float
    flood_area_km2: float
    low_confidence_area_km2: float
    per_zone_flood_fraction: Dict[str, float]
    urban_sar_limits_note: str
    eval_iou_vs_truth: float | None = None


class SatelliteFloodDetector:
    """Primary Sentinel-1 SAR change detection with monsoon cloud-aware Sentinel-2 cross-check."""

    def __init__(
        self,
        sar_water_threshold_db: float = -15.0,
        sar_drop_threshold_db: float = -4.0,
        ndwi_post_threshold: float = 0.20,
        ndwi_change_threshold: float = 0.18,
    ) -> None:
        self.sar_water_threshold_db = sar_water_threshold_db
        self.sar_drop_threshold_db = sar_drop_threshold_db
        self.ndwi_post_threshold = ndwi_post_threshold
        self.ndwi_change_threshold = ndwi_change_threshold

    @staticmethod
    def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
        denom = green + nir
        return np.where(denom > 1e-6, (green - nir) / denom, 0.0)

    def detect(self, satellite: dict, zones: list[dict]) -> SatelliteFloodResult:
        sar_pre = satellite["sar_pre_db"]
        sar_post = satellite["sar_post_db"]
        s2_pre = satellite["s2_pre"]
        s2_post = satellite["s2_post"]
        cloud_mask = satellite.get("cloud_mask", np.zeros_like(sar_post, dtype=bool))

        # 1. Primary: Sentinel-1 SAR water thresholding + multi-temporal backscatter drop
        sar_change = sar_post - sar_pre
        sar_new_flood = (sar_post < self.sar_water_threshold_db) & (
            sar_change < self.sar_drop_threshold_db
        )

        # 2. Secondary (cloud-free pixels only): Sentinel-2 Optical NDWI change
        ndwi_pre = self.compute_ndwi(s2_pre["green"], s2_pre["nir"])
        ndwi_post = self.compute_ndwi(s2_post["green"], s2_post["nir"])
        delta_ndwi = ndwi_post - ndwi_pre
        optical_new_flood = (~cloud_mask) & (ndwi_post > self.ndwi_post_threshold) & (
            delta_ndwi > self.ndwi_change_threshold
        )

        # 3. Urban SAR limitations detection:
        #    (a) Radar shadow: SAR dark drop in cloud-free pixels NOT confirmed by optical NDWI
        radar_shadow_suspected = (~cloud_mask) & sar_new_flood & (~optical_new_flood)
        #    (b) Urban double-bounce: bright backscatter (> -6 dB) adjacent to flooded pixels
        dilated_flood = ndimage.binary_dilation(sar_new_flood, structure=np.ones((3, 3)))
        double_bounce_suspected = (sar_post > -6.0) & dilated_flood & (
            optical_new_flood | cloud_mask
        )
        low_conf_sar = radar_shadow_suspected | double_bounce_suspected

        # Under cloud, trust SAR; in cloud-free areas, remove likely radar shadows & retain optical-confirmed water
        fused = np.where(
            cloud_mask,
            sar_new_flood,
            (sar_new_flood & optical_new_flood) | (optical_new_flood & (sar_post > -6.5)),
        )
        fused = ndimage.binary_opening(fused, structure=np.ones((2, 2)))
        fused = ndimage.binary_closing(fused, structure=np.ones((2, 2)))

        bounds = satellite["bounds"]
        h, w = fused.shape
        height_m = horizontal_distance_m(
            bounds["lat_min"], bounds["lon_min"], bounds["lat_max"], bounds["lon_min"]
        )
        width_m = horizontal_distance_m(
            bounds["lat_min"], bounds["lon_min"], bounds["lat_min"], bounds["lon_max"]
        )
        pixel_area_km2 = (height_m / h) * (width_m / w) / 1_000_000.0
        flood_area_km2 = float(np.count_nonzero(fused)) * pixel_area_km2
        low_conf_area_km2 = float(np.count_nonzero(low_conf_sar)) * pixel_area_km2

        lats = np.linspace(bounds["lat_max"], bounds["lat_min"], h)
        lons = np.linspace(bounds["lon_min"], bounds["lon_max"], w)
        lon_grid, lat_grid = np.meshgrid(lons, lats)

        per_zone_frac: Dict[str, float] = {}
        for z in zones:
            d_lat_m = (lat_grid - z["centroid_lat"]) * 111_000.0
            d_lon_m = (lon_grid - z["centroid_lon"]) * 108_400.0
            in_zone = np.hypot(d_lat_m, d_lon_m) <= z["radius_m"]
            total_px = int(np.count_nonzero(in_zone))
            flooded_px = int(np.count_nonzero(fused & in_zone))
            per_zone_frac[z["zone_id"]] = round(flooded_px / max(1, total_px), 4)

        iou = None
        if "true_new_flood_mask" in satellite:
            truth = satellite["true_new_flood_mask"]
            inter = np.count_nonzero(fused & truth)
            union = np.count_nonzero(fused | truth)
            iou = round(float(inter) / max(1, int(union)), 4)

        return SatelliteFloodResult(
            source_label=satellite["source_label"],
            bounds=bounds,
            sar_flood_mask=sar_new_flood,
            optical_flood_mask=optical_new_flood,
            fused_new_flood_mask=fused,
            low_confidence_sar_mask=low_conf_sar,
            cloud_cover_fraction=round(float(np.mean(cloud_mask)), 4),
            flood_area_km2=round(flood_area_km2, 4),
            low_confidence_area_km2=round(low_conf_area_km2, 4),
            per_zone_flood_fraction=per_zone_frac,
            urban_sar_limits_note=(
                "Urban C-band SAR suffers from building wall double-bounce (bright backscatter hiding "
                "floodwater in dense wards) and flyover/high-rise radar shadow (dark false positives); "
                "marked low-confidence areas for UAV cross-verification."
            ),
            eval_iou_vs_truth=iou,
        )
