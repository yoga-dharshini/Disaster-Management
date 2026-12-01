"""Exporters for GeoJSON, CSV, evaluation reports, H.264 MP4 video, and map snapshots."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import contourpy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from disaster_response.perception.satellite_detector import SatelliteFloodResult
from disaster_response.schemas.models import (
    DataOrigin,
    DetectionClass,
    DetectionRecord,
    FrameTelemetry,
    GeorefEvaluationSummary,
    Recommendation,
    ZoneSummary,
)


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def export_detections_geojson(
    detections: List[DetectionRecord],
    path: Path,
    metadata: dict,
    unique_summary: dict,
) -> Path:
    features = [
        {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [round(d.lon, 7), round(d.lat, 7)],
            },
            "properties": d.to_flat_dict(),
        }
        for d in detections
    ]
    collection = {
        "type": "FeatureCollection",
        "metadata": metadata,
        "unique_objects_summary": {
            "total_detection_records": unique_summary["total_detection_records"],
            "total_unique_objects": unique_summary["total_unique_objects"],
            "unique_counts_by_class": unique_summary["unique_counts_by_class"],
        },
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, indent=2), encoding="utf-8")
    return path


def export_detections_csv(detections: List[DetectionRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "track_id",
        "mission_id",
        "class",
        "confidence",
        "status",
        "damage_level",
        "bbox_px",
        "lat",
        "lon",
        "pos_error_est_m",
        "gsd_cm",
        "small_object_flag",
        "timestamp",
        "timestamp_ist",
        "frame_id",
        "video_time_s",
        "zone_id",
        "nav_source",
        "navic_sats_used",
        "navic_fallback_triggered",
        "hdop",
        "source",
        "data_origin",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for d in detections:
            row = d.to_flat_dict()
            row["bbox_px"] = json.dumps(row["bbox_px"])
            writer.writerow(row)
    return path


def export_unique_objects_json(
    unique_summary: dict, path: Path, metadata: dict
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, **unique_summary}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _mask_to_geojson_polygons(
    mask: np.ndarray, bounds: dict, prefix: str, props: dict
) -> List[dict]:
    h, w = mask.shape
    padded = np.pad(mask.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
    cg = contourpy.contour_generator(z=padded)
    lines = cg.lines(0.5)
    features = []
    for idx, poly in enumerate(lines, start=1):
        if len(poly) < 4:
            continue
        ring = []
        for x_px, y_px in poly:
            c = np.clip(x_px - 1.0, 0.0, w - 1.0)
            r = np.clip(y_px - 1.0, 0.0, h - 1.0)
            lon = bounds["lon_min"] + (c / (w - 1.0)) * (bounds["lon_max"] - bounds["lon_min"])
            lat = bounds["lat_max"] - (r / (h - 1.0)) * (bounds["lat_max"] - bounds["lat_min"])
            ring.append([round(float(lon), 6), round(float(lat), 6)])
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        if len(ring) >= 4:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": {"polygon_id": f"{prefix}-{idx:03d}", **props},
                }
            )
    return features


def export_flood_extent_geojson(
    sat_result: SatelliteFloodResult, path: Path, metadata: dict
) -> Tuple[Path, dict]:
    flood_feats = _mask_to_geojson_polygons(
        sat_result.fused_new_flood_mask,
        sat_result.bounds,
        "FLOOD",
        {
            "layer": "flood_extent",
            "confidence": "high_sar_primary",
            "source": "satellite",
            "data_origin": metadata.get("data_origin", "synthetic"),
            "sensor_fusion": "Sentinel-1 SAR VV + Sentinel-2 NDWI (cloud-masked)",
        },
    )
    low_conf_feats = _mask_to_geojson_polygons(
        sat_result.low_confidence_sar_mask,
        sat_result.bounds,
        "SAR-LOWCONF",
        {
            "layer": "urban_sar_low_confidence",
            "confidence": "low_urban_sar_double_bounce_or_shadow",
            "source": "satellite",
            "data_origin": metadata.get("data_origin", "synthetic"),
        },
    )
    collection = {
        "type": "FeatureCollection",
        "metadata": {
            **metadata,
            "flood_area_km2": sat_result.flood_area_km2,
            "low_confidence_area_km2": sat_result.low_confidence_area_km2,
            "cloud_cover_fraction": sat_result.cloud_cover_fraction,
            "urban_sar_limits_note": sat_result.urban_sar_limits_note,
            "eval_iou_vs_truth": sat_result.eval_iou_vs_truth,
        },
        "features": flood_feats + low_conf_feats,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, indent=2), encoding="utf-8")
    return path, collection


def export_zones_geojson(
    zones: List[dict],
    ranked_zones: List[ZoneSummary],
    recommendations: List[Recommendation],
    path: Path,
    metadata: dict,
) -> Tuple[Path, dict]:
    summary_by_id = {z.zone_id: z for z in ranked_zones}
    rank_by_id = {r.zone_id: r.priority_rank for r in recommendations}
    features = []
    for z in zones:
        zid = z["zone_id"]
        zs = summary_by_id[zid]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [z["polygon"]]},
                "properties": {
                    "zone_id": zid,
                    "name": zs.name,
                    "gcc_zone": z.get("gcc_zone", "approximate"),
                    "boundary_note": z.get("boundary_note", "approximate"),
                    "osm_reference": z.get("osm_reference"),
                    "priority_rank": rank_by_id.get(zid),
                    "flood_fraction": zs.flood_fraction,
                    "unique_objects_count": zs.unique_objects_count,
                    "counts_by_class": zs.counts_by_class,
                    "people_detected": zs.people_detected,
                    "people_in_water": zs.people_in_water,
                    "people_stranded": zs.people_stranded,
                    "estimated_population_at_risk": zs.estimated_population_at_risk,
                    "damaged_buildings": zs.damaged_buildings,
                    "damaged_roads": zs.damaged_roads,
                    "severity_score": zs.severity_score,
                    "inaccessibility_score": zs.inaccessibility_score,
                    "critical_facility_exposure": zs.critical_facility_exposure,
                    "accessible_routes_available": zs.accessible_routes_available,
                    "data_origin": metadata.get("data_origin", "synthetic"),
                },
            }
        )
    collection = {"type": "FeatureCollection", "metadata": metadata, "features": features}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, indent=2), encoding="utf-8")
    return path, collection


def export_recommendations_json(
    recommendations: List[Recommendation], path: Path, metadata: dict
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "recommendations": [r.model_dump(by_alias=True) for r in recommendations],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def export_evaluation_report(
    gcp_eval: GeorefEvaluationSummary,
    detections: List[DetectionRecord],
    unique_summary: dict,
    flight_report: dict,
    edge_metrics_dict: dict,
    sat_summary: dict,
    video_exports: dict,
    metadata: dict,
    json_path: Path,
    md_path: Path,
    map_exports: Optional[dict] = None,
) -> Tuple[Path, Path]:
    gsds = [d.gsd_cm for d in detections] or [0.0]
    errs = [d.pos_error_est_m for d in detections] or [0.0]
    small_cnt = sum(1 for d in detections if d.small_object_flag)

    report = {
        "metadata": metadata,
        "georeferencing_accuracy": gcp_eval.model_dump(),
        "uncertainty_and_gsd": {
            "mean_gsd_cm": round(float(np.mean(gsds)), 2),
            "min_gsd_cm": round(float(np.min(gsds)), 2),
            "max_gsd_cm": round(float(np.max(gsds)), 2),
            "mean_pos_error_est_m": round(float(np.mean(errs)), 2),
            "small_object_detections": small_cnt,
            "small_object_threshold_px": "< 12 px min dimension or < 120 px^2",
        },
        "tracking_summary": {
            "total_detection_records": unique_summary["total_detection_records"],
            "total_unique_objects": unique_summary["total_unique_objects"],
            "unique_counts_by_class": unique_summary["unique_counts_by_class"],
        },
        "flight_plausibility": flight_report,
        "satellite_evaluation": sat_summary,
        "edge_budget": edge_metrics_dict,
        "video_exports": video_exports,
        "map_exports": map_exports or {},
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    nav_rows = "\n".join(
        f"| `{ns}` | {acc.num_gcps} | {acc.mean_error_m:.2f} | {acc.median_error_m:.2f} | "
        f"{acc.rmse_m:.2f} | {acc.p90_error_m:.2f} | {'PASS' if acc.passes_target else 'FAIL'} |"
        for ns, acc in gcp_eval.by_nav_source.items()
    )

    md_lines = [
        "# Evaluation Report — AEGIS-DMSP (Chennai Flood Demo)",
        "",
        f"> **Data Origin:** `{metadata.get('data_origin', 'synthetic')}` — {gcp_eval.simulation_note}",
        "",
        "## 1. Georeferencing Accuracy (Simulated GCPs vs 10 m Target)",
        f"- **Overall N (GCPs):** {gcp_eval.num_gcps} | **Mean:** {gcp_eval.mean_error_m:.3f} m | "
        f"**Median:** {gcp_eval.median_error_m:.3f} m | **RMSE:** {gcp_eval.rmse_m:.3f} m | "
        f"**P90:** {gcp_eval.p90_error_m:.3f} m | **Target <= 10 m:** {'PASS' if gcp_eval.passes_target else 'FAIL'}",
        "",
        "| `nav_source` | N | Mean (m) | Median (m) | RMSE (m) | P90 (m) | <= 10 m |",
        "|---|---:|---:|---:|---:|---:|---|",
        nav_rows,
        "",
        "## 2. GSD, Uncertainty & Small-Object Reliability",
        f"- **Mean GSD:** {report['uncertainty_and_gsd']['mean_gsd_cm']} cm/px",
        f"- **Mean Estimated Per-Detection Error (`pos_error_est_m`):** {report['uncertainty_and_gsd']['mean_pos_error_est_m']} m",
        f"- **Small-Object Flagged Detections:** {small_cnt} / {len(detections)}",
        "",
        "## 3. Flight Plausibility & Tracking",
        f"- **Sorties (Missions):** {flight_report['num_missions']} | **Max Intra-Mission Speed:** {flight_report['max_intra_mission_speed_mps']} m/s (<= 20 m/s: {flight_report['all_missions_plausible']})",
        f"- **Unique Tracked Objects:** {unique_summary['total_unique_objects']} across {unique_summary['total_detection_records']} records ({unique_summary['unique_counts_by_class']})",
        "",
        "## 4. Edge Budget",
        f"- **Detector implementation:** {edge_metrics_dict['model_name']} v{edge_metrics_dict['model_version']} ({edge_metrics_dict['model_size_kb']} KB; heuristic demo, not a trained model)",
        f"- **Throughput / Latency:** {edge_metrics_dict['effective_fps']} FPS ({edge_metrics_dict['mean_latency_ms']} ms/frame) | **RSS:** {edge_metrics_dict['process_rss_mb']} MB",
        "",
        "## 5. Video & Map Exports",
        f"- **MP4 (H.264):** {video_exports.get('mp4_status')}",
        "- **Web app:** FastAPI same-origin UI with locally served Leaflet assets",
        f"- **Map snapshot PNG:** {(map_exports or {}).get('snapshot_path', 'not generated')}",
        "",
        "All scenario imagery, detections, boundary AOIs, facility locations, and GNSS error values are synthetic. "
        "Synthetic accuracy results are not field performance.",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path


def render_annotated_frames(
    frames: List[np.ndarray],
    detections: List[DetectionRecord],
    telemetry: Dict[int, FrameTelemetry],
    data_origin: DataOrigin = DataOrigin.SYNTHETIC,
    fps: float = 2.0,
) -> Tuple[List[Image.Image], Dict[int, List[Tuple[int, int, int, int]]]]:
    """Render class-colored boxes, collision-free short labels, NavIC+IST HUD, and SYNTHETIC DEMO watermark."""
    by_frame: Dict[int, List[DetectionRecord]] = {}
    for d in detections:
        by_frame.setdefault(d.frame_id, []).append(d)

    class_colors = {
        DetectionClass.PERSON: (251, 146, 60),        # Orange
        DetectionClass.VEHICLE: (56, 189, 248),       # Cyan
        DetectionClass.BUILDING: (192, 132, 252),     # Violet
        DetectionClass.ROAD_SEGMENT: (248, 113, 113), # Coral red
    }

    annotated: List[Image.Image] = []
    placed_labels_by_frame: Dict[int, List[Tuple[int, int, int, int]]] = {}

    for fid, frame in enumerate(frames):
        img = Image.fromarray(frame).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size
        telem = telemetry.get(fid)

        hud_rect = (0, 0, w, 32)
        wm_rect = (w - 175, h - 32, w, h) if data_origin == DataOrigin.SYNTHETIC else (0, 0, 0, 0)
        occupied: List[Tuple[int, int, int, int]] = [hud_rect]
        if data_origin == DataOrigin.SYNTHETIC:
            occupied.append(wm_rect)

        frame_label_rects: List[Tuple[int, int, int, int]] = []
        frame_dets = sorted(by_frame.get(fid, []), key=lambda d: d.bbox_px[1])

        for d in frame_dets:
            x1, y1, x2, y2 = d.bbox_px
            col = class_colors[d.detection_class]
            draw.rectangle([x1, y1, x2, y2], outline=col, width=2)

            short_cls = "road" if d.detection_class == DetectionClass.ROAD_SEGMENT else d.detection_class.value
            label = f"{short_cls} {d.confidence:.2f} #{d.track_id}"
            tb = draw.textbbox((0, 0), label)
            lw = (tb[2] - tb[0]) + 8
            lh = (tb[3] - tb[1]) + 6

            candidates = [
                (int(x1), int(y1) - lh - 3),
                (int(x1), int(y2) + 3),
                (int(x2) + 4, int(y1)),
                (int(x1) - lw - 4, int(y1)),
            ]
            for step in range(1, 8):
                dy = step * (lh + 4)
                candidates.append((int(x1), int(y1) - lh - 3 - dy))
                candidates.append((int(x1), int(y2) + 3 + dy))
                candidates.append((int(x2) + 4, int(y1) + dy))

            chosen: Optional[Tuple[int, int, int, int]] = None
            for cx, cy in candidates:
                cx_c = max(2, min(w - lw - 2, cx))
                cy_c = max(34, min(h - lh - 2, cy))
                rect = (cx_c, cy_c, cx_c + lw, cy_c + lh)
                if not any(_rects_overlap(rect, o) for o in occupied):
                    chosen = rect
                    break

            if chosen is None:
                for cy_scan in range(36, h - lh - 4, lh + 4):
                    for cx_scan in range(4, w - lw - 4, 40):
                        rect = (cx_scan, cy_scan, cx_scan + lw, cy_scan + lh)
                        if not any(_rects_overlap(rect, o) for o in occupied):
                            chosen = rect
                            break
                    if chosen is not None:
                        break

            assert chosen is not None
            occupied.append(chosen)
            frame_label_rects.append(chosen)

            lx1, ly1, lx2, ly2 = chosen
            draw.line(
                [(int(0.5 * (x1 + x2)), int(y1)), (int(0.5 * (lx1 + lx2)), ly2)],
                fill=col,
                width=1,
            )
            draw.rectangle([lx1, ly1, lx2, ly2], fill=(15, 23, 42), outline=col, width=1)
            draw.text((lx1 + 4, ly1 + 2), label, fill=col)

        placed_labels_by_frame[fid] = frame_label_rects

        # Top telemetry HUD with IST time + NavIC fix status
        draw.rectangle([0, 0, w, 32], fill=(15, 23, 42))
        if telem is not None:
            mean_gsd = sum(d.gsd_cm for d in frame_dets) / len(frame_dets) if frame_dets else 0.0
            fb_tag = " [FALLBACK]" if telem.navic_fallback_triggered else ""
            ist_str = telem.timestamp_ist.strftime("%H:%M:%S IST")
            hud = (
                f"{telem.mission_id} | F{fid:02d} ({fid/fps:.1f}s) | {ist_str} | "
                f"{telem.nav_source.value}{fb_tag} (NavIC:{telem.navic_sats_used} HDOP:{telem.hdop:.1f}) | "
                f"({telem.lat:.5f}, {telem.lon:.5f}) | GSD {mean_gsd:.1f}cm | DETS {len(frame_dets)}"
            )
        else:
            hud = f"FRAME {fid:02d} | TELEMETRY MISSING"
        draw.text((10, 10), hud, fill=(56, 189, 248))

        if data_origin == DataOrigin.SYNTHETIC:
            draw.rectangle([w - 172, h - 30, w - 4, h - 4], fill=(69, 26, 3), outline=(245, 158, 11), width=1)
            draw.text((w - 160, h - 22), "SYNTHETIC DEMO", fill=(252, 211, 77))

        annotated.append(img)

    return annotated, placed_labels_by_frame


def write_mp4_h264(
    frames: List[Image.Image], path: Path, fps: float = 2.0
) -> Tuple[Path, str]:
    """Encode annotated RGB frames as an H.264 MP4 using the bundled FFmpeg binary."""
    if not frames:
        raise ValueError("Cannot write an empty video.")

    import imageio_ffmpeg

    width, height = frames[0].size
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (width, height),
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=16,
        ffmpeg_log_level="error",
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for frame in frames:
            writer.send(np.asarray(frame.convert("RGB"), dtype=np.uint8))
    finally:
        writer.close()

    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError("FFmpeg did not produce a non-empty H.264 MP4.")
    return path, f"H.264 MP4 encoded with imageio-ffmpeg ({path.stat().st_size} bytes)"


def render_satellite_overlay_png(
    satellite: dict, sat_result: SatelliteFloodResult, path: Path
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=130)
    fig.patch.set_facecolor("#0f172a")

    im0 = axes[0].imshow(satellite["sar_post_db"], cmap="gray", vmin=-22, vmax=-4)
    axes[0].set_title("Sentinel-1 SAR Post (VV dB) [SYNTHETIC]", color="#e2e8f0", fontsize=9.5)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    ndwi_post = (satellite["s2_post"]["green"] - satellite["s2_post"]["nir"]) / (
        satellite["s2_post"]["green"] + satellite["s2_post"]["nir"] + 1e-6
    )
    ndwi_masked = np.where(satellite["cloud_mask"], np.nan, ndwi_post)
    im1 = axes[1].imshow(ndwi_masked, cmap="RdYlBu", vmin=-0.5, vmax=0.7)
    axes[1].set_title("Sentinel-2 NDWI (Cloud Masked) [SYNTHETIC]", color="#e2e8f0", fontsize=9.5)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(satellite["sar_post_db"], cmap="gray", vmin=-22, vmax=-4)
    ov_flood = np.zeros((*sat_result.fused_new_flood_mask.shape, 4), dtype=np.float32)
    ov_flood[sat_result.fused_new_flood_mask] = [0.06, 0.72, 0.96, 0.70]
    axes[2].imshow(ov_flood)
    ov_low = np.zeros((*sat_result.low_confidence_sar_mask.shape, 4), dtype=np.float32)
    ov_low[sat_result.low_confidence_sar_mask] = [0.96, 0.62, 0.04, 0.65]
    axes[2].imshow(ov_low)
    axes[2].set_title(
        f"SAR Flood ({sat_result.flood_area_km2} km²) & Urban Low-Conf",
        color="#38bdf8",
        fontsize=9.5,
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def render_chennai_map_snapshot_png(
    state: dict, zones_geojson: dict, flood_geojson: dict, path: Path
) -> Path:
    """Export static high-resolution Chennai flood & response map snapshot PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8.5), dpi=140)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#07101f")

    b = state["bounds"]
    ax.set_xlim(b["lon_min"], b["lon_max"])
    ax.set_ylim(b["lat_min"], b["lat_max"])

    # Flood polygons & urban SAR low-confidence polygons
    for feat in flood_geojson["features"]:
        ring = np.array(feat["geometry"]["coordinates"][0])
        is_low = feat["properties"]["layer"] == "urban_sar_low_confidence"
        ax.fill(
            ring[:, 0],
            ring[:, 1],
            color="#f59e0b" if is_low else "#0ea5e9",
            alpha=0.45 if is_low else 0.40,
            edgecolor="#fbbf24" if is_low else "#38bdf8",
            linewidth=0.7,
        )

    # Zone polygons
    for feat in zones_geojson["features"]:
        ring = np.array(feat["geometry"]["coordinates"][0])
        props = feat["properties"]
        rank = props["priority_rank"]
        col = "#ef4444" if rank == 1 else ("#f97316" if rank <= 3 else "#22c55e")
        ax.plot(ring[:, 0], ring[:, 1], linestyle="--", color=col, linewidth=1.4)
        cx = float(np.mean(ring[:-1, 0]))
        cy = float(np.max(ring[:-1, 1])) + 0.002
        ax.text(cx, cy, f"#{rank} {props['zone_id']}", color="#e2e8f0", fontsize=8, ha="center", weight="bold")

    # MAA Airport Red Zone circle
    maa = state["restricted_airspace"]
    ang = np.linspace(0, 2 * np.pi, 80)
    dlat = (maa["radius_m"] / 111_000.0) * np.sin(ang)
    dlon = (maa["radius_m"] / 108_400.0) * np.cos(ang)
    ax.plot(maa["lon"] + dlon, maa["lat"] + dlat, linestyle=":", color="#f43f5e", linewidth=1.5)
    ax.text(maa["lon"], maa["lat"], "MAA Airport\nDGCA Red Zone", color="#fda4af", fontsize=7.5, ha="center")

    # Road network (red dashed blocked subways/causeways, green solid elevated/open)
    for e in state["road_edges"]:
        ax.plot(
            [e["u_lon"], e["v_lon"]],
            [e["u_lat"], e["v_lat"]],
            color="#ef4444" if not e["accessible"] else "#22c55e",
            linestyle="--" if not e["accessible"] else "-",
            linewidth=2.0 if e["accessible"] else 1.8,
        )

    # Depots & facilities
    for f in state["facilities"]:
        ax.scatter([f["lon"]], [f["lat"]], marker="s", s=45, color="#c084fc", zorder=5)
    for d in state["depots"]:
        ax.scatter([d["lon"]], [d["lat"]], marker="^", s=65, color="#38bdf8", edgecolor="#ffffff", zorder=6)

    # Detections
    cls_col = {"person": "#fb923c", "vehicle": "#38bdf8", "building": "#c084fc", "road_segment": "#f87171"}
    for det in state["detections"]:
        ax.scatter([det["lon"]], [det["lat"]], s=22, color=cls_col.get(det["class"], "#facc15"), zorder=7)

    ax.set_title(
        f"Chennai NE Monsoon Flood Assessment & Routing [SYNTHETIC DEMO] ({state['metadata']['scenario_date']})",
        color="#38bdf8",
        fontsize=11,
        pad=10,
    )
    ax.set_xlabel("Longitude (EPSG:4326)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Latitude (EPSG:4326)", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.grid(color="#162033", linestyle="-", linewidth=0.5)

    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
