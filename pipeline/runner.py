"""End-to-end pipeline runner connecting ingestion, perception, georeferencing, spatial, agents, and presentation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from disaster_response.agents import OrchestratorAgent
from disaster_response.ingestion import build_chennai_flood_scenario
from disaster_response.presentation import (
    export_detections_csv,
    export_detections_geojson,
    export_evaluation_report,
    export_flood_extent_geojson,
    export_recommendations_json,
    export_unique_objects_json,
    export_zones_geojson,
    render_annotated_frames,
    render_chennai_map_snapshot_png,
    render_satellite_overlay_png,
    write_mp4_h264,
)
from disaster_response.schemas.models import DataOrigin

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def run_disaster_pipeline(
    frame_skip: int = 1,
    downscale_factor: float = 1.0,
    output_dir: Optional[Path] = None,
    seed: int = 2026,
    scenario_date: str = "2026-12-01",
) -> dict:
    """Execute the full disaster assessment pipeline and materialize all output artifacts."""
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario = build_chennai_flood_scenario(scenario_date=scenario_date, seed=seed)
    orchestrator = OrchestratorAgent(
        frame_skip=frame_skip, downscale_factor=downscale_factor
    )
    result = orchestrator.execute(scenario)

    edge_dict = asdict(result["edge_metrics"])
    mission_ids = sorted(result["flight_plausibility"]["missions"].keys())
    full_metadata = {
        **result["metadata"],
        "mission_ids": mission_ids,
        "seed": seed,
        "model": {
            "uav_detector_name": edge_dict["model_name"],
            "uav_detector_version": edge_dict["model_version"],
            "uav_model_size_kb": edge_dict["model_size_kb"],
            "satellite_model": "SAR-NDWI-Fusion-v1",
        },
    }

    # Export data deliverables
    export_detections_geojson(
        result["detections"],
        out_dir / "detections.geojson",
        full_metadata,
        result["unique_objects_summary"],
    )
    export_detections_csv(result["detections"], out_dir / "detections.csv")
    export_unique_objects_json(
        result["unique_objects_summary"], out_dir / "unique_objects.json", full_metadata
    )
    _, flood_geojson = export_flood_extent_geojson(
        result["satellite_result"], out_dir / "flood_extent.geojson", full_metadata
    )
    _, zones_geojson = export_zones_geojson(
        scenario["zones"],
        result["ranked_zones"],
        result["recommendations"],
        out_dir / "zones.geojson",
        full_metadata,
    )
    export_recommendations_json(
        result["recommendations"], out_dir / "recommendations.json", full_metadata
    )

    # Export visual deliverables
    data_origin = DataOrigin(full_metadata.get("data_origin", "synthetic"))
    annotated_imgs, placed_label_rects = render_annotated_frames(
        scenario["frames"],
        result["detections"],
        scenario["telemetry"],
        data_origin=data_origin,
    )
    mp4_path, mp4_status = write_mp4_h264(
        annotated_imgs, out_dir / "annotated_uav.mp4", fps=2.0
    )

    video_exports = {
        "mp4_path": mp4_path.name,
        "mp4_status": mp4_status,
        "fps": 2.0,
    }

    render_satellite_overlay_png(
        scenario["satellite"], result["satellite_result"], out_dir / "satellite_flood_overlay.png"
    )

    sat_summary = {
        "source_label": result["satellite_result"].source_label,
        "flood_area_km2": result["satellite_result"].flood_area_km2,
        "eval_iou_vs_truth": result["satellite_result"].eval_iou_vs_truth,
        "per_zone_flood_fraction": result["satellite_result"].per_zone_flood_fraction,
    }

    graph = result["annotated_graph"]
    road_edges = []
    for u, v, data in graph.edges(data=True):
        road_edges.append(
            {
                "u": u,
                "v": v,
                "u_lat": graph.nodes[u]["lat"],
                "u_lon": graph.nodes[u]["lon"],
                "v_lat": graph.nodes[v]["lat"],
                "v_lon": graph.nodes[v]["lon"],
                "road_name": data["road_name"],
                "road_structure": data.get("road_structure", "surface"),
                "length_m": data["length_m"],
                "accessible": bool(data.get("accessible", True)),
                "blocked_reason": data.get("blocked_reason", "clear"),
            }
        )

    sat_mask = result["satellite_result"].fused_new_flood_mask
    flood_cells = []
    h, w = sat_mask.shape
    b = result["satellite_result"].bounds
    for r in range(0, h, 3):
        for c in range(0, w, 3):
            if sat_mask[r, c]:
                lat = b["lat_max"] - (r / (h - 1)) * (b["lat_max"] - b["lat_min"])
                lon = b["lon_min"] + (c / (w - 1)) * (b["lon_max"] - b["lon_min"])
                flood_cells.append([round(lat, 6), round(lon, 6)])

    state = {
        "metadata": full_metadata,
        "intrinsics": scenario["intrinsics"].model_dump(),
        "sample_telemetry": {
            str(fid): t.model_dump(mode="json") for fid, t in scenario["telemetry"].items()
        },
        "flight_plausibility": result["flight_plausibility"],
        "bounds": b,
        "restricted_airspace": scenario["restricted_airspace"],
        "edge_metrics": edge_dict,
        "satellite_summary": sat_summary,
        "gcp_evaluation": result["gcp_evaluation"].model_dump(),
        "unique_objects_summary": result["unique_objects_summary"],
        "routes": result["routes"],
        "ranked_zones": [z.model_dump() for z in result["ranked_zones"]],
        "zones_geojson_polygons": [
            {"zone_id": z["zone_id"], "polygon": z["polygon"]} for z in scenario["zones"]
        ],
        "recommendations": [r.model_dump(by_alias=True) for r in result["recommendations"]],
        "conflicts_resolved": result["conflicts_resolved"],
        "agent_logs": [asdict(entry) for entry in result["agent_logs"]],
        "detections": [d.to_flat_dict() for d in result["detections"]],
        "facilities": scenario["facilities"],
        "depots": scenario["depots"],
        "road_edges": road_edges,
        "flood_cells": flood_cells,
        "video_exports": video_exports,
        "placed_label_rects": placed_label_rects,
        "frame_count": len(annotated_imgs),
    }
    render_chennai_map_snapshot_png(
        state, zones_geojson, flood_geojson, out_dir / "chennai_map_snapshot.png"
    )
    state["map_exports"] = {
        "snapshot_path": "chennai_map_snapshot.png",
    }
    mission = {
        "schema_version": "1.0.0",
        "seed": seed,
        "metadata": full_metadata,
        "bounds": b,
        "telemetry": state["sample_telemetry"],
        "intrinsics": state["intrinsics"],
        "frame_count": state["frame_count"],
        "fps": 2.0,
        "video": {
            "id": "annotated_uav",
            "file": mp4_path.name,
            "media_type": "video/mp4",
        },
        "flight_plausibility": state["flight_plausibility"],
        "road_edges": road_edges,
        "facilities": state["facilities"],
        "depots": state["depots"],
        "restricted_airspace": state["restricted_airspace"],
    }
    (out_dir / "mission.json").write_text(
        json.dumps(mission, indent=2), encoding="utf-8"
    )
    export_evaluation_report(
        gcp_eval=result["gcp_evaluation"],
        detections=result["detections"],
        unique_summary=result["unique_objects_summary"],
        flight_report=result["flight_plausibility"],
        edge_metrics_dict=edge_dict,
        sat_summary=sat_summary,
        video_exports=video_exports,
        metadata=full_metadata,
        json_path=out_dir / "evaluation_report.json",
        md_path=out_dir / "evaluation_report.md",
        map_exports=state["map_exports"],
    )
    return state
