"""End-to-end integration and T1-T7 acceptance tests for the disaster response pipeline."""

from __future__ import annotations

import importlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from disaster_response.georeferencing import horizontal_distance_m
from disaster_response.ingestion import (
    check_flight_plausibility,
    format_nmea_gga,
    parse_nmea_gga,
    select_nav_source,
)
from disaster_response.pipeline import run_disaster_pipeline
from disaster_response.schemas.models import FrameTelemetry, NavSource
from disaster_response.server.app import app
from disaster_response.spatial import point_in_polygon


def _rects_overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def test_acceptance_t1_to_t7_and_outputs(tmp_path: Path) -> None:
    state = run_disaster_pipeline(frame_skip=1, downscale_factor=1.0, output_dir=tmp_path, seed=2026)

    detections = state["detections"]
    assert len(detections) > 0

    # T1: zero same-class pairs < 2 m within a frame or duplicate track_id in same frame
    seen_frame_track = set()
    for i in range(len(detections)):
        d1 = detections[i]
        key = (d1["frame_id"], d1["track_id"])
        assert key not in seen_frame_track, f"Duplicate track in frame: {key}"
        seen_frame_track.add(key)
        for j in range(i + 1, len(detections)):
            d2 = detections[j]
            if d1["frame_id"] == d2["frame_id"] and d1["class"] == d2["class"]:
                dist = horizontal_distance_m(d1["lat"], d1["lon"], d2["lat"], d2["lon"])
                assert dist >= 2.0, f"T1 failed: {d1['class']} pair {dist:.2f}m apart in frame {d1['frame_id']}"

    # T2: damage_level non-null only for building/road_segment; status non-null only for person/vehicle
    for d in detections:
        if d["class"] in ("building", "road_segment"):
            assert d["damage_level"] in ("none", "minor", "major", "destroyed")
            assert d["status"] is None
        else:
            assert d["damage_level"] is None
            assert d["status"] is not None

    # T3: every point with a zone_id lies inside its zone polygon from zones.geojson
    zones_geo = json.loads((tmp_path / "zones.geojson").read_text(encoding="utf-8"))
    poly_by_zone = {
        f["properties"]["zone_id"]: f["geometry"]["coordinates"][0]
        for f in zones_geo["features"]
    }
    for d in detections:
        assert d["zone_id"] in poly_by_zone, f"Unexpected zone_id {d['zone_id']}"
        assert point_in_polygon(d["lat"], d["lon"], poly_by_zone[d["zone_id"]]), (
            f"T3 failed: detection {d['track_id']} outside {d['zone_id']}"
        )

    # T4: implied UAV speed between consecutive frames <= 20 m/s per mission
    telem_by_mission = {}
    for fid_str, t_dict in state["sample_telemetry"].items():
        t = FrameTelemetry(**t_dict)
        telem_by_mission.setdefault(t.mission_id, []).append(t)
    for mid, frames in telem_by_mission.items():
        frames.sort(key=lambda t: t.frame_id)
        for k in range(1, len(frames)):
            dt = (frames[k].timestamp - frames[k - 1].timestamp).total_seconds()
            dist = horizontal_distance_m(
                frames[k - 1].lat, frames[k - 1].lon, frames[k].lat, frames[k].lon
            )
            speed = dist / dt
            assert speed <= 20.0, f"T4 failed in {mid}: {speed:.1f} m/s > 20 m/s"
    assert state["flight_plausibility"]["all_missions_plausible"] is True

    # T5: every GeoJSON feature has track_id, pos_error_est_m, source, data_origin + top-level metadata
    det_geo = json.loads((tmp_path / "detections.geojson").read_text(encoding="utf-8"))
    assert det_geo["metadata"]["crs"] == "EPSG:4326"
    assert det_geo["metadata"]["data_origin"] == "synthetic"
    assert det_geo["metadata"]["schema_version"] == "1.2.0"
    for feat in det_geo["features"]:
        p = feat["properties"]
        assert p["track_id"] and p["track_id"] != "UNTRACKED"
        assert isinstance(p["pos_error_est_m"], (int, float)) and p["pos_error_est_m"] > 0
        assert p["source"] in ("uav", "satellite")
        assert p["data_origin"] == "synthetic"
        assert p["nav_source"] in ("NavIC", "NavIC+GPS", "GPS", "multi-GNSS")
        assert p["mission_id"] and p["frame_id"] >= 0 and p["video_time_s"] >= 0

    # T6: mean error reported with N and compared to 10 m target
    eval_rep = json.loads((tmp_path / "evaluation_report.json").read_text(encoding="utf-8"))
    gcp_acc = eval_rep["georeferencing_accuracy"]
    assert gcp_acc["num_gcps"] >= 5
    assert gcp_acc["target_threshold_m"] == 10.0
    assert gcp_acc["passes_target"] is True
    assert gcp_acc["mean_error_m"] <= 10.0
    assert "p90_error_m" in gcp_acc
    assert {"NavIC", "NavIC+GPS", "multi-GNSS", "GPS"} <= set(gcp_acc["by_nav_source"])
    assert all(row["num_gcps"] > 0 for row in gcp_acc["by_nav_source"].values())

    # T7: no overlapping labels in any video frame
    for fid, rects in state["placed_label_rects"].items():
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                assert not _rects_overlap(rects[i], rects[j]), (
                    f"T7 failed in frame {fid}: overlapping labels {rects[i]} vs {rects[j]}"
                )

    # Verify the committed data contract and browser-ready H.264 asset exist.
    for fname in [
        "mission.json",
        "detections.geojson",
        "detections.csv",
        "unique_objects.json",
        "flood_extent.geojson",
        "zones.geojson",
        "recommendations.json",
        "evaluation_report.json",
        "evaluation_report.md",
        "annotated_uav.mp4",
        "satellite_flood_overlay.png",
        "chennai_map_snapshot.png",
    ]:
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 0

    flood_geo = json.loads((tmp_path / "flood_extent.geojson").read_text(encoding="utf-8"))
    assert len(flood_geo["features"]) > 0
    assert flood_geo["features"][0]["geometry"]["type"] == "Polygon"

    # T8: the UI is one same-origin SPA with locally served Leaflet and API-backed data.
    ui_path = Path(__file__).resolve().parents[1] / "server" / "static" / "index.html"
    html = ui_path.read_text(encoding="utf-8")
    assert 'id="overview"' in html and 'id="map-video"' in html
    assert 'id="detections"' in html and 'id="recommendations"' in html
    assert 'id="evaluation"' in html and 'id="about"' in html
    assert 'src="/assets/leaflet.js"' in html
    assert 'src="http' not in html and 'rel="stylesheet" href="http' not in html

    # T11: each recommendation's road path contains only edges retained in the accessible graph.
    edge_access = {
        frozenset((edge["u"], edge["v"])): edge["accessible"]
        for edge in state["road_edges"]
    }
    for route in state["routes"].values():
        nodes = route["path_nodes"]
        for u, v in zip(nodes, nodes[1:]):
            assert edge_access[frozenset((u, v))] is True
    blocked_names = [edge["road_name"] for edge in state["road_edges"] if not edge["accessible"]]
    for rec in state["recommendations"]:
        assert not any(name in rec["access_route"] for name in blocked_names)

    # T12: all exported detections and telemetry are inside the configured Chennai extent.
    bounds = state["bounds"]
    for detection in detections:
        assert bounds["lat_min"] <= detection["lat"] <= bounds["lat_max"]
        assert bounds["lon_min"] <= detection["lon"] <= bounds["lon_max"]
    for telemetry in state["sample_telemetry"].values():
        assert bounds["lat_min"] <= telemetry["lat"] <= bounds["lat_max"]
        assert bounds["lon_min"] <= telemetry["lon"] <= bounds["lon_max"]
    for location in [*state["facilities"], *state["depots"]]:
        assert bounds["lat_min"] <= location["lat"] <= bounds["lat_max"]
        assert bounds["lon_min"] <= location["lon"] <= bounds["lon_max"]
    for edge in state["road_edges"]:
        for lat_key, lon_key in (("u_lat", "u_lon"), ("v_lat", "v_lon")):
            assert bounds["lat_min"] <= edge[lat_key] <= bounds["lat_max"]
            assert bounds["lon_min"] <= edge[lon_key] <= bounds["lon_max"]
    for filename in ("zones.geojson", "flood_extent.geojson"):
        collection = json.loads((tmp_path / filename).read_text(encoding="utf-8"))
        for feature in collection["features"]:
            pending = [feature["geometry"]["coordinates"]]
            while pending:
                coordinates = pending.pop()
                if (
                    len(coordinates) == 2
                    and isinstance(coordinates[0], (int, float))
                    and isinstance(coordinates[1], (int, float))
                ):
                    lon, lat = coordinates
                    assert bounds["lat_min"] <= lat <= bounds["lat_max"]
                    assert bounds["lon_min"] <= lon <= bounds["lon_max"]
                else:
                    pending.extend(coordinates)


def test_navic_fallback_when_fewer_than_four_satellites() -> None:
    source, fallback = select_nav_source(
        has_navic_l5_s_rx=True,
        navic_sats_used=2,
        gps_sats_used=7,
    )
    assert source == NavSource.MULTI_GNSS
    assert fallback is True


def test_gn_nmea_does_not_infer_navic_satellites() -> None:
    ts = datetime(2026, 12, 1, 3, 30, tzinfo=timezone.utc)
    sentence = format_nmea_gga("GN", ts, 12.98, 80.22, 1, 9, 1.1, 83.0)
    telemetry = parse_nmea_gga(
        sentence,
        mission_date=date(2026, 12, 1),
        frame_id=0,
        mission_id="M-01",
        yaw_deg=0.0,
        pitch_deg=-80.0,
        roll_deg=0.0,
    )
    assert telemetry.navic_sats_used == 0
    assert telemetry.nav_source == NavSource.MULTI_GNSS
    assert telemetry.navic_fallback_triggered is True


def test_deterministic_reproducibility(tmp_path: Path) -> None:
    s1 = run_disaster_pipeline(frame_skip=1, downscale_factor=1.0, output_dir=tmp_path / "r1", seed=2026)
    s2 = run_disaster_pipeline(frame_skip=1, downscale_factor=1.0, output_dir=tmp_path / "r2", seed=2026)
    assert s1["detections"] == s2["detections"]
    assert s1["gcp_evaluation"] == s2["gcp_evaluation"]
    assert s1["recommendations"] == s2["recommendations"]


def test_flight_plausibility_splits_impossible_jump() -> None:
    t0 = datetime(2026, 7, 15, 8, 30, 0, tzinfo=timezone.utc)
    telem = {
        0: FrameTelemetry(frame_id=0, timestamp=t0, lat=12.9785, lon=80.2215, altitude_m=120.0, yaw_deg=0.0, pitch_deg=-80.0),
        1: FrameTelemetry(frame_id=1, timestamp=t0 + timedelta(seconds=2), lat=12.9786, lon=80.2215, altitude_m=120.0, yaw_deg=0.0, pitch_deg=-80.0),
        2: FrameTelemetry(frame_id=2, timestamp=t0 + timedelta(seconds=4), lat=12.9845, lon=80.2265, altitude_m=120.0, yaw_deg=0.0, pitch_deg=-80.0),
    }
    updated, rep = check_flight_plausibility(telem, max_speed_mps=20.0)
    assert rep["num_missions"] == 2
    assert updated[0].mission_id == "M-01"
    assert updated[1].mission_id == "M-01"
    assert updated[2].mission_id == "M-02"
    assert rep["all_missions_plausible"] is True


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/api/health").json()["ready"] is True
    assert "CHENNAI RESPONSE" in client.get("/").text
    assert client.get("/assets/leaflet.js").status_code == 200
    assert client.get("/assets/leaflet.css").status_code == 200

    mission = client.get("/api/mission").json()
    assert mission["metadata"]["data_origin"] == "synthetic"
    assert 0.0 <= mission["navic_fallback_share"] <= 1.0
    detections = client.get("/api/detections")
    assert detections.status_code == 200
    assert detections.json()["type"] == "FeatureCollection"
    assert client.get("/api/detections.csv").text.startswith("track_id,")
    assert client.get("/api/zones").json()["type"] == "FeatureCollection"
    assert client.get("/api/flood-extent").json()["type"] == "FeatureCollection"
    assert client.get("/api/recommendations").json()["recommendations"]
    evaluation = client.get("/api/evaluation").json()
    assert evaluation["n"] >= 5
    assert evaluation["by_nav_source"]
    assert client.get("/api/video/annotated_uav").content[4:8] == b"ftyp"
    assert client.get("/api/video/unknown").status_code == 404

    r_geo = client.post(
        "/api/georeference",
        json={"frame_id": 0, "pixel_x": 640.0, "pixel_y": 360.0},
    )
    assert r_geo.status_code == 200
    geo = r_geo.json()
    assert geo["pos_error_est_m"] > 0
    assert geo["gsd_cm"] > 0

    assert client.get("/api/state").status_code == 200
    for endpoint in [
        "/api/outputs/detections.geojson",
        "/api/outputs/zones.geojson",
        "/api/outputs/flood_extent.geojson",
        "/api/outputs/evaluation_report.json",
    ]:
        assert client.get(endpoint).status_code == 200

    r_run = client.post("/api/run", json={"seed": 2026})
    assert r_run.status_code == 200
    assert r_run.json()["seed"] == 2026


def test_no_legacy_scenario_references() -> None:
    root = Path(__file__).resolve().parents[1]
    legacy_terms = ("Guwa" + "hati", "As" + "sam", "Pan" + "du")
    ignored = {".git", ".pytest_cache", ".ruff_cache", "__pycache__", ".venv"}
    for path in root.rglob("*"):
        if not path.is_file() or any(part in ignored for part in path.parts):
            continue
        if path.suffix.lower() in {".avi", ".gif", ".mp4", ".png", ".jpg", ".jpeg"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        assert not any(
            re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE)
            for term in legacy_terms
        ), str(path)


def test_missing_precomputed_data_triggers_one_generation(
    tmp_path: Path, monkeypatch
) -> None:
    server_module = importlib.import_module("disaster_response.server.app")
    generated = {}

    def fake_pipeline(*, output_dir: Path, seed: int) -> None:
        generated.update(output_dir=output_dir, seed=seed)
        output_dir.mkdir(parents=True, exist_ok=True)
        for filename in server_module._REQUIRED_OUTPUTS:
            (output_dir / filename).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(server_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_module, "run_disaster_pipeline", fake_pipeline)
    server_module._ensure_data()

    assert generated == {"output_dir": tmp_path, "seed": server_module.SEED}
    assert all((tmp_path / name).is_file() for name in server_module._REQUIRED_OUTPUTS)
