"""Single-origin FastAPI app for the synthetic Chennai disaster-response demo."""

from __future__ import annotations

import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from disaster_response.georeferencing import (
    RayHorizonError,
    estimate_position_uncertainty_m,
    georeference_pixel,
)
from disaster_response.pipeline import run_disaster_pipeline
from disaster_response.schemas.models import CameraIntrinsics, FrameTelemetry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
STATIC_DIR = Path(__file__).resolve().parent / "static"
LEAFLET_DIR = PROJECT_ROOT / "presentation" / "vendor" / "leaflet"
_configured_data_dir = Path(
    os.environ.get("DATA_DIR", str(PROJECT_ROOT / "outputs"))
)
DATA_DIR = (
    _configured_data_dir
    if _configured_data_dir.is_absolute()
    else (PROJECT_ROOT / _configured_data_dir).resolve()
)
SEED = int(os.environ.get("SEED", "2026"))
PORT = int(os.environ.get("PORT", "8000"))
TILE_URL = os.environ.get("TILE_URL", "").strip() or None

_REQUIRED_OUTPUTS = (
    "mission.json",
    "detections.geojson",
    "detections.csv",
    "zones.geojson",
    "flood_extent.geojson",
    "recommendations.json",
    "evaluation_report.json",
    "annotated_uav.mp4",
)
_OUTPUT_ALLOWLIST = frozenset(
    {
        *_REQUIRED_OUTPUTS,
        "unique_objects.json",
        "evaluation_report.md",
        "satellite_flood_overlay.png",
        "chennai_map_snapshot.png",
    }
)
_RUN_LOCK = RLock()


def _read_json(filename: str) -> dict[str, Any]:
    path = DATA_DIR / filename
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Demo data is not ready; missing {filename}.",
        ) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Generated data file {filename} is invalid JSON.",
        ) from exc


def _ensure_data() -> None:
    missing = [name for name in _REQUIRED_OUTPUTS if not (DATA_DIR / name).is_file()]
    if missing:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        run_disaster_pipeline(output_dir=DATA_DIR, seed=SEED)


@asynccontextmanager
async def lifespan(_: FastAPI):
    with _RUN_LOCK:
        _ensure_data()
    yield


app = FastAPI(
    title="Chennai Agentic Disaster Response",
    version="0.1.0",
    description="Synthetic Chennai flood-response demonstrator. Not operational data.",
    lifespan=lifespan,
)


class RunRequest(BaseModel):
    seed: int = Field(default=SEED, ge=0, le=2**32 - 1)


class GeoreferenceRequest(BaseModel):
    frame_id: int = Field(0, ge=0)
    pixel_x: float
    pixel_y: float


def _file_response(filename: str, media_type: str | None = None) -> FileResponse:
    path = DATA_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Output not found: {filename}")
    return FileResponse(path, media_type=media_type)


def _mission_response() -> dict[str, Any]:
    mission = _read_json("mission.json")
    telemetry = mission.get("telemetry", {})
    fallback_count = sum(
        bool(frame.get("navic_fallback_triggered"))
        for frame in telemetry.values()
    )
    mission["navic_fallback_count"] = fallback_count
    mission["navic_fallback_share"] = (
        fallback_count / len(telemetry) if telemetry else 0.0
    )
    mission["tile_url"] = TILE_URL
    return mission


def _run_pipeline(seed: int) -> dict[str, Any]:
    with _RUN_LOCK:
        run_disaster_pipeline(output_dir=DATA_DIR, seed=seed)
        return _mission_response()


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    path = STATIC_DIR / "index.html"
    if not path.is_file():
        raise HTTPException(status_code=500, detail="Frontend entry point is missing.")
    return FileResponse(path, media_type="text/html")


@app.get("/assets/leaflet.js", include_in_schema=False)
def leaflet_javascript() -> FileResponse:
    return FileResponse(LEAFLET_DIR / "leaflet.js", media_type="text/javascript")


@app.get("/assets/leaflet.css", include_in_schema=False)
def leaflet_stylesheet() -> PlainTextResponse:
    css = (LEAFLET_DIR / "leaflet.css").read_text(encoding="utf-8")
    css = re.sub(r"url\([^)]*\)", "none", css)
    return PlainTextResponse(css, media_type="text/css")


@app.get("/api/health")
@app.get("/health", include_in_schema=False)
def health() -> dict[str, Any]:
    mission = _mission_response()
    return {
        "status": "ok",
        "ready": all((DATA_DIR / name).is_file() for name in _REQUIRED_OUTPUTS),
        "data_origin": mission.get("metadata", {}).get("data_origin", "unknown"),
    }


@app.get("/api/mission")
def get_mission() -> dict[str, Any]:
    return _mission_response()


@app.get("/api/detections")
def get_detections() -> FileResponse:
    return _file_response("detections.geojson", "application/geo+json")


@app.get("/api/detections.csv")
def get_detections_csv() -> FileResponse:
    return _file_response("detections.csv", "text/csv")


@app.get("/api/zones")
def get_zones() -> FileResponse:
    return _file_response("zones.geojson", "application/geo+json")


@app.get("/api/flood-extent")
def get_flood_extent() -> FileResponse:
    return _file_response("flood_extent.geojson", "application/geo+json")


@app.get("/api/recommendations")
def get_recommendations() -> dict[str, Any]:
    return _read_json("recommendations.json")


@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:
    report = _read_json("evaluation_report.json")
    accuracy = report["georeferencing_accuracy"]
    by_nav_source = {
        source: {
            "n": stats["num_gcps"],
            "mean_error_m": stats["mean_error_m"],
            "rmse_m": stats["rmse_m"],
            "p90_m": stats["p90_error_m"],
            "pass": stats["passes_target"],
        }
        for source, stats in accuracy["by_nav_source"].items()
    }
    return {
        "data_origin": accuracy.get("data_origin", "synthetic"),
        "n": accuracy["num_gcps"],
        "mean_error_m": accuracy["mean_error_m"],
        "median_error_m": accuracy["median_error_m"],
        "rmse_m": accuracy["rmse_m"],
        "p90_m": accuracy["p90_error_m"],
        "target_m": accuracy["target_threshold_m"],
        "pass": accuracy["passes_target"],
        "by_nav_source": by_nav_source,
        "per_gcp_errors_m": accuracy["per_gcp_errors_m"],
        "note": accuracy.get("simulation_note", ""),
        "uncertainty_and_gsd": report.get("uncertainty_and_gsd", {}),
    }


@app.get("/api/video/{video_id}")
def get_video(video_id: str) -> FileResponse:
    mission = _read_json("mission.json")
    video = mission.get("video", {})
    if video_id != video.get("id"):
        raise HTTPException(status_code=404, detail="Unknown video id.")
    filename = video.get("file", "")
    if Path(filename).name != filename or filename not in _OUTPUT_ALLOWLIST:
        raise HTTPException(status_code=500, detail="Invalid configured video filename.")
    return _file_response(filename, video.get("media_type", "video/mp4"))


@app.post("/api/run")
def run_demo(request: RunRequest) -> dict[str, Any]:
    mission = _run_pipeline(request.seed)
    return {
        "status": "ok",
        "seed": request.seed,
        "scenario": mission.get("metadata", {}).get("scenario"),
        "data_origin": mission.get("metadata", {}).get("data_origin"),
    }


@app.post("/api/georeference")
def georeference_endpoint(request: GeoreferenceRequest) -> dict[str, Any]:
    mission = _read_json("mission.json")
    telemetry = mission.get("telemetry", {}).get(str(request.frame_id))
    if telemetry is None:
        raise HTTPException(status_code=404, detail=f"Unknown frame_id {request.frame_id}.")
    frame = FrameTelemetry(**telemetry)
    intrinsics = CameraIntrinsics(**mission["intrinsics"])
    try:
        lat, lon, elevation = georeference_pixel(
            request.pixel_x, request.pixel_y, frame, intrinsics
        )
        error_m, gsd_cm = estimate_position_uncertainty_m(
            request.pixel_x, request.pixel_y, frame, intrinsics
        )
    except RayHorizonError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "frame_id": request.frame_id,
        "mission_id": frame.mission_id,
        "pixel_x": request.pixel_x,
        "pixel_y": request.pixel_y,
        "lat": round(lat, 7),
        "lon": round(lon, 7),
        "ground_elevation_m": elevation,
        "pos_error_est_m": error_m,
        "gsd_cm": gsd_cm,
    }


@app.get("/api/state", include_in_schema=False)
def get_state() -> dict[str, Any]:
    mission = _mission_response()
    return {
        "mission": mission,
        "detections": _read_json("detections.geojson"),
        "zones": _read_json("zones.geojson"),
        "flood_extent": _read_json("flood_extent.geojson"),
        "recommendations": _read_json("recommendations.json"),
        "evaluation": get_evaluation(),
    }


@app.get("/api/outputs/{filename}", include_in_schema=False)
def download_output(filename: str) -> FileResponse:
    if filename not in _OUTPUT_ALLOWLIST:
        raise HTTPException(status_code=404, detail="File not found.")
    media_type = "video/mp4" if filename.endswith(".mp4") else None
    return _file_response(filename, media_type)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("disaster_response.server.app:app", host="0.0.0.0", port=PORT)
