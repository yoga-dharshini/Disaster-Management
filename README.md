# Chennai Agentic Disaster Response

[![CI](https://github.com/OWNER/chennai-agentic-disaster-response/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/OWNER/chennai-agentic-disaster-response/actions/workflows/ci.yml)

> Replace `OWNER` in the CI badge after choosing the GitHub account that will host this repository.

**Chennai Agentic Disaster Response** is a single-origin, offline-first web demonstrator for the PromptWars × TechSpark concept: it combines synthetic UAV detections, simulated NavIC-first/multi-GNSS telemetry, SAR-like flood extent, approximate Chennai areas of interest, route accessibility, and explainable response prioritization in one FastAPI-served application. Run it with Docker Compose and open `http://localhost:8000`; all displayed scenario data and performance figures are explicitly marked synthetic.

![Application overview captured from the running local web app](docs/chennai-app-overview.png)

## Quick start

### Docker (recommended)

Requirements: Docker Engine/Desktop with the Compose plugin.

```sh
git clone https://github.com/OWNER/chennai-agentic-disaster-response.git
cd chennai-agentic-disaster-response
docker compose up
```

Open [http://localhost:8000](http://localhost:8000). The default seed and precomputed output bundle are included, so the app does not run the analysis pipeline at startup unless required data is missing. To use a non-default port or seed, copy `.env.example` to `.env` and edit it before starting.

### Local development

Python 3.12 is supported. On Windows:

```powershell
Copy-Item .env.example .env
.\run.ps1 setup
.\run.ps1 run
```

The app is at `http://localhost:8000`. Helper commands are `.\run.ps1 test`, `.\run.ps1 lint`, and `.\run.ps1 docker`.

On macOS/Linux:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
cp .env.example .env
python -m pip install -r requirements-dev.txt -e .
python -m uvicorn disaster_response.server.app:app --host 0.0.0.0 --port "${PORT:-8000}"
```

## Application

The FastAPI server serves both the vanilla-JavaScript single-page UI and JSON/file APIs from one origin and port. The interface has six tabs:

- **Overview:** detection and track totals, simulated GCP error, NavIC fallback share, flood-extent summary, and highest-priority zones.
- **Map + Video:** Leaflet vectors and H.264 playback; video time moves the UAV marker, and detection clicks seek to the recorded frame. Layer controls and the IST clock are included. No basemap tiles are requested by default.
- **Detections:** class, status/damage, zone, and track filters; backward-compatible GeoJSON and CSV downloads.
- **Recommendations:** ranked actions with evidence, reasoning, resources, and access route.
- **Evaluation:** GCP statistics split by `nav_source`, a per-GCP error histogram, and pass/fail against the 10 m target.
- **About:** provenance, limitations, attribution, and the DGCA/Digital Sky note.

A visible **SYNTHETIC DEMO** banner is displayed whenever `data_origin` is `synthetic`.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Readiness and data-origin status |
| `GET` | `/api/mission` | Scenario metadata, bounds, telemetry, route graph, and video metadata |
| `GET` | `/api/detections` | Detection GeoJSON FeatureCollection |
| `GET` | `/api/detections.csv` | Detection CSV |
| `GET` | `/api/zones` | Priority-zone GeoJSON |
| `GET` | `/api/flood-extent` | Flood-extent GeoJSON |
| `GET` | `/api/recommendations` | Existing recommendation JSON envelope and schema |
| `GET` | `/api/evaluation` | GCP metrics, source groups, and per-GCP errors |
| `GET` | `/api/video/{id}` | H.264 MP4 stream (`annotated_uav`) |
| `POST` | `/api/run` | Regenerate all outputs using `{"seed": 2026}` |
| `POST` | `/api/georeference` | Project a pixel using frame telemetry and camera intrinsics |
| `GET` | `/docs` | Interactive OpenAPI documentation |

`GET /api/evaluation` returns the computed sample count, mean/RMSE/P90, target and pass status, navigation-source groups, histogram values, and an explicit simulation note. Numerical values are read from generated evaluation files; they are not hard-coded UI claims.

## Architecture

```mermaid
flowchart LR
  A[Scenario inputs<br/>synthetic Chennai UAV / GNSS / SAR-like data] --> B[Ingestion and georeferencing]
  B --> C[Detection tracking and flood analysis]
  C --> D[Agent orchestration<br/>zones / routes / recommendations]
  D --> E[Deterministic output bundle<br/>GeoJSON / CSV / JSON / H.264]
  E --> F[FastAPI same-origin API]
  F --> G[Leaflet + vanilla-JS tabs]
  F --> H[Video and downloads]
```

## Project structure

```text
agents/                     Ranking and response orchestration
georeferencing/             Camera projection, ENU/UTM, GCP evaluation
ingestion/                  Chennai scenario and NavIC/GNSS parsing
perception/                 Heuristic detections and synthetic flood analysis
pipeline/                   Deterministic output generation
presentation/               Exporters and licensed local Leaflet assets
schemas/                    Pydantic data models
server/app.py               FastAPI API and application entry point
server/static/index.html    Six-tab single-page interface
outputs/                    Precomputed compact demo bundle
tests/                      Pipeline, acceptance, and API tests
Dockerfile                  Non-root Python 3.12 container
docker-compose.yml          One-command local deployment
```

## Chennai scenario

The five demonstration zones are Velachery, Adyar-Saidapet, Pallikaranai, Mudichur-Tambaram, and Cooum-Koyambedu. The data bundle is deterministic with seed `2026` and contains tracked detections, a 15-frame H.264 clip, simulated telemetry, flood/zone GeoJSON, recommendations, and evaluation output. `DATA_DIR` can point to another writable output directory; missing required outputs are generated at first start.

AOI rectangles are **approximate synthetic geometries**, informed by OpenStreetMap Nominatim place/zone references. They are not GCC, Survey of India, or official ward boundaries. The road graph, facilities, relief resources, UAV frames, and SAR-like arrays are synthetic placeholders.

## NavIC and georeferencing

The demo exercises a NavIC-first source selector and multi-GNSS fallback path, including a fallback when fewer than four NavIC satellites are used. NMEA talker totals are not treated as per-constellation counts. The projection uses camera distortion correction, local true-ENU offsets, UTM Zone 44N metric calculations, and WGS84 GeoJSON output.

The current saved evaluation reports **N=8 synthetic GCPs**, mean error **1.2092 m**, RMSE **1.3811 m**, and P90 **2.1608 m** against a 10 m demo threshold. This is a simulation—not a NavIC receiver field trial or measured positioning accuracy. Per-source sample counts are small and should not be interpreted as comparative field performance.

## Evaluation and tests

The acceptance suite covers duplicate same-class detections, label semantics, zone membership, sortie speed, GeoJSON provenance, GCP reporting, annotation overlap, same-origin/offline UI assets, accessible routes, Chennai bounds, NavIC fallback, API responses, and deterministic generation.

```sh
python -m pytest -q
python -m ruff check .
```

GitHub Actions runs Ruff, pytest, and a Docker build on pushes and pull requests to `main`.

## Configuration

Copy `.env.example` to `.env`:

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8000` | HTTP port |
| `DATA_DIR` | `outputs` | Generated/precomputed data directory |
| `SEED` | `2026` | Default deterministic run seed |
| `TILE_URL` | empty | Optional licensed tile URL template; leave empty for offline vectors |

Do not commit `.env` files or tokenized tile URLs. Docker Compose reads `.env` for interpolation. Local startup loads `.env` from the repository root.

## Limitations and honesty

- **All data and metrics are synthetic.** No real Sentinel imagery, Chennai UAV footage, receiver logs, surveyed boundaries, or verified responder/facility locations are included.
- Georeferencing figures are a simulation on **N=8 synthetic GCPs**, not measured NavIC field accuracy.
- Areas of interest are approximate and are not official administrative boundaries.
- NavIC availability and satellite visibility depend on the current constellation, receiver, antenna, and operating conditions; this demo cannot establish real availability.
- Real drone flights require current DGCA/Digital Sky compliance, authorization, and airspace review. The simplified demo geofence is not an authorization.
- Recommendations and routes are illustrative only and are not emergency instructions.
- The heuristic detector is not a trained model. Computed scores are demo outputs, not operational validation.

## Attribution and licences

OSM place references and attribution: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0. Leaflet 1.9.4 is vendored under its BSD-2-Clause licence at `presentation/vendor/leaflet/LICENSE`. The project is MIT-licensed; see [LICENSE](LICENSE). No Sentinel-1, Bhuvan, or other live imagery is redistributed.

## Roadmap

- Ingest and validate real, appropriately licensed Chennai UAV footage.
- Evaluate with real NavIC receiver logs and surveyed control points.
- Replace approximate AOIs with licensed official ward boundaries when available.
- Add licensed Sentinel-1 live ingestion and operational data provenance.
- Validate the routing graph, responder assets, and dispatch process with authorized agencies.

## CPU and edge deployment

The runtime uses CPU-capable NumPy/SciPy and a bundled FFmpeg binary for H.264; it has no GPU requirement and does not import OpenCV. `opencv-python-headless` is intentionally omitted because there are no OpenCV call sites. Detector performance figures describe the existing heuristic implementation on the generating machine, not a general edge-device benchmark.
