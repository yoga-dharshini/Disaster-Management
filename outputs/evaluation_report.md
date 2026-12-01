# Evaluation Report — AEGIS-DMSP (Chennai Flood Demo)

> **Data Origin:** `synthetic` — Evaluated on synthetic GCPs using simulated NavIC/GNSS noise; simulation only, not NavIC field performance.

## 1. Georeferencing Accuracy (Simulated GCPs vs 10 m Target)
- **Overall N (GCPs):** 8 | **Mean:** 1.209 m | **Median:** 1.148 m | **RMSE:** 1.381 m | **P90:** 2.161 m | **Target <= 10 m:** PASS

| `nav_source` | N | Mean (m) | Median (m) | RMSE (m) | P90 (m) | <= 10 m |
|---|---:|---:|---:|---:|---:|---|
| `GPS` | 3 | 1.20 | 1.27 | 1.21 | 1.31 | PASS |
| `NavIC` | 3 | 1.13 | 0.86 | 1.43 | 2.02 | PASS |
| `NavIC+GPS` | 1 | 0.58 | 0.58 | 0.58 | 0.58 | PASS |
| `multi-GNSS` | 1 | 2.10 | 2.10 | 2.10 | 2.10 | PASS |

## 2. GSD, Uncertainty & Small-Object Reliability
- **Mean GSD:** 9.02 cm/px
- **Mean Estimated Per-Detection Error (`pos_error_est_m`):** 2.2 m
- **Small-Object Flagged Detections:** 6 / 18

## 3. Flight Plausibility & Tracking
- **Sorties (Missions):** 5 | **Max Intra-Mission Speed:** 9.75 m/s (<= 20 m/s: True)
- **Unique Tracked Objects:** 12 across 18 records ({'person': 3, 'building': 4, 'road_segment': 2, 'vehicle': 3})

## 4. Edge Budget
- **Detector implementation:** EdgeMorphCC-Detector v1.1.0 (12.47 KB; heuristic demo, not a trained model)
- **Throughput / Latency:** 5.42 FPS (184.42 ms/frame) | **RSS:** 203.5 MB

## 5. Video & Map Exports
- **MP4 (H.264):** H.264 MP4 encoded with imageio-ffmpeg (83570 bytes)
- **Web app:** FastAPI same-origin UI with locally served Leaflet assets
- **Map snapshot PNG:** chennai_map_snapshot.png

All scenario imagery, detections, boundary AOIs, facility locations, and GNSS error values are synthetic. Synthetic accuracy results are not field performance.