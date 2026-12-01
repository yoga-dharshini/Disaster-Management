"""Cross-frame geospatial object tracker and intra-frame ground-space NMS."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

from disaster_response.georeferencing.transform import horizontal_distance_m
from disaster_response.schemas.models import DetectionClass, DetectionRecord

_CLASS_PREFIX = {
    DetectionClass.PERSON: "P",
    DetectionClass.VEHICLE: "V",
    DetectionClass.BUILDING: "B",
    DetectionClass.ROAD_SEGMENT: "R",
}


def deduplicate_frame_ground(
    detections: List[DetectionRecord], min_separation_m: float = 2.0
) -> List[DetectionRecord]:
    """Ensure zero same-class pairs closer than min_separation_m within the same frame."""
    ordered = sorted(
        detections,
        key=lambda d: (d.frame_id, -d.confidence),
    )
    kept: List[DetectionRecord] = []
    for det in ordered:
        too_close = False
        for prev in kept:
            if prev.frame_id == det.frame_id and prev.detection_class == det.detection_class:
                if horizontal_distance_m(prev.lat, prev.lon, det.lat, det.lon) < min_separation_m:
                    too_close = True
                    break
        if not too_close:
            kept.append(det)
    return kept


def assign_cross_frame_tracks(
    detections: List[DetectionRecord],
    match_radius_m: float = 8.0,
) -> Tuple[List[DetectionRecord], dict]:
    """Assign deterministic track_ids across frames by class + ground proximity, one record per track/frame."""
    deduped = deduplicate_frame_ground(detections, min_separation_m=2.0)

    # Active tracks: list of dicts {track_id, class, lat, lon, frames_seen}
    active_tracks: List[dict] = []
    counters: Dict[DetectionClass, int] = {c: 0 for c in DetectionClass}

    # Sort deterministically by frame_id, class, lat, lon
    ordered = sorted(
        deduped,
        key=lambda d: (d.frame_id, d.detection_class.value, d.lat, d.lon),
    )

    tracked_records: List[DetectionRecord] = []
    used_track_in_frame: set[Tuple[int, str]] = set()

    for det in ordered:
        best_track = None
        best_dist = match_radius_m + 1.0

        for tr in active_tracks:
            if tr["class"] != det.detection_class:
                continue
            if (det.frame_id, tr["track_id"]) in used_track_in_frame:
                continue
            dist = horizontal_distance_m(tr["lat"], tr["lon"], det.lat, det.lon)
            if dist <= match_radius_m and dist < best_dist:
                best_dist = dist
                best_track = tr

        if best_track is None:
            counters[det.detection_class] += 1
            tid = f"{_CLASS_PREFIX[det.detection_class]}-{counters[det.detection_class]:03d}"
            best_track = {
                "track_id": tid,
                "class": det.detection_class,
                "lat": det.lat,
                "lon": det.lon,
                "records": [],
            }
            active_tracks.append(best_track)
        else:
            # Running centroid update
            n = len(best_track["records"])
            best_track["lat"] = (best_track["lat"] * n + det.lat) / (n + 1)
            best_track["lon"] = (best_track["lon"] * n + det.lon) / (n + 1)

        used_track_in_frame.add((det.frame_id, best_track["track_id"]))
        rec = det.model_copy(update={"track_id": best_track["track_id"]})
        best_track["records"].append(rec)
        tracked_records.append(rec)

    # Build unique-objects summary
    unique_items = []
    class_counts: Counter = Counter()
    for tr in active_tracks:
        recs: List[DetectionRecord] = tr["records"]
        class_counts[tr["class"].value] += 1
        # Most severe / representative observation
        best_obs = max(recs, key=lambda r: r.confidence)
        unique_items.append(
            {
                "track_id": tr["track_id"],
                "class": tr["class"].value,
                "frames_observed": [r.frame_id for r in recs],
                "observation_count": len(recs),
                "mean_lat": round(tr["lat"], 7),
                "mean_lon": round(tr["lon"], 7),
                "zone_id": best_obs.zone_id,
                "status": best_obs.status,
                "damage_level": best_obs.damage_level.value if best_obs.damage_level else None,
                "max_confidence": round(best_obs.confidence, 4),
                "small_object_flag": any(r.small_object_flag for r in recs),
            }
        )

    summary = {
        "total_detection_records": len(tracked_records),
        "total_unique_objects": len(active_tracks),
        "unique_counts_by_class": dict(class_counts),
        "unique_objects": unique_items,
    }
    return tracked_records, summary
