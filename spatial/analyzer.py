"""Spatial reasoning: point-in-polygon zone join, subway/underpass blocking, flyover preference, and routing."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

import networkx as nx
import numpy as np

from disaster_response.georeferencing.transform import horizontal_distance_m
from disaster_response.perception.satellite_detector import SatelliteFloodResult
from disaster_response.schemas.models import (
    DamageLevel,
    DetectionClass,
    DetectionRecord,
    PersonStatus,
)


@dataclass
class RouteOption:
    depot_id: str
    depot_name: str
    reachable_by_road: bool
    staging_node: str
    staging_label: str
    road_path_nodes: List[str]
    road_names: List[str]
    road_distance_m: float
    last_mile_water_m: float
    route_summary: str


@dataclass
class SpatialZoneAnalysis:
    zone_id: str
    name: str
    centroid_lat: float
    centroid_lon: float
    polygon: List[List[float]]
    flood_fraction: float
    unique_objects_count: int
    counts_by_class: Dict[str, int]
    people_detected: int
    people_in_water: int
    people_stranded: int
    estimated_population_at_risk: int
    damaged_buildings: int
    damaged_roads: int
    inaccessibility_score: float
    critical_facility_exposure: float
    exposed_facilities: List[str]
    best_route: RouteOption


def point_in_polygon(lat: float, lon: float, ring_lon_lat: List[List[float]]) -> bool:
    """Ray-casting point-in-polygon test against a closed [[lon, lat], ...] GeoJSON ring."""
    inside = False
    n = len(ring_lon_lat)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring_lon_lat[i][0], ring_lon_lat[i][1]
        xj, yj = ring_lon_lat[j][0], ring_lon_lat[j][1]
        if ((yi <= lat <= yj) or (yj <= lat <= yi)) and (abs(yj - yi) > 1e-12):
            x_intersect = xi + (lat - yi) * (xj - xi) / (yj - yi)
            if lon < x_intersect:
                inside = not inside
        j = i
    return inside


def assign_zones_to_detections(
    detections: List[DetectionRecord], zones: List[dict]
) -> List[DetectionRecord]:
    """Assign zone_id strictly by point-in-polygon test against Chennai zones.geojson polygons."""
    assigned: List[DetectionRecord] = []
    for det in detections:
        matched_zone = "outside_zones"
        for z in zones:
            if point_in_polygon(det.lat, det.lon, z["polygon"]):
                matched_zone = z["zone_id"]
                break
        assigned.append(det.model_copy(update={"zone_id": matched_zone}))
    return assigned


def _sample_flood_near_point(
    lat: float, lon: float, sat_result: SatelliteFloodResult, radius_px: int = 2
) -> bool:
    b = sat_result.bounds
    mask = sat_result.fused_new_flood_mask
    h, w = mask.shape
    if not (b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lon <= b["lon_max"]):
        return False
    r = int(np.clip((b["lat_max"] - lat) / (b["lat_max"] - b["lat_min"]) * (h - 1), 0, h - 1))
    c = int(np.clip((lon - b["lon_min"]) / (b["lon_max"] - b["lon_min"]) * (w - 1), 0, w - 1))
    r0, r1 = max(0, r - radius_px), min(h, r + radius_px + 1)
    c0, c1 = max(0, c - radius_px), min(w, c + radius_px + 1)
    return bool(np.any(mask[r0:r1, c0:c1]))


def build_accessible_road_graph(
    road_graph: nx.Graph,
    detections: List[DetectionRecord],
    sat_result: SatelliteFloodResult,
) -> tuple[nx.Graph, nx.Graph]:
    """Prune flooded/damaged edges; force subways/underpasses/causeways blocked near flood; keep flyovers usable."""
    pruned = road_graph.copy()
    damaged_road_dets = [
        d
        for d in detections
        if d.detection_class == DetectionClass.ROAD_SEGMENT
        and d.damage_level in (DamageLevel.MAJOR, DamageLevel.DESTROYED)
    ]

    for u, v, data in list(pruned.edges(data=True)):
        u_lat, u_lon = pruned.nodes[u]["lat"], pruned.nodes[u]["lon"]
        v_lat, v_lon = pruned.nodes[v]["lat"], pruned.nodes[v]["lon"]
        mid_lat, mid_lon = 0.5 * (u_lat + v_lat), 0.5 * (u_lon + v_lon)
        r_struct = data.get("road_structure", "surface")

        # Sample flood extent along endpoints and midpoint
        sat_flooded = (
            _sample_flood_near_point(mid_lat, mid_lon, sat_result, radius_px=2)
            or _sample_flood_near_point(u_lat, u_lon, sat_result, radius_px=2)
            or _sample_flood_near_point(v_lat, v_lon, sat_result, radius_px=2)
        )
        uav_damaged = any(
            horizontal_distance_m(d.lat, d.lon, mid_lat, mid_lon) < 250.0
            or horizontal_distance_m(d.lat, d.lon, u_lat, u_lon) < 250.0
            or horizontal_distance_m(d.lat, d.lon, v_lat, v_lon) < 250.0
            for d in damaged_road_dets
        )

        if r_struct in ("flyover", "arterial_elevated"):
            # Elevated corridors stay usable unless directly structurally damaged
            is_blocked = bool(uav_damaged)
            pruned[u][v]["route_cost_m"] = float(data["length_m"]) * 0.90  # Prefer elevated arterials
            reason = "uav_structural_damage" if is_blocked else "elevated_clear"
        elif r_struct in ("subway", "underpass", "causeway"):
            # Treat subways, underpasses, and low-lying causeways as blocked whenever flood intersects
            is_blocked = bool(data.get("flooded", False) or sat_flooded or uav_damaged)
            pruned[u][v]["route_cost_m"] = float(data["length_m"])
            reason = f"{r_struct}_flooded_blocked" if is_blocked else "clear"
        else:
            is_blocked = bool(data.get("flooded", False) or sat_flooded or uav_damaged)
            pruned[u][v]["route_cost_m"] = float(data["length_m"])
            reason = "flood_or_damage_blocked" if is_blocked else "clear"

        pruned[u][v]["accessible"] = not is_blocked
        pruned[u][v]["blocked_reason"] = reason

    accessible_graph = nx.Graph()
    accessible_graph.add_nodes_from(pruned.nodes(data=True))
    for u, v, data in pruned.edges(data=True):
        if data.get("accessible", True):
            accessible_graph.add_edge(u, v, **data)

    return pruned, accessible_graph


def find_best_route_to_zone(
    zone: dict,
    annotated_graph: nx.Graph,
    accessible_graph: nx.Graph,
    depots: List[dict],
) -> RouteOption:
    """Find shortest open elevated/arterial route or closest dry staging node avoiding blocked subways."""
    z_lat, z_lon = zone["centroid_lat"], zone["centroid_lon"]
    target_node = min(
        annotated_graph.nodes,
        key=lambda n: horizontal_distance_m(
            z_lat, z_lon, annotated_graph.nodes[n]["lat"], annotated_graph.nodes[n]["lon"]
        ),
    )

    best_open: Optional[RouteOption] = None
    best_open_cost = float("inf")
    for depot in depots:
        src = depot["node_id"]
        if nx.has_path(accessible_graph, src, target_node):
            path = nx.shortest_path(accessible_graph, src, target_node, weight="route_cost_m")
            cost = float(nx.shortest_path_length(accessible_graph, src, target_node, weight="route_cost_m"))
            dist_m = sum(
                float(accessible_graph[path[i]][path[i + 1]]["length_m"])
                for i in range(len(path) - 1)
            )
            road_names = [
                accessible_graph[path[i]][path[i + 1]]["road_name"]
                for i in range(len(path) - 1)
            ]
            summary = f"{depot['name']} -> {' -> '.join(road_names)} ({dist_m:.0f} m, OPEN elevated/arterial)"
            cand = RouteOption(
                depot_id=depot["depot_id"],
                depot_name=depot["name"],
                reachable_by_road=True,
                staging_node=target_node,
                staging_label=annotated_graph.nodes[target_node]["label"],
                road_path_nodes=path,
                road_names=road_names,
                road_distance_m=round(dist_m, 1),
                last_mile_water_m=0.0,
                route_summary=summary,
            )
            if cost < best_open_cost:
                best_open = cand
                best_open_cost = cost

    if best_open is not None:
        return best_open

    best_staged: Optional[RouteOption] = None
    best_staged_cost = float("inf")
    for depot in depots:
        src = depot["node_id"]
        reachable_nodes = nx.node_connected_component(accessible_graph, src)
        for st in reachable_nodes:
            water_m = horizontal_distance_m(
                annotated_graph.nodes[st]["lat"],
                annotated_graph.nodes[st]["lon"],
                z_lat,
                z_lon,
            )
            path = nx.shortest_path(accessible_graph, src, st, weight="route_cost_m")
            road_m = sum(
                float(accessible_graph[path[i]][path[i + 1]]["length_m"])
                for i in range(len(path) - 1)
            )
            road_names = [
                accessible_graph[path[i]][path[i + 1]]["road_name"]
                for i in range(len(path) - 1)
            ]
            total_cost = road_m + 3.0 * water_m
            cand_label = annotated_graph.nodes[st]["label"]
            road_part = " -> ".join(road_names) if road_names else "Direct Staging"
            summary = (
                f"{depot['name']} -> {road_part} ({road_m:.0f} m road) "
                f"-> Staging at {cand_label} -> {water_m:.0f} m inflatable boat insertion (SUBWAY/CAUSEWAY BLOCKED)"
            )
            cand = RouteOption(
                depot_id=depot["depot_id"],
                depot_name=depot["name"],
                reachable_by_road=False,
                staging_node=st,
                staging_label=cand_label,
                road_path_nodes=path,
                road_names=road_names,
                road_distance_m=round(road_m, 1),
                last_mile_water_m=round(water_m, 1),
                route_summary=summary,
            )
            if total_cost < best_staged_cost:
                best_staged = cand
                best_staged_cost = total_cost

    assert best_staged is not None
    return best_staged


def analyze_spatial_context(
    zones: List[dict],
    detections: List[DetectionRecord],
    sat_result: SatelliteFloodResult,
    road_graph: nx.Graph,
    facilities: List[dict],
    depots: List[dict],
) -> tuple[List[SpatialZoneAnalysis], nx.Graph, nx.Graph]:
    """Fuse tracked detections, satellite flood extent, facilities, and Chennai road graph."""
    annotated_graph, accessible_graph = build_accessible_road_graph(
        road_graph, detections, sat_result
    )

    analyses: List[SpatialZoneAnalysis] = []
    for z in zones:
        zid = z["zone_id"]
        z_dets = [d for d in detections if d.zone_id == zid]
        flood_frac = sat_result.per_zone_flood_fraction.get(zid, 0.0)

        by_track: Dict[str, List[DetectionRecord]] = {}
        for d in z_dets:
            by_track.setdefault(d.track_id, []).append(d)

        counts_by_class: Counter = Counter()
        people_in_water = 0
        people_stranded = 0
        damaged_bldgs = 0
        damaged_roads = 0

        for _, recs in by_track.items():
            rep = max(recs, key=lambda r: r.confidence)
            counts_by_class[rep.detection_class.value] += 1
            if rep.detection_class == DetectionClass.PERSON:
                if rep.status == PersonStatus.IN_WATER.value:
                    people_in_water += 1
                elif rep.status == PersonStatus.STRANDED.value:
                    people_stranded += 1
            elif rep.detection_class == DetectionClass.BUILDING and rep.damage_level in (
                DamageLevel.MINOR,
                DamageLevel.MAJOR,
                DamageLevel.DESTROYED,
            ):
                damaged_bldgs += 1
            elif rep.detection_class == DetectionClass.ROAD_SEGMENT and rep.damage_level in (
                DamageLevel.MINOR,
                DamageLevel.MAJOR,
                DamageLevel.DESTROYED,
            ):
                damaged_roads += 1

        unique_people = counts_by_class.get(DetectionClass.PERSON.value, 0)
        pop_at_risk = int(round(z["population"] * min(1.0, 0.15 + 0.85 * flood_frac)))
        route = find_best_route_to_zone(z, annotated_graph, accessible_graph, depots)

        if not route.reachable_by_road:
            inaccess = min(1.0, 0.78 + 0.22 * flood_frac)
        else:
            inaccess = min(0.65, 0.15 + 0.40 * flood_frac + (route.road_distance_m / 20000.0))

        z_facs = [f for f in facilities if f["zone_id"] == zid]
        exposed_names = [f"{f['name']} ({f['type']})" for f in z_facs]
        if z_facs:
            max_crit = max(f["criticality"] for f in z_facs)
            fac_exposure = min(1.0, max_crit * (0.35 + 0.65 * flood_frac))
        else:
            fac_exposure = round(0.2 * flood_frac, 4)

        analyses.append(
            SpatialZoneAnalysis(
                zone_id=zid,
                name=z["name"],
                centroid_lat=z["centroid_lat"],
                centroid_lon=z["centroid_lon"],
                polygon=z["polygon"],
                flood_fraction=round(flood_frac, 4),
                unique_objects_count=len(by_track),
                counts_by_class=dict(counts_by_class),
                people_detected=unique_people,
                people_in_water=people_in_water,
                people_stranded=people_stranded,
                estimated_population_at_risk=pop_at_risk,
                damaged_buildings=damaged_bldgs,
                damaged_roads=damaged_roads,
                inaccessibility_score=round(inaccess, 4),
                critical_facility_exposure=round(fac_exposure, 4),
                exposed_facilities=exposed_names,
                best_route=route,
            )
        )

    return analyses, annotated_graph, accessible_graph
