"""Chennai northeast-monsoon flood synthetic dataset (Oct-Dec window, NavIC/GNSS, DGCA airspace)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw

from disaster_response.georeferencing.transform import (
    horizontal_distance_m,
    project_ground_to_pixel,
)
from disaster_response.ingestion.navic import (
    format_nmea_gga,
    ingest_telemetry_packet,
    simulate_navic_gnss_noise,
)
from disaster_response.schemas.models import (
    CameraIntrinsics,
    DamageLevel,
    DataOrigin,
    DetectionClass,
    FrameTelemetry,
    GroundControlPoint,
    NavSource,
    PersonStatus,
    VehicleStatus,
)

# Chennai bounding box (EPSG:4326)
CHENNAI_BBOX = {
    "lat_min": 12.875,
    "lat_max": 13.105,
    "lon_min": 80.055,
    "lon_max": 80.275,
}

# Chennai International Airport (MAA) DGCA Red Zone (restricted airspace)
MAA_AIRPORT_RESTRICTED = {
    "name": "Chennai International Airport (VOMM/MAA) DGCA Red Zone",
    "lat": 12.9900,
    "lon": 80.1693,
    "radius_m": 5000.0,
    "note": "DGCA Digital Sky Red Zone — UAV operations prohibited without ATC clearance; all demo sorties routed outside.",
}


def sync_frames_with_telemetry(
    frame_timestamps: List[Tuple[int, datetime]],
    telemetry_stream: List[FrameTelemetry],
    max_delta_sec: float = 0.5,
) -> Dict[int, FrameTelemetry]:
    if not telemetry_stream:
        raise ValueError("Telemetry stream is empty.")
    sorted_telem = sorted(telemetry_stream, key=lambda t: t.timestamp)
    telem_times = np.array([t.timestamp.timestamp() for t in sorted_telem], dtype=np.float64)

    synced: Dict[int, FrameTelemetry] = {}
    for frame_id, ts in frame_timestamps:
        t_sec = ts.timestamp()
        idx = int(np.searchsorted(telem_times, t_sec))
        candidates = []
        if idx > 0:
            candidates.append(idx - 1)
        if idx < len(sorted_telem):
            candidates.append(idx)
        best_idx = min(candidates, key=lambda i: abs(telem_times[i] - t_sec))
        if abs(telem_times[best_idx] - t_sec) <= max_delta_sec:
            matched = sorted_telem[best_idx]
            synced[frame_id] = matched.model_copy(
                update={"frame_id": frame_id, "timestamp": ts}
            )
    return synced


def check_flight_plausibility(
    telemetry: Dict[int, FrameTelemetry],
    max_speed_mps: float = 20.0,
) -> Tuple[Dict[int, FrameTelemetry], dict]:
    """Validate UAV frame-to-frame speed <= 20 m/s; split inter-zone transit jumps into separate missions."""
    ordered_fids = sorted(telemetry.keys())
    if not ordered_fids:
        return telemetry, {"missions": {}, "split_events": [], "max_intra_mission_speed_mps": 0.0, "all_missions_plausible": True}

    updated: Dict[int, FrameTelemetry] = {}
    mission_idx = 1
    current_mission = f"M-{mission_idx:02d}"
    split_events: List[dict] = []
    missions_info: Dict[str, dict] = {}
    max_intra_speed = 0.0

    prev_fid = ordered_fids[0]
    updated[prev_fid] = telemetry[prev_fid].model_copy(update={"mission_id": current_mission})
    missions_info[current_mission] = {"frame_ids": [prev_fid], "max_speed_mps": 0.0}

    for fid in ordered_fids[1:]:
        t_prev = telemetry[prev_fid]
        t_curr = telemetry[fid]
        dt = max(1e-3, (t_curr.timestamp - t_prev.timestamp).total_seconds())
        dist_m = horizontal_distance_m(t_prev.lat, t_prev.lon, t_curr.lat, t_curr.lon)
        speed_mps = dist_m / dt

        if speed_mps > max_speed_mps or t_curr.mission_id != t_prev.mission_id:
            if speed_mps > max_speed_mps:
                split_events.append(
                    {
                        "from_frame": prev_fid,
                        "to_frame": fid,
                        "distance_m": round(dist_m, 1),
                        "dt_s": round(dt, 2),
                        "implied_speed_mps": round(speed_mps, 1),
                        "action": f"Split into separate sortie M{mission_idx + 1} (exceeded {max_speed_mps} m/s)",
                    }
                )
            mission_idx += 1
            current_mission = f"M-{mission_idx:02d}"
            missions_info[current_mission] = {"frame_ids": [], "max_speed_mps": 0.0}
        else:
            missions_info[current_mission]["max_speed_mps"] = round(
                max(missions_info[current_mission]["max_speed_mps"], speed_mps), 2
            )
            max_intra_speed = max(max_intra_speed, speed_mps)

        updated[fid] = t_curr.model_copy(update={"mission_id": current_mission})
        missions_info[current_mission]["frame_ids"].append(fid)
        prev_fid = fid

    report = {
        "max_allowed_speed_mps": max_speed_mps,
        "num_missions": len(missions_info),
        "max_intra_mission_speed_mps": round(max_intra_speed, 2),
        "all_missions_plausible": max_intra_speed <= max_speed_mps,
        "missions": missions_info,
        "split_events": split_events,
    }
    return updated, report


def _rect_polygon(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> List[List[float]]:
    return [
        [lon_min, lat_min],
        [lon_max, lat_min],
        [lon_max, lat_max],
        [lon_min, lat_max],
        [lon_min, lat_min],
    ]


def build_chennai_flood_scenario(
    scenario_date: str = "2026-12-01",
    seed: int = 2026,
) -> dict:
    """Build deterministic synthetic Chennai NE-monsoon flood scenario (Oct-Dec window)."""
    parsed_date = date.fromisoformat(scenario_date)
    in_ne_monsoon = parsed_date.month in (10, 11, 12)
    rng = np.random.default_rng(seed)

    intrinsics = CameraIntrinsics.from_sensor_specs(
        image_width=1280,
        image_height=720,
        focal_length_mm=4.5,
        sensor_width_mm=6.4,
        k1=-0.06,
        k2=0.015,
        p1=0.0008,
        p2=-0.0005,
    )

    # Synthetic rectangular areas of interest; not official GCC, Survey of India, or OSM boundaries.
    zones = [
        {
            "zone_id": "Z1-Velachery",
            "name": "Velachery Lake & Buckingham Canal Basin",
            "gcc_zone": "Zone 13 (Adyar) / Ward 177-179 approx",
            "boundary_note": "Synthetic AOI near OSM Nominatim Velachery reference node/14306417136; not a GCC boundary.",
            "osm_reference": "node/14306417136",
            "centroid_lat": 12.9785,
            "centroid_lon": 80.2215,
            "radius_m": 450.0,
            "polygon": _rect_polygon(12.9720, 12.9860, 80.2140, 80.2290),
            "population": 18500,
            "flood_severity_true": 0.86,
            "urban_density": 0.80,
            "facility_exposure": 0.92,
        },
        {
            "zone_id": "Z2-Adyar-Saidapet",
            "name": "Adyar Riverfront & Saidapet Causeway",
            "gcc_zone": "Zone 10 (Kodambakkam) / Zone 13 approx",
            "boundary_note": "Synthetic AOI within OSM Zone 13 Adyar relation/7880736; not the relation boundary.",
            "osm_reference": "relation/7880736",
            "centroid_lat": 13.0165,
            "centroid_lon": 80.2245,
            "radius_m": 420.0,
            "polygon": _rect_polygon(13.0100, 13.0230, 80.2170, 80.2320),
            "population": 16200,
            "flood_severity_true": 0.78,
            "urban_density": 0.85,
            "facility_exposure": 0.88,
        },
        {
            "zone_id": "Z3-Pallikaranai",
            "name": "Pallikaranai Marsh & OMR Lowland",
            "gcc_zone": "Zone 14 (Perungudi) / Ward 188-191 approx",
            "boundary_note": "Synthetic AOI near OSM Nominatim Pallikaranai reference node/964604382; not a GCC boundary.",
            "osm_reference": "node/964604382",
            "centroid_lat": 12.9420,
            "centroid_lon": 80.2130,
            "radius_m": 480.0,
            "polygon": _rect_polygon(12.9350, 12.9490, 80.2050, 80.2210),
            "population": 12400,
            "flood_severity_true": 0.72,
            "urban_density": 0.35,
            "facility_exposure": 0.65,
        },
        {
            "zone_id": "Z4-Mudichur-Tambaram",
            "name": "Mudichur-Tambaram Chembarambakkam Outflow",
            "gcc_zone": "Tambaram Corp / Mudichur approx",
            "boundary_note": "Synthetic AOI near OSM Nominatim Mudichur reference node/306118067; not a GCC boundary.",
            "osm_reference": "node/306118067",
            "centroid_lat": 12.9180,
            "centroid_lon": 80.0880,
            "radius_m": 460.0,
            "polygon": _rect_polygon(12.9110, 12.9250, 80.0800, 80.0960),
            "population": 14800,
            "flood_severity_true": 0.82,
            "urban_density": 0.45,
            "facility_exposure": 0.78,
        },
        {
            "zone_id": "Z5-Cooum-Koyambedu",
            "name": "Cooum River & Koyambedu Market Corridor",
            "gcc_zone": "Zone 8 (Anna Nagar) / Zone 10 approx",
            "boundary_note": "Synthetic AOI near OSM Nominatim Koyambedu reference node/14074374537; not a GCC boundary.",
            "osm_reference": "node/14074374537",
            "centroid_lat": 13.0730,
            "centroid_lon": 80.1950,
            "radius_m": 420.0,
            "polygon": _rect_polygon(13.0660, 13.0800, 80.1870, 80.2030),
            "population": 15000,
            "flood_severity_true": 0.44,
            "urban_density": 0.75,
            "facility_exposure": 0.55,
        },
    ]

    facilities = [
        {"id": "FAC-HOSP-1", "name": "Velachery GCC Relief Centre & PHC", "type": "relief_centre", "lat": 12.9788, "lon": 80.2225, "zone_id": "Z1-Velachery", "criticality": 0.95},
        {"id": "FAC-HOSP-2", "name": "Saidapet Govt Peripheral Hospital", "type": "hospital", "lat": 13.0172, "lon": 80.2238, "zone_id": "Z2-Adyar-Saidapet", "criticality": 1.0},
        {"id": "FAC-SUB-1", "name": "Taramani-Pallikaranai 110kV Substation", "type": "substation", "lat": 12.9432, "lon": 80.2145, "zone_id": "Z3-Pallikaranai", "criticality": 0.85},
        {"id": "FAC-SHLT-1", "name": "Mudichur-Tambaram GCC Relief School", "type": "relief_centre", "lat": 12.9188, "lon": 80.0892, "zone_id": "Z4-Mudichur-Tambaram", "criticality": 0.90},
        {"id": "FAC-WTP-1", "name": "Koyambedu CMWSSB Pumping Station", "type": "water_plant", "lat": 13.0725, "lon": 80.1962, "zone_id": "Z5-Cooum-Koyambedu", "criticality": 0.75},
    ]

    # Chennai OSM-style routing network (flyovers/elevated arterials vs subways/underpasses/causeways)
    road_graph = nx.Graph()
    nodes = {
        "DEPOT_GCC_ADYAR": (13.0065, 80.2560, "GCC Adyar Relief Hub & CMWSSB Yard (ECR)"),
        "DEPOT_SDRF_OMR": (12.9620, 80.2460, "TNSDMA / TN SDRF & Fire-Rescue OMR Base"),
        "DEPOT_NDRF_TAMBARAM": (12.9260, 80.1180, "NDRF Forward Staging & 108 Hub (GST Road)"),
        "DEPOT_GCC_KOYAMBEDU": (13.0785, 80.2090, "GCC Koyambedu Relief Centre & CMWSSB Depot"),
        "N_KATHIPARA": (13.0068, 80.2030, "Kathipara Flyover Interchange (GST Road)"),
        "N_VELACHERY_BYPASS": (12.9835, 80.2285, "Velachery Bypass Elevated Junction"),
        "N_Z1": (12.9785, 80.2215, "Velachery Inner Hub"),
        "N_Z2": (13.0165, 80.2245, "Saidapet / Adyar Hub"),
        "N_Z3": (12.9420, 80.2130, "Pallikaranai-OMR Junction"),
        "N_Z4": (12.9180, 80.0880, "Mudichur Residential Core"),
        "N_Z5": (13.0730, 80.1950, "Koyambedu Market Hub"),
    }
    for nid, (nlat, nlon, label) in nodes.items():
        road_graph.add_node(nid, lat=nlat, lon=nlon, label=label)

    # Each edge carries road_structure: 'flyover' | 'arterial_elevated' | 'surface' | 'subway' | 'underpass' | 'causeway'
    edges = [
        ("DEPOT_GCC_ADYAR", "N_VELACHERY_BYPASS", 3900.0, "Sardar Patel - Taramani Link (Elevated)", "arterial_elevated", False),
        ("N_VELACHERY_BYPASS", "N_Z1", 950.0, "Velachery-Taramani Underpass", "underpass", True),
        ("DEPOT_SDRF_OMR", "N_Z3", 4200.0, "OMR IT Expressway Elevated", "arterial_elevated", False),
        ("DEPOT_SDRF_OMR", "N_VELACHERY_BYPASS", 3100.0, "OMR - Velachery Bypass Elevated", "flyover", False),
        ("N_Z3", "N_Z1", 4300.0, "Pallikaranai-Velachery Causeway", "causeway", True),
        ("DEPOT_GCC_ADYAR", "N_Z2", 3600.0, "Adyar-Saidapet Causeway", "causeway", True),
        ("N_KATHIPARA", "N_Z2", 2600.0, "Anna Salai - Saidapet Elevated Flyover", "flyover", False),
        ("DEPOT_NDRF_TAMBARAM", "N_KATHIPARA", 12800.0, "GST Road Flyover Corridor", "flyover", False),
        ("DEPOT_NDRF_TAMBARAM", "N_Z4", 3400.0, "Mudichur-Tambaram Causeway", "causeway", True),
        ("DEPOT_GCC_KOYAMBEDU", "N_Z5", 1700.0, "Koyambedu Inner Ring Flyover", "flyover", False),
        ("DEPOT_GCC_KOYAMBEDU", "N_Z2", 7100.0, "Madley Subway Link", "subway", True),
        ("N_Z5", "N_KATHIPARA", 7600.0, "Inner Ring Road Elevated (Jawaharlal Nehru Salai)", "arterial_elevated", False),
    ]
    for u, v, length_m, road_name, r_struct, flooded in edges:
        road_graph.add_edge(
            u,
            v,
            length_m=length_m,
            road_name=road_name,
            road_structure=r_struct,
            flooded=flooded,
            accessible=not flooded,
        )

    depots = [
        {
            "depot_id": "DEPOT_GCC_ADYAR",
            "name": "GCC Adyar Relief Hub & CMWSSB Yard",
            "node_id": "DEPOT_GCC_ADYAR",
            "lat": nodes["DEPOT_GCC_ADYAR"][0],
            "lon": nodes["DEPOT_GCC_ADYAR"][1],
            "inventory": {"gcc_relief_team": 3, "sdrf_ndrf_team": 2, "inflatable_boat": 3, "ambulance_108": 3, "cmwssb_pump_team": 3, "medical_unit": 2},
        },
        {
            "depot_id": "DEPOT_SDRF_OMR",
            "name": "TNSDMA / TN SDRF & Fire-Rescue OMR Base",
            "node_id": "DEPOT_SDRF_OMR",
            "lat": nodes["DEPOT_SDRF_OMR"][0],
            "lon": nodes["DEPOT_SDRF_OMR"][1],
            "inventory": {"gcc_relief_team": 2, "sdrf_ndrf_team": 4, "inflatable_boat": 5, "ambulance_108": 3, "cmwssb_pump_team": 3, "medical_unit": 3},
        },
        {
            "depot_id": "DEPOT_NDRF_TAMBARAM",
            "name": "NDRF 4th Bn Forward Staging & 108 Hub",
            "node_id": "DEPOT_NDRF_TAMBARAM",
            "lat": nodes["DEPOT_NDRF_TAMBARAM"][0],
            "lon": nodes["DEPOT_NDRF_TAMBARAM"][1],
            "inventory": {"gcc_relief_team": 2, "sdrf_ndrf_team": 4, "inflatable_boat": 4, "ambulance_108": 4, "cmwssb_pump_team": 2, "medical_unit": 3},
        },
        {
            "depot_id": "DEPOT_GCC_KOYAMBEDU",
            "name": "GCC Koyambedu Relief Centre & CMWSSB Depot",
            "node_id": "DEPOT_GCC_KOYAMBEDU",
            "lat": nodes["DEPOT_GCC_KOYAMBEDU"][0],
            "lon": nodes["DEPOT_GCC_KOYAMBEDU"][1],
            "inventory": {"gcc_relief_team": 3, "sdrf_ndrf_team": 2, "inflatable_boat": 2, "ambulance_108": 3, "cmwssb_pump_team": 4, "medical_unit": 2},
        },
    ]

    # Sentinel-1 SAR (primary under monsoon cloud) + Sentinel-2 (cloudy/partially masked) across Chennai
    sat_h, sat_w = 180, 180
    lats = np.linspace(CHENNAI_BBOX["lat_max"], CHENNAI_BBOX["lat_min"], sat_h)
    lons = np.linspace(CHENNAI_BBOX["lon_min"], CHENNAI_BBOX["lon_max"], sat_w)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # Permanent rivers/canals (Adyar & Cooum rivers + coast strip)
    adyar_river = np.abs((lat_grid - (13.016 - 0.35 * (lon_grid - 80.22)))) < 0.0014
    cooum_river = np.abs((lat_grid - (13.074 - 0.12 * (lon_grid - 80.19)))) < 0.0012
    bay_of_bengal = lon_grid > 80.268
    perm_water = adyar_river | cooum_river | bay_of_bengal

    flood_field = np.zeros((sat_h, sat_w), dtype=np.float32)
    urban_double_bounce_mask = np.zeros((sat_h, sat_w), dtype=bool)
    radar_shadow_mask = np.zeros((sat_h, sat_w), dtype=bool)

    for z in zones:
        d_lat_m = (lat_grid - z["centroid_lat"]) * 111_000.0
        d_lon_m = (lon_grid - z["centroid_lon"]) * 108_400.0
        dist_m = np.hypot(d_lat_m, d_lon_m)
        plume = z["flood_severity_true"] * np.exp(-0.5 * (dist_m / (z["radius_m"] * 0.95)) ** 2)
        flood_field = np.maximum(flood_field, plume)
        # Urban SAR double-bounce pockets inside high-density flooded wards
        if z["urban_density"] >= 0.75:
            db_pocket = (dist_m < 140.0) & (dist_m > 65.0) & (lat_grid > z["centroid_lat"])
            urban_double_bounce_mask |= db_pocket
        # Radar shadow strip behind tall corridor structures
        sh_pocket = (dist_m < 120.0) & (lon_grid < z["centroid_lon"] - 0.0015)
        radar_shadow_mask |= sh_pocket

    noise = rng.normal(0.0, 0.035, size=(sat_h, sat_w)).astype(np.float32)
    true_new_flood = (flood_field + noise > 0.43) & (~perm_water)
    water_post = perm_water | true_new_flood

    sar_pre_db = np.where(perm_water, -19.5, -9.2) + rng.normal(0.0, 1.0, size=(sat_h, sat_w))
    sar_post_db = np.where(water_post, -19.0, -9.0) + rng.normal(0.0, 1.1, size=(sat_h, sat_w))
    # Inject realistic urban SAR limits: bright double-bounce (-4.5 dB) & dark shadow (-18.5 dB)
    sar_post_db = np.where(urban_double_bounce_mask & true_new_flood, -4.8, sar_post_db)
    sar_post_db = np.where(radar_shadow_mask & (~true_new_flood), -18.3, sar_post_db)

    # Sentinel-2 optical (with monsoon cloud mask flag over ~35% of scene)
    cloud_mask = ((lat_grid > 12.96) & (lat_grid < 13.03) & (lon_grid > 80.10) & (lon_grid < 80.19))
    s2_pre_green = np.where(perm_water, 0.14, 0.17) + rng.normal(0.0, 0.015, size=(sat_h, sat_w))
    s2_pre_nir = np.where(perm_water, 0.04, 0.33) + rng.normal(0.0, 0.02, size=(sat_h, sat_w))
    s2_post_green = np.where(water_post, 0.19, 0.17) + rng.normal(0.0, 0.015, size=(sat_h, sat_w))
    s2_post_nir = np.where(water_post, 0.04, 0.31) + rng.normal(0.0, 0.02, size=(sat_h, sat_w))

    satellite = {
        "source_label": "synthetic_chennai_sar_change_detection (Sentinel-1-like VV + Sentinel-2-like NDWI)",
        "data_origin": DataOrigin.SYNTHETIC.value,
        "bounds": dict(CHENNAI_BBOX),
        "shape": [sat_h, sat_w],
        "sar_pre_db": sar_pre_db.astype(np.float32),
        "sar_post_db": sar_post_db.astype(np.float32),
        "cloud_mask": cloud_mask,
        "s2_pre": {
            "green": np.clip(s2_pre_green, 0.01, 1.0).astype(np.float32),
            "nir": np.clip(s2_pre_nir, 0.01, 1.0).astype(np.float32),
        },
        "s2_post": {
            "green": np.clip(s2_post_green, 0.01, 1.0).astype(np.float32),
            "nir": np.clip(s2_post_nir, 0.01, 1.0).astype(np.float32),
        },
        "true_new_flood_mask": true_new_flood,
        "true_urban_double_bounce_mask": urban_double_bounce_mask,
        "true_radar_shadow_mask": radar_shadow_mask,
    }

    # Well-separated ground objects in all 5 Chennai zones
    ground_objects = [
        # Z1-Velachery (M1)
        {"id": "OBJ-1", "class": DetectionClass.PERSON, "lat": 12.97865, "lon": 80.22130, "status": PersonStatus.IN_WATER.value, "damage": None, "zone_id": "Z1-Velachery", "small": True},
        {"id": "OBJ-2", "class": DetectionClass.PERSON, "lat": 12.97840, "lon": 80.22170, "status": PersonStatus.STRANDED.value, "damage": None, "zone_id": "Z1-Velachery", "small": False},
        {"id": "OBJ-3", "class": DetectionClass.BUILDING, "lat": 12.97820, "lon": 80.22200, "status": None, "damage": DamageLevel.DESTROYED, "zone_id": "Z1-Velachery", "small": False},
        {"id": "OBJ-4", "class": DetectionClass.ROAD_SEGMENT, "lat": 12.97800, "lon": 80.22140, "status": None, "damage": DamageLevel.DESTROYED, "zone_id": "Z1-Velachery", "small": False},
        # Z2-Adyar-Saidapet (M2)
        {"id": "OBJ-5", "class": DetectionClass.VEHICLE, "lat": 13.01665, "lon": 80.22425, "status": VehicleStatus.PARTIALLY_SUBMERGED.value, "damage": None, "zone_id": "Z2-Adyar-Saidapet", "small": False},
        {"id": "OBJ-6", "class": DetectionClass.PERSON, "lat": 13.01635, "lon": 80.22485, "status": PersonStatus.STRANDED.value, "damage": None, "zone_id": "Z2-Adyar-Saidapet", "small": False},
        {"id": "OBJ-7", "class": DetectionClass.BUILDING, "lat": 13.01610, "lon": 80.22410, "status": None, "damage": DamageLevel.MAJOR, "zone_id": "Z2-Adyar-Saidapet", "small": False},
        # Z3-Pallikaranai (M3)
        {"id": "OBJ-8", "class": DetectionClass.VEHICLE, "lat": 12.94220, "lon": 80.21275, "status": VehicleStatus.SUBMERGED.value, "damage": None, "zone_id": "Z3-Pallikaranai", "small": False},
        {"id": "OBJ-9", "class": DetectionClass.BUILDING, "lat": 12.94180, "lon": 80.21330, "status": None, "damage": DamageLevel.MAJOR, "zone_id": "Z3-Pallikaranai", "small": False},
        {"id": "OBJ-10", "class": DetectionClass.PERSON, "lat": 12.94205, "lon": 80.21235, "status": PersonStatus.IN_WATER.value, "damage": None, "zone_id": "Z3-Pallikaranai", "small": True},
        # Z4-Mudichur-Tambaram (M4)
        {"id": "OBJ-11", "class": DetectionClass.ROAD_SEGMENT, "lat": 12.91825, "lon": 80.08790, "status": None, "damage": DamageLevel.DESTROYED, "zone_id": "Z4-Mudichur-Tambaram", "small": False},
        {"id": "OBJ-12", "class": DetectionClass.BUILDING, "lat": 12.91785, "lon": 80.08760, "status": None, "damage": DamageLevel.MAJOR, "zone_id": "Z4-Mudichur-Tambaram", "small": False},
        {"id": "OBJ-13", "class": DetectionClass.PERSON, "lat": 12.91775, "lon": 80.08830, "status": PersonStatus.IN_WATER.value, "damage": None, "zone_id": "Z4-Mudichur-Tambaram", "small": True},
        # Z5-Cooum-Koyambedu (M5)
        {"id": "OBJ-14", "class": DetectionClass.VEHICLE, "lat": 13.07315, "lon": 80.19520, "status": VehicleStatus.CLEAR.value, "damage": None, "zone_id": "Z5-Cooum-Koyambedu", "small": False},
        {"id": "OBJ-15", "class": DetectionClass.BUILDING, "lat": 13.07285, "lon": 80.19485, "status": None, "damage": DamageLevel.MINOR, "zone_id": "Z5-Cooum-Koyambedu", "small": False},
        {"id": "OBJ-16", "class": DetectionClass.PERSON, "lat": 13.07325, "lon": 80.19465, "status": PersonStatus.ON_DRY_GROUND.value, "damage": None, "zone_id": "Z5-Cooum-Koyambedu", "small": False},
    ]

    # 5 separate UAV sorties (3 frames each = 15 frames), <= 14 m/s inside each sortie, outside MAA Red Zone
    sortie_specs = [
        # (mission_id, base_lat, base_lon, dlat, dlon, yaw, pitch, fmt, navic_sats, gps_sats, gagan, hdop)
        ("M1", 12.97855, 80.22140, -0.00010, 0.00012, 110.0, -78.0, "NMEA-GI", 5, 0, False, 1.1),
        ("M2", 13.01655, 80.22425, -0.00010, 0.00012, 115.0, -80.0, "UBX-NAV-PVT", 4, 7, True, 0.9),
        ("M3", 12.94210, 80.21280, -0.00010, 0.00012, 108.0, -79.0, "NMEA-GI", 5, 0, False, 1.2),
        # M4 simulates NavIC occlusion (< 4 sats => triggers automatic multi-GNSS fallback)
        ("M4", 12.91815, 80.08795, -0.00010, 0.00012, 112.0, -80.0, "MAVLINK-GPS_RAW_INT", 2, 8, False, 1.4),
        # M5 simulates GPS-only fallback (0 NavIC sats => fallback triggered)
        ("M5", 13.07315, 80.19490, -0.00010, 0.00012, 114.0, -82.0, "NMEA-GP", 0, 7, False, 1.5),
    ]

    # 03:30:00 UTC == 09:00:00 IST on scenario_date
    t_base_utc = datetime.combine(parsed_date, time(3, 30, 0), tzinfo=timezone.utc)

    true_telemetry: Dict[int, FrameTelemetry] = {}
    telemetry_stream: List[FrameTelemetry] = []
    frame_timestamps: List[Tuple[int, datetime]] = []
    frames: List[np.ndarray] = []
    gcps: List[GroundControlPoint] = []

    class_colors = {
        DetectionClass.PERSON: (255, 132, 22),
        DetectionClass.VEHICLE: (224, 48, 60),
        DetectionClass.BUILDING: (218, 214, 198),
        DetectionClass.ROAD_SEGMENT: (110, 94, 78),
    }

    fid = 0
    for s_idx, (mid, blat, blon, dlat, dlon, yaw, pitch, fmt, n_navic, n_gps, gagan, hdop) in enumerate(sortie_specs):
        # Each mission starts 10 minutes after the previous (plausible road relocation between sorties)
        mission_t0 = t_base_utc + timedelta(minutes=10 * s_idx)
        for step in range(3):
            ts = mission_t0 + timedelta(seconds=step * 2)
            u_lat = blat + step * dlat
            u_lon = blon + step * dlon

            # Verify DGCA MAA Airport 5 km Red Zone geofence compliance
            dist_maa = horizontal_distance_m(
                u_lat, u_lon, MAA_AIRPORT_RESTRICTED["lat"], MAA_AIRPORT_RESTRICTED["lon"]
            )
            assert dist_maa > MAA_AIRPORT_RESTRICTED["radius_m"], (
                f"Sortie {mid} violates MAA Airport Red Zone ({dist_maa:.0f} m <= 5000 m)"
            )

            t_true = FrameTelemetry(
                frame_id=fid,
                mission_id=mid,
                timestamp=ts,
                lat=u_lat,
                lon=u_lon,
                altitude_m=83.0,          # Chennai ~8 m MSL -> ~75 m AGL
                ground_elevation_m=8.0,
                yaw_deg=yaw + step * 1.5,
                pitch_deg=pitch,
                roll_deg=float(rng.uniform(-1.0, 1.0)),
                nav_source=NavSource.NAVIC,
                navic_sats_used=n_navic,
                navic_fallback_triggered=(n_navic < 4),
                hdop=hdop,
                pdop=round(hdop * 1.45, 2),
                fix_quality=2 if gagan else 1,
                raw_sentence_format=fmt,
            )
            true_telemetry[fid] = t_true

            # First parse raw NavIC/UBX/MAVLink packet to derive nav_source & fallback flags cleanly
            if fmt == "NMEA-GI":
                pkt = {
                    "format": "NMEA",
                    "sentence": format_nmea_gga("GI", ts, u_lat, u_lon, 1, n_navic, hdop, 83.0),
                    "frame_id": fid, "mission_id": mid, "yaw_deg": t_true.yaw_deg,
                    "pitch_deg": t_true.pitch_deg, "roll_deg": t_true.roll_deg,
                    "ground_elevation_m": 8.0, "has_navic_l5_s_rx": True,
                }
            elif fmt == "NMEA-GP":
                pkt = {
                    "format": "NMEA",
                    "sentence": format_nmea_gga("GP", ts, u_lat, u_lon, 1, n_gps, hdop, 83.0),
                    "frame_id": fid, "mission_id": mid, "yaw_deg": t_true.yaw_deg,
                    "pitch_deg": t_true.pitch_deg, "roll_deg": t_true.roll_deg,
                    "ground_elevation_m": 8.0, "has_navic_l5_s_rx": False, "navic_sats_used": 0,
                }
            elif fmt == "UBX-NAV-PVT":
                pkt = {
                    "format": "UBX-NAV-PVT", "frame_id": fid, "mission_id": mid,
                    "timestamp": ts, "lat_deg": u_lat, "lon_deg": u_lon, "h_msl_m": 83.0,
                    "ground_elevation_m": 8.0, "yaw_deg": t_true.yaw_deg,
                    "pitch_deg": t_true.pitch_deg, "roll_deg": t_true.roll_deg,
                    "navic_sats_used": n_navic, "gps_sats_used": n_gps,
                    "gagan_sbas": gagan, "hdop": hdop, "has_navic_l5_s_rx": True,
                    "prefer_combined": True,
                }
            else:  # MAVLINK-GPS_RAW_INT
                pkt = {
                    "format": "MAVLINK-GPS_RAW_INT", "frame_id": fid, "mission_id": mid,
                    "timestamp": ts, "lat_e7": int(round(u_lat * 1e7)), "lon_e7": int(round(u_lon * 1e7)),
                    "alt_mm": 83000, "ground_elevation_m": 8.0,
                    "yaw_deg": t_true.yaw_deg, "pitch_deg": t_true.pitch_deg, "roll_deg": t_true.roll_deg,
                    "navic_sats_used": n_navic, "satellites_visible": n_navic + n_gps,
                    "eph": int(round(hdop * 100)), "fix_type": 3, "has_navic_l5_s_rx": True,
                }

            parsed_t = ingest_telemetry_packet(pkt, parsed_date)
            n_lat, n_lon, n_alt = simulate_navic_gnss_noise(
                rng, u_lat, u_lon, 83.0, parsed_t.nav_source, hdop, parsed_t.fix_quality
            )
            noisy_t = parsed_t.model_copy(
                update={
                    "lat": n_lat,
                    "lon": n_lon,
                    "altitude_m": n_alt,
                    "yaw_deg": t_true.yaw_deg + float(rng.normal(0.0, 0.35)),
                    "pitch_deg": max(-89.9, min(-10.0, t_true.pitch_deg + float(rng.normal(0.0, 0.35)))),
                    "roll_deg": t_true.roll_deg + float(rng.normal(0.0, 0.35)),
                }
            )
            telemetry_stream.append(noisy_t)
            frame_timestamps.append((fid, ts))

            # Render synthetic Chennai aerial frame
            zone_match = min(
                zones,
                key=lambda z: (z["centroid_lat"] - u_lat) ** 2 + (z["centroid_lon"] - u_lon) ** 2,
            )
            flood_sev = zone_match["flood_severity_true"]
            bg_col = (42, 84, 114) if flood_sev > 0.55 else (82, 114, 76)
            img = Image.new("RGB", (intrinsics.image_width, intrinsics.image_height), bg_col)
            draw = ImageDraw.Draw(img)

            for stripe in range(0, intrinsics.image_height, 85):
                draw.line(
                    [(0, stripe), (intrinsics.image_width, stripe + 20)],
                    fill=(max(10, bg_col[0] - 8), min(250, bg_col[1] + 5), min(250, bg_col[2] + 8)),
                    width=5,
                )
            draw.polygon(
                [(0, 460), (intrinsics.image_width, 390), (intrinsics.image_width, 455), (0, 525)],
                fill=(74, 78, 82),
            )
            if flood_sev > 0.40:
                draw.ellipse([210, 130, 1070, 445], fill=(38, 82, 116))

            for obj in ground_objects:
                px = project_ground_to_pixel(obj["lat"], obj["lon"], 8.0, t_true, intrinsics)
                if px is None:
                    continue
                u_px, v_px = px
                if not (45 < u_px < intrinsics.image_width - 45 and 45 < v_px < intrinsics.image_height - 45):
                    continue

                if obj["class"] == DetectionClass.PERSON:
                    bw, bh = (7, 10) if obj.get("small") else (12, 16)
                elif obj["class"] == DetectionClass.VEHICLE:
                    bw, bh = (28, 20)
                elif obj["class"] == DetectionClass.BUILDING:
                    bw, bh = (56, 46)
                else:
                    bw, bh = (66, 26)

                x1, y1 = int(u_px - bw / 2), int(v_px - bh)
                x2, y2 = int(u_px + bw / 2), int(v_px)

                pad_ctx = 8
                if obj["status"] in (PersonStatus.IN_WATER.value, VehicleStatus.SUBMERGED.value):
                    draw.rectangle([x1 - pad_ctx, y1 - pad_ctx, x2 + pad_ctx, y2 + pad_ctx], fill=(36, 80, 118))
                elif obj["status"] in (PersonStatus.STRANDED.value, VehicleStatus.PARTIALLY_SUBMERGED.value):
                    draw.rectangle([x1 - pad_ctx, y1 - pad_ctx, x2 + pad_ctx, y2 + pad_ctx], fill=(54, 96, 112))
                elif obj["status"] in (PersonStatus.ON_DRY_GROUND.value, VehicleStatus.CLEAR.value):
                    draw.rectangle([x1 - pad_ctx, y1 - pad_ctx, x2 + pad_ctx, y2 + pad_ctx], fill=(86, 118, 78))

                col = class_colors[obj["class"]]
                draw.rectangle([x1, y1, x2, y2], fill=col, outline=(28, 28, 28), width=1)
                if obj["damage"] == DamageLevel.DESTROYED:
                    draw.rectangle([x1 + 6, y1 + 6, x1 + max(12, bw // 3), y1 + max(12, bh // 3)], fill=(170, 36, 30))
                elif obj["damage"] == DamageLevel.MAJOR:
                    draw.rectangle([x1 + 5, y1 + 5, x1 + max(9, bw // 4), y1 + max(9, bh // 4)], fill=(175, 42, 34))
                elif obj["damage"] == DamageLevel.MINOR:
                    draw.rectangle([x1 + 4, y1 + 4, x1 + 8, y1 + 8], fill=(165, 95, 40))

                # Collect simulated GCPs across all frames/nav_sources
                if step in (0, 2) and obj["id"] in {
                    "OBJ-1", "OBJ-3", "OBJ-5", "OBJ-7", "OBJ-8", "OBJ-9", "OBJ-11", "OBJ-12", "OBJ-14", "OBJ-15"
                }:
                    gcps.append(
                        GroundControlPoint(
                            gcp_id=f"GCP-{obj['id']}-F{fid}",
                            frame_id=fid,
                            pixel_x=float(u_px),
                            pixel_y=float(v_px),
                            true_lat=obj["lat"],
                            true_lon=obj["lon"],
                            true_elevation_m=8.0,
                            nav_source=parsed_t.nav_source,
                            data_origin=DataOrigin.SYNTHETIC,
                        )
                    )

            frames.append(np.asarray(img, dtype=np.uint8))
            fid += 1

    synced = sync_frames_with_telemetry(frame_timestamps, telemetry_stream)
    checked_telemetry, flight_report = check_flight_plausibility(synced, max_speed_mps=20.0)

    return {
        "metadata": {
            "schema_version": "1.2.0",
            "crs": "EPSG:4326",
            "metric_crs": "EPSG:32644",
            "scenario": f"Chennai Northeast Monsoon Flood Demo ({scenario_date})",
            "scenario_date": scenario_date,
            "ne_monsoon_window_oct_dec": in_ne_monsoon,
            "data_origin": DataOrigin.SYNTHETIC.value,
            "data_source": "synthetic_chennai_disaster_response_demo",
            "alignment": "Demonstration workflow inspired by DMSP, Sentinel-1 SAR, NavIC/Multi-GNSS, and Chennai response",
            "zone_reference_source": "OSM Nominatim place/zone references; AOI polygons are synthetic rectangles",
            "osm_attribution": "© OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright",
            "georef_method": "brown_conrady_undistort_ned_ray_utm44n_wgs84",
            "dgca_airspace_note": MAA_AIRPORT_RESTRICTED["note"],
            "assumptions": [
                "Flat local coastal terrain at 8.0 m MSL (no DEM relief)",
                "Known calibrated pinhole + Brown-Conrady camera intrinsics",
                "Simulated NavIC/GNSS noise model scaled by HDOP; simulation only, not real NavIC field data",
                "Synthetic rectangular areas of interest anchored to OSM Nominatim place/zone references; not official GCC or Survey of India boundaries",
                "Synthetic placeholder facilities, depots, road graph, satellite arrays, and UAV footage; no operational assets or real imagery are represented",
                "Airport restriction is a simplified 5 km demo geofence, not a DGCA Digital Sky authorization or complete airspace determination",
                f"Deterministic RNG seed={seed}",
            ],
            "origin": {"lat": 12.985, "lon": 80.200},
        },
        "chennai_bbox": CHENNAI_BBOX,
        "restricted_airspace": MAA_AIRPORT_RESTRICTED,
        "intrinsics": intrinsics,
        "frames": frames,
        "telemetry": checked_telemetry,
        "true_telemetry": true_telemetry,
        "flight_plausibility": flight_report,
        "gcps": gcps,
        "satellite": satellite,
        "zones": zones,
        "road_graph": road_graph,
        "facilities": facilities,
        "depots": depots,
        "ground_truth_objects": ground_objects,
    }
