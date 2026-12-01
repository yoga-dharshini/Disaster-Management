"""Multi-agent decision-support system for Chennai flood assessment & NavIC-aware response."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from disaster_response.georeferencing import (
    estimate_position_uncertainty_m,
    evaluate_georeferencing,
    georeference_bbox,
)
from disaster_response.perception import (
    EdgePerformanceMetrics,
    EdgeUAVDetector,
    RawPixelDetection,
    SatelliteFloodDetector,
    SatelliteFloodResult,
    assign_cross_frame_tracks,
)
from disaster_response.schemas.models import (
    DamageLevel,
    DataOrigin,
    DetectionRecord,
    DetectionSource,
    GeorefEvaluationSummary,
    PersonStatus,
    Recommendation,
    ResourceAllocation,
    VehicleStatus,
    ZoneSummary,
)
from disaster_response.spatial import (
    SpatialZoneAnalysis,
    analyze_spatial_context,
    assign_zones_to_detections,
)


@dataclass
class AgentLogEntry:
    agent: str
    step: int
    summary: str
    details: dict


class ImageInterpretationAgent:
    """Runs edge UAV detector + Sentinel-1 SAR primary flood detector (with urban SAR limits)."""

    name = "ImageInterpretationAgent"

    def __init__(self, frame_skip: int = 1, downscale_factor: float = 1.0) -> None:
        self.uav_detector = EdgeUAVDetector(
            frame_skip=frame_skip, downscale_factor=downscale_factor
        )
        self.sat_detector = SatelliteFloodDetector()

    def run(
        self, scenario: dict
    ) -> Tuple[List[RawPixelDetection], EdgePerformanceMetrics, SatelliteFloodResult, AgentLogEntry]:
        raw_dets, edge_metrics = self.uav_detector.run(scenario["frames"])
        sat_result = self.sat_detector.detect(scenario["satellite"], scenario["zones"])
        small_cnt = sum(1 for d in raw_dets if d.small_object_flag)
        log = AgentLogEntry(
            agent=self.name,
            step=1,
            summary=(
                f"Detected {len(raw_dets)} NMS-filtered UAV instances ({small_cnt} small-object flagged) "
                f"across {edge_metrics.processed_frames}/{edge_metrics.total_frames} frames "
                f"({edge_metrics.effective_fps} FPS, {edge_metrics.mean_latency_ms} ms/frame); "
                f"Sentinel-1 SAR mapped {sat_result.flood_area_km2} km^2 flood "
                f"({sat_result.low_confidence_area_km2} km^2 urban SAR low-confidence)."
            ),
            details={
                "model_name": edge_metrics.model_name,
                "model_version": edge_metrics.model_version,
                "model_size_kb": edge_metrics.model_size_kb,
                "effective_fps": edge_metrics.effective_fps,
                "mean_latency_ms": edge_metrics.mean_latency_ms,
                "process_rss_mb": edge_metrics.process_rss_mb,
                "small_object_count": small_cnt,
                "satellite_flood_area_km2": sat_result.flood_area_km2,
                "low_confidence_area_km2": sat_result.low_confidence_area_km2,
                "cloud_cover_fraction": sat_result.cloud_cover_fraction,
            },
        )
        return raw_dets, edge_metrics, sat_result, log


class SpatialReasoningAgent:
    """Georeferences via UTM 44N + NavIC/GNSS uncertainty, tracks across frames, and routes on OSM."""

    name = "SpatialReasoningAgent"

    def run(
        self,
        raw_dets: List[RawPixelDetection],
        sat_result: SatelliteFloodResult,
        scenario: dict,
        video_fps: float = 2.0,
    ) -> Tuple[
        List[DetectionRecord],
        dict,
        GeorefEvaluationSummary,
        List[SpatialZoneAnalysis],
        object,
        object,
        AgentLogEntry,
    ]:
        telemetry = scenario["telemetry"]
        intrinsics = scenario["intrinsics"]
        data_origin = DataOrigin(scenario["metadata"].get("data_origin", "synthetic"))

        georef_dets: List[DetectionRecord] = []
        for raw in raw_dets:
            telem = telemetry.get(raw.frame_id)
            if telem is None:
                continue
            lat, lon = georeference_bbox(
                raw.bbox_px, telem, intrinsics, anchor="bottom_center"
            )
            u_mid = 0.5 * (raw.bbox_px[0] + raw.bbox_px[2])
            v_bot = raw.bbox_px[3]
            pos_err_m, gsd_cm = estimate_position_uncertainty_m(
                u_mid, v_bot, telem, intrinsics
            )

            georef_dets.append(
                DetectionRecord(
                    mission_id=telem.mission_id,
                    detection_class=raw.detection_class,
                    confidence=raw.confidence,
                    status=raw.status,
                    damage_level=raw.damage_level,
                    bbox_px=raw.bbox_px,
                    lat=lat,
                    lon=lon,
                    pos_error_est_m=pos_err_m,
                    gsd_cm=gsd_cm,
                    small_object_flag=raw.small_object_flag,
                    timestamp=telem.timestamp,
                    timestamp_ist=telem.timestamp_ist,
                    frame_id=raw.frame_id,
                    video_time_s=round(raw.frame_id / video_fps, 2),
                    nav_source=telem.nav_source,
                    navic_sats_used=telem.navic_sats_used,
                    navic_fallback_triggered=telem.navic_fallback_triggered,
                    hdop=telem.hdop,
                    source=DetectionSource.UAV,
                    data_origin=data_origin,
                )
            )

        georef_dets = assign_zones_to_detections(georef_dets, scenario["zones"])
        tracked_dets, unique_summary = assign_cross_frame_tracks(georef_dets, match_radius_m=8.0)

        gcp_eval = evaluate_georeferencing(
            scenario["gcps"], telemetry, intrinsics, target_threshold_m=10.0
        )
        spatial_zones, annotated_graph, accessible_graph = analyze_spatial_context(
            scenario["zones"],
            tracked_dets,
            sat_result,
            scenario["road_graph"],
            scenario["facilities"],
            scenario["depots"],
        )

        severed = [sz.zone_id for sz in spatial_zones if not sz.best_route.reachable_by_road]
        fb_frames = [fid for fid, t in telemetry.items() if t.navic_fallback_triggered]
        log = AgentLogEntry(
            agent=self.name,
            step=2,
            summary=(
                f"Tracked {unique_summary['total_unique_objects']} unique Chennai objects via UTM 44N + "
                f"point-in-polygon; GCP mean error={gcp_eval.mean_error_m} m (N={gcp_eval.num_gcps}, "
                f"<=10m: {gcp_eval.passes_target}); NavIC fallback triggered on frames {fb_frames}; "
                f"subway/causeway-severed zones: {severed or ['none']}."
            ),
            details={
                "unique_objects_summary": unique_summary["unique_counts_by_class"],
                "gcp_mean_error_m": gcp_eval.mean_error_m,
                "by_nav_source": {k: v.model_dump() for k, v in gcp_eval.by_nav_source.items()},
                "navic_fallback_frames": fb_frames,
                "road_severed_zones": severed,
            },
        )
        return (
            tracked_dets,
            unique_summary,
            gcp_eval,
            spatial_zones,
            annotated_graph,
            accessible_graph,
            log,
        )


class DamageAnalysisAgent:
    """Fuses UAV structural damage + person/vehicle hazard status with SAR/optical flood extent."""

    name = "DamageAnalysisAgent"

    _STRUCT_DAMAGE_WEIGHTS = {
        DamageLevel.NONE: 0.0,
        DamageLevel.MINOR: 0.3,
        DamageLevel.MAJOR: 0.7,
        DamageLevel.DESTROYED: 1.0,
    }

    _STATUS_RISK_WEIGHTS = {
        PersonStatus.IN_WATER.value: 1.0,
        PersonStatus.STRANDED.value: 0.75,
        PersonStatus.ON_DRY_GROUND.value: 0.1,
        PersonStatus.UNKNOWN.value: 0.4,
        VehicleStatus.SUBMERGED.value: 0.9,
        VehicleStatus.PARTIALLY_SUBMERGED.value: 0.6,
        VehicleStatus.CLEAR.value: 0.0,
        VehicleStatus.UNKNOWN.value: 0.3,
    }

    def run(
        self,
        detections: List[DetectionRecord],
        spatial_zones: List[SpatialZoneAnalysis],
    ) -> Tuple[Dict[str, float], AgentLogEntry]:
        severity_by_zone: Dict[str, float] = {}
        for sz in spatial_zones:
            z_dets = [d for d in detections if d.zone_id == sz.zone_id]
            by_track: Dict[str, DetectionRecord] = {}
            for d in z_dets:
                if d.track_id not in by_track or d.confidence > by_track[d.track_id].confidence:
                    by_track[d.track_id] = d

            if by_track:
                track_scores = []
                for d in by_track.values():
                    if d.damage_level is not None:
                        track_scores.append(self._STRUCT_DAMAGE_WEIGHTS[d.damage_level])
                    else:
                        track_scores.append(self._STATUS_RISK_WEIGHTS.get(d.status or "unknown", 0.3))
                mean_uav_sev = sum(track_scores) / len(track_scores)
            else:
                mean_uav_sev = 0.0

            fused_sev = min(
                1.0,
                0.55 * sz.flood_fraction
                + 0.30 * mean_uav_sev
                + 0.15 * min(1.0, (sz.damaged_buildings + sz.damaged_roads + sz.people_in_water) / 3.0),
            )
            severity_by_zone[sz.zone_id] = round(fused_sev, 4)

        worst_zone = max(severity_by_zone, key=severity_by_zone.get)
        log = AgentLogEntry(
            agent=self.name,
            step=3,
            summary=f"Fused UAV damage/status + Sentinel-1 SAR flood extent; highest severity in {worst_zone} ({severity_by_zone[worst_zone]:.2f}).",
            details={"severity_by_zone": severity_by_zone},
        )
        return severity_by_zone, log


class PrioritisationAgent:
    """Computes transparent, weighted priority scores and ranks Chennai zones."""

    name = "PrioritisationAgent"

    def __init__(
        self,
        w_people: float = 0.30,
        w_severity: float = 0.30,
        w_inaccess: float = 0.20,
        w_facility: float = 0.20,
    ) -> None:
        self.w_people = w_people
        self.w_severity = w_severity
        self.w_inaccess = w_inaccess
        self.w_facility = w_facility

    def run(
        self,
        spatial_zones: List[SpatialZoneAnalysis],
        severity_by_zone: Dict[str, float],
    ) -> Tuple[List[Tuple[ZoneSummary, SpatialZoneAnalysis, Dict[str, float]]], AgentLogEntry]:
        max_pop = max(1, max(sz.estimated_population_at_risk for sz in spatial_zones))
        scored: List[Tuple[float, ZoneSummary, SpatialZoneAnalysis, Dict[str, float]]] = []

        for sz in spatial_zones:
            pop_norm = sz.estimated_population_at_risk / max_pop
            sev = severity_by_zone[sz.zone_id]
            inacc = sz.inaccessibility_score
            fac = sz.critical_facility_exposure

            score = (
                self.w_people * pop_norm
                + self.w_severity * sev
                + self.w_inaccess * inacc
                + self.w_facility * fac
            )
            breakdown = {
                "people_at_risk_norm": round(pop_norm, 3),
                "severity": round(sev, 3),
                "inaccessibility": round(inacc, 3),
                "facility_exposure": round(fac, 3),
                "weighted_score": round(score, 4),
            }
            summary = ZoneSummary(
                zone_id=sz.zone_id,
                name=sz.name,
                centroid_lat=sz.centroid_lat,
                centroid_lon=sz.centroid_lon,
                flood_fraction=sz.flood_fraction,
                unique_objects_count=sz.unique_objects_count,
                counts_by_class=sz.counts_by_class,
                people_detected=sz.people_detected,
                people_in_water=sz.people_in_water,
                people_stranded=sz.people_stranded,
                estimated_population_at_risk=sz.estimated_population_at_risk,
                damaged_buildings=sz.damaged_buildings,
                damaged_roads=sz.damaged_roads,
                severity_score=sev,
                inaccessibility_score=inacc,
                critical_facility_exposure=fac,
                accessible_routes_available=sz.best_route.reachable_by_road,
                nearest_open_route=sz.best_route.route_summary,
            )
            scored.append((score, summary, sz, breakdown))

        scored.sort(key=lambda item: item[0], reverse=True)
        ranked = [(s, sz, bd) for _, s, sz, bd in scored]
        order_str = " > ".join(f"{s.zone_id}({bd['weighted_score']:.2f})" for s, _, bd in ranked)
        log = AgentLogEntry(
            agent=self.name,
            step=4,
            summary=f"Ranked Chennai zones ({self.w_people}*pop + {self.w_severity}*sev + {self.w_inaccess}*inaccess + {self.w_facility}*facility): {order_str}.",
            details={"ranking": [bd | {"zone_id": s.zone_id} for s, _, bd in ranked]},
        )
        return ranked, log


class ResponsePlanningAgent:
    """Allocates concrete Chennai resources (GCC, TNSDMA/SDRF, NDRF, 108 ambulances, CMWSSB pumps, boats)."""

    name = "ResponsePlanningAgent"

    def run(
        self,
        ranked_zones: List[Tuple[ZoneSummary, SpatialZoneAnalysis, Dict[str, float]]],
        depots: List[dict],
        data_origin: DataOrigin = DataOrigin.SYNTHETIC,
    ) -> Tuple[List[Recommendation], List[str], AgentLogEntry]:
        remaining: Dict[str, Dict[str, int]] = {
            d["depot_id"]: dict(d["inventory"]) for d in depots
        }
        depot_names = {d["depot_id"]: d["name"] for d in depots}

        recommendations: List[Recommendation] = []
        conflicts_resolved: List[str] = []

        for rank, (z_sum, sz, breakdown) in enumerate(ranked_zones, start=1):
            route = sz.best_route
            preferred_depot = route.depot_id
            ordered_depots = [preferred_depot] + [
                d["depot_id"] for d in depots if d["depot_id"] != preferred_depot
            ]

            needs_boats = (not route.reachable_by_road) or (z_sum.flood_fraction >= 0.55) or (z_sum.people_in_water > 0)
            demand: Dict[str, int] = {}
            if z_sum.severity_score >= 0.62:
                demand["sdrf_ndrf_team"] = 2
                demand["gcc_relief_team"] = 2
                demand["cmwssb_pump_team"] = 2
                demand["medical_unit"] = 1
                if needs_boats:
                    demand["inflatable_boat"] = 2
                if route.reachable_by_road:
                    demand["ambulance_108"] = 2
                else:
                    demand["ambulance_108"] = 1
                    conflicts_resolved.append(
                        f"Conflict on {z_sum.zone_id}: subway/causeway access blocked by floodwater; "
                        f"staged 108 ambulance at {route.staging_label} and dispatched 2 inflatable boats + SDRF/NDRF teams."
                    )
            elif z_sum.severity_score >= 0.38:
                demand["sdrf_ndrf_team"] = 1
                demand["gcc_relief_team"] = 1
                demand["cmwssb_pump_team"] = 1
                demand["medical_unit"] = 1
                if needs_boats:
                    demand["inflatable_boat"] = 1
                demand["ambulance_108"] = 1
            else:
                demand["gcc_relief_team"] = 1
                demand["cmwssb_pump_team"] = 1

            allocations: List[ResourceAllocation] = []
            for res_type, qty_needed in demand.items():
                still_need = qty_needed
                for did in ordered_depots:
                    avail = remaining[did].get(res_type, 0)
                    if avail <= 0:
                        continue
                    take = min(avail, still_need)
                    remaining[did][res_type] -= take
                    still_need -= take
                    allocations.append(
                        ResourceAllocation(
                            type=res_type,
                            qty=take,
                            from_depot=depot_names[did],
                        )
                    )
                    if did != preferred_depot:
                        conflicts_resolved.append(
                            f"Depot overflow on {z_sum.zone_id}: reallocated {take} {res_type} from {depot_names[did]}."
                        )
                    if still_need == 0:
                        break

            evidence = [
                f"Sentinel-1 SAR flood extent covers {z_sum.flood_fraction*100:.1f}% of {z_sum.zone_id} (~{z_sum.estimated_population_at_risk:,} residents exposed).",
                (
                    f"UAV tracked {z_sum.unique_objects_count} unique object(s): {z_sum.people_detected} person(s) "
                    f"({z_sum.people_in_water} in_water, {z_sum.people_stranded} stranded), "
                    f"{z_sum.damaged_buildings} damaged building(s), {z_sum.damaged_roads} damaged road segment(s)."
                ),
                f"Critical facility exposure={z_sum.critical_facility_exposure:.2f}; exposed: {', '.join(sz.exposed_facilities) if sz.exposed_facilities else 'none'}.",
                f"OSM/Chennai routing: {'OPEN elevated/arterial corridor' if route.reachable_by_road else 'SUBWAY/CAUSEWAY BLOCKED — elevated staging + boat insertion'}.",
            ]

            if not route.reachable_by_road:
                action = (
                    f"Dispatch TN SDRF/NDRF inflatable boats from elevated staging '{route.staging_label}' "
                    f"to evacuate in-water/stranded residents; deploy CMWSSB dewatering pumps and stage 108 ambulance."
                )
            elif z_sum.severity_score >= 0.45:
                action = (
                    f"Deploy TN SDRF + GCC relief convoy & CMWSSB pumping teams via elevated corridor to {z_sum.name}."
                )
            else:
                action = (
                    f"Operate {z_sum.name} as GCC elevated relief centre, dewatering standby, and 108 medical hub."
                )

            reasoning = (
                f"Ranked #{rank} with composite score {breakdown['weighted_score']:.3f} "
                f"(pop_norm={breakdown['people_at_risk_norm']:.2f}, severity={breakdown['severity']:.2f}, "
                f"inaccessibility={breakdown['inaccessibility']:.2f}, facility_exposure={breakdown['facility_exposure']:.2f}). "
                f"Blocked subways/underpasses/causeways were pruned from the OSM graph and elevated corridors (OMR/GST/Flyovers) prioritised."
            )

            recommendations.append(
                Recommendation(
                    zone_id=z_sum.zone_id,
                    priority_rank=rank,
                    score=breakdown["weighted_score"],
                    evidence=evidence,
                    recommended_action=action,
                    resources=allocations,
                    access_route=route.route_summary,
                    reasoning=reasoning,
                    data_origin=data_origin,
                )
            )

        log = AgentLogEntry(
            agent=self.name,
            step=5,
            summary=f"Generated {len(recommendations)} Chennai deployment plans; resolved {len(conflicts_resolved)} conflict(s).",
            details={"conflicts_resolved": conflicts_resolved, "remaining_inventory": remaining},
        )
        return recommendations, conflicts_resolved, log


class OrchestratorAgent:
    """Sequences all specialised agents, resolves conflicts, and outputs auditable decisions."""

    name = "OrchestratorAgent"

    def __init__(self, frame_skip: int = 1, downscale_factor: float = 1.0) -> None:
        self.image_agent = ImageInterpretationAgent(
            frame_skip=frame_skip, downscale_factor=downscale_factor
        )
        self.spatial_agent = SpatialReasoningAgent()
        self.damage_agent = DamageAnalysisAgent()
        self.priority_agent = PrioritisationAgent()
        self.response_agent = ResponsePlanningAgent()

    def execute(self, scenario: dict) -> dict:
        logs: List[AgentLogEntry] = []

        raw_dets, edge_metrics, sat_result, log1 = self.image_agent.run(scenario)
        logs.append(log1)

        (
            detections,
            unique_summary,
            gcp_eval,
            spatial_zones,
            annotated_graph,
            accessible_graph,
            log2,
        ) = self.spatial_agent.run(raw_dets, sat_result, scenario)
        logs.append(log2)

        severity_by_zone, log3 = self.damage_agent.run(detections, spatial_zones)
        logs.append(log3)

        ranked_zones, log4 = self.priority_agent.run(spatial_zones, severity_by_zone)
        logs.append(log4)

        data_origin = DataOrigin(scenario["metadata"].get("data_origin", "synthetic"))
        recommendations, conflicts, log5 = self.response_agent.run(
            ranked_zones, scenario["depots"], data_origin=data_origin
        )
        logs.append(log5)

        logs.append(
            AgentLogEntry(
                agent=self.name,
                step=6,
                summary=(
                    f"Chennai workflow complete. Top priority: {recommendations[0].zone_id} "
                    f"(score={recommendations[0].score:.3f}); simulated GCP mean error="
                    f"{gcp_eval.mean_error_m} m ({'PASS' if gcp_eval.passes_target else 'FAIL'} vs 10 m target)."
                ),
                details={"conflicts_resolved": conflicts},
            )
        )

        return {
            "metadata": scenario["metadata"],
            "flight_plausibility": scenario["flight_plausibility"],
            "detections": detections,
            "unique_objects_summary": unique_summary,
            "edge_metrics": edge_metrics,
            "satellite_result": sat_result,
            "gcp_evaluation": gcp_eval,
            "spatial_zones": spatial_zones,
            "routes": {
                zone.zone_id: {
                    "path_nodes": zone.best_route.road_path_nodes,
                    "road_names": zone.best_route.road_names,
                    "reachable_by_road": zone.best_route.reachable_by_road,
                    "staging_node": zone.best_route.staging_node,
                    "road_distance_m": zone.best_route.road_distance_m,
                }
                for zone in spatial_zones
            },
            "ranked_zones": [z_sum for z_sum, _, _ in ranked_zones],
            "recommendations": recommendations,
            "conflicts_resolved": conflicts,
            "agent_logs": logs,
            "annotated_graph": annotated_graph,
            "accessible_graph": accessible_graph,
        }
