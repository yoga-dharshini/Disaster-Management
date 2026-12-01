"""Spatial analysis module: point-in-polygon zone joins, flooded road pruning, and routing."""

from .analyzer import (
    RouteOption,
    SpatialZoneAnalysis,
    analyze_spatial_context,
    assign_zones_to_detections,
    build_accessible_road_graph,
    find_best_route_to_zone,
    point_in_polygon,
)

__all__ = [
    "RouteOption",
    "SpatialZoneAnalysis",
    "analyze_spatial_context",
    "assign_zones_to_detections",
    "build_accessible_road_graph",
    "find_best_route_to_zone",
    "point_in_polygon",
]
