"""Perception module: edge UAV detector, cross-frame tracker, and SAR/optical satellite flood detector."""

from .satellite_detector import SatelliteFloodDetector, SatelliteFloodResult
from .tracker import assign_cross_frame_tracks, deduplicate_frame_ground
from .uav_detector import EdgePerformanceMetrics, EdgeUAVDetector, RawPixelDetection

__all__ = [
    "EdgePerformanceMetrics",
    "EdgeUAVDetector",
    "RawPixelDetection",
    "SatelliteFloodDetector",
    "SatelliteFloodResult",
    "assign_cross_frame_tracks",
    "deduplicate_frame_ground",
]
