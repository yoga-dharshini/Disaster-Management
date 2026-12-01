"""Ingestion module: NavIC/GNSS telemetry parsers, flight plausibility, and Chennai flood scenario."""

from .chennai_scenario import (
    CHENNAI_BBOX,
    MAA_AIRPORT_RESTRICTED,
    build_chennai_flood_scenario,
    check_flight_plausibility,
    sync_frames_with_telemetry,
)
from .navic import (
    format_nmea_gga,
    ingest_telemetry_packet,
    parse_nmea_gga,
    select_nav_source,
    simulate_navic_gnss_noise,
)

__all__ = [
    "CHENNAI_BBOX",
    "MAA_AIRPORT_RESTRICTED",
    "build_chennai_flood_scenario",
    "check_flight_plausibility",
    "format_nmea_gga",
    "ingest_telemetry_packet",
    "parse_nmea_gga",
    "select_nav_source",
    "simulate_navic_gnss_noise",
    "sync_frames_with_telemetry",
]
