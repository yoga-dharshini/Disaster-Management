"""NavIC (IRNSS) + Multi-GNSS telemetry ingestion (NMEA GI/GN/GP, UBX, MAVLink) & synthetic error model."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import Optional, Tuple

import numpy as np

from disaster_response.georeferencing.transform import enu_to_latlon
from disaster_response.schemas.models import FrameTelemetry, NavSource


def _nmea_degmin_to_decimal(raw: str, hemi: str) -> float:
    val = float(raw)
    deg = int(val // 100)
    mins = val - deg * 100.0
    dec = deg + mins / 60.0
    if hemi in ("S", "W"):
        dec = -dec
    return dec


def select_nav_source(
    has_navic_l5_s_rx: bool,
    navic_sats_used: int,
    gps_sats_used: int = 0,
    gagan_sbas: bool = False,
    prefer_combined: bool = False,
) -> Tuple[NavSource, bool]:
    """Select positioning mode with NavIC primary (if dual-freq L5/S & >=4 sats) and automatic fallback.

    Returns (nav_source, navic_fallback_triggered).
    """
    if has_navic_l5_s_rx and navic_sats_used >= 4:
        if prefer_combined and (gps_sats_used >= 4 or gagan_sbas):
            return NavSource.NAVIC_GPS, False
        return NavSource.NAVIC, False

    # Fallback when receiver lacks L5/S or navic_sats_used < 4
    fallback_triggered = True
    if gps_sats_used >= 4 and navic_sats_used >= 1:
        return NavSource.MULTI_GNSS, fallback_triggered
    if gps_sats_used >= 4:
        return NavSource.GPS if navic_sats_used == 0 else NavSource.MULTI_GNSS, fallback_triggered
    return NavSource.MULTI_GNSS, fallback_triggered


def parse_nmea_gga(
    sentence: str,
    mission_date: date,
    frame_id: int,
    mission_id: str,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    ground_elevation_m: float = 8.0,
    has_navic_l5_s_rx: bool = True,
    navic_sats_override: Optional[int] = None,
) -> FrameTelemetry:
    """Parse NMEA 0183 GGA sentence (including NavIC talker ID 'GI') into FrameTelemetry."""
    body = sentence.strip()
    if "*" in body:
        payload, cksum_hex = body[1:].split("*", 1)
        calc = 0
        for ch in payload:
            calc ^= ord(ch)
        if f"{calc:02X}" != cksum_hex.strip().upper():
            raise ValueError(f"NMEA checksum mismatch on sentence: {sentence}")
    else:
        payload = body.lstrip("$")

    parts = payload.split(",")
    talker = parts[0][:2].upper()
    msg_type = parts[0][2:].upper()
    if msg_type != "GGA":
        raise ValueError(f"Unsupported NMEA sentence type: {parts[0]}")

    t_str = parts[1]
    hh, mm, ss = int(t_str[0:2]), int(t_str[2:4]), float(t_str[4:])
    sec_i = int(ss)
    micro = int(round((ss - sec_i) * 1_000_000))
    ts = datetime.combine(
        mission_date, time(hh, mm, sec_i, micro), tzinfo=timezone.utc
    )

    lat = _nmea_degmin_to_decimal(parts[2], parts[3])
    lon = _nmea_degmin_to_decimal(parts[4], parts[5])
    fix_quality = int(parts[6] or 0)
    sats_used = int(parts[7] or 0)
    hdop = float(parts[8] or 1.5)
    alt_m = float(parts[9] or 100.0)

    if talker == "GI":
        n_navic = sats_used if navic_sats_override is None else navic_sats_override
        nav_src, fb = select_nav_source(
            has_navic_l5_s_rx, n_navic, gps_sats_used=0, gagan_sbas=(fix_quality == 2)
        )
    elif talker == "GN":
        # GNGGA reports a combined count, not per-constellation counts; never infer NavIC usage.
        n_navic = navic_sats_override if navic_sats_override is not None else 0
        nav_src, fb = select_nav_source(
            has_navic_l5_s_rx, n_navic, gps_sats_used=0,
            gagan_sbas=(fix_quality == 2), prefer_combined=True,
        )
        if n_navic < 4:
            nav_src, fb = NavSource.MULTI_GNSS, True
    else:  # GP
        n_navic = navic_sats_override or 0
        nav_src, fb = select_nav_source(
            has_navic_l5_s_rx, n_navic, gps_sats_used=sats_used, gagan_sbas=(fix_quality == 2)
        )

    return FrameTelemetry(
        frame_id=frame_id,
        mission_id=mission_id,
        timestamp=ts,
        lat=lat,
        lon=lon,
        altitude_m=alt_m,
        ground_elevation_m=ground_elevation_m,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        nav_source=nav_src,
        navic_sats_used=n_navic,
        navic_fallback_triggered=fb,
        hdop=hdop,
        pdop=round(hdop * 1.45, 2),
        fix_quality=fix_quality,
        raw_sentence_format=f"NMEA-{talker}",
    )


def format_nmea_gga(
    talker: str,
    ts_utc: datetime,
    lat: float,
    lon: float,
    fix_quality: int,
    sats: int,
    hdop: float,
    alt_m: float,
) -> str:
    """Format a valid checksummed NMEA GGA sentence (talker e.g. 'GI', 'GN', 'GP')."""
    lat_abs = abs(lat)
    lat_d = int(lat_abs)
    lat_m = (lat_abs - lat_d) * 60.0
    lat_hemi = "N" if lat >= 0 else "S"

    lon_abs = abs(lon)
    lon_d = int(lon_abs)
    lon_m = (lon_abs - lon_d) * 60.0
    lon_hemi = "E" if lon >= 0 else "W"

    t_str = ts_utc.astimezone(timezone.utc).strftime("%H%M%S.00")
    payload = (
        f"{talker}GGA,{t_str},{lat_d:02d}{lat_m:07.4f},{lat_hemi},"
        f"{lon_d:03d}{lon_m:07.4f},{lon_hemi},{fix_quality},{sats:02d},"
        f"{hdop:.1f},{alt_m:.1f},M,0.0,M,,"
    )
    ck = 0
    for ch in payload:
        ck ^= ord(ch)
    return f"${payload}*{ck:02X}"


def ingest_telemetry_packet(packet: dict, mission_date: date) -> FrameTelemetry:
    """Unified telemetry adapter supporting NMEA (GI/GN/GP), UBX-NAV-PVT, and MAVLink GPS_RAW_INT."""
    fmt = packet.get("format", "NMEA").upper()
    if fmt.startswith("NMEA"):
        return parse_nmea_gga(
            sentence=packet["sentence"],
            mission_date=mission_date,
            frame_id=packet["frame_id"],
            mission_id=packet["mission_id"],
            yaw_deg=packet["yaw_deg"],
            pitch_deg=packet["pitch_deg"],
            roll_deg=packet.get("roll_deg", 0.0),
            ground_elevation_m=packet.get("ground_elevation_m", 8.0),
            has_navic_l5_s_rx=packet.get("has_navic_l5_s_rx", True),
            navic_sats_override=packet.get("navic_sats_used"),
        )

    if fmt == "UBX-NAV-PVT":
        navic_sats = int(packet.get("navic_sats_used", 0))
        gps_sats = int(packet.get("gps_sats_used", 0))
        gagan = bool(packet.get("gagan_sbas", False))
        nav_src, fb = select_nav_source(
            packet.get("has_navic_l5_s_rx", True),
            navic_sats,
            gps_sats,
            gagan_sbas=gagan,
            prefer_combined=bool(packet.get("prefer_combined", True)),
        )
        return FrameTelemetry(
            frame_id=packet["frame_id"],
            mission_id=packet["mission_id"],
            timestamp=packet["timestamp"],
            lat=packet["lat_deg"],
            lon=packet["lon_deg"],
            altitude_m=packet["h_msl_m"],
            ground_elevation_m=packet.get("ground_elevation_m", 8.0),
            yaw_deg=packet["yaw_deg"],
            pitch_deg=packet["pitch_deg"],
            roll_deg=packet.get("roll_deg", 0.0),
            nav_source=nav_src,
            navic_sats_used=navic_sats,
            navic_fallback_triggered=fb,
            hdop=packet["hdop"],
            pdop=packet.get("pdop", round(packet["hdop"] * 1.4, 2)),
            fix_quality=2 if gagan else int(packet.get("fix_type", 1)),
            raw_sentence_format="UBX-NAV-PVT",
        )

    if fmt == "MAVLINK-GPS_RAW_INT":
        navic_sats = int(packet.get("navic_sats_used", 0))
        gps_sats = int(packet.get("satellites_visible", 8)) - navic_sats
        nav_src, fb = select_nav_source(
            packet.get("has_navic_l5_s_rx", True),
            navic_sats,
            max(0, gps_sats),
            gagan_sbas=(packet.get("fix_type", 3) >= 4),
            prefer_combined=True,
        )
        return FrameTelemetry(
            frame_id=packet["frame_id"],
            mission_id=packet["mission_id"],
            timestamp=packet["timestamp"],
            lat=packet["lat_e7"] / 1e7,
            lon=packet["lon_e7"] / 1e7,
            altitude_m=packet["alt_mm"] / 1000.0,
            ground_elevation_m=packet.get("ground_elevation_m", 8.0),
            yaw_deg=packet["yaw_deg"],
            pitch_deg=packet["pitch_deg"],
            roll_deg=packet.get("roll_deg", 0.0),
            nav_source=nav_src,
            navic_sats_used=navic_sats,
            navic_fallback_triggered=fb,
            hdop=packet["eph"] / 100.0,
            pdop=round((packet["eph"] / 100.0) * 1.45, 2),
            fix_quality=2 if packet.get("fix_type", 3) >= 4 else 1,
            raw_sentence_format="MAVLINK-GPS_RAW_INT",
        )

    raise ValueError(f"Unsupported telemetry packet format: {fmt}")


def simulate_navic_gnss_noise(
    rng: np.random.Generator,
    true_lat: float,
    true_lon: float,
    true_alt_m: float,
    nav_source: NavSource,
    hdop: float,
    fix_quality: int = 1,
) -> Tuple[float, float, float]:
    """Synthetic error model for simulated NavIC/GNSS positioning (simulation only, not field data)."""
    base_sigma_m = {
        NavSource.NAVIC: 1.5,
        NavSource.NAVIC_GPS: 1.0,
        NavSource.MULTI_GNSS: 1.3,
        NavSource.GPS: 1.9,
    }[nav_source]
    if fix_quality == 2:  # GAGAN SBAS simulated improvement
        base_sigma_m *= 0.85

    sigma_h = base_sigma_m * hdop
    d_e = float(rng.normal(0.0, sigma_h * 0.707))
    d_n = float(rng.normal(0.0, sigma_h * 0.707))
    n_lat, n_lon = enu_to_latlon(d_e, d_n, true_lat, true_lon)
    n_alt = true_alt_m + float(rng.normal(0.0, 0.75 * hdop))
    return n_lat, n_lon, n_alt
