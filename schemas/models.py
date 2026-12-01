"""Canonical data schemas for the Agentic Disaster Assessment & Emergency Response System."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")


class DetectionClass(str, Enum):
    PERSON = "person"
    VEHICLE = "vehicle"
    BUILDING = "building"
    ROAD_SEGMENT = "road_segment"


class DamageLevel(str, Enum):
    NONE = "none"
    MINOR = "minor"
    MAJOR = "major"
    DESTROYED = "destroyed"


class PersonStatus(str, Enum):
    IN_WATER = "in_water"
    STRANDED = "stranded"
    ON_DRY_GROUND = "on_dry_ground"
    UNKNOWN = "unknown"


class VehicleStatus(str, Enum):
    SUBMERGED = "submerged"
    PARTIALLY_SUBMERGED = "partially_submerged"
    CLEAR = "clear"
    UNKNOWN = "unknown"


class DataOrigin(str, Enum):
    REAL = "real"
    SYNTHETIC = "synthetic"


class DetectionSource(str, Enum):
    UAV = "uav"
    SATELLITE = "satellite"


class NavSource(str, Enum):
    NAVIC = "NavIC"
    NAVIC_GPS = "NavIC+GPS"
    GPS = "GPS"
    MULTI_GNSS = "multi-GNSS"


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsics with Brown-Conrady distortion coefficients."""

    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    fx: float = Field(..., gt=0)
    fy: float = Field(..., gt=0)
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @classmethod
    def from_sensor_specs(
        cls,
        image_width: int,
        image_height: int,
        focal_length_mm: float,
        sensor_width_mm: float,
        sensor_height_mm: Optional[float] = None,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
        k1: float = 0.0,
        k2: float = 0.0,
        p1: float = 0.0,
        p2: float = 0.0,
        k3: float = 0.0,
    ) -> "CameraIntrinsics":
        if sensor_height_mm is None:
            sensor_height_mm = sensor_width_mm * (image_height / image_width)
        fx = focal_length_mm * (image_width / sensor_width_mm)
        fy = focal_length_mm * (image_height / sensor_height_mm)
        return cls(
            image_width=image_width,
            image_height=image_height,
            fx=fx,
            fy=fy,
            cx=cx if cx is not None else image_width / 2.0,
            cy=cy if cy is not None else image_height / 2.0,
            k1=k1,
            k2=k2,
            p1=p1,
            p2=p2,
            k3=k3,
        )


class FrameTelemetry(BaseModel):
    """Synchronized UAV GNSS/NavIC & camera attitude metadata (stored UTC, displayable in IST)."""

    frame_id: int = Field(..., ge=0)
    mission_id: str = "M1"
    timestamp: datetime
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    altitude_m: float
    ground_elevation_m: float = 0.0
    yaw_deg: float
    pitch_deg: float = Field(..., ge=-90.0, le=90.0)
    roll_deg: float = Field(0.0, ge=-180.0, le=180.0)
    nav_source: NavSource = NavSource.NAVIC_GPS
    navic_sats_used: int = Field(4, ge=0)
    navic_fallback_triggered: bool = False
    hdop: float = Field(1.2, gt=0.0)
    pdop: float = Field(2.0, gt=0.0)
    fix_quality: int = Field(2, ge=0, le=8)
    raw_sentence_format: str = "NMEA-GI"

    @property
    def timestamp_ist(self) -> datetime:
        ts_utc = self.timestamp if self.timestamp.tzinfo else self.timestamp.replace(tzinfo=timezone.utc)
        return ts_utc.astimezone(IST_TZ)


class DetectionRecord(BaseModel):
    """Output detection schema matching GeoJSON Feature properties and CSV rows."""

    track_id: str = "UNTRACKED"
    mission_id: str = "M1"
    detection_class: DetectionClass = Field(..., alias="class")
    confidence: float = Field(..., ge=0.0, le=1.0)
    status: Optional[str] = None
    damage_level: Optional[DamageLevel] = None
    bbox_px: Tuple[float, float, float, float]
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    pos_error_est_m: float = Field(..., ge=0.0)
    gsd_cm: float = Field(..., gt=0.0)
    small_object_flag: bool = False
    timestamp: datetime
    timestamp_ist: Optional[datetime] = None
    frame_id: int = Field(..., ge=0)
    video_time_s: float = Field(0.0, ge=0.0)
    zone_id: str = "unassigned"
    nav_source: NavSource = NavSource.NAVIC_GPS
    navic_sats_used: int = Field(4, ge=0)
    navic_fallback_triggered: bool = False
    hdop: float = Field(1.2, gt=0.0)
    source: DetectionSource = DetectionSource.UAV
    data_origin: DataOrigin = DataOrigin.SYNTHETIC

    model_config = {"populate_by_name": True}

    @field_validator("bbox_px")
    @classmethod
    def validate_bbox(cls, v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = v
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid bbox_px {v}: expected x2 >= x1 and y2 >= y1")
        return v

    @model_validator(mode="after")
    def validate_semantic_and_time(self) -> "DetectionRecord":
        if self.detection_class in (DetectionClass.PERSON, DetectionClass.VEHICLE):
            if self.damage_level is not None:
                raise ValueError(
                    f"damage_level must be null for {self.detection_class.value}; use status instead."
                )
            allowed = (
                {s.value for s in PersonStatus}
                if self.detection_class == DetectionClass.PERSON
                else {s.value for s in VehicleStatus}
            )
            if self.status not in allowed:
                raise ValueError(f"Invalid status '{self.status}' for {self.detection_class.value}")
        else:
            if self.damage_level is None:
                raise ValueError(f"damage_level is required for {self.detection_class.value}")
            if self.status is not None:
                raise ValueError(f"status must be null for {self.detection_class.value}")

        if self.timestamp_ist is None:
            ts_utc = self.timestamp if self.timestamp.tzinfo else self.timestamp.replace(tzinfo=timezone.utc)
            self.timestamp_ist = ts_utc.astimezone(IST_TZ)
        return self

    def to_flat_dict(self) -> dict:
        ts_utc = self.timestamp if self.timestamp.tzinfo else self.timestamp.replace(tzinfo=timezone.utc)
        ts_ist = (self.timestamp_ist or ts_utc.astimezone(IST_TZ))
        return {
            "track_id": self.track_id,
            "mission_id": self.mission_id,
            "class": self.detection_class.value,
            "confidence": round(self.confidence, 4),
            "status": self.status,
            "damage_level": self.damage_level.value if self.damage_level is not None else None,
            "bbox_px": [round(float(v), 1) for v in self.bbox_px],
            "lat": round(self.lat, 7),
            "lon": round(self.lon, 7),
            "pos_error_est_m": round(self.pos_error_est_m, 2),
            "gsd_cm": round(self.gsd_cm, 2),
            "small_object_flag": self.small_object_flag,
            "timestamp": ts_utc.astimezone(timezone.utc).isoformat(),
            "timestamp_ist": ts_ist.isoformat(),
            "frame_id": self.frame_id,
            "video_time_s": round(self.video_time_s, 2),
            "zone_id": self.zone_id,
            "nav_source": self.nav_source.value,
            "navic_sats_used": self.navic_sats_used,
            "navic_fallback_triggered": self.navic_fallback_triggered,
            "hdop": round(self.hdop, 2),
            "source": self.source.value,
            "data_origin": self.data_origin.value,
        }


class GroundControlPoint(BaseModel):
    """Known ground-truth coordinate paired with an observed image pixel for error evaluation."""

    gcp_id: str
    frame_id: int
    pixel_x: float
    pixel_y: float
    true_lat: float
    true_lon: float
    true_elevation_m: Optional[float] = None
    nav_source: Optional[NavSource] = None
    data_origin: DataOrigin = DataOrigin.SYNTHETIC


class NavSourceAccuracy(BaseModel):
    nav_source: str
    num_gcps: int
    mean_error_m: float
    median_error_m: float
    rmse_m: float
    p90_error_m: float
    max_error_m: float
    passes_target: bool


class GeorefEvaluationSummary(BaseModel):
    """Summary statistics of georeferencing accuracy against GCPs, split by nav_source."""

    num_gcps: int
    mean_error_m: float
    median_error_m: float
    rmse_m: float
    p90_error_m: float
    p95_error_m: float
    max_error_m: float
    target_threshold_m: float = 10.0
    passes_target: bool
    by_nav_source: Dict[str, NavSourceAccuracy] = Field(default_factory=dict)
    data_origin: DataOrigin = DataOrigin.SYNTHETIC
    simulation_note: str = (
        "Evaluated on synthetic GCPs using simulated NavIC/GNSS noise; simulation only, not NavIC field performance."
    )
    per_gcp_errors_m: Dict[str, float]


class ZoneSummary(BaseModel):
    """Fused UAV + satellite + GIS state for a geographic response zone."""

    zone_id: str
    name: str
    centroid_lat: float
    centroid_lon: float
    flood_fraction: float = Field(0.0, ge=0.0, le=1.0)
    unique_objects_count: int = 0
    counts_by_class: Dict[str, int] = Field(default_factory=dict)
    people_detected: int = 0
    people_in_water: int = 0
    people_stranded: int = 0
    estimated_population_at_risk: int = 0
    damaged_buildings: int = 0
    damaged_roads: int = 0
    severity_score: float = Field(0.0, ge=0.0, le=1.0)
    inaccessibility_score: float = Field(0.0, ge=0.0, le=1.0)
    critical_facility_exposure: float = Field(0.0, ge=0.0, le=1.0)
    accessible_routes_available: bool = True
    nearest_open_route: Optional[str] = None


class ResourceAllocation(BaseModel):
    type: str
    qty: int = Field(..., ge=1)
    from_depot: str = Field(..., alias="from")

    model_config = {"populate_by_name": True}


class Recommendation(BaseModel):
    """Explainable emergency response recommendation schema."""

    zone_id: str
    priority_rank: int = Field(..., ge=1)
    score: float
    evidence: List[str]
    recommended_action: str
    resources: List[ResourceAllocation]
    access_route: str
    reasoning: str
    data_origin: DataOrigin = DataOrigin.SYNTHETIC
