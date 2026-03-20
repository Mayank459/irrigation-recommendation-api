# models.py
# ─────────────────────────────────────────────────────────────────────────────
# Pydantic models define the shape of data going IN and OUT of every endpoint.
# FastAPI uses these automatically for:
#   • Request body validation
#   • Auto-generated OpenAPI docs (Swagger UI)
#   • Response serialisation
# ─────────────────────────────────────────────────────────────────────────────

from pydantic import BaseModel, Field
from typing import List, Optional


# ─── Request Models ───────────────────────────────────────────────────────────

class IrrigationRequest(BaseModel):
    """
    Sent by the client when asking for a single-day irrigation recommendation
    or a full 7-day schedule.
    """
    # Crop info
    crop: str = Field(
        ...,
        description="Crop name. Must be one of the supported crops.",
        examples=["Rice"]
    )
    stage: str = Field(
        ...,
        description="Growth stage of the crop.",
        examples=["Vegetative"]
    )

    # Current soil condition (0–100%)
    current_soil_moisture: float = Field(
        ...,
        ge=0, le=100,
        description="Current soil moisture as a percentage (0–100)."
    )

    # 7-day rain forecast (one value per day, mm expected)
    rain_forecast_mm: List[float] = Field(
        ...,
        min_length=7,
        max_length=7,
        description="Expected rainfall in mm for the next 7 days. Provide exactly 7 values."
    )

    # Past-week data (for soil carryover & memory)
    last_week_irrigation_mm: float = Field(
        default=0.0,
        ge=0,
        description="Total irrigation applied last week in mm."
    )
    last_week_rain_mm: float = Field(
        default=0.0,
        ge=0,
        description="Total rainfall received last week in mm."
    )
    last_irrigated_day: int = Field(
        default=0,
        ge=0, le=7,
        description="How many days ago was the last irrigation (0 = today, 7 = 7 days ago)."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "crop": "Rice",
                "stage": "Vegetative",
                "current_soil_moisture": 35,
                "rain_forecast_mm": [0, 0, 11, 11, 11, 11, 0],
                "last_week_irrigation_mm": 40,
                "last_week_rain_mm": 10,
                "last_irrigated_day": 3
            }
        }


# ─── Response Models ──────────────────────────────────────────────────────────

class IrrigationRecommendation(BaseModel):
    """
    Response for the /recommend endpoint — today's single-day recommendation.
    """
    crop: str
    stage: str

    # Calculated water needs
    weekly_etc_mm: float           = Field(description="Total weekly ETc-based water need (mm).")
    rain_cluster_detected: bool    = Field(description="True if a rain cluster was found in the forecast.")
    total_rain_this_week_mm: float = Field(description="Total expected rainfall this week (mm).")
    rain_replaces_mm: float        = Field(description="How much of the crop need rain covers (mm).")
    adjusted_need_mm: float        = Field(description="Remaining irrigation need after rain (mm).")

    # Soil carryover
    estimated_soil_moisture: float = Field(description="Estimated soil moisture after carryover model (%).")
    emergency_irrigation: bool     = Field(description="True if soil is below critical threshold — irrigate immediately.")

    # Today's recommendation
    irrigate_today: bool           = Field(description="Should you irrigate today?")
    irrigation_amount_mm: float    = Field(description="Recommended irrigation amount for today (mm).")
    reason: str                    = Field(description="Plain-English explanation of the recommendation.")


class DayPlan(BaseModel):
    """One day in the 7-day irrigation schedule."""
    day: int                    = Field(description="Day number (1 = today, 7 = last day of week).")
    irrigate: bool              = Field(description="Whether to irrigate on this day.")
    amount_mm: float            = Field(description="Irrigation amount for this day (mm). 0 if no irrigation.")
    rain_expected_mm: float     = Field(description="Expected rainfall on this day (mm).")
    reason: str                 = Field(description="Why irrigation is or isn't recommended.")


class WeeklySchedule(BaseModel):
    """Response for the /schedule endpoint — full 7-day plan."""
    crop: str
    stage: str
    weekly_etc_mm: float
    total_rain_mm: float
    rain_cluster_detected: bool
    emergency_irrigation: bool
    total_irrigation_planned_mm: float
    schedule: List[DayPlan]


class CropInfo(BaseModel):
    """One entry in the /crops response."""
    crop: str
    stages: dict               = Field(description="Stage name → ETc (mm/day).")


class HealthResponse(BaseModel):
    """Response for the /health endpoint."""
    status: str
    message: str
