# models.py  (updated — weather fields now auto-fetched, farmer inputs minimized)
# ─────────────────────────────────────────────────────────────────────────────
# The farmer now only needs to provide 4 things:
#   1. crop name
#   2. crop growth stage
#   3. last_week_irrigation_mm  (only they know this)
#   4. last_irrigated_day       (only they know this)
#   5. district (optional, defaults to Ludhiana)
#
# Everything weather-related is fetched automatically from Open-Meteo.
# ─────────────────────────────────────────────────────────────────────────────

from pydantic import BaseModel, Field
from typing import List, Optional


# ─── Request Models ───────────────────────────────────────────────────────────

class IrrigationRequest(BaseModel):
    """
    Simplified farmer input — only what the farmer actually knows.
    All weather data (rain forecast, soil moisture, last week rain)
    is fetched automatically from Open-Meteo for the given Punjab district.
    """
    # What crop & where
    crop: str = Field(
        ...,
        description="Crop name.",
        examples=["Rice"]
    )
    stage: str = Field(
        ...,
        description="Growth stage of the crop.",
        examples=["Vegetative"]
    )
    district: str = Field(
        default="Ludhiana",
        description=(
            "Punjab district name. Determines the weather station coordinates. "
            "Defaults to Ludhiana (central Punjab). "
            "Supported: Amritsar, Ludhiana, Jalandhar, Patiala, Bathinda, "
            "Mohali, Gurdaspur, Hoshiarpur, Firozpur, Faridkot, Moga, "
            "Sangrur, Barnala, Mansa, Fatehgarh Sahib, Rupnagar, Nawanshahr, "
            "Tarn Taran, Kapurthala, Pathankot, Fazilka, Muktsar."
        ),
        examples=["Amritsar"]
    )

    # Only the farmer knows these — cannot be fetched from any API
    last_week_irrigation_mm: float = Field(
        default=0.0,
        ge=0,
        description="Total irrigation you applied last week (in mm). Only you know this."
    )
    last_irrigated_day: int = Field(
        default=0,
        ge=0, le=14,
        description="How many days ago you last irrigated (0 = today, 7 = a week ago)."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "crop": "Rice",
                "stage": "Vegetative",
                "district": "Amritsar",
                "last_week_irrigation_mm": 40,
                "last_irrigated_day": 3
            }
        }


# ─── Response Models ──────────────────────────────────────────────────────────

class WeatherSnapshot(BaseModel):
    """Auto-fetched weather data included in every response for transparency."""
    district: str
    coordinates: List[float]            = Field(description="[latitude, longitude]")
    soil_moisture_pct: float            = Field(description="Current soil moisture from Open-Meteo (%).")
    last_week_rain_mm: float            = Field(description="Total rainfall last 7 days (mm).")
    last_week_evap_mm: float            = Field(description="Total evapotranspiration last 7 days (mm).")
    rain_forecast_7day_mm: List[float]  = Field(description="Next 7 days rainfall forecast (mm/day).")
    rain_forecast_14day_mm: List[float] = Field(description="Next 14 days rainfall forecast (mm/day).")


class IrrigationRecommendation(BaseModel):
    """Response for POST /recommend — today's single-day recommendation."""
    crop: str
    stage: str
    district: str

    # Auto-fetched weather (shown for transparency)
    weather: WeatherSnapshot

    # Calculated water needs
    weekly_etc_mm: float           = Field(description="Weekly ETc-based water need (mm).")
    rain_cluster_detected: bool    = Field(description="True if a rain cluster was found in 14-day forecast.")
    total_rain_7day_mm: float      = Field(description="Total expected rainfall in next 7 days (mm).")
    rain_replaces_mm: float        = Field(description="How much rain covers the crop need (mm).")
    adjusted_need_mm: float        = Field(description="Remaining irrigation need after rain (mm).")

    # Soil
    estimated_soil_moisture: float = Field(description="Estimated soil moisture after carryover model (%).")
    emergency_irrigation: bool     = Field(description="True if soil is critically low — irrigate immediately.")

    # Today
    irrigate_today: bool           = Field(description="Should you irrigate today?")
    irrigation_amount_mm: float    = Field(description="Recommended irrigation for today (mm).")
    reason: str                    = Field(description="Plain-English explanation of the recommendation.")


class DayPlan(BaseModel):
    """One day in the irrigation schedule."""
    day: int                    = Field(description="Day number (1 = today).")
    date: str                   = Field(description="Calendar date (YYYY-MM-DD).")
    irrigate: bool              = Field(description="Whether to irrigate on this day.")
    amount_mm: float            = Field(description="Irrigation amount (mm). 0 if no irrigation.")
    rain_expected_mm: float     = Field(description="Expected rainfall on this day (mm).")
    reason: str                 = Field(description="Why irrigation is or isn't recommended.")


class WeeklySchedule(BaseModel):
    """Response for POST /schedule — full 14-day plan."""
    crop: str
    stage: str
    district: str
    weather: WeatherSnapshot
    weekly_etc_mm: float
    total_rain_14day_mm: float
    rain_cluster_detected: bool
    emergency_irrigation: bool
    total_irrigation_planned_mm: float
    schedule: List[DayPlan]


class HealthResponse(BaseModel):
    status: str
    message: str
