# main.py
# ─────────────────────────────────────────────────────────────────────────────
# KhetBuddy Smart Irrigation API — Entry Point
#
# How to run locally:
#   pip install -r requirements.txt
#   uvicorn main:app --reload --port 8000
#
# Then open: http://localhost:8000/docs
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import (
    IrrigationRequest,
    IrrigationRecommendation,
    WeeklySchedule,
    DayPlan,
    CropInfo,
    HealthResponse,
)
from config import CROP_ETC, SUPPORTED_CROPS
from utils.irrigation_engine import get_single_day_recommendation
from utils.scheduler import build_weekly_schedule
from utils.ml_predictor import is_model_loaded


# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="🌿 KhetBuddy Smart Irrigation API",
    description=(
        "AI-powered irrigation recommendation system for Indian farmers. "
        "Handles soil moisture carryover, rain cluster detection, "
        "emergency irrigation triggers, and 7-day scheduling."
    ),
    version="1.0.0",
    contact={
        "name": "KhetBuddy Team",
    },
    license_info={
        "name": "MIT",
    },
)

# Allow cross-origin requests (needed for frontend apps / Render deployments)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # In production, restrict this to your domain
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helper ────────────────────────────────────────────────────────────────────

def validate_crop_and_stage(crop: str, stage: str):
    """Raises HTTP 400 if crop or stage is not supported."""
    if crop not in CROP_ETC:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported crop '{crop}'. Supported: {SUPPORTED_CROPS}"
        )
    if stage not in CROP_ETC[crop]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported stage '{stage}' for {crop}. "
                   f"Supported stages: {list(CROP_ETC[crop].keys())}"
        )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    tags=["System"],
)
def health_check():
    """
    Returns API health status and whether the ML model is loaded.
    Use this to verify the server is running correctly.
    """
    ml_status = "loaded ✅" if is_model_loaded() else "not loaded ⚠️ (run train_model.ipynb)"
    return {
        "status": "ok",
        "message": f"KhetBuddy API is running. ML model: {ml_status}",
    }


@app.get(
    "/crops",
    summary="List Supported Crops",
    tags=["Reference"],
)
def list_crops():
    """
    Returns all supported crops with their growth stages and
    daily ETc (water requirement) values in mm/day.
    """
    return {
        "supported_crops": [
            {
                "crop": crop,
                "stages": {
                    stage: f"{etc} mm/day"
                    for stage, etc in stages.items()
                }
            }
            for crop, stages in CROP_ETC.items()
        ]
    }


@app.post(
    "/recommend",
    response_model=IrrigationRecommendation,
    summary="Get Today's Irrigation Recommendation",
    tags=["Irrigation"],
)
def recommend_irrigation(request: IrrigationRequest):
    """
    Analyzes crop type, current soil condition, and 7-day rainfall forecast
    to recommend whether to irrigate today and how much.

    **Features considered:**
    - ETc-based weekly water need
    - Soil moisture carryover (last week's data)
    - Rainfall cluster detection (3+ days > 8mm)
    - Rain replacement of irrigation need
    - Post-rain recovery (skip 2 days after cluster)
    - Emergency trigger (soil below critical threshold)
    - Minimum gap constraint (no consecutive-day irrigation)
    """
    validate_crop_and_stage(request.crop, request.stage)

    result = get_single_day_recommendation(
        crop                    = request.crop,
        stage                   = request.stage,
        current_soil_moisture   = request.current_soil_moisture,
        rain_forecast_mm        = request.rain_forecast_mm,
        last_week_irrigation_mm = request.last_week_irrigation_mm,
        last_week_rain_mm       = request.last_week_rain_mm,
        last_irrigated_day      = request.last_irrigated_day,
    )

    return IrrigationRecommendation(**result)


@app.post(
    "/schedule",
    response_model=WeeklySchedule,
    summary="Get 7-Day Irrigation Schedule",
    tags=["Irrigation"],
)
def get_schedule(request: IrrigationRequest):
    """
    Generates a full 7-day irrigation plan respecting all constraints:
    rain clusters, post-rain delays, no consecutive irrigation, and 
    emergency overrides.

    Each day in the response tells you:
    - Whether to irrigate
    - How much water to apply (mm)
    - Expected rainfall on that day
    - Plain-English reason for the decision
    """
    validate_crop_and_stage(request.crop, request.stage)

    result = build_weekly_schedule(
        crop                    = request.crop,
        stage                   = request.stage,
        current_soil_moisture   = request.current_soil_moisture,
        rain_forecast_mm        = request.rain_forecast_mm,
        last_week_irrigation_mm = request.last_week_irrigation_mm,
        last_week_rain_mm       = request.last_week_rain_mm,
        last_irrigated_day      = request.last_irrigated_day,
    )

    # Convert raw dicts to DayPlan objects
    result["schedule"] = [DayPlan(**day) for day in result["schedule"]]
    return WeeklySchedule(**result)
