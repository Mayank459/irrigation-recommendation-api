# main.py  (updated — weather auto-fetched from Open-Meteo per request)
# ─────────────────────────────────────────────────────────────────────────────
# KhetBuddy Smart Irrigation API — Entry Point
#
# How to run locally:
#   pip install -r requirements.txt
#   python -m uvicorn main:app --reload --port 8000
#
# Then open: http://localhost:8000/docs
# ─────────────────────────────────────────────────────────────────────────────

# Load .env (sets IRRIGATION_MODEL_BACKEND and other config)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv optional — set env vars manually if not installed

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


from models import (
    IrrigationRequest,
    IrrigationRecommendation,
    WeeklySchedule,
    DayPlan,
    WeatherSnapshot,
    HealthResponse,
)
from config import CROP_ETC, SUPPORTED_CROPS
from utils.irrigation_engine import get_single_day_recommendation
from utils.scheduler import build_schedule
from utils.weather_service import (
    fetch_all_weather,
    PUNJAB_DISTRICTS,
    DEFAULT_DISTRICT,
)
from utils.ml_predictor import is_model_loaded, active_backend


# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="KhetBuddy Smart Irrigation API",
    description=(
        "AI-powered irrigation recommendation system for Punjab farmers. "
        "**Weather data (rain forecast, soil moisture, historical rain) is fetched "
        "automatically from Open-Meteo — no manual weather input needed.**\n\n"
        "The farmer only needs to provide:\n"
        "- Crop name and growth stage\n"
        "- District (for accurate local weather)\n"
        "- Their own irrigation history (last week + last irrigated day)\n\n"
        "The system returns 14-day irrigation schedules with daily reasoning."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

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
            detail=(
                f"Unsupported stage '{stage}' for {crop}. "
                f"Supported stages: {list(CROP_ETC[crop].keys())}"
            )
        )


def validate_district(district: str) -> str:
    """Returns the district if valid, else raises HTTP 400."""
    # Case-insensitive match
    for known in PUNJAB_DISTRICTS:
        if known.lower() == district.lower():
            return known
    raise HTTPException(
        status_code=400,
        detail=(
            f"Unknown Punjab district '{district}'. "
            f"Supported: {list(PUNJAB_DISTRICTS.keys())}"
        )
    )


def build_weather_snapshot(weather: dict) -> WeatherSnapshot:
    """Converts the weather dict into a WeatherSnapshot Pydantic model."""
    return WeatherSnapshot(
        district             = weather["district"],
        coordinates          = list(weather["coordinates"]),
        soil_moisture_pct    = weather["soil_moisture_pct"],
        last_week_rain_mm    = weather["last_week"]["total_rain_mm"],
        last_week_evap_mm    = weather["last_week"]["total_evap_mm"],
        rain_forecast_7day_mm  = weather["rain_next_7_mm"],
        rain_forecast_14day_mm = weather["rain_next_14_mm"],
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
    Returns API health status, active ML backend, and whether the model is loaded.
    Set env var IRRIGATION_MODEL_BACKEND=dl to switch to the PyTorch MLP.
    """
    loaded  = is_model_loaded()
    backend = active_backend()
    status  = "loaded" if loaded else "not loaded"
    return {
        "status":  "ok",
        "message": f"KhetBuddy API v2 is running. ML backend: {backend} ({status})",
    }


@app.get(
    "/crops",
    summary="List Supported Crops",
    tags=["Reference"],
)
def list_crops():
    """
    Returns all supported crops, their growth stages, and daily ETc values.
    """
    return {
        "supported_crops": [
            {
                "crop": crop,
                "stages": {stage: f"{etc} mm/day" for stage, etc in stages.items()}
            }
            for crop, stages in CROP_ETC.items()
        ]
    }


@app.get(
    "/districts",
    summary="List Supported Punjab Districts",
    tags=["Reference"],
)
def list_districts():
    """
    Returns all supported Punjab districts with their coordinates.
    Pass one of these as the 'district' field in your request.
    """
    return {
        "total": len(PUNJAB_DISTRICTS),
        "default": DEFAULT_DISTRICT,
        "districts": {
            name: {"latitude": lat, "longitude": lon}
            for name, (lat, lon) in PUNJAB_DISTRICTS.items()
        }
    }


@app.post(
    "/recommend",
    response_model=IrrigationRecommendation,
    summary="Get Today's Irrigation Recommendation",
    tags=["Irrigation"],
)
def recommend_irrigation(request: IrrigationRequest):
    """
    **Automatically fetches weather from Open-Meteo** for the given Punjab
    district and returns today's irrigation recommendation.

    Farmer only needs to provide:
    - `crop` and `stage`
    - `district` (defaults to Ludhiana)
    - `last_week_irrigation_mm` (how much you irrigated last week)
    - `last_irrigated_day` (how many days ago you last irrigated)

    The system auto-fetches:
    - 14-day rainfall forecast
    - Past 7 days of actual rainfall
    - Current soil moisture (volumetric, from satellite data)
    """
    validate_crop_and_stage(request.crop, request.stage)
    district = validate_district(request.district)

    # ── Auto-fetch all weather data ───────────────────────────────────────────
    try:
        weather = fetch_all_weather(district)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Weather service unavailable: {str(e)}. Please try again."
        )

    # ── Run irrigation logic ──────────────────────────────────────────────────
    result = get_single_day_recommendation(
        crop                    = request.crop,
        stage                   = request.stage,
        weather                 = weather,
        last_week_irrigation_mm = request.last_week_irrigation_mm,
        last_irrigated_day      = request.last_irrigated_day,
    )

    return IrrigationRecommendation(
        crop     = request.crop,
        stage    = request.stage,
        district = district,
        weather  = build_weather_snapshot(weather),
        **result,
    )


@app.post(
    "/schedule",
    response_model=WeeklySchedule,
    summary="Get 14-Day Irrigation Schedule",
    tags=["Irrigation"],
)
def get_schedule(request: IrrigationRequest):
    """
    **Automatically fetches weather from Open-Meteo** and generates a full
    **14-day irrigation plan** for the given crop and Punjab district.

    Each day in the response tells you:
    - Whether to irrigate and how much (mm)
    - Expected rainfall on that day
    - The calendar date
    - Plain-English reason for the decision

    The 14-day window lets the system see upcoming rain clusters and plan
    irrigation events more efficiently than a 7-day window.
    """
    validate_crop_and_stage(request.crop, request.stage)
    district = validate_district(request.district)

    # ── Auto-fetch all weather data ───────────────────────────────────────────
    try:
        weather = fetch_all_weather(district)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Weather service unavailable: {str(e)}. Please try again."
        )

    # ── Build 14-day schedule ─────────────────────────────────────────────────
    result = build_schedule(
        crop                    = request.crop,
        stage                   = request.stage,
        current_soil_moisture   = weather["soil_moisture_pct"],
        rain_forecast_mm        = weather["rain_next_14_mm"],
        last_week_irrigation_mm = request.last_week_irrigation_mm,
        last_week_rain_mm       = weather["last_week"]["total_rain_mm"],
        last_irrigated_day      = request.last_irrigated_day,
        forecast_dates          = weather["forecast_14day"]["dates"],
    )

    result["schedule"] = [DayPlan(**day) for day in result["schedule"]]

    return WeeklySchedule(
        district = district,
        weather  = build_weather_snapshot(weather),
        **result,
    )
