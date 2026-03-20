# config.py
# ─────────────────────────────────────────────────────────────────────────────
# Central place for all constants used across the KhetBuddy irrigation system.
# Change these values here to affect the whole application.
# ─────────────────────────────────────────────────────────────────────────────

# ── Crop Water Requirements (ETc) ────────────────────────────────────────────
# ETc = Evapotranspiration Coefficient (mm/day) per crop per growth stage.
# Source: FAO-56 guidelines (adjusted for Indian conditions).
CROP_ETC = {
    "Rice": {
        "Seedling":   5.0,
        "Vegetative": 7.0,
        "Flowering":  8.0,
        "Ripening":   4.0,
    },
    "Wheat": {
        "Seedling":   3.0,
        "Vegetative": 5.0,
        "Flowering":  6.0,
        "Ripening":   3.5,
    },
    "Maize": {
        "Seedling":   3.5,
        "Vegetative": 6.0,
        "Flowering":  7.5,
        "Ripening":   4.0,
    },
    "Sugarcane": {
        "Seedling":   4.0,
        "Vegetative": 8.0,
        "Flowering":  9.0,
        "Ripening":   5.0,
    },
    "Cotton": {
        "Seedling":   3.0,
        "Vegetative": 6.5,
        "Flowering":  7.0,
        "Ripening":   4.5,
    },
}

# ── Root Zone Depth (mm) ─────────────────────────────────────────────────────
# Used in soil moisture calculations.
ROOT_DEPTH = {
    "Rice":      300,
    "Wheat":     600,
    "Maize":     700,
    "Sugarcane": 500,
    "Cotton":    800,
}

# ── Critical Soil Moisture Threshold (%) ─────────────────────────────────────
# If soil moisture falls below this level, emergency irrigation is triggered.
CRITICAL_MOISTURE_PERCENT = {
    "Rice":      40,   # Rice needs consistently high moisture
    "Wheat":     30,
    "Maize":     30,
    "Sugarcane": 35,
    "Cotton":    25,
}

# ── Rain Cluster Detection Rules ─────────────────────────────────────────────
# A "rain cluster" = rain > this mm/day for this many consecutive days.
RAIN_CLUSTER_MIN_MM    = 8    # Minimum mm/day to count as a rain day
RAIN_CLUSTER_MIN_DAYS  = 3    # Minimum consecutive rain days to form a cluster

# ── Post-Rain Recovery ───────────────────────────────────────────────────────
# After a rain cluster ends, skip irrigation for this many days.
POST_RAIN_DELAY_DAYS = 2

# ── Soil Evaporation Rate (mm/day) ───────────────────────────────────────────
# Approximate daily evaporation from soil (used in carryover formula).
DAILY_EVAPORATION_MM = 3.0

# ── Schedule Constraints ─────────────────────────────────────────────────────
# Minimum gap (in days) between two irrigation events.
MIN_IRRIGATION_GAP_DAYS = 1   # No consecutive-day irrigation

# ── Supported crops list (for the /crops endpoint) ───────────────────────────
SUPPORTED_CROPS = list(CROP_ETC.keys())
