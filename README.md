# 🌿 KhetBuddy Smart Irrigation API

An AI-powered irrigation recommendation system mapped for Indian farmers (focusing on Punjab).
Combines **FAO-56 ETc-based rules**, **Open-Meteo auto weather fetching**, and a **trained RandomForest ML model** to give smart, context-aware 14-day irrigation advice.

---

## 🚀 Key Features

| Feature | Description |
|---|---|
| ☁️ Auto Weather Fetch | Automatically securely pulls 14-day rainfall forecasts, historic rain, and soil moisture from Open-Meteo based on the farmer's district. |
| 📊 ETc-based water need | Per-crop, per-stage daily water requirement mapped to FAO standards |
| 🌱 Soil moisture carryover | Moisture levels carried forward and dynamically tracked |
| 🌧 Rain cluster detection | 3+ consecutive days >8mm detected and treated as a cluster to adjust irrigation |
| 💧 Rain replacement | Expected rainfall correctly offsets the weekly crop water need |
| ⏰ Post-rain delay | Built-in delay after rain clusters to allow aeration and prevent waterlogging |
| ⚠️ Emergency irrigation | Instantly triggers if current soil moisture dips below critical levels |
| 📅 14-day scheduler | Generates a full two-week scheduling layout allowing farmers to plan ahead effectively |
| 🤖 Integrated ML model | Base daily needs are intelligently scaled by a customized RandomForest regressor |

---

## 📂 Project Structure

```
khetBuddy irrigation api/
├── main.py                  ← FastAPI app (entry point)
├── models.py                ← Request/Response Pydantic schemas (simplified inputs)
├── config.py                ← Constants (ETc, thresholds, Punjab districts)
├── requirements.txt         ← Python dependencies
├── train_model.ipynb        ← Notebook: train & save the ML model
├── run_tests_v2.py          ← Local integrated test cases script
├── ml_model/                ← Auto-created by the notebook
│   ├── irrigation_model.pkl
│   └── encoders.pkl
└── utils/
    ├── weather_service.py   ← Open-Meteo live integration
    ├── soil_model.py        ← Soil moisture carryover formula & emergency trigger
    ├── rain_cluster.py      ← Rain cluster detection & replacement calculations
    ├── irrigation_engine.py ← Single-day core water need logic
    ├── scheduler.py         ← Deep 14-day layout schedule builder
    └── ml_predictor.py      ← Model loader mapping live conditions
```

---

## 🛣️ API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API system health |
| GET | `/crops` | List all supported crop profiles and ETc constants |
| GET | `/districts` | List all supported Punjab district configurations for weather mapping |
| POST | `/recommend` | Calculate today's immediate irrigation recommendation and auto-fetch related weather |
| POST | `/schedule` | Generate a comprehensive step-by-step 14-day irrigation plan |

Interactive API documentation available locally at: [`http://localhost:8000/docs`](http://localhost:8000/docs)

---

## 🛠️ Running Locally

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Start the API
```bash
uvicorn main:app --reload --port 8000
```
> ⚠️ **The API detects the ML model automatically.** If model files (`irrigation_model.pkl` and `encoders.pkl`) are missing in `ml_model/`, it falls back cleanly to robust rule-based logic.

### Step 3 — Optional: Train the ML model
To re-generate or modify the predictions, execute the provided pipeline:
```bash
python train_model_script.py
```
*(Or interact with the interactive `train_model.ipynb` via Jupyter)*

---

## 📝 API Endpoint Examples

### 1. `GET /health`
Returns API health status and whether the ML model is loaded.
```json
{
  "status": "ok",
  "message": "KhetBuddy API v2 is running. ML model: loaded"
}
```

### 2. `GET /crops`
Returns all supported crops, their growth stages, and daily ETc values.
```json
{
  "supported_crops": [
    {
      "crop": "Rice",
      "stages": {
        "Seedling": "5.0 mm/day",
        "Vegetative": "7.0 mm/day",
        "Flowering": "8.0 mm/day",
        "Ripening": "4.0 mm/day"
      }
    },
    ...
  ]
}
```

### 3. `GET /districts`
Returns a list of supported Punjab districts and their coordinates.
```json
{
  "total": 22,
  "default": "Ludhiana",
  "districts": {
    "Amritsar": {
      "latitude": 31.634,
      "longitude": 74.872
    },
    ...
  }
}
```

### 4. `POST /recommend`
Provides today's irrigation recommendation based on the current date, location, and conditions.

**Request Payload:**
```json
{
  "crop": "Rice",
  "stage": "Vegetative",
  "district": "Amritsar",
  "last_week_irrigation_mm": 40,
  "last_irrigated_day": 3
}
```

**Response:**
```json
{
  "crop": "Rice",
  "stage": "Vegetative",
  "district": "Amritsar",
  "weather": {
    "district": "Amritsar",
    "coordinates": [31.634, 74.872],
    "soil_moisture_pct": 39.56,
    "last_week_rain_mm": 4.7,
    "last_week_evap_mm": 27.16,
    "rain_forecast_7day_mm": [0.0, 0.0, 0.4, 13.9, 0.6, 0.3, 0.6],
    "rain_forecast_14day_mm": [0.0, 0.0, 0.4, 13.9, 0.6, 0.3, 0.6, 4.5, 0.0, 0.9, 4.8, 11.4, 8.4, 0.0]
  },
  "weekly_etc_mm": 18.17,
  "rain_cluster_detected": false,
  "total_rain_7day_mm": 15.8,
  "rain_replaces_mm": 15.8,
  "adjusted_need_mm": 2.37,
  "estimated_soil_moisture": 47.46,
  "emergency_irrigation": false,
  "irrigate_today": true,
  "irrigation_amount_mm": 0.34,
  "reason": "Crop needs 2.4mm more this week (after rain covers 15.8mm). Applying 0.34mm today."
}
```

### 5. `POST /schedule`
Generates a full 14-day scheduling layout.

**Request Payload:** *(same as above)*

**Response:**
```json
{
  "crop": "Rice",
  "stage": "Vegetative",
  "district": "Amritsar",
  "weather": { ... },
  "weekly_etc_mm": 18.17,
  "total_rain_14day_mm": 45.8,
  "rain_cluster_detected": false,
  "emergency_irrigation": false,
  "total_irrigation_planned_mm": 0.0,
  "schedule": [
    {
      "day": 1,
      "date": "2026-03-27",
      "irrigate": false,
      "amount_mm": 0.0,
      "rain_expected_mm": 0.0,
      "reason": "2-week water need already satisfied by rain + scheduled irrigations."
    },
    {
      "day": 4,
...
      "irrigate": false,
      "amount_mm": 0.0,
      "rain_expected_mm": 13.9,
      "reason": "Rain expected (13.9mm). Skipping to avoid overwatering."
    },
    ... (Up to 14 days)
  ]
}
```

---

## 📋 Supported Output Profiles

**Crops mapped:**
- Rice, Wheat, Maize, Sugarcane, Cotton
*(Stages tracked: Seedling, Vegetative, Flowering, Ripening)*

**Punjab Districts Mapped:**
- Amritsar, Ludhiana, Jalandhar, Patiala, Bathinda, Mohali, Gurdaspur, Hoshiarpur, Firozpur, Faridkot, Moga, Sangrur, Barnala, Mansa, Fatehgarh Sahib, Rupnagar, Nawanshahr, Tarn Taran, Kapurthala, Pathankot, Fazilka, Muktsar
