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

## 📝 Sample Request

The system restricts manual fields down to exactly what the farmer knows—handling everything else intelligently!

### `POST /recommend`
```json
{
  "crop": "Rice",
  "stage": "Vegetative",
  "district": "Amritsar",
  "last_week_irrigation_mm": 40,
  "last_irrigated_day": 3
}
```

### Response
```json
{
  "crop": "Rice",
  "stage": "Vegetative",
  "district": "Amritsar",
  "weather": {
    "district": "Amritsar",
    "coordinates": [31.634, 74.872],
    "soil_moisture_pct": 58.81,
    "last_week_rain_mm": 22.6,
    "last_week_evap_mm": 20.8,
    "rain_forecast_7day_mm": [7.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
    "rain_forecast_14day_mm": [7.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  },
  "weekly_etc_mm": 41.6,
  "rain_cluster_detected": false,
  "total_rain_7day_mm": 7.4,
  "rain_replaces_mm": 7.4,
  "adjusted_need_mm": 34.2,
  "estimated_soil_moisture": 68.3,
  "emergency_irrigation": false,
  "irrigate_today": true,
  "irrigation_amount_mm": 5.94,
  "reason": "Crop needs 34.2mm more this week (after rain covers 7.4mm). Applying 5.94mm today."
}
```

---

## 📋 Supported Output Profiles

**Crops mapped:**
- Rice, Wheat, Maize, Sugarcane, Cotton
*(Stages tracked: Seedling, Vegetative, Flowering, Ripening)*

**Punjab Districts Mapped:**
- Amritsar, Ludhiana, Jalandhar, Patiala, Bathinda, Mohali, Gurdaspur, Hoshiarpur, Firozpur, Faridkot, Moga, Sangrur, Barnala, Mansa, Fatehgarh Sahib, Rupnagar, Nawanshahr, Tarn Taran, Kapurthala, Pathankot, Fazilka, Muktsar
