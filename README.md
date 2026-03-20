# 🌿 KhetBuddy Smart Irrigation API

An AI-powered irrigation recommendation system for Indian farmers.
Combines **FAO-56 ETc-based rules** with a **trained RandomForest ML model**
to give smart, context-aware irrigation advice.

---

## Features

| Feature | Description |
|---|---|
| 📊 ETc-based water need | Per-crop, per-stage daily water requirement |
| 🌱 Soil moisture carryover | Moisture from last week is carried forward |
| 🌧 Rain cluster detection | 3+ consecutive days >8mm treated as a cluster |
| 💧 Rain replacement | Rainfall counts toward weekly crop water need |
| ⏰ Post-rain delay | 2-day delay after cluster to prevent waterlogging |
| ⚠️ Emergency irrigation | Auto-trigger if soil falls below critical level |
| 📅 7-day scheduler | Full weekly plan with per-day reasoning |
| 🤖 ML model | RandomForest trained on crop/weather/soil data |

---

## Project Structure

```
khetBuddy irrigation api/
├── main.py                  ← FastAPI app (entry point)
├── models.py                ← Request/Response Pydantic schemas
├── config.py                ← All constants (ETc, thresholds, etc.)
├── requirements.txt         ← Python dependencies
├── render.yaml              ← Render.com auto-deploy config
├── Procfile                 ← Fallback start command
├── train_model.ipynb        ← Notebook: train & save the ML model
├── ml_model/                ← Auto-created by notebook
│   ├── irrigation_model.pkl
│   └── encoders.pkl
└── utils/
    ├── soil_model.py        ← Soil moisture carryover formula
    ├── rain_cluster.py      ← Rain cluster detection & replacement
    ├── irrigation_engine.py ← Core single-day recommendation logic
    ├── scheduler.py         ← 7-day schedule builder
    └── ml_predictor.py      ← Load and use the trained model
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check if API is running |
| GET | `/crops` | List supported crops, stages & ETc values |
| POST | `/recommend` | Get today's irrigation recommendation |
| POST | `/schedule` | Get full 7-day irrigation schedule |

Interactive docs: [`http://localhost:8000/docs`](http://localhost:8000/docs)

---

## Running Locally

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the ML model (Jupyter)
```bash
jupyter notebook train_model.ipynb
```
Run all cells. This creates `ml_model/irrigation_model.pkl` and `ml_model/encoders.pkl`.

> ⚠️ **The API works WITHOUT the model** (falls back to rule-based ETc logic).
> Run the notebook only when you want ML-enhanced predictions.

### Step 3 — Start the API
```bash
uvicorn main:app --reload --port 8000
```

### Step 4 — Test it
Open: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Deploying to Render (Free Hosting)

### Step 1 — Add a `.keepfile` to ml_model/ (so Git tracks the folder)
```bash
echo "" > ml_model/.gitkeep
```

### Step 2 — Push code to GitHub
```bash
git init
git add .
git commit -m "Initial KhetBuddy API"
git remote add origin https://github.com/YOUR_USERNAME/khetbuddy-api.git
git push -u origin main
```

> 💡 Make sure `ml_model/irrigation_model.pkl` and `ml_model/encoders.pkl` are
> also committed (do **NOT** add `ml_model/` to `.gitignore`) so they deploy with
> the app. OR, see **Option B** below to train directly on Render.

### Step 3 — Connect to Render
1. Go to [render.com](https://render.com) and sign in
2. Click **New → Web Service**
3. Connect your GitHub repository
4. Render auto-detects `render.yaml` — just click **Create Web Service**

Render will:
- Install dependencies from `requirements.txt`
- Start the server with `uvicorn main:app --host 0.0.0.0 --port $PORT`

Your live URL will be: `https://khetbuddy-irrigation-api.onrender.com`

### Step 4 — Verify deployment
```
GET https://khetbuddy-irrigation-api.onrender.com/health
Expected: {"status": "ok", "message": "KhetBuddy API is running. ML model: ..."}
```

---

### Option B — Train the model on Render (Build Command)

If you don't want to commit `.pkl` files, change `render.yaml`:

```yaml
buildCommand: "pip install -r requirements.txt && python -c \"
import subprocess; subprocess.run(['jupyter', 'nbconvert', '--to', 'script', 'train_model.ipynb']); subprocess.run(['python', 'train_model.py'])
\""
```

Or simpler — create a `train_on_server.py` script:

```python
# train_on_server.py — run this as build command on Render
exec(open('train_model.ipynb').read())  # Not recommended; use nbconvert instead
```

Recommended approach: **commit the `.pkl` files** (they are small, ~1MB).

---

## Sample API Request

### POST /recommend
```json
{
  "crop": "Rice",
  "stage": "Vegetative",
  "current_soil_moisture": 35,
  "rain_forecast_mm": [0, 0, 11, 11, 11, 11, 0],
  "last_week_irrigation_mm": 40,
  "last_week_rain_mm": 10,
  "last_irrigated_day": 3
}
```

### Response
```json
{
  "crop": "Rice",
  "stage": "Vegetative",
  "weekly_etc_mm": 49.0,
  "rain_cluster_detected": true,
  "total_rain_this_week_mm": 44.0,
  "rain_replaces_mm": 44.0,
  "adjusted_need_mm": 5.0,
  "estimated_soil_moisture": 72.3,
  "emergency_irrigation": false,
  "irrigate_today": true,
  "irrigation_amount_mm": 0.71,
  "reason": "✅ Crop needs 5.0mm more water this week (after rain replaces 44.0mm). Applying 0.71mm today."
}
```

---

## Supported Crops

| Crop | Stages |
|---|---|
| Rice | Seedling, Vegetative, Flowering, Ripening |
| Wheat | Seedling, Vegetative, Flowering, Ripening |
| Maize | Seedling, Vegetative, Flowering, Ripening |
| Sugarcane | Seedling, Vegetative, Flowering, Ripening |
| Cotton | Seedling, Vegetative, Flowering, Ripening |
