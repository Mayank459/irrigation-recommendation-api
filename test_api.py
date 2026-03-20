"""
test_api.py — KhetBuddy API live test
Run with: python test_api.py
Server must be running: python -m uvicorn main:app --port 8000
"""

import urllib.request
import json

BASE = "http://localhost:8000"

def get(path):
    res = urllib.request.urlopen(BASE + path)
    return json.loads(res.read())

def post(path, payload):
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        res = urllib.request.urlopen(req)
        return json.loads(res.read()), None
    except urllib.error.HTTPError as e:
        return None, {"code": e.code, "detail": json.loads(e.read()).get("detail")}

def sep(title):
    print("\n" + "=" * 62)
    print(f"  {title}")
    print("=" * 62)


# ─── TEST 1: Health check ────────────────────────────────────────────────────
sep("TEST 1: GET /health")
resp = get("/health")
print(json.dumps(resp, indent=2))
assert resp["status"] == "ok", "FAILED: status != ok"
print("PASS ✅")


# ─── TEST 2: Crops list ──────────────────────────────────────────────────────
sep("TEST 2: GET /crops")
resp = get("/crops")
for c in resp["supported_crops"]:
    stages = list(c["stages"].keys())
    print(f"  {c['crop']:<12} stages: {stages}")
assert len(resp["supported_crops"]) == 5, "FAILED: expected 5 crops"
print("PASS ✅")


# ─── TEST 3: /recommend — rain cluster scenario ──────────────────────────────
sep("TEST 3: POST /recommend  (Rice, Vegetative, rain cluster days 3-6)")
payload = {
    "crop": "Rice",
    "stage": "Vegetative",
    "current_soil_moisture": 35,
    "rain_forecast_mm": [0, 0, 11, 11, 11, 11, 0],
    "last_week_irrigation_mm": 40,
    "last_week_rain_mm": 10,
    "last_irrigated_day": 3
}
resp, err = post("/recommend", payload)
if err:
    print(f"ERROR: {err}")
else:
    print(json.dumps(resp, indent=2))
    assert resp["rain_cluster_detected"] == True, "FAILED: should detect rain cluster"
    print("PASS ✅  (rain cluster detected correctly)")


# ─── TEST 4: /schedule — full 7-day plan ────────────────────────────────────
sep("TEST 4: POST /schedule  (full 7-day plan)")
resp, err = post("/schedule", payload)
if err:
    print(f"ERROR: {err}")
else:
    print(f"  Crop: {resp['crop']}  |  Stage: {resp['stage']}")
    print(f"  Weekly ETc      : {resp['weekly_etc_mm']} mm")
    print(f"  Total Rain      : {resp['total_rain_mm']} mm")
    print(f"  Cluster Detected: {resp['rain_cluster_detected']}")
    print(f"  Emergency       : {resp['emergency_irrigation']}")
    print(f"  Total Planned   : {resp['total_irrigation_planned_mm']} mm")
    print()
    print(f"  {'Day':<5} {'Action':<10} {'Amount':>8}  {'Rain':>6}  Reason")
    print(f"  {'-'*4} {'-'*9} {'-'*8}  {'-'*6}  {'-'*40}")
    for day in resp["schedule"]:
        action = "IRRIGATE" if day["irrigate"] else "skip    "
        print(f"  {day['day']:<5} {action:<10} {day['amount_mm']:>7.2f}mm  "
              f"{day['rain_expected_mm']:>5.1f}mm  {day['reason']}")
    assert len(resp["schedule"]) == 7, "FAILED: schedule should have 7 days"
    print("\nPASS ✅")


# ─── TEST 5: Emergency scenario ─────────────────────────────────────────────
sep("TEST 5: POST /recommend  (Wheat, critically low soil moisture = 15%)")
em_payload = {
    "crop": "Wheat",
    "stage": "Flowering",
    "current_soil_moisture": 15,
    "rain_forecast_mm": [0, 0, 0, 0, 0, 0, 0],
    "last_week_irrigation_mm": 0,
    "last_week_rain_mm": 0,
    "last_irrigated_day": 7
}
resp, err = post("/recommend", em_payload)
if err:
    print(f"ERROR: {err}")
else:
    print(f"  emergency_irrigation : {resp['emergency_irrigation']}")
    print(f"  irrigate_today       : {resp['irrigate_today']}")
    print(f"  irrigation_amount_mm : {resp['irrigation_amount_mm']}")
    print(f"  reason               : {resp['reason']}")
    assert resp["emergency_irrigation"] == True, "FAILED: should trigger emergency"
    print("PASS ✅  (emergency correctly triggered)")


# ─── TEST 6: Bad crop — must return HTTP 400 ─────────────────────────────────
sep("TEST 6: POST /recommend  (invalid crop → expect HTTP 400)")
bad_payload = {
    "crop": "Banana",
    "stage": "Vegetative",
    "current_soil_moisture": 50,
    "rain_forecast_mm": [0, 0, 0, 0, 0, 0, 0],
    "last_week_irrigation_mm": 0,
    "last_week_rain_mm": 0,
    "last_irrigated_day": 7
}
resp, err = post("/recommend", bad_payload)
if err and err["code"] == 400:
    print(f"  HTTP 400 received  ✅")
    print(f"  detail: {err['detail']}")
    print("PASS ✅")
else:
    print(f"FAILED: expected 400, got resp={resp}, err={err}")


# ─── Summary ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  ALL TESTS COMPLETED")
print("=" * 62)
