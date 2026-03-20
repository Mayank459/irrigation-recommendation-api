"""
run_tests.py — Starts the API server in a background thread and runs all tests.
Usage: python run_tests.py
"""
import threading
import time
import urllib.request
import json
import sys
import os

# ── Start uvicorn in a background thread ─────────────────────────────────────
def start_server():
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8765, log_level="error")

server_thread = threading.Thread(target=start_server, daemon=True)
server_thread.start()
time.sleep(3)  # Wait for server to be ready

BASE = "http://127.0.0.1:8765"
PASS = 0
FAIL = 0

def sep(title):
    print("\n" + "=" * 62)
    print(f"  {title}")
    print("=" * 62)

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

# ─── TEST 1 ───────────────────────────────────────────────────────────────────
sep("TEST 1: GET /health")
try:
    resp = get("/health")
    print(json.dumps(resp, indent=2))
    assert resp["status"] == "ok"
    print("RESULT: PASS ✅")
    PASS += 1
except Exception as ex:
    print(f"RESULT: FAIL ❌  {ex}")
    FAIL += 1

# ─── TEST 2 ───────────────────────────────────────────────────────────────────
sep("TEST 2: GET /crops")
try:
    resp = get("/crops")
    for c in resp["supported_crops"]:
        stages = list(c["stages"].keys())
        print(f"  {c['crop']:<12}: {stages}")
    assert len(resp["supported_crops"]) == 5
    print("RESULT: PASS ✅")
    PASS += 1
except Exception as ex:
    print(f"RESULT: FAIL ❌  {ex}")
    FAIL += 1

# ─── TEST 3 ───────────────────────────────────────────────────────────────────
sep("TEST 3: POST /recommend  (Rice, Vegetative — rain cluster)")
rice_payload = {
    "crop": "Rice",
    "stage": "Vegetative",
    "current_soil_moisture": 35,
    "rain_forecast_mm": [0, 0, 11, 11, 11, 11, 0],
    "last_week_irrigation_mm": 40,
    "last_week_rain_mm": 10,
    "last_irrigated_day": 3
}
try:
    resp, err = post("/recommend", rice_payload)
    if err:
        raise RuntimeError(err)
    print(json.dumps(resp, indent=2))
    assert resp["rain_cluster_detected"] == True
    print("RESULT: PASS ✅  (rain_cluster_detected=True)")
    PASS += 1
except Exception as ex:
    print(f"RESULT: FAIL ❌  {ex}")
    FAIL += 1

# ─── TEST 4 ───────────────────────────────────────────────────────────────────
sep("TEST 4: POST /schedule  (7-day plan)")
try:
    resp, err = post("/schedule", rice_payload)
    if err:
        raise RuntimeError(err)
    print(f"  Crop          : {resp['crop']}  |  Stage: {resp['stage']}")
    print(f"  Weekly ETc    : {resp['weekly_etc_mm']} mm")
    print(f"  Total Rain    : {resp['total_rain_mm']} mm")
    print(f"  Cluster Found : {resp['rain_cluster_detected']}")
    print(f"  Emergency     : {resp['emergency_irrigation']}")
    print(f"  Total Planned : {resp['total_irrigation_planned_mm']} mm")
    print()
    print(f"  {'Day':<5} {'Action':<10} {'Amt(mm)':>8}  {'Rain(mm)':>9}  Reason")
    print(f"  {'-'*5} {'-'*10} {'-'*8}  {'-'*9}  {'-'*35}")
    for day in resp["schedule"]:
        action = "IRRIGATE" if day["irrigate"] else "skip"
        print(f"  {day['day']:<5} {action:<10} {day['amount_mm']:>8.2f}  "
              f"{day['rain_expected_mm']:>9.1f}  {day['reason']}")
    assert len(resp["schedule"]) == 7
    print("\nRESULT: PASS ✅")
    PASS += 1
except Exception as ex:
    print(f"RESULT: FAIL ❌  {ex}")
    FAIL += 1

# ─── TEST 5 ───────────────────────────────────────────────────────────────────
sep("TEST 5: POST /recommend  (Wheat, soil=15% — EMERGENCY)")
em_payload = {
    "crop": "Wheat",
    "stage": "Flowering",
    "current_soil_moisture": 15,
    "rain_forecast_mm": [0, 0, 0, 0, 0, 0, 0],
    "last_week_irrigation_mm": 0,
    "last_week_rain_mm": 0,
    "last_irrigated_day": 7
}
try:
    resp, err = post("/recommend", em_payload)
    if err:
        raise RuntimeError(err)
    print(f"  emergency_irrigation : {resp['emergency_irrigation']}")
    print(f"  irrigate_today       : {resp['irrigate_today']}")
    print(f"  irrigation_amount_mm : {resp['irrigation_amount_mm']} mm")
    print(f"  reason               : {resp['reason']}")
    assert resp["emergency_irrigation"] == True
    assert resp["irrigate_today"] == True
    print("RESULT: PASS ✅  (emergency triggered correctly)")
    PASS += 1
except Exception as ex:
    print(f"RESULT: FAIL ❌  {ex}")
    FAIL += 1

# ─── TEST 6 ───────────────────────────────────────────────────────────────────
sep("TEST 6: POST /recommend  (invalid crop 'Banana' → expect HTTP 400)")
bad_payload = {
    "crop": "Banana",
    "stage": "Vegetative",
    "current_soil_moisture": 50,
    "rain_forecast_mm": [0, 0, 0, 0, 0, 0, 0],
    "last_week_irrigation_mm": 0,
    "last_week_rain_mm": 0,
    "last_irrigated_day": 7
}
try:
    resp, err = post("/recommend", bad_payload)
    if err and err["code"] == 400:
        print(f"  HTTP 400 received ✅")
        print(f"  detail: {err['detail']}")
        print("RESULT: PASS ✅")
        PASS += 1
    else:
        raise RuntimeError(f"Expected 400, got resp={resp}, err={err}")
except Exception as ex:
    print(f"RESULT: FAIL ❌  {ex}")
    FAIL += 1

# ─── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print(f"  RESULTS:  {PASS} passed  |  {FAIL} failed  |  {PASS+FAIL} total")
print("=" * 62)
sys.exit(0 if FAIL == 0 else 1)
