"""
run_tests_v2.py — Live tests for the updated KhetBuddy API v2
(auto weather fetch + 14-day schedule + Punjab districts)
"""
import threading, time, urllib.request, json, sys

def start_server():
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8766, log_level="error")

server_thread = threading.Thread(target=start_server, daemon=True)
server_thread.start()
time.sleep(4)

BASE = "http://127.0.0.1:8766"
PASS = 0
FAIL = 0

def sep(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)

def get(path):
    res = urllib.request.urlopen(BASE + path)
    return json.loads(res.read())

def post(path, payload):
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        return json.loads(urllib.request.urlopen(req).read()), None
    except urllib.error.HTTPError as e:
        return None, {"code": e.code, "detail": json.loads(e.read()).get("detail")}

# ─── TEST 1: Health ──────────────────────────────────────────────────────────
sep("TEST 1: GET /health")
try:
    resp = get("/health")
    print(json.dumps(resp, indent=2))
    assert resp["status"] == "ok"
    print("PASS")
    PASS += 1
except Exception as ex:
    print(f"FAIL: {ex}"); FAIL += 1

# ─── TEST 2: Districts ───────────────────────────────────────────────────────
sep("TEST 2: GET /districts  (Punjab district list)")
try:
    resp = get("/districts")
    print(f"  Total districts: {resp['total']}")
    print(f"  Default: {resp['default']}")
    print(f"  Sample - Amritsar: {resp['districts']['Amritsar']}")
    assert resp["total"] == 22
    print("PASS")
    PASS += 1
except Exception as ex:
    print(f"FAIL: {ex}"); FAIL += 1

# ─── TEST 3: /recommend (minimal input - auto weather fetch) ─────────────────
sep("TEST 3: POST /recommend  (auto weather fetch for Amritsar)")
minimal_payload = {
    "crop": "Rice",
    "stage": "Vegetative",
    "district": "Amritsar",
    "last_week_irrigation_mm": 40,
    "last_irrigated_day": 3
}
try:
    resp, err = post("/recommend", minimal_payload)
    if err: raise RuntimeError(err)
    print(f"  District        : {resp['district']}")
    print(f"  Coordinates     : {resp['weather']['coordinates']}")
    print(f"  Soil Moisture   : {resp['weather']['soil_moisture_pct']}%  (auto-fetched)")
    print(f"  Last Week Rain  : {resp['weather']['last_week_rain_mm']}mm  (auto-fetched)")
    print(f"  7-day forecast  : {resp['weather']['rain_forecast_7day_mm']}  (auto-fetched)")
    print(f"  Cluster Detected: {resp['rain_cluster_detected']}")
    print(f"  Emergency       : {resp['emergency_irrigation']}")
    print(f"  Irrigate Today  : {resp['irrigate_today']}")
    print(f"  Amount          : {resp['irrigation_amount_mm']} mm")
    print(f"  Reason          : {resp['reason']}")
    assert "weather" in resp
    assert "soil_moisture_pct" in resp["weather"]
    print("PASS  (weather auto-fetched successfully)")
    PASS += 1
except Exception as ex:
    print(f"FAIL: {ex}"); FAIL += 1

# ─── TEST 4: /schedule (14-day plan) ────────────────────────────────────────
sep("TEST 4: POST /schedule  (14-day plan for Ludhiana)")
payload = {
    "crop": "Wheat",
    "stage": "Flowering",
    "district": "Ludhiana",
    "last_week_irrigation_mm": 20,
    "last_irrigated_day": 2
}
try:
    resp, err = post("/schedule", payload)
    if err: raise RuntimeError(err)
    print(f"  Crop          : {resp['crop']}  |  Stage: {resp['stage']}")
    print(f"  District      : {resp['district']}")
    print(f"  Weekly ETc    : {resp['weekly_etc_mm']} mm")
    print(f"  14-day Rain   : {resp['total_rain_14day_mm']} mm")
    print(f"  Total Planned : {resp['total_irrigation_planned_mm']} mm")
    print()
    print(f"  {'Day':<4} {'Date':<13} {'Action':<10} {'Amt':>7}  {'Rain':>7}  Reason")
    print(f"  {'-'*4} {'-'*12} {'-'*9} {'-'*7}  {'-'*7}  {'-'*30}")
    for day in resp["schedule"]:
        action = "IRRIGATE" if day["irrigate"] else "skip"
        print(f"  {day['day']:<4} {day['date']:<13} {action:<10} "
              f"{day['amount_mm']:>6.2f}mm  {day['rain_expected_mm']:>6.1f}mm  {day['reason'][:50]}")
    assert len(resp["schedule"]) == 14
    print("\nPASS  (14-day schedule generated)")
    PASS += 1
except Exception as ex:
    print(f"FAIL: {ex}"); FAIL += 1

# ─── TEST 5: Invalid district ─────────────────────────────────────────────
sep("TEST 5: POST /recommend  (invalid district 'Delhi' -> expect 400)")
bad = {
    "crop": "Rice", "stage": "Vegetative", "district": "Delhi",
    "last_week_irrigation_mm": 0, "last_irrigated_day": 7
}
try:
    resp, err = post("/recommend", bad)
    if err and err["code"] == 400:
        print(f"  HTTP 400 received")
        print(f"  detail: {err['detail'][:100]}")
        print("PASS")
        PASS += 1
    else:
        raise RuntimeError(f"Expected 400, got: {resp}")
except Exception as ex:
    print(f"FAIL: {ex}"); FAIL += 1

# ─── Summary ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print(f"  RESULTS:  {PASS} passed  |  {FAIL} failed  |  {PASS+FAIL} total")
print("=" * 65)
sys.exit(0 if FAIL == 0 else 1)
