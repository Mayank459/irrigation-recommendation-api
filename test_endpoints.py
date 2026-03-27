import json
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

print("==== GET /health ====")
r1 = client.get("/health")
print("Status Code:", r1.status_code)
print("Response:", json.dumps(r1.json(), indent=2))

print("\n==== GET /crops ====")
r2 = client.get("/crops")
print("Status Code:", r2.status_code)
print("Response:", json.dumps(r2.json(), indent=2) if r2.status_code == 200 else r2.text)

print("\n==== GET /districts ====")
r3 = client.get("/districts")
print("Status Code:", r3.status_code)
print("Response:", json.dumps(r3.json(), indent=2) if r3.status_code == 200 else r3.text)

print("\n==== POST /recommend ====")
payload = {
    "crop": "Rice",
    "stage": "Vegetative",
    "district": "Amritsar",
    "last_week_irrigation_mm": 40,
    "last_irrigated_day": 3
}
print("Payload:", json.dumps(payload, indent=2))
r4 = client.post("/recommend", json=payload)
print("Status Code:", r4.status_code)
try:
    print("Response:", json.dumps(r4.json(), indent=2))
except Exception:
    print("Response:", r4.text)

print("\n==== POST /schedule ====")
print("Payload:", json.dumps(payload, indent=2))
r5 = client.post("/schedule", json=payload)
print("Status Code:", r5.status_code)
try:
    print("Response:", json.dumps(r5.json(), indent=2))
except Exception:
    print("Response:", r5.text)
