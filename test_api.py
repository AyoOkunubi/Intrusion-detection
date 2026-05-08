"""
E-COMMERCE IDS — API TEST SCRIPT
Run this AFTER starting app.py to verify all endpoints work correctly.

"""

import requests, json, time

BASE = "http://127.0.0.1:5000"
PASS = "\033[92m✅ PASS\033[0m"
FAIL = "\033[91m❌ FAIL\033[0m"
SEP  = "─" * 60

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"  {status}  {name}")
    if detail and not condition:
        print(f"         {detail}")
    return condition

results = []

print(f"\n{'='*60}")
print("E-COMMERCE IDS — ENDPOINT TEST SUITE")
print(f"{'='*60}")

# ── TEST 1: Health check 
print(f"\n{SEP}\nTEST 1 — Health Check\n{SEP}")
try:
    r = requests.get(f"{BASE}/api/health", timeout=10)
    d = r.json()
    results.append(check("Status 200",        r.status_code == 200))
    results.append(check("Model = LSTM",       d.get('model') == 'LSTM'))
    results.append(check("30 features",        d.get('features') == 30))
    results.append(check("4 classes returned", len(d.get('classes', [])) == 4))
    print(f"  Classes: {d.get('classes')}")
except Exception as e:
    print(f"  {FAIL}  Could not connect — is app.py running? ({e})")
    exit(1)

# ── TEST 2: Simulate all 4 attack types 
print(f"\n{SEP}\nTEST 2 — Simulate All Attack Types\n{SEP}")
attack_types = ["BENIGN", "SQL_INJECTION", "XSS", "BRUTE_FORCE"]
for attack in attack_types:
    try:
        r = requests.post(f"{BASE}/api/simulate",
                          json={"attack_type": attack}, timeout=10)
        d = r.json()
        results.append(check(f"POST /api/simulate ({attack})",
                             r.status_code == 200 and 'prediction' in d))
        print(f"  → Predicted: {d.get('prediction'):15s} | "
              f"Confidence: {d.get('confidence'):5.1f}% | "
              f"Latency: {d.get('latency_ms')}ms")
    except Exception as e:
        results.append(False)
        print(f"  {FAIL}  {attack}: {e}")

# ── TEST 3: Custom feature vector
print(f"\n{SEP}\nTEST 3 — Custom Feature Vector\n{SEP}")

# High PSH flag count + high packet length = likely attack
custom_features = {
    "PSH Flag Count":        0.92,
    "Protocol":              0.08,
    "Init Fwd Win Bytes":    0.10,
    "Packet Length Min":     0.85,
    "Bwd Packet Length Min": 0.80,
    "Fwd PSH Flags":         0.90,
    "SYN Flag Count":        0.12,
    "Init Bwd Win Bytes":    0.08,
    "Fwd Packet Length Min": 0.88,
    "Avg Packet Size":       0.82,
}

try:
    r = requests.post(f"{BASE}/api/predict",
                      json={"features": custom_features}, timeout=10)
    d = r.json()
    results.append(check("POST /api/predict returns 200",  r.status_code == 200))
    results.append(check("Prediction field present",       'prediction' in d))
    results.append(check("Probabilities field present",    'probabilities' in d))
    results.append(check("Confidence > 0",                 d.get('confidence', 0) > 0))
    results.append(check("is_attack field present",        'is_attack' in d))
    print(f"  → Predicted: {d.get('prediction')} "
          f"({d.get('confidence')}% confidence) | "
          f"Attack: {d.get('is_attack')}")
    print(f"  → Probabilities: {d.get('probabilities')}")
except Exception as e:
    results.append(False)
    print(f"  {FAIL}  {e}")

# ── TEST 4: List-format input
print(f"\n{SEP}\nTEST 4 — List-Format Feature Vector\n{SEP}")
try:
    feature_list = [0.05] * 30   # all low values → should predict BENIGN
    r = requests.post(f"{BASE}/api/predict",
                      json={"features": feature_list}, timeout=10)
    d = r.json()
    results.append(check("List input accepted",            r.status_code == 200))
    results.append(check("Returns valid prediction",       'prediction' in d))
    print(f"  → Predicted: {d.get('prediction')} ({d.get('confidence')}%)")
except Exception as e:
    results.append(False)
    print(f"  {FAIL}  {e}")

# ── TEST 5: Stats endpoint
print(f"\n{SEP}\nTEST 5 — Stats & Log\n{SEP}")
try:
    r = requests.get(f"{BASE}/api/stats", timeout=10)
    d = r.json()
    results.append(check("GET /api/stats returns 200",     r.status_code == 200))
    results.append(check("Stats dict present",             'stats' in d))
    results.append(check("Total count > 0",                d['stats'].get('total', 0) > 0))
    results.append(check("Recent log present",             'recent' in d))
    print(f"  → Total predictions so far: {d['stats'].get('total')}")
    print(f"  → Log entries: {d.get('log_size')}")
    print(f"  → Counts: {d.get('stats')}")
except Exception as e:
    results.append(False)
    print(f"  {FAIL}  {e}")

# ── TEST 6: Error handling 
print(f"\n{SEP}\nTEST 6 — Error Handling\n{SEP}")
try:
    # Missing features key
    r = requests.post(f"{BASE}/api/predict",
                      json={"wrong_key": []}, timeout=10)
    results.append(check("Missing features → 400 error",  r.status_code == 400))

    # Unknown attack type
    r = requests.post(f"{BASE}/api/simulate",
                      json={"attack_type": "UNKNOWN"}, timeout=10)
    results.append(check("Unknown attack type → 400",     r.status_code == 400))
    print(f"  → Error response: {r.json().get('error')}")
except Exception as e:
    results.append(False)
    print(f"  {FAIL}  {e}")

# ── TEST 7: Clear log
print(f"\n{SEP}\nTEST 7 — Clear Log\n{SEP}")
try:
    r = requests.post(f"{BASE}/api/clear", timeout=10)
    d = r.json()
    results.append(check("POST /api/clear returns 200",   r.status_code == 200))
    # Check stats reset
    r2 = requests.get(f"{BASE}/api/stats", timeout=10)
    d2 = r2.json()
    results.append(check("Total reset to 0 after clear",  d2['stats'].get('total') == 0))
    print(f"  → Message: {d.get('message')}")
except Exception as e:
    results.append(False)
    print(f"  {FAIL}  {e}")

# ── SUMMARY 
passed = sum(results)
total  = len(results)
print(f"\n{'='*60}")
print(f"TEST SUMMARY:  {passed}/{total} passed")
if passed == total:
    print("  All tests passed ✅  System integration verified.")
else:
    print(f"  {total - passed} test(s) failed ❌  Check the output above.")
print(f"{'='*60}\n")
