"""
SETUP:
    pip install flask tensorflow pandas numpy scikit-learn

RUN:
    python app.py
    Open: http://127.0.0.1:5000

"""

import os, json, time, datetime, random
import numpy as np
import pandas as pd
from collections import deque

# Silence TF before import 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES']  = ''
os.environ['TF_METAL_ENABLE']       = '0'

import tensorflow as tf
from flask import Flask, request, jsonify, render_template_string
import warnings
warnings.filterwarnings('ignore')


# PATHS

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(BASE_DIR, "data/processed/results/dnn_model/dnn_final.h5")
FEATURES_PATH = os.path.join(BASE_DIR, "data/processed/selected_features.json")
LABELS_PATH   = os.path.join(BASE_DIR, "data/processed/label_mapping.json")
DATASET_PATH  = os.path.join(BASE_DIR, "data/processed/unified_dataset.csv")


# LOAD MODEL + CONFIG

print("Loading DNN model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("  Model loaded.")

with open(FEATURES_PATH) as f:
    FEATURES = json.load(f)

with open(LABELS_PATH) as f:
    label_map = json.load(f)

INV_LABEL   = {v: k for k, v in label_map.items()}
CLASS_NAMES = [INV_LABEL[i] for i in range(len(INV_LABEL))]
N_CLASSES   = len(CLASS_NAMES)

print(f"  Features : {len(FEATURES)}")
print(f"  Classes  : {CLASS_NAMES}")


# LOAD DATASET SAMPLES INTO MEMORY (50 real rows per class for simulation)

print("Loading simulation samples from dataset...")
SAMPLES = {}   # { class_name: np.array of shape (N, 30) }

try:
    df = pd.read_csv(DATASET_PATH)
    for cls in CLASS_NAMES:
        rows = df[df['Label'] == cls][FEATURES].dropna()
        rows = rows.replace([np.inf, -np.inf], np.nan).dropna()
        # Sample up to 200 rows, shuffle for variety
        sample = rows.sample(n=min(200, len(rows)), random_state=42).values.astype(np.float32)
        SAMPLES[cls] = sample
        print(f"  {cls}: {len(sample)} simulation samples loaded")
    del df
    print("  Dataset unloaded from memory.")
except Exception as e:
    print(f"  WARNING: Could not load dataset samples: {e}")
    print("  Simulation buttons will not work — /api/predict still works.")


# STYLING

CLASS_COLORS = {
    "BENIGN":        "#2E7D32",
    "BRUTE_FORCE":   "#E65100",
    "SQL_INJECTION": "#C62828",
    "XSS":           "#6A1B9A",
}
CLASS_ICONS = {
    "BENIGN":        "✅",
    "BRUTE_FORCE":   "🔨",
    "SQL_INJECTION": "💉",
    "XSS":           "⚠️",
}


# IN-MEMORY LOG

prediction_log = deque(maxlen=300)
stats = {cls: 0 for cls in CLASS_NAMES}
stats['total'] = 0


# PREDICT HELPER

def run_predict(x_raw):
    """
    x_raw: np.array shape (30,) — already normalised [0,1]
    Returns result dict.
    """
    x = np.array([x_raw], dtype=np.float32)   # (1, 30)
    x = np.clip(x, 0.0, 1.0)

    t0    = time.time()
    probs = model.predict(x, verbose=0)[0]
    ms    = round((time.time() - t0) * 1000, 2)

    idx   = int(np.argmax(probs))
    cls   = CLASS_NAMES[idx]
    conf  = round(float(probs[idx]) * 100, 2)
    prob_dict = {CLASS_NAMES[i]: round(float(probs[i]) * 100, 2)
                 for i in range(N_CLASSES)}

    return {
        "prediction":    cls,
        "confidence":    conf,
        "probabilities": prob_dict,
        "latency_ms":    ms,
        "is_attack":     cls != "BENIGN",
        "color":         CLASS_COLORS[cls],
        "icon":          CLASS_ICONS[cls],
    }

def log_result(result, source):
    entry = {**result,
             "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
             "source": source}
    prediction_log.appendleft(entry)
    stats[result["prediction"]] += 1
    stats["total"] += 1


# FLASK APP

app = Flask(__name__)

# ── /api/predict 
@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Classify a custom feature vector.
    Body: { "features": { "PSH Flag Count": 0.72, ... } }
       OR { "features": [0.72, 0.45, ...] }  (list of 30 values)
    """
    data = request.get_json(force=True)
    if not data or 'features' not in data:
        return jsonify({"error": "Missing 'features' key"}), 400

    fv = data['features']
    if isinstance(fv, dict):
        x = np.array([float(fv.get(f, 0.0)) for f in FEATURES], dtype=np.float32)
    elif isinstance(fv, list):
        if len(fv) != len(FEATURES):
            return jsonify({"error": f"Expected {len(FEATURES)} features, got {len(fv)}"}), 400
        x = np.array(fv, dtype=np.float32)
    else:
        return jsonify({"error": "features must be a dict or list"}), 400

    result = run_predict(x)
    log_result(result, "api")
    return jsonify(result)


# ── /api/simulate 
@app.route('/api/simulate', methods=['POST'])
def api_simulate():
    """
    Simulate a real e-commerce request of a given attack type.
    Pulls an actual row from unified_dataset.csv for that class.
    Body: { "attack_type": "SQL_INJECTION" }
    """
    data        = request.get_json(force=True)
    attack_type = data.get('attack_type', 'BENIGN').upper()

    if attack_type not in CLASS_NAMES:
        return jsonify({"error": f"Unknown attack_type. Choose: {CLASS_NAMES}"}), 400

    if attack_type not in SAMPLES or len(SAMPLES[attack_type]) == 0:
        return jsonify({"error": "No samples loaded. Check dataset path."}), 500

    # Pick a random real row for this class
    row    = SAMPLES[attack_type][random.randint(0, len(SAMPLES[attack_type]) - 1)]
    result = run_predict(row)
    result['simulated_type'] = attack_type
    log_result(result, f"sim:{attack_type}")
    return jsonify(result)


# ── /api/stats 
@app.route('/api/stats', methods=['GET'])
def api_stats():
    return jsonify({
        "stats":    stats,
        "recent":   list(prediction_log)[:20],
        "log_size": len(prediction_log),
    })


# ── /api/clear 
@app.route('/api/clear', methods=['POST'])
def api_clear():
    prediction_log.clear()
    for k in stats:
        stats[k] = 0
    return jsonify({"message": "Cleared."})


# ── /api/health 
@app.route('/api/health', methods=['GET'])
def api_health():
    return jsonify({
        "status":      "ok",
        "model":       "DNN",
        "features":    len(FEATURES),
        "classes":     CLASS_NAMES,
        "samples":     {cls: len(v) for cls, v in SAMPLES.items()},
        "tf_version":  tf.__version__,
    })


# ── / dashboard 
@app.route('/')
def dashboard():
    return render_template_string(DASHBOARD_HTML,
        class_names=CLASS_NAMES,
        class_colors=CLASS_COLORS,
        class_icons=CLASS_ICONS,
        features=FEATURES)



# DASHBOARD HTML

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>E-Commerce IDS Dashboard</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:"Segoe UI",sans-serif;background:#0d1117;color:#c9d1d9;min-height:100vh}

/* ── header ── */
.hdr{background:linear-gradient(135deg,#161b27,#1f2d50);
     padding:14px 28px;display:flex;justify-content:space-between;
     align-items:center;border-bottom:1px solid #30363d}
.hdr-left h1{font-size:1.2rem;color:#e6edf3;font-weight:700}
.hdr-left p{font-size:0.73rem;color:#8b949e;margin-top:3px}
.live-badge{background:#1a472a;color:#3fb950;border:1px solid #238636;
            padding:4px 14px;border-radius:20px;font-size:0.78rem;font-weight:600}

/* ── layout ── */
.layout{display:grid;grid-template-columns:300px 1fr;height:calc(100vh - 57px)}

/* ── sidebar ── */
.sidebar{background:#161b22;border-right:1px solid #21262d;
         padding:18px;overflow-y:auto;display:flex;flex-direction:column;gap:14px}
.card{background:#21262d;border:1px solid #30363d;border-radius:8px;padding:14px}
.card-title{font-size:0.72rem;color:#8b949e;text-transform:uppercase;
            letter-spacing:.8px;margin-bottom:11px;font-weight:600}

/* simulate buttons */
.sim-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.btn{padding:9px 6px;border:none;border-radius:6px;font-size:0.8rem;
     font-weight:600;cursor:pointer;transition:.15s;letter-spacing:.3px}
.btn:hover{filter:brightness(1.15);transform:translateY(-1px)}
.btn:active{transform:translateY(0)}
.b-green{background:#1a472a;color:#3fb950;border:1px solid #238636}
.b-red  {background:#4a0000;color:#f85149;border:1px solid #6e1a1a}
.b-purple{background:#2d1b69;color:#bc8cff;border:1px solid #553098}
.b-orange{background:#4a1c00;color:#f0883e;border:1px solid #6e3010}

/* feature inputs */
.feat-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px;
           max-height:190px;overflow-y:auto;margin-bottom:8px}
.fi label{font-size:0.63rem;color:#8b949e;display:block;
          white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fi input{width:100%;background:#0d1117;border:1px solid #30363d;
          color:#c9d1d9;padding:3px 6px;border-radius:4px;font-size:0.76rem}
.fi input:focus{outline:none;border-color:#388bfd}
.btn-classify{width:100%;padding:8px;background:#1f6feb;color:#fff;
              border:none;border-radius:6px;font-weight:600;font-size:0.83rem;
              cursor:pointer;margin-top:6px}
.btn-classify:hover{background:#388bfd}

/* stats */
.stat-row{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.stat-box{background:#0d1117;border-radius:6px;padding:10px;text-align:center;
          border:1px solid #21262d}
.stat-n{font-size:1.5rem;font-weight:700}
.stat-l{font-size:0.65rem;color:#8b949e;margin-top:2px}

/* ── main content ── */
.content{padding:20px;overflow-y:auto;display:flex;flex-direction:column;gap:16px}

/* spinner */
.spinner{display:none;text-align:center;padding:12px;
         color:#388bfd;font-size:0.88rem}
.spinner.on{display:block}

/* result card */
.result{display:none;border-radius:10px;padding:18px;border:2px solid;
        animation:pop .25s ease}
.result.on{display:block}
@keyframes pop{from{opacity:0;transform:translateY(6px)}
               to{opacity:1;transform:translateY(0)}}
.r-hdr{display:flex;align-items:center;gap:14px;margin-bottom:14px}
.r-icon{font-size:2.1rem;line-height:1}
.r-cls{font-size:1.55rem;font-weight:700}
.r-conf{font-size:0.85rem;opacity:.75;margin-top:2px}
.r-meta{font-size:0.73rem;opacity:.55;margin-top:2px}
.bars{display:flex;flex-direction:column;gap:8px}
.bar-row{display:flex;align-items:center;gap:10px}
.bar-lbl{width:140px;font-size:0.77rem;flex-shrink:0}
.bar-track{flex:1;background:rgba(255,255,255,.07);border-radius:3px;
           height:16px;overflow:hidden}
.bar-fill{height:100%;border-radius:3px;transition:width .5s ease}
.bar-val{width:46px;font-size:0.76rem;text-align:right;flex-shrink:0}

/* log */
.log-card{background:#161b22;border:1px solid #21262d;border-radius:8px;
          padding:16px;flex:1}
.log-hdr{display:flex;justify-content:space-between;align-items:center;
         margin-bottom:12px}
.log-hdr h3{font-size:0.88rem;color:#c9d1d9}
.btn-clr{background:transparent;border:1px solid #30363d;color:#8b949e;
         padding:3px 10px;border-radius:5px;font-size:0.72rem;cursor:pointer}
.btn-clr:hover{border-color:#f85149;color:#f85149}
table{width:100%;border-collapse:collapse;font-size:0.78rem}
th{color:#8b949e;font-weight:600;padding:6px 8px;
   border-bottom:1px solid #21262d;text-align:left;white-space:nowrap}
td{padding:6px 8px;border-bottom:1px solid #161b22}
tr:last-child td{border:none}
tr:hover td{background:#21262d}
.pill{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;
      border-radius:12px;font-size:0.7rem;font-weight:600}
</style>
</head>
<body>

<div class="hdr">
  <div class="hdr-left">
    <h1>🛡️ E-Commerce Intrusion Detection System</h1>
    <p>DNN Model &nbsp;·&nbsp; 30 Features &nbsp;·&nbsp; 4 Classes &nbsp;·&nbsp; Ulster University — B20075284</p>
  </div>
  <div class="live-badge">● LIVE</div>
</div>

<div class="layout">

  <!-- SIDEBAR -->
  <div class="sidebar">

    <div class="card">
      <div class="card-title">Simulate Traffic</div>
      <div class="sim-grid">
        <button class="btn b-green"  onclick="sim('BENIGN')">✅ Benign</button>
        <button class="btn b-red"    onclick="sim('SQL_INJECTION')">💉 SQL Injection</button>
        <button class="btn b-purple" onclick="sim('XSS')">⚠️ XSS Attack</button>
        <button class="btn b-orange" onclick="sim('BRUTE_FORCE')">🔨 Brute Force</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Custom Feature Vector</div>
      <div class="feat-grid" id="featGrid"></div>
      <button class="btn-classify" onclick="classify()">Classify Request</button>
    </div>

    <div class="card">
      <div class="card-title">Prediction Counts</div>
      <div class="stat-row">
        <div class="stat-box">
          <div class="stat-n" id="s-total" style="color:#58a6ff">0</div>
          <div class="stat-l">Total</div>
        </div>
        <div class="stat-box">
          <div class="stat-n" id="s-benign" style="color:#3fb950">0</div>
          <div class="stat-l">Benign</div>
        </div>
        <div class="stat-box">
          <div class="stat-n" id="s-attacks" style="color:#f85149">0</div>
          <div class="stat-l">Attacks</div>
        </div>
        <div class="stat-box">
          <div class="stat-n" id="s-brute" style="color:#f0883e">0</div>
          <div class="stat-l">Brute Force</div>
        </div>
      </div>
    </div>

  </div>

  <!-- MAIN -->
  <div class="content">

    <div class="spinner" id="spin">⏳ Classifying request…</div>

    <div class="result" id="resultCard">
      <div class="r-hdr">
        <div class="r-icon" id="rIcon"></div>
        <div>
          <div class="r-cls"  id="rCls"></div>
          <div class="r-conf" id="rConf"></div>
          <div class="r-meta" id="rMeta"></div>
        </div>
      </div>
      <div class="bars" id="rBars"></div>
    </div>

    <div class="log-card">
      <div class="log-hdr">
        <h3>Recent Predictions</h3>
        <button class="btn-clr" onclick="clearAll()">Clear</button>
      </div>
      <table>
        <thead>
          <tr><th>Time</th><th>Source</th><th>Prediction</th>
              <th>Confidence</th><th>Latency</th></tr>
        </thead>
        <tbody id="logBody"></tbody>
      </table>
    </div>

  </div>
</div>

<script>
const FEATURES = {{ features | tojson }};
const COLORS   = {{ class_colors | tojson }};
const ICONS    = {{ class_icons  | tojson }};

// Build feature input grid (show all 30)
const grid = document.getElementById('featGrid');
FEATURES.forEach(f => {
  const d = document.createElement('div');
  d.className = 'fi';
  const id = 'f_' + f.replace(/\W/g,'_');
  d.innerHTML = `<label title="${f}">${f.length>20?f.slice(0,18)+'…':f}</label>
    <input type="number" id="${id}" step="0.01" min="0" max="1" value="0.05">`;
  grid.appendChild(d);
});

// Simulate button
async function sim(type) {
  spin(true);
  try {
    const r = await fetch('/api/simulate',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({attack_type: type})
    });
    const d = await r.json();
    if (d.error){ alert('Error: '+d.error); return; }
    showResult(d);
    refreshStats();
  } catch(e){ alert('Error: '+e); }
  finally { spin(false); }
}

// Classify custom vector
async function classify() {
  const features = {};
  FEATURES.forEach(f => {
    const el = document.getElementById('f_'+f.replace(/\W/g,'_'));
    features[f] = el ? parseFloat(el.value)||0 : 0;
  });
  spin(true);
  try {
    const r = await fetch('/api/predict',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({features})
    });
    const d = await r.json();
    if (d.error){ alert('Error: '+d.error); return; }
    showResult(d);
    refreshStats();
  } catch(e){ alert('Error: '+e); }
  finally { spin(false); }
}

// Show result
function showResult(d) {
  const card = document.getElementById('resultCard');
  card.style.borderColor = d.color;
  card.style.background  = d.color + '18';
  card.classList.add('on');

  document.getElementById('rIcon').textContent  = d.icon||'🔍';
  document.getElementById('rCls').textContent   = d.prediction;
  document.getElementById('rCls').style.color   = d.color;
  document.getElementById('rConf').textContent  = `Confidence: ${d.confidence}%`;
  document.getElementById('rMeta').textContent  =
    `Latency: ${d.latency_ms}ms  ·  Attack: ${d.is_attack ? 'YES ⚠️' : 'NO ✅'}`;

  // Probability bars
  const bars = document.getElementById('rBars');
  bars.innerHTML = '';
  Object.entries(d.probabilities)
    .sort((a,b)=>b[1]-a[1])
    .forEach(([cls,pct])=>{
      const col = COLORS[cls]||'#555';
      bars.innerHTML += `
        <div class="bar-row">
          <div class="bar-lbl">${ICONS[cls]||''} ${cls}</div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${pct}%;background:${col}80"></div>
          </div>
          <div class="bar-val" style="color:${col}">${pct.toFixed(1)}%</div>
        </div>`;
    });

  // Log table row
  const tbody = document.getElementById('logBody');
  const t = new Date().toLocaleTimeString('en-GB',
    {hour:'2-digit',minute:'2-digit',second:'2-digit'});
  const src = d.simulated_type ? 'sim:'+d.simulated_type : 'custom';
  const tr  = document.createElement('tr');
  tr.innerHTML = `
    <td>${t}</td>
    <td style="color:#8b949e">${src}</td>
    <td><span class="pill" style="background:${d.color}22;color:${d.color}">
        ${d.icon} ${d.prediction}</span></td>
    <td>${d.confidence}%</td>
    <td style="color:#8b949e">${d.latency_ms}ms</td>`;
  tbody.prepend(tr);
  while (tbody.children.length > 20) tbody.removeChild(tbody.lastChild);
}

// Refresh stat counters
async function refreshStats() {
  const r = await fetch('/api/stats');
  const d = await r.json();
  document.getElementById('s-total').textContent  = d.stats.total;
  document.getElementById('s-benign').textContent = d.stats.BENIGN||0;
  document.getElementById('s-brute').textContent  = d.stats.BRUTE_FORCE||0;
  const atk = (d.stats.BRUTE_FORCE||0)+(d.stats.SQL_INJECTION||0)+(d.stats.XSS||0);
  document.getElementById('s-attacks').textContent = atk;
}

// Clear
async function clearAll() {
  await fetch('/api/clear',{method:'POST'});
  document.getElementById('logBody').innerHTML = '';
  document.getElementById('resultCard').classList.remove('on');
  refreshStats();
}

function spin(on){
  document.getElementById('spin').classList[on?'add':'remove']('on');
}

refreshStats();
</script>
</body>
</html>"""


# RUN

if __name__ == '__main__':
    print("\n" + "="*60)
    print("E-COMMERCE IDS — DNN SERVER")
    print("="*60)
    print(f"  Model    : DNN — {MODEL_PATH}")
    print(f"  Features : {len(FEATURES)}")
    print(f"  Classes  : {CLASS_NAMES}")
    print(f"  Samples  : { {c: len(v) for c,v in SAMPLES.items()} }")
    print(f"  Dashboard: http://127.0.0.1:5000")
    print("="*60 + "\n")
    app.run(debug=False, host='127.0.0.1', port=5000)
