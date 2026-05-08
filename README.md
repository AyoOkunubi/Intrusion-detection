# E-Commerce Intrusion Detection System
### Detection of Application-Layer Attacks Using Deep Learning & Machine Learning

**Okunubi Ayomide · B20075284 · School of Computing, Ulster University · MSc Final Project 2025/26**

---

## Overview

This project implements a network-flow-based multi-attack classification system that simultaneously detects three application-layer attack types targeting e-commerce platforms:

- **SQL Injection (SQLi)** — malicious database query injection via user input fields
- **Cross-Site Scripting (XSS)** — malicious script injection executed in victim browsers
- **Brute-Force** — repeated HTTP credential attacks against login endpoints

Four machine learning architectures are evaluated in a comparative study:

| Model | Type | Best Metric |
|-------|------|------------|
| **XGBoost** ⭐ | Gradient-boosted trees | 97.57% accuracy · 0.81% FPR |
| **Random Forest** | Bagged trees | 97.47% accuracy · 0.84% FPR |
| **LSTM** | Deep learning (gating-based) | 96.27% accuracy · 0.9925 AUC |
| **DNN** | Deep learning (feedforward) | 95.33% accuracy · REST API model |

---

## Project Structure

```
ecommerce-ids/
├── preprocessing_pipeline.py   # Stage 1 — data cleaning, normalisation, SMOTE
├── model_training.py           # Stage 2 — train all 4 models, generate results
├── app.py                      # Stage 3 — Flask REST API + web dashboard
├── diagnose_labels.py          # Utility — inspect raw dataset label values
├── test_api.py                 # Utility — automated API endpoint test suite
├── data/
│   ├── cic-2017/               # CIC-IDS2017 parquet files
│   ├── CSE-CIC-IDS2018/        # CSE-CIC-IDS2018 CSV files
│   ├── UNSW-NB15/              # UNSW-NB15 CSV files
│   └── processed/              # Generated outputs (created by pipeline)
│       ├── unified_dataset.csv
│       ├── selected_features.json
│       ├── label_mapping.json
│       └── results/            # Model files, plots, metrics
└── README.md
```

---

## Requirements

### Python Version
Python 3.9 or higher

### Install Dependencies
```bash
pip install tensorflow pandas numpy scikit-learn imbalanced-learn \
            xgboost matplotlib seaborn flask pyarrow
```

> **Mac users:** TensorFlow Metal plugin is incompatible with Python 3.9. Uninstall it if present:
> ```bash
> pip uninstall tensorflow-metal -y
> ```
> All training runs on CPU — this is fine for tabular data at this scale.

---

## Datasets

Download the following datasets and place them in the folder structure shown above:

| Dataset | Source | Format | Notes |
|---------|--------|--------|-------|
| **CIC-IDS2017** | [UNB CIC](https://www.unb.ca/cic/datasets/ids-2017.html) | `.parquet` | Download the no-metadata parquet version |
| **CSE-CIC-IDS2018** | [Mendeley Data](https://data.mendeley.com/datasets/29hdbdzx2r/1) | `.csv` | Use the cleaned Mendeley version (fixes label bugs) |
| **UNSW-NB15** | [UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | `.csv` | Download all 4 CSV files + features file |

**Required files from CIC-IDS2017:**
```
data/cic-2017/
├── WebAttacks-Thursday-no-metadata.parquet
├── Bruteforce-Tuesday-no-metadata.parquet
└── Benign-Monday-no-metadata.parquet
```

**Required files from CSE-CIC-IDS2018:**
```
data/CSE-CIC-IDS2018/
├── SQL Injection.csv
├── Brute Force -Web.csv
├── Brute Force -XSS.csv
├── SSH-BruteForce.csv
└── FTP-BruteForce.csv
```

**Required files from UNSW-NB15:**
```
data/UNSW-NB15/
├── UNSW-NB15_1.csv
├── UNSW-NB15_2.csv
├── UNSW-NB15_3.csv
├── UNSW-NB15_4.csv
└── UNSW-NB15_features.csv
```

---

## Usage

### Step 1 — Preprocessing

```bash
python preprocessing_pipeline.py
```

**What it does:**
- Loads and harmonises all three datasets (fixes Unicode corruption, remaps labels)
- Aligns 77 common numeric features, excludes metadata (IP, ports, timestamps)
- Cleans data: removes ±∞, NaN, duplicates, zero-variance features
- Applies Min-Max normalisation to scale features to [0, 1]
- Selects top K=30 features by ANOVA F-score
- Applies **SMOTE post-split** on training data only (prevents data leakage)
- Saves `unified_dataset.csv`, `selected_features.json`, `label_mapping.json`

> **Note:** Update `BASE_DIR` at the top of the script to match your local data folder path.

**Expected output:**
```
Final shape:    (3943296, 32)
Features used:  30
Classes:        ['BENIGN', 'BRUTE_FORCE', 'SQL_INJECTION', 'XSS']

Class counts after SMOTE:
BENIGN           985824
BRUTE_FORCE      985824
XSS              985824
SQL_INJECTION    985824
```

---

### Step 2 — Model Training

```bash
python model_training.py
```

**What it does:**
- Loads `unified_dataset.csv` and splits 80/20 (stratified)
- Trains DNN (256→128→64→32, ReLU, BN, Dropout 0.3)
- Trains LSTM (128→64 LSTM layers, input shape 1×30)
- Trains Random Forest (T=200, max depth=20)
- Trains XGBoost (T=200, η=0.1, max depth=8)
- Generates evaluation plots and saves all model files

> **Note:** Update `BASE_DIR` at the top of the script if needed. Training runs on CPU — expect approximately 15–45 minutes depending on hardware.

**Outputs saved to `data/processed/results/`:**
```
dnn_model/dnn_final.h5          # Saved DNN model
lstm_model/lstm_final.h5        # Saved LSTM model
training_history.png            # Accuracy & loss curves
confusion_matrices.png          # Normalised confusion matrices (all 4 models)
roc_curves.png                  # Per-class ROC curves (all 4 models)
metrics_comparison.png          # Side-by-side 6-metric comparison
all_metrics_summary.csv         # Complete metrics table
classification_reports.txt      # Per-class precision/recall/F1
```

---

### Step 3 — Flask REST API + Dashboard

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

**API Endpoints:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/predict` | Classify a custom 30-feature normalised vector |
| `POST` | `/api/simulate` | Sample a real dataset row for a given attack class |
| `GET` | `/api/stats` | Live prediction counts and recent log |
| `POST` | `/api/clear` | Reset session counters and log |
| `GET` | `/api/health` | Model status, TF version, feature count |

**Example — classify a custom vector:**
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"PSH Flag Count": 0.88, "Protocol": 0.10, "Init Fwd Win Bytes": 0.15}}'
```

**Example — simulate an attack:**
```bash
curl -X POST http://127.0.0.1:5000/api/simulate \
  -H "Content-Type: application/json" \
  -d '{"attack_type": "SQL_INJECTION"}'
```

> **Note:** The app samples real rows from `unified_dataset.csv` for simulation — the dataset file must be present in `data/processed/`. Update `BASE_DIR` at the top of the script if needed.

---

## Utility Scripts

### diagnose_labels.py
Run this if `preprocessing_pipeline.py` fails or produces unexpected results. It prints the exact raw label values and column names from each dataset file — essential for debugging encoding and naming issues.

```bash
python diagnose_labels.py
```

### test_api.py
Automated test suite for all API endpoints. Run it while `app.py` is running.

```bash
python test_api.py
```

Runs 7 test groups covering all endpoints, error handling, and counter reset. All tests should pass.

---

## Key Results

| Model | Accuracy | F1 (Weighted) | FPR | ROC-AUC |
|-------|----------|---------------|-----|---------|
| **XGBoost** ⭐ | **97.57%** | **0.9757** | **0.81%** | **0.9973** |
| Random Forest | 97.47% | 0.9747 | 0.84% | 0.9965 |
| LSTM | 96.27% | 0.9623 | 1.24% | 0.9925 |
| DNN | 95.33% | 0.9530 | 1.56% | 0.9891 |

**Per-class highlights:**
- XSS: **100% recall** across all four models
- SQL Injection: **99–100% recall** across all four models
- Brute Force: **85–91% recall** — dominant misclassification is BRUTE_FORCE → XSS (8–11%) across all models, a known flow-level feature ambiguity between these two attack types

---

## Important Notes

### SMOTE and Data Leakage
SMOTE is applied **after** the train-test split, exclusively to the training set. This prevents data leakage — a common error in IDS research where applying SMOTE before splitting allows synthetic test samples to be interpolated from training neighbours, artificially inflating reported metrics. The test set contains only original, unmodified records.

### LSTM Single-Timestep Configuration
The LSTM uses input shape `(1, 30)` — a single timestep with 30 features. This eliminates sequential temporal modelling across multiple requests. The LSTM's performance advantage over the DNN reflects its gating mechanism acting as learnable feature weighting, not temporal sequence learning. Future work should implement multi-timestep session-level inputs.

### Inference Latency
The Flask API was tested on a MacBook Pro with Apple M-series processor running TensorFlow 2.13 on CPU. Measured inference latency of 70–100ms per request is hardware-dependent and not representative of production deployment. GPU acceleration and model optimisation are required for production sub-10ms latency.

---

## License

This project was developed as an MSc Final Project at Ulster University. All datasets used are publicly available research benchmarks licensed for academic use.
