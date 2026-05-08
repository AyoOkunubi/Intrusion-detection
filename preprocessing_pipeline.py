"""
DATA PREPROCESSING PIPELINE 

Fixes applied based on diagnostic output:
  - CIC-IDS2017 labels use \ufffd (corrupted dash) not –
  - CIC-IDS2017 brute force labels are FTP-Patator / SSH-Patator
  - CSE-CIC-IDS2018 labels are 'SQL Injection', 'Brute Force -Web', 'Brute Force -XSS'
  - Column names differ between datasets — remapped to a common scheme

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, json, warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE

print("All imports successful.")


# SECTION 1: PATHS  — update BASE_DIR to your local folder

BASE_DIR    = "/Users/mac/Downloads/ML/data"   # <-- UPDATE IF NEEDED
CIC2017_DIR = os.path.join(BASE_DIR, "cic-2017")
CIC2018_DIR = os.path.join(BASE_DIR, "CSE-CIC-IDS2018")
UNSW_DIR    = os.path.join(BASE_DIR, "UNSW-NB15")
OUTPUT_DIR  = os.path.join(BASE_DIR, "processed")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "unified_dataset.csv")


# SECTION 2: COLUMN NAME HARMONISATION MAP
# CIC-IDS2017 and CSE-CIC-IDS2018 use different names for the same features.
# We rename CSE-CIC-IDS2018 columns to match CIC-IDS2017 naming.

CIC2018_COL_RENAME = {
    'Tot Fwd Pkts':       'Total Fwd Packets',
    'Tot Bwd Pkts':       'Total Backward Packets',
    'TotLen Fwd Pkts':    'Fwd Packets Length Total',
    'TotLen Bwd Pkts':    'Bwd Packets Length Total',
    'Fwd Pkt Len Max':    'Fwd Packet Length Max',
    'Fwd Pkt Len Min':    'Fwd Packet Length Min',
    'Fwd Pkt Len Mean':   'Fwd Packet Length Mean',
    'Fwd Pkt Len Std':    'Fwd Packet Length Std',
    'Bwd Pkt Len Max':    'Bwd Packet Length Max',
    'Bwd Pkt Len Min':    'Bwd Packet Length Min',
    'Bwd Pkt Len Mean':   'Bwd Packet Length Mean',
    'Bwd Pkt Len Std':    'Bwd Packet Length Std',
    'Flow Byts/s':        'Flow Bytes/s',
    'Flow Pkts/s':        'Flow Packets/s',
    'Fwd IAT Tot':        'Fwd IAT Total',
    'Bwd IAT Tot':        'Bwd IAT Total',
    'Fwd Header Len':     'Fwd Header Length',
    'Bwd Header Len':     'Bwd Header Length',
    'Fwd Pkts/s':         'Fwd Packets/s',
    'Bwd Pkts/s':         'Bwd Packets/s',
    'Pkt Len Min':        'Packet Length Min',
    'Pkt Len Max':        'Packet Length Max',
    'Pkt Len Mean':       'Packet Length Mean',
    'Pkt Len Std':        'Packet Length Std',
    'Pkt Len Var':        'Packet Length Variance',
    'FIN Flag Cnt':       'FIN Flag Count',
    'SYN Flag Cnt':       'SYN Flag Count',
    'RST Flag Cnt':       'RST Flag Count',
    'PSH Flag Cnt':       'PSH Flag Count',
    'ACK Flag Cnt':       'ACK Flag Count',
    'URG Flag Cnt':       'URG Flag Count',
    'ECE Flag Cnt':       'ECE Flag Count',
    'Pkt Size Avg':       'Avg Packet Size',
    'Fwd Seg Size Avg':   'Avg Fwd Segment Size',
    'Bwd Seg Size Avg':   'Avg Bwd Segment Size',
    'Fwd Byts/b Avg':     'Fwd Avg Bytes/Bulk',
    'Fwd Pkts/b Avg':     'Fwd Avg Packets/Bulk',
    'Fwd Blk Rate Avg':   'Fwd Avg Bulk Rate',
    'Bwd Byts/b Avg':     'Bwd Avg Bytes/Bulk',
    'Bwd Pkts/b Avg':     'Bwd Avg Packets/Bulk',
    'Bwd Blk Rate Avg':   'Bwd Avg Bulk Rate',
    'Subflow Fwd Pkts':   'Subflow Fwd Packets',
    'Subflow Fwd Byts':   'Subflow Fwd Bytes',
    'Subflow Bwd Pkts':   'Subflow Bwd Packets',
    'Subflow Bwd Byts':   'Subflow Bwd Bytes',
    'Init Fwd Win Byts':  'Init Fwd Win Bytes',
    'Init Bwd Win Byts':  'Init Bwd Win Bytes',
    'Fwd Act Data Pkts':  'Fwd Act Data Packets',
}


# SECTION 3: LOAD CIC-IDS2017 (.parquet)
# Exact labels confirmed by diagnostic:
#   'Benign'
#   'Web Attack \ufffd Brute Force'   (corrupted dash)
#   'Web Attack \ufffd XSS'
#   'Web Attack \ufffd Sql Injection'
#   'FTP-Patator'
#   'SSH-Patator'

print("\n[1/4] Loading CIC-IDS2017...")

CIC2017_LABEL_MAP = {
    'Benign':                              'BENIGN',
    # Corrupted dash variant (what your files actually contain)
    'Web Attack \ufffd Brute Force':       'BRUTE_FORCE',
    'Web Attack \ufffd XSS':              'XSS',
    'Web Attack \ufffd Sql Injection':     'SQL_INJECTION',
    # Standard dash variants (fallback)
    'Web Attack – Brute Force':            'BRUTE_FORCE',
    'Web Attack – XSS':                    'XSS',
    'Web Attack – Sql Injection':          'SQL_INJECTION',
    # Brute force file — actual labels from diagnostic
    'FTP-Patator':                         'BRUTE_FORCE',
    'SSH-Patator':                         'BRUTE_FORCE',
}

parquet_files = [
    "WebAttacks-Thursday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "Benign-Monday-no-metadata.parquet",
]

dfs_2017 = []
for fname in parquet_files:
    fpath = os.path.join(CIC2017_DIR, fname)
    if not os.path.exists(fpath):
        print(f"  Not found (skipping): {fname}")
        continue
    df = pd.read_parquet(fpath)
    df.columns = df.columns.str.strip()
    df['Label'] = df['Label'].astype(str).str.strip()
    df['Label'] = df['Label'].map(CIC2017_LABEL_MAP)
    before = len(df)
    df.dropna(subset=['Label'], inplace=True)
    print(f"  {fname}: {len(df):,}/{before:,} rows kept → {df['Label'].value_counts().to_dict()}")
    dfs_2017.append(df)

df_2017 = pd.concat(dfs_2017, ignore_index=True) if dfs_2017 else pd.DataFrame()
if len(df_2017):
    df_2017['Source'] = 'CIC-IDS2017'
    print(f"\n  CIC-IDS2017 total: {len(df_2017):,}")
    print(df_2017['Label'].value_counts())


# SECTION 4: LOAD CSE-CIC-IDS2018 (.csv)
# Exact labels confirmed by diagnostic:
#   'Benign', 'SQL Injection', 'Brute Force -Web', 'Brute Force -XSS'

print("\n[2/4] Loading CSE-CIC-IDS2018...")

CIC2018_FILES = {
    "SQL Injection.csv":    "SQL_INJECTION",
    "Brute Force -Web.csv": "BRUTE_FORCE",
    "Brute Force -XSS.csv": "XSS",
    "SSH-BruteForce.csv":   "BRUTE_FORCE",
    "FTP-BruteForce.csv":   "BRUTE_FORCE",
}
BENIGN_VALS = {'Benign', 'BENIGN', 'benign', 'Normal', 'normal'}

dfs_2018 = []
for fname, attack_label in CIC2018_FILES.items():
    fpath = os.path.join(CIC2018_DIR, fname)
    if not os.path.exists(fpath):
        print(f"  Not found (skipping): {fname}")
        continue
    df = pd.read_csv(fpath, low_memory=False)
    df.columns = df.columns.str.strip()
    # Rename columns to match CIC-IDS2017 naming
    df.rename(columns=CIC2018_COL_RENAME, inplace=True)
    df['Label'] = df['Label'].astype(str).str.strip()
    df['Label'] = df['Label'].apply(
        lambda l: 'BENIGN' if l in BENIGN_VALS else attack_label
    )
    print(f"  {fname}: {len(df):,} rows → {df['Label'].value_counts().to_dict()}")
    dfs_2018.append(df)

if dfs_2018:
    df_2018 = pd.concat(dfs_2018, ignore_index=True)
    attacks_2018 = df_2018[df_2018['Label'] != 'BENIGN']
    benign_2018  = df_2018[df_2018['Label'] == 'BENIGN'].drop_duplicates()
    benign_2018  = benign_2018.sample(n=min(50000, len(benign_2018)), random_state=42)
    df_2018 = pd.concat([attacks_2018, benign_2018], ignore_index=True)
    df_2018['Source'] = 'CSE-CIC-IDS2018'
    print(f"\n  CSE-CIC-IDS2018 total: {len(df_2018):,}")
    print(df_2018['Label'].value_counts())
else:
    df_2018 = pd.DataFrame()


# SECTION 5: LOAD UNSW-NB15 (benign supplement)

print("\n[3/4] Loading UNSW-NB15 (benign only)...")

unsw_raw = [os.path.join(UNSW_DIR, f"UNSW-NB15_{i}.csv") for i in range(1, 5)]
feat_path = os.path.join(UNSW_DIR, "UNSW-NB15_features.csv")
col_names = pd.read_csv(feat_path)['Name'].tolist() if os.path.exists(feat_path) else None

dfs_unsw = []
for fpath in unsw_raw:
    if not os.path.exists(fpath):
        print(f"  Not found: {os.path.basename(fpath)}")
        continue
    df = pd.read_csv(fpath, header=None, low_memory=False)
    if col_names and df.shape[1] <= len(col_names) + 1:
        df.columns = (col_names + ['extra'])[:df.shape[1]]
    dfs_unsw.append(df)
    print(f"  Loaded {os.path.basename(fpath)}: {len(df):,} rows")

if dfs_unsw:
    df_unsw = pd.concat(dfs_unsw, ignore_index=True)
    label_col = next((c for c in ['label','Label','attack_cat'] if c in df_unsw.columns), df_unsw.columns[-1])
    df_unsw[label_col] = df_unsw[label_col].astype(str).str.strip()
    df_unsw = df_unsw[df_unsw[label_col].isin(['0','Normal','normal',''])].copy()
    df_unsw.drop(columns=[label_col], inplace=True, errors='ignore')
    df_unsw['Label'] = 'BENIGN'
    df_unsw = df_unsw.sample(n=min(30000, len(df_unsw)), random_state=42)
    df_unsw['Source'] = 'UNSW-NB15'
    print(f"  UNSW-NB15 benign sampled: {len(df_unsw):,}")
else:
    df_unsw = pd.DataFrame()


# SECTION 6: ALIGN ON COMMON FEATURES & COMBINE

print("\n[4/4] Aligning and combining datasets...")

EXCLUDE = {'Label','Source','Timestamp','timestamp','Flow ID',
           'Source IP','Destination IP','Src IP','Dst IP',
           'SrcIP','DstIP','Dst Port'}

def num_features(df):
    return set(df.select_dtypes(include=[np.number]).columns) - EXCLUDE

available = [df for df in [df_2017, df_2018, df_unsw] if len(df) > 0]
if not available:
    raise RuntimeError("No datasets loaded — check BASE_DIR and file paths.")

common = num_features(available[0])
for df in available[1:]:
    common = common.intersection(num_features(df))
common = sorted(common)
print(f"  Common numeric features: {len(common)}")

# Sanity check — print first 10
print(f"  Example features: {common[:10]}")

if len(common) < 5:
    print("\n  WARNING: Very few common features. Using CIC-IDS2017 only.")
    df_combined = df_2017.copy()
    common = sorted(num_features(df_combined))
else:
    keep = common + ['Label', 'Source']
    df_combined = pd.concat(
        [df[[c for c in keep if c in df.columns]] for df in available],
        ignore_index=True
    )

print(f"\n  Combined shape: {df_combined.shape}")
print(df_combined['Label'].value_counts())


# SECTION 7: CLEAN

print("\nCleaning...")

df_combined[common] = df_combined[common].replace([np.inf, -np.inf], np.nan)
n = len(df_combined)
df_combined.dropna(inplace=True)
print(f"  Removed {n - len(df_combined):,} NaN/Inf rows")

n = len(df_combined)
df_combined.drop_duplicates(inplace=True)
print(f"  Removed {n - len(df_combined):,} duplicates")

zero_var = [c for c in common if df_combined[c].var() == 0]
df_combined.drop(columns=zero_var, inplace=True)
common = [c for c in common if c not in zero_var]
print(f"  Removed {len(zero_var)} zero-variance columns → {len(common)} features remaining")
print(f"\n  Final label distribution:")
print(df_combined['Label'].value_counts())


# SECTION 8: NORMALISE & ENCODE LABELS

scaler = MinMaxScaler()
df_combined[common] = scaler.fit_transform(df_combined[common])

le = LabelEncoder()
df_combined['Label_Encoded'] = le.fit_transform(df_combined['Label'])
label_map = dict(zip(le.classes_, le.transform(le.classes_).tolist()))
print(f"\nLabel encoding: {label_map}")


# SECTION 9: FEATURE SELECTION (Top 30)

print("\nSelecting top 30 features...")
k = min(30, len(common))
selector = SelectKBest(f_classif, k=k).fit(
    df_combined[common].values, df_combined['Label_Encoded'].values
)
scores = dict(zip(common, selector.scores_))
selected = [f for f, s in zip(common, selector.get_support()) if s]
print(f"  Selected {len(selected)} features")
for f in selected:
    print(f"    {f:50s} F={scores[f]:.1f}")

df_final = df_combined[selected + ['Label', 'Label_Encoded']].copy()


# SECTION 10: SMOTE — balance classes

print("\nApplying SMOTE...")
print("Before SMOTE:"); print(df_final['Label'].value_counts())

# Remove any class with fewer than 6 samples
small = df_final['Label'].value_counts()
small = small[small < 6].index.tolist()
if small:
    print(f"  Removing classes with < 6 samples: {small}")
    df_final = df_final[~df_final['Label'].isin(small)]
    le = LabelEncoder()
    df_final['Label_Encoded'] = le.fit_transform(df_final['Label'])
    label_map = dict(zip(le.classes_, le.transform(le.classes_).tolist()))

n_classes = df_final['Label'].nunique()
if n_classes < 2:
    raise ValueError(f"Only {n_classes} class found after filtering — check label mapping above.")

X_res, y_res = SMOTE(random_state=42, k_neighbors=5).fit_resample(
    df_final[selected].values, df_final['Label_Encoded'].values
)
df_resampled = pd.DataFrame(X_res, columns=selected)
df_resampled['Label_Encoded'] = y_res
df_resampled['Label'] = le.inverse_transform(y_res)

print("\nAfter SMOTE:"); print(df_resampled['Label'].value_counts())


# SECTION 11: SAVE

os.makedirs(OUTPUT_DIR, exist_ok=True)
df_resampled.to_csv(OUTPUT_PATH, index=False)
with open(os.path.join(OUTPUT_DIR, "label_mapping.json"), "w") as f:
    json.dump(label_map, f, indent=2)
with open(os.path.join(OUTPUT_DIR, "selected_features.json"), "w") as f:
    json.dump(selected, f, indent=2)

print(f"\nSaved: {OUTPUT_PATH}  shape={df_resampled.shape}")


# SECTION 12: PLOTS

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df_final['Label'].value_counts().plot(kind='bar', ax=axes[0],
    color='steelblue', edgecolor='black')
axes[0].set_title('Class Distribution — Before SMOTE')
axes[0].tick_params(axis='x', rotation=30)

df_resampled['Label'].value_counts().plot(kind='bar', ax=axes[1],
    color='darkorange', edgecolor='black')
axes[1].set_title('Class Distribution — After SMOTE')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'), dpi=150)
plt.show()

top20 = sorted([(f, scores[f]) for f in selected], key=lambda x: x[1], reverse=True)[:20]
fn, fs = zip(*top20)
plt.figure(figsize=(12, 6))
plt.barh(fn[::-1], fs[::-1], color='teal', edgecolor='black')
plt.xlabel('ANOVA F-Score'); plt.title('Top 20 Features by Importance')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=150)
plt.show()

plt.figure(figsize=(12, 10))
sns.heatmap(df_resampled[list(fn[:15])].corr(), annot=False,
            cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap — Top 15 Features')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_correlation.png'), dpi=150)
plt.show()


# SECTION 13: SUMMARY

print("\n" + "="*60)
print("PREPROCESSING COMPLETE")
print("="*60)
print(f"Final shape:    {df_resampled.shape}")
print(f"Features used:  {len(selected)}")
print(f"Classes:        {list(label_map.keys())}")
print(f"\nClass counts after SMOTE:")
print(df_resampled['Label'].value_counts().to_string())
print(f"\nOutputs saved to: {OUTPUT_DIR}/")
print("  unified_dataset.csv")
print("  label_mapping.json")
print("  selected_features.json")
print("  class_distribution.png")
print("  feature_importance.png")
print("  feature_correlation.png")
print("="*60)
