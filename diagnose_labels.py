"""
DIAGNOSTIC SCRIPT 
"""

import pandas as pd
import os

BASE_DIR    = "/Users/mac/Downloads/ML/data"   # <-- UPDATE IF DIFFERENT
CIC2017_DIR = os.path.join(BASE_DIR, "cic-2017")
CIC2018_DIR = os.path.join(BASE_DIR, "CSE-CIC-IDS2018")

print("=" * 60)
print("CIC-IDS2017 — LABEL INSPECTION (parquet files)")
print("=" * 60)

parquet_files = [
    "WebAttacks-Thursday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "Benign-Monday-no-metadata.parquet",
]

for fname in parquet_files:
    fpath = os.path.join(CIC2017_DIR, fname)
    if not os.path.exists(fpath):
        print(f"\n[NOT FOUND] {fname}")
        continue
    df = pd.read_parquet(fpath)
    df.columns = df.columns.str.strip()
    print(f"\nFile: {fname}")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    # Find label column
    label_col = next((c for c in df.columns if 'label' in c.lower() or 'attack' in c.lower()), None)
    if label_col:
        print(f"  Label column: '{label_col}'")
        print(f"  Unique labels (repr):")
        for val in df[label_col].unique():
            print(f"    {repr(val)}")
    else:
        print(f"  WARNING: No label column found!")
        print(f"  All columns: {list(df.columns)}")

print("\n")
print("=" * 60)
print("CSE-CIC-IDS2018 — LABEL INSPECTION (CSV files)")
print("=" * 60)

csv_files = [
    "SQL Injection.csv",
    "Brute Force -Web.csv",
    "Brute Force -XSS.csv",
]

for fname in csv_files:
    fpath = os.path.join(CIC2018_DIR, fname)
    if not os.path.exists(fpath):
        print(f"\n[NOT FOUND] {fname}")
        continue
    df = pd.read_csv(fpath, low_memory=False, nrows=5000)  # sample only
    df.columns = df.columns.str.strip()
    print(f"\nFile: {fname}")
    print(f"  Shape (sample): {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    label_col = next((c for c in df.columns if 'label' in c.lower()), None)
    if label_col:
        print(f"  Label column: '{label_col}'")
        print(f"  Unique labels (repr):")
        for val in df[label_col].unique():
            print(f"    {repr(val)}")
    else:
        print(f"  WARNING: No label column found!")
