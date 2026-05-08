
# SECTION 0: DISABLE METAL/GPU BEFORE TENSORFLOW LOADS  ← must be first

import os
os.environ['TF_CPP_MIN_LOG_LEVEL']     = '2'   # suppress TF info messages
os.environ['CUDA_VISIBLE_DEVICES']     = ''     # disable CUDA
os.environ['TF_METAL_ENABLE']          = '0'    # disable Metal plugin
os.environ['TF_DISABLE_MKL']           = '1'    # avoid AVX warnings

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import json, time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection  import train_test_split
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score,
                                      confusion_matrix, classification_report,
                                      roc_auc_score, roc_curve)
from sklearn.preprocessing    import label_binarize
from xgboost                  import XGBClassifier

# TensorFlow imports — Metal plugin already disabled above
import tensorflow as tf
from tensorflow.keras.models    import Sequential
from tensorflow.keras.layers    import (Dense, Dropout, BatchNormalization,
                                         LSTM, Activation)
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                         ModelCheckpoint)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils      import to_categorical

print("="*65)
print("ENVIRONMENT")
print("="*65)
print(f"  TensorFlow:  {tf.__version__}")
print(f"  Device:      CPU (Metal plugin disabled for Python 3.9 compat)")
print(f"  NumPy:       {np.__version__}")
print("="*65)


# SECTION 1: PATHS

BASE_DIR    = "/Users/mac/Downloads/ML/data"   # ← update if different
PROC_DIR    = os.path.join(BASE_DIR, "processed")
RESULTS_DIR = os.path.join(PROC_DIR, "results")

for d in [RESULTS_DIR,
          os.path.join(RESULTS_DIR, "dnn_model"),
          os.path.join(RESULTS_DIR, "lstm_model")]:
    os.makedirs(d, exist_ok=True)

DATASET_PATH  = os.path.join(PROC_DIR, "unified_dataset.csv")
FEATURES_PATH = os.path.join(PROC_DIR, "selected_features.json")
LABEL_PATH    = os.path.join(PROC_DIR, "label_mapping.json")


# SECTION 2: LOAD DATA

print("\n[1/8] Loading dataset...")
df = pd.read_csv(DATASET_PATH)

with open(FEATURES_PATH) as f:
    selected_features = json.load(f)
with open(LABEL_PATH) as f:
    label_map = json.load(f)

inv_label_map = {v: k for k, v in label_map.items()}
class_names   = [inv_label_map[i] for i in range(len(label_map))]
n_classes     = len(class_names)

print(f"  Dataset shape : {df.shape}")
print(f"  Features      : {len(selected_features)}")
print(f"  Classes       : {class_names}")
print(f"\n  Label distribution:")
print(df['Label'].value_counts().to_string())

X = df[selected_features].values.astype(np.float32)
y = df['Label_Encoded'].values.astype(np.int32)


# SECTION 3: TRAIN / TEST SPLIT

print("\n[2/8] Splitting dataset (stratified 80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train : {X_train.shape[0]:,} samples")
print(f"  Test  : {X_test.shape[0]:,} samples")

y_train_cat = to_categorical(y_train, n_classes)
y_test_cat  = to_categorical(y_test,  n_classes)
y_test_bin  = label_binarize(y_test, classes=list(range(n_classes)))


# SECTION 4: METRICS HELPER

def compute_metrics(y_true, y_pred, y_prob, model_name):
    acc      = accuracy_score(y_true, y_pred)
    prec_w   = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec_w    = recall_score(y_true, y_pred,    average='weighted', zero_division=0)
    f1_w     = f1_score(y_true, y_pred,        average='weighted', zero_division=0)
    prec_m   = precision_score(y_true, y_pred, average='macro',    zero_division=0)
    rec_m    = recall_score(y_true, y_pred,    average='macro',    zero_division=0)
    f1_m     = f1_score(y_true, y_pred,        average='macro',    zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    fpr_list = []
    for i in range(n_classes):
        fp = cm[:, i].sum() - cm[i, i]
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fpr_list.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
    fpr_avg = float(np.mean(fpr_list))

    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    try:
        auc = roc_auc_score(y_bin, y_prob, multi_class='ovr', average='weighted')
    except Exception:
        auc = float('nan')

    sep = "─" * 52
    print(f"\n  {sep}")
    print(f"  {model_name}")
    print(f"  {sep}")
    print(f"  Accuracy              : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision (weighted)  : {prec_w:.4f}")
    print(f"  Recall    (weighted)  : {rec_w:.4f}")
    print(f"  F1-Score  (weighted)  : {f1_w:.4f}")
    print(f"  Precision (macro)     : {prec_m:.4f}")
    print(f"  Recall    (macro)     : {rec_m:.4f}")
    print(f"  F1-Score  (macro)     : {f1_m:.4f}")
    print(f"  False Positive Rate   : {fpr_avg:.4f}  ({fpr_avg*100:.2f}%)")
    print(f"  ROC-AUC   (weighted)  : {auc:.4f}")

    return {
        'Model'      : model_name,
        'Accuracy'   : round(acc,     4),
        'Precision_W': round(prec_w,  4),
        'Recall_W'   : round(rec_w,   4),
        'F1_W'       : round(f1_w,    4),
        'Precision_M': round(prec_m,  4),
        'Recall_M'   : round(rec_m,   4),
        'F1_M'       : round(f1_m,    4),
        'FPR'        : round(fpr_avg, 4),
        'ROC_AUC'    : round(auc,     4),
    }

all_metrics  = []
all_cms      = {}
all_roc_data = {}
all_histories= {}


# SECTION 5: DNN MODEL

print("\n[3/8] Building and training DNN...")

def build_dnn(input_dim, n_cls):
    m = Sequential([
        Dense(256, input_dim=input_dim),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.3),

        Dense(128),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.3),

        Dense(64),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.3),

        Dense(32),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.3),

        Dense(n_cls, activation='softmax'),
    ])
    m.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
    return m

dnn = build_dnn(len(selected_features), n_classes)
dnn.summary()

dnn_callbacks = [
    EarlyStopping(monitor='val_loss', patience=10,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=5, min_lr=1e-6, verbose=1),
    ModelCheckpoint(os.path.join(RESULTS_DIR, 'dnn_model', 'best_dnn.h5'),
                    save_best_only=True, monitor='val_loss', verbose=0, save_format='h5'),
]

t0 = time.time()
dnn_hist = dnn.fit(
    X_train, y_train_cat,
    validation_split=0.1,
    epochs=50,
    batch_size=512,       # larger batch = faster on CPU
    callbacks=dnn_callbacks,
    verbose=1,
)
dnn_time = round(time.time() - t0, 1)
print(f"  DNN training time: {dnn_time}s")
all_histories['DNN'] = dnn_hist.history

dnn_probs = dnn.predict(X_test, batch_size=512)
dnn_preds = np.argmax(dnn_probs, axis=1)
m = compute_metrics(y_test, dnn_preds, dnn_probs, "DNN")
m['Training_Time_s'] = dnn_time
all_metrics.append(m)
all_cms['DNN'] = confusion_matrix(y_test, dnn_preds)

for i, cls in enumerate(class_names):
    fpr_r, tpr_r, _ = roc_curve(y_test_bin[:, i], dnn_probs[:, i])
    all_roc_data[f'DNN_{cls}'] = (fpr_r, tpr_r)


# SECTION 6: LSTM MODEL

print("\n[4/8] Building and training LSTM...")

X_train_l = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
X_test_l  = X_test.reshape(X_test.shape[0],   1, X_test.shape[1])

def build_lstm(timesteps, feats, n_cls):
    m = Sequential([
        LSTM(128, input_shape=(timesteps, feats), return_sequences=True),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(n_cls, activation='softmax'),
    ])
    m.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
    return m

lstm = build_lstm(1, len(selected_features), n_classes)
lstm.summary()

lstm_callbacks = [
    EarlyStopping(monitor='val_loss', patience=10,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=5, min_lr=1e-6, verbose=1),
    ModelCheckpoint(os.path.join(RESULTS_DIR, 'lstm_model', 'best_lstm.h5'),
                    save_best_only=True, monitor='val_loss', verbose=0, save_format='h5'),
]

t0 = time.time()
lstm_hist = lstm.fit(
    X_train_l, y_train_cat,
    validation_split=0.1,
    epochs=50,
    batch_size=512,
    callbacks=lstm_callbacks,
    verbose=1,
)
lstm_time = round(time.time() - t0, 1)
print(f"  LSTM training time: {lstm_time}s")
all_histories['LSTM'] = lstm_hist.history

lstm_probs = lstm.predict(X_test_l, batch_size=512)
lstm_preds = np.argmax(lstm_probs, axis=1)
m = compute_metrics(y_test, lstm_preds, lstm_probs, "LSTM")
m['Training_Time_s'] = lstm_time
all_metrics.append(m)
all_cms['LSTM'] = confusion_matrix(y_test, lstm_preds)

for i, cls in enumerate(class_names):
    fpr_r, tpr_r, _ = roc_curve(y_test_bin[:, i], lstm_probs[:, i])
    all_roc_data[f'LSTM_{cls}'] = (fpr_r, tpr_r)


# SECTION 7: BASELINES

print("\n[5/8] Training Random Forest...")
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=200, max_depth=20, min_samples_split=5,
    n_jobs=-1, random_state=42
)
rf.fit(X_train, y_train)
rf_time = round(time.time() - t0, 1)

rf_preds = rf.predict(X_test)
rf_probs = rf.predict_proba(X_test)
m = compute_metrics(y_test, rf_preds, rf_probs, "Random Forest")
m['Training_Time_s'] = rf_time
all_metrics.append(m)
all_cms['Random Forest'] = confusion_matrix(y_test, rf_preds)
for i, cls in enumerate(class_names):
    fpr_r, tpr_r, _ = roc_curve(y_test_bin[:, i], rf_probs[:, i])
    all_roc_data[f'RF_{cls}'] = (fpr_r, tpr_r)

print("\n[6/8] Training XGBoost...")
t0 = time.time()
xgb = XGBClassifier(
    n_estimators=200, max_depth=8, learning_rate=0.1,
    n_jobs=-1, random_state=42,
    use_label_encoder=False, eval_metric='mlogloss', verbosity=0,
)
xgb.fit(X_train, y_train)
xgb_time = round(time.time() - t0, 1)

xgb_preds = xgb.predict(X_test)
xgb_probs = xgb.predict_proba(X_test)
m = compute_metrics(y_test, xgb_preds, xgb_probs, "XGBoost")
m['Training_Time_s'] = xgb_time
all_metrics.append(m)
all_cms['XGBoost'] = confusion_matrix(y_test, xgb_preds)
for i, cls in enumerate(class_names):
    fpr_r, tpr_r, _ = roc_curve(y_test_bin[:, i], xgb_probs[:, i])
    all_roc_data[f'XGB_{cls}'] = (fpr_r, tpr_r)


# SECTION 8: VISUALISATIONS

print("\n[7/8] Generating plots...")
short = ['BEN','BRU','XSS','SQL']
model_styles = [
    ('DNN',           '#1565C0'),
    ('LSTM',          '#00838F'),
    ('Random Forest', '#2E7D32'),
    ('XGBoost',       '#C62828'),
]

# ── Training history 
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Model Training History — DNN and LSTM",
             fontsize=14, fontweight='bold')
for col, (name, hist) in enumerate([('DNN',  all_histories['DNN']),
                                     ('LSTM', all_histories['LSTM'])]):
    axes[0,col].plot(hist['accuracy'],     color='#1565C0', lw=2, label='Train')
    axes[0,col].plot(hist['val_accuracy'], color='#EF6C00', lw=2, ls='--', label='Val')
    axes[0,col].set_title(f'{name} — Accuracy', fontweight='bold')
    axes[0,col].set_xlabel('Epoch'); axes[0,col].set_ylabel('Accuracy')
    axes[0,col].legend(); axes[0,col].grid(alpha=0.3, ls='--')
    axes[0,col].spines['top'].set_visible(False)
    axes[0,col].spines['right'].set_visible(False)

    axes[1,col].plot(hist['loss'],     color='#C62828', lw=2, label='Train')
    axes[1,col].plot(hist['val_loss'], color='#2E7D32', lw=2, ls='--', label='Val')
    axes[1,col].set_title(f'{name} — Loss', fontweight='bold')
    axes[1,col].set_xlabel('Epoch'); axes[1,col].set_ylabel('Loss')
    axes[1,col].legend(); axes[1,col].grid(alpha=0.3, ls='--')
    axes[1,col].spines['top'].set_visible(False)
    axes[1,col].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'training_history.png'),
            dpi=160, bbox_inches='tight')
plt.close()

# ── Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight='bold')
cm_pairs = [('DNN',all_cms['DNN']),('LSTM',all_cms['LSTM']),
            ('Random Forest',all_cms['Random Forest']),('XGBoost',all_cms['XGBoost'])]
for ax, (name, cm) in zip(axes.flat, cm_pairs):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=short, yticklabels=short,
                ax=ax, linewidths=0.5, linecolor='white',
                annot_kws={"size": 11, "weight": "bold"})
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrices.png'),
            dpi=160, bbox_inches='tight')
plt.close()

# ── ROC curves 
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("ROC Curves — Per Class, All Models", fontsize=14, fontweight='bold')
prefix_map = {'DNN':'DNN','LSTM':'LSTM','RF':'Random Forest','XGB':'XGBoost'}
for ax, cls in zip(axes.flat, class_names):
    for prefix, color in [('DNN','#1565C0'),('LSTM','#00838F'),
                           ('RF','#2E7D32'),('XGB','#C62828')]:
        key = f'{prefix}_{cls}'
        if key in all_roc_data:
            fpr_r, tpr_r = all_roc_data[key]
            auc_v = float(np.trapz(tpr_r, fpr_r))
            ax.plot(fpr_r, tpr_r, color=color, lw=2,
                    label=f'{prefix_map[prefix]} (AUC={auc_v:.3f})')
    ax.plot([0,1],[0,1],'k--',lw=1,alpha=0.4)
    ax.set_title(f'Class: {cls}', fontweight='bold')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(fontsize=8.5, loc='lower right')
    ax.grid(alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'roc_curves.png'),
            dpi=160, bbox_inches='tight')
plt.close()

# ── Metrics bar chart 
metrics_df  = pd.DataFrame(all_metrics)
metric_cols = ['Accuracy','F1_W','Recall_W','Precision_W','FPR','ROC_AUC']
metric_lbls = ['Accuracy','F1-Score (Weighted)','Recall (Weighted)',
               'Precision (Weighted)','False Positive Rate','ROC-AUC']
bar_cols    = ['#1565C0','#00838F','#2E7D32','#C62828']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Performance Comparison — All Models", fontsize=14, fontweight='bold')
for ax, col, lbl in zip(axes.flat, metric_cols, metric_lbls):
    bars = ax.bar(metrics_df['Model'], metrics_df[col],
                  color=bar_cols, edgecolor='black', linewidth=0.7)
    ax.set_title(lbl, fontweight='bold', fontsize=11)
    ax.set_ylabel(lbl); ax.set_ylim(0, 1.15)
    ax.tick_params(axis='x', rotation=20, labelsize=9)
    ax.grid(axis='y', alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for bar, val in zip(bars, metrics_df[col]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison.png'),
            dpi=160, bbox_inches='tight')
plt.close()


# SECTION 9: SAVE ALL OUTPUTS

print("\n[8/8] Saving outputs...")

metrics_df.to_csv(os.path.join(RESULTS_DIR, 'all_metrics_summary.csv'), index=False)

with open(os.path.join(RESULTS_DIR, 'classification_reports.txt'), 'w') as f:
    for name, preds in [('DNN',dnn_preds),('LSTM',lstm_preds),
                        ('Random Forest',rf_preds),('XGBoost',xgb_preds)]:
        f.write(f"\n{'='*60}\n{name}\n{'='*60}\n")
        f.write(classification_report(y_test, preds, target_names=class_names))

dnn.save(os.path.join(RESULTS_DIR,  'dnn_model',  'dnn_final.h5'))
lstm.save(os.path.join(RESULTS_DIR, 'lstm_model', 'lstm_final.h5'))


# SECTION 10: SUMMARY

print("\n" + "="*65)
print("COMPLETE — RESULTS SUMMARY")
print("="*65)
display_cols = ['Model','Accuracy','F1_W','Recall_W','FPR','ROC_AUC','Training_Time_s']
print(metrics_df[display_cols].to_string(index=False))
print(f"\nAll outputs → {RESULTS_DIR}/")
print("  training_history.png | confusion_matrices.png")
print("  roc_curves.png       | metrics_comparison.png")
print("  all_metrics_summary.csv | classification_reports.txt")
print("  dnn_model/dnn_final.h5 | lstm_model/lstm_final.h5")
print("="*65)
