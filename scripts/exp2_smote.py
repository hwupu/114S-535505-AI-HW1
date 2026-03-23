"""
Experiment 2: Class Imbalance — With vs Without SMOTE
======================================================
Research question: Does our dataset have a class imbalance problem, and does
fixing it with SMOTE improve model performance?

Class imbalance means one label appears far more often than the other.
For example, if 70% of samples are "Healthy", a lazy model that always predicts
"Healthy" would get 70% accuracy — but it has learned nothing useful.

SMOTE (Synthetic Minority Over-sampling TEchnique) fixes this by generating
synthetic new samples for the minority class, so both classes are equally
represented during training.

Critical rule: SMOTE is applied ONLY inside each training fold, never on the
test set. Applying it before splitting would let synthetic samples leak
information into the test set, inflating results artificially.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential

BASE_DIR = Path(__file__).parent.parent

FEATURE_COLS = [
    "calories", "protein", "fat", "saturated_fat", "trans_fat",
    "carbohydrate", "sugar", "fiber", "sodium", "is_processed", "is_drink",
]


# ── Helper functions ─────────────────────────────────────────────────────────

def load_dataset(path):
    """Load and clean a nutrition CSV. See main.py for full explanation."""
    df = pd.read_csv(path)
    df.columns = [
        "id", "chinese", "english",
        "calories", "protein", "fat", "saturated_fat", "trans_fat",
        "carbohydrate", "sugar", "fiber", "sodium",
        "is_processed", "is_drink", "label", "reference",
    ]
    df = df.drop(columns=["id", "chinese", "reference"])
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    return df


def build_neural_network(n_features):
    """Build a small feedforward neural network. See main.py for full explanation."""
    model = Sequential([
        Input(shape=(n_features,)),
        Dense(8, activation="relu"),
        Dense(4, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def run_cv(X, y, use_smote):
    """Run 5-fold stratified CV and return per-fold F1 scores for RF and NN.

    When use_smote=True, SMOTE is applied to each training fold individually.
    This is the correct way — the test fold is never touched.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_f1s, dl_f1s = [], []

    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if use_smote:
            # SMOTE interpolates new samples between existing minority-class
            # samples. After resampling, both classes have equal count.
            sm = SMOTE(random_state=42)
            X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_tr, y_tr)
        rf_f1s.append(f1_score(y_te, rf.predict(X_te), zero_division=0))

        dl = build_neural_network(X_tr_scaled.shape[1])
        dl.fit(X_tr_scaled, y_tr, epochs=50, verbose=0)
        dl_probs = dl(X_te_scaled, training=False).numpy().flatten()
        dl_f1s.append(f1_score(y_te, (dl_probs > 0.5).astype(int), zero_division=0))

    return rf_f1s, dl_f1s


# ── Step 1: Load data ────────────────────────────────────────────────────────

df = load_dataset(BASE_DIR / "dataset/nutritions.csv")
X = df[FEATURE_COLS].values
y = df["label"].values

print(f"Class distribution — Healthy: {y.sum()}  Unhealthy: {(y == 0).sum()}")

# ── Step 2: Cross-validation — with and without SMOTE ────────────────────────

print("\n" + "="*50)
print("  Without SMOTE")
print("="*50)
rf_no, dl_no = run_cv(X, y, use_smote=False)
print(f"  Random Forest  F1: {np.mean(rf_no):.2f} ± {np.std(rf_no):.2f}")
print(f"  Neural Network F1: {np.mean(dl_no):.2f} ± {np.std(dl_no):.2f}")

print("\n" + "="*50)
print("  With SMOTE")
print("="*50)
rf_sm, dl_sm = run_cv(X, y, use_smote=True)
print(f"  Random Forest  F1: {np.mean(rf_sm):.2f} ± {np.std(rf_sm):.2f}")
print(f"  Neural Network F1: {np.mean(dl_sm):.2f} ± {np.std(dl_sm):.2f}")

# ── Step 3: Summary table ─────────────────────────────────────────────────────
# Side-by-side comparison makes it easy to see whether SMOTE helped.

print("\n" + "="*50)
print("  Summary")
print("="*50)
print(f"{'':20} {'RF (no SMOTE)':>15} {'RF (SMOTE)':>12} {'DL (no SMOTE)':>15} {'DL (SMOTE)':>12}")
print(f"{'Mean F1':20} {np.mean(rf_no):>15.2f} {np.mean(rf_sm):>12.2f} {np.mean(dl_no):>15.2f} {np.mean(dl_sm):>12.2f}")
print(f"{'Std  F1':20} {np.std(rf_no):>15.2f} {np.std(rf_sm):>12.2f} {np.std(dl_no):>15.2f} {np.std(dl_sm):>12.2f}")

# ── Step 4: Comfort foods prediction ─────────────────────────────────────────
# Train four final models on all data (two with SMOTE, two without) and compare
# their predictions on the comfort foods set side by side.

def train_final_and_predict(X, y, X_cf, use_smote):
    """Train on all data (optionally with SMOTE) and predict comfort foods."""
    X_tr, y_tr = X.copy(), y.copy()
    if use_smote:
        sm = SMOTE(random_state=42)
        X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_cf_scaled = scaler.transform(X_cf)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_tr)
    rf_preds = rf.predict(X_cf)

    dl = build_neural_network(X_tr_scaled.shape[1])
    dl.fit(X_tr_scaled, y_tr, epochs=50, verbose=0)
    dl_preds = (dl(X_cf_scaled, training=False).numpy().flatten() > 0.5).astype(int)

    return rf_preds, dl_preds


df_cf = load_dataset(BASE_DIR / "dataset/comfort_foods.csv")
X_cf = df_cf[FEATURE_COLS].values

rf_cf_no, dl_cf_no = train_final_and_predict(X, y, X_cf, use_smote=False)
rf_cf_sm, dl_cf_sm = train_final_and_predict(X, y, X_cf, use_smote=True)

result = pd.DataFrame({
    "food":          df_cf["english"].values,
    "rf (no SMOTE)": ["Healthy" if p else "Unhealthy" for p in rf_cf_no],
    "rf (SMOTE)":    ["Healthy" if p else "Unhealthy" for p in rf_cf_sm],
    "dl (no SMOTE)": ["Healthy" if p else "Unhealthy" for p in dl_cf_no],
    "dl (SMOTE)":    ["Healthy" if p else "Unhealthy" for p in dl_cf_sm],
})
print("\n" + "="*50)
print("  Comfort Foods Prediction")
print("="*50)
print(result.to_string(index=False))
