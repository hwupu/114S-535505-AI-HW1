"""
Experiment 1: Effect of Training Data Size
==========================================
Research question: How does the amount of training data affect model performance?

We train both models on increasing fractions of the training set (25%, 50%, 75%, 100%)
and evaluate each on the same fixed held-out test set. This tells us:
  - How quickly each model improves as data grows
  - Whether one model benefits more from additional data than the other
  - Whether ~100 samples is "enough" or if we should collect more

Intuition: Neural networks typically need more data to learn well. Random Forests
are more data-efficient because each tree only uses a subset of samples.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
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


# ── Step 1: Load data ────────────────────────────────────────────────────────

df = load_dataset(BASE_DIR / "dataset/nutritions.csv")
X = df[FEATURE_COLS].values
y = df["label"].values

# Set aside a fixed 20% test set that is NEVER used for training.
# Using a fixed test set (rather than CV) is intentional here — we want every
# fraction to be evaluated on exactly the same samples so the comparison is fair.
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Step 2: Train on increasing fractions of the training set ────────────────
#
# For each fraction, we carve out that percentage of the training pool and
# train fresh models from scratch. The test set stays the same throughout.
# We save the 100%-fraction models to reuse for the comfort foods prediction.

fractions = [0.25, 0.50, 0.75, 1.00]
rf_f1s, dl_f1s = [], []
rf_final = dl_final = scaler_final = None

print(f"\n{'Fraction':>10} {'Train N':>10} {'RF F1':>10} {'DL F1':>10}")
print("─" * 44)

for frac in fractions:
    # Slice the desired fraction out of the full training pool.
    # At 100% we use everything; below that we sample a stratified subset.
    if frac < 1.0:
        _, X_tr, _, y_tr = train_test_split(
            X_train_full, y_train_full,
            test_size=frac, random_state=42, stratify=y_train_full,
        )
    else:
        X_tr, y_tr = X_train_full, y_train_full

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest — unscaled features are fine for tree-based models
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_tr)
    rf_f1 = f1_score(y_test, rf.predict(X_test), zero_division=0)
    rf_f1s.append(rf_f1)

    # Neural Network — requires scaled features
    dl = build_neural_network(X_tr_scaled.shape[1])
    dl.fit(X_tr_scaled, y_tr, epochs=50, verbose=0)
    dl_probs = dl(X_test_scaled, training=False).numpy().flatten()
    dl_f1 = f1_score(y_test, (dl_probs > 0.5).astype(int), zero_division=0)
    dl_f1s.append(dl_f1)

    print(f"{frac:>10.0%} {len(y_tr):>10} {rf_f1:>10.2f} {dl_f1:>10.2f}")

    if frac == 1.0:
        rf_final, dl_final, scaler_final = rf, dl, scaler

# ── Step 3: Plot F1 vs training size ─────────────────────────────────────────
#
# A steeper curve means the model improves quickly with more data.
# A flat curve at low data means the model is data-efficient.
# If both curves are still rising at 100%, collecting more data would help.

train_sizes = [int(f * len(y_train_full)) for f in fractions]

plt.figure(figsize=(7, 4))
plt.plot(train_sizes, rf_f1s, marker="o", label="Random Forest")
plt.plot(train_sizes, dl_f1s, marker="s", label="Neural Network")
plt.xlabel("Training set size")
plt.ylabel("F1-Score")
plt.title("F1-Score vs Training Data Size")
plt.xticks(train_sizes)
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig(BASE_DIR / "results/exp1_datasize.png", dpi=150)
plt.show()
print("Plot saved to results/exp1_datasize.png")

# ── Step 4: Comfort foods prediction ─────────────────────────────────────────
# Use the models trained on 100% of the data (most informed models we have).

df_cf = load_dataset(BASE_DIR / "dataset/comfort_foods.csv")
X_cf = df_cf[FEATURE_COLS].values
X_cf_scaled = scaler_final.transform(X_cf)

rf_cf_preds = rf_final.predict(X_cf)
dl_cf_preds = (dl_final(X_cf_scaled, training=False).numpy().flatten() > 0.5).astype(int)

result = pd.DataFrame({
    "food":    df_cf["english"].values,
    "rf_pred": ["Healthy" if p else "Unhealthy" for p in rf_cf_preds],
    "dl_pred": ["Healthy" if p else "Unhealthy" for p in dl_cf_preds],
})
print("\n" + "="*50)
print("  Comfort Foods Prediction (100% training data)")
print("="*50)
print(result.to_string(index=False))
