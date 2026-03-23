"""
Experiment 3: Feature Importance — Focus on Sugar & Fat
========================================================
Research question: Which nutritional features matter most for classifying
healthy vs unhealthy food? Can sugar or fat alone predict healthiness?

Part A — Feature importance:
  Random Forest records how much each feature reduces prediction error across
  all its trees. A higher importance score means that feature is more useful.
  We highlight sugar and fat specifically — sugar is a key marker of processed
  snacks, while fat content (especially saturated fat) is strongly associated
  with unhealthy foods.

Part B — Feature subset comparison:
  We train the model on different subsets of features and compare F1 scores.
  This answers: "If we only knew the sugar or fat content of a food, how well
  could we classify it?" — useful for understanding which data to collect.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

BASE_DIR = Path(__file__).parent.parent

ALL_FEATURES = [
    "calories", "protein", "fat", "saturated_fat", "trans_fat",
    "carbohydrate", "sugar", "fiber", "sodium", "is_processed", "is_drink",
]


# ── Helper function ──────────────────────────────────────────────────────────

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


# ── Step 1: Load data ────────────────────────────────────────────────────────

df = load_dataset(BASE_DIR / "dataset/nutritions.csv")
X_all = df[ALL_FEATURES].values
y = df["label"].values

# ── Step 2: Feature importance ───────────────────────────────────────────────
#
# We train RF on all features and read off feature_importances_, which is
# the average reduction in "impurity" (uncertainty) each feature provides
# across all trees. Values sum to 1.0.

rf_full = RandomForestClassifier(n_estimators=100, random_state=42)
rf_full.fit(X_all, y)

importances = pd.Series(rf_full.feature_importances_, index=ALL_FEATURES)

print("\n" + "="*50)
print("  Feature Importances (all features)")
print("="*50)
for feat, imp in importances.sort_values(ascending=False).items():
    bar = "█" * int(imp * 50)
    print(f"  {feat:>15}: {imp:.4f}  {bar}")

print(f"\n  Sugar importance  : {importances['sugar']:.4f}")
print(f"  Fat importance    : {importances['fat']:.4f}")

# ── Step 3: Plot feature importances ─────────────────────────────────────────
# Sugar and protein are highlighted in orange for easy visual comparison.

importances_sorted = importances.sort_values(ascending=True)
colors = [
    "tab:orange" if f in ("sugar", "fat") else "steelblue"
    for f in importances_sorted.index
]

plt.figure(figsize=(7, 5))
importances_sorted.plot(kind="barh", color=colors)
plt.xlabel("Importance")
plt.title("Random Forest Feature Importances\n(orange = sugar & fat)")
plt.tight_layout()
plt.savefig(BASE_DIR / "results/exp3_feature_importance.png", dpi=150)
plt.show()
print("Plot saved to results/exp3_feature_importance.png")

# ── Step 4: CV comparison across feature subsets ─────────────────────────────
#
# We run 5-fold CV four times, each time using a different subset of features.
# Comparing "all features" vs single features tells us how much information
# each feature carries on its own.

feature_subsets = {
    "all features": ALL_FEATURES,
    "sugar only":   ["sugar"],
    "fat only":     ["fat"],
    "sugar + fat":  ["sugar", "fat"],
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n" + "="*50)
print("  F1-Score by Feature Subset (5-Fold CV)")
print("="*50)
print(f"  {'Subset':>20} {'Mean F1':>10} {'Std F1':>10}")
print("  " + "─" * 44)

for name, cols in feature_subsets.items():
    X_sub = df[cols].values
    f1s = []
    for train_idx, test_idx in skf.split(X_sub, y):
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_sub[train_idx], y[train_idx])
        f1s.append(f1_score(y[test_idx], rf.predict(X_sub[test_idx]), zero_division=0))
    print(f"  {name:>20} {np.mean(f1s):>10.2f} {np.std(f1s):>10.2f}")

# ── Step 5: Comfort foods prediction ─────────────────────────────────────────
# Use rf_full (trained on all features) — the most informed model from this experiment.

df_cf = load_dataset(BASE_DIR / "dataset/comfort_foods.csv")
X_cf = df_cf[ALL_FEATURES].values
rf_cf_preds = rf_full.predict(X_cf)

result = pd.DataFrame({
    "food":    df_cf["english"].values,
    "rf_pred": ["Healthy" if p else "Unhealthy" for p in rf_cf_preds],
})
print("\n" + "="*50)
print("  Comfort Foods Prediction (all-features RF)")
print("="*50)
print(result.to_string(index=False))
