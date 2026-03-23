"""
Healthy Food Classifier
=======================
Goal: Given a food's nutrition facts, predict whether it is healthy (1) or not (0).

Two models are compared:
  - Random Forest : a traditional ML method, works well on small tabular data
  - Neural Network: a deep learning method, generally needs more data to shine

Workflow:
  1. Load & clean data
  2. Cross-validation  → estimate how well each model generalises
  3. Final evaluation  → train once, test on a held-out set, print metrics
  4. Comfort foods     → run the trained models on an unseen real-world set
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential

# Path(__file__) is the absolute path of this script file.
# .parent gives the scripts/ directory, .parent again gives the project root.
# This way paths always resolve correctly regardless of where you run from.
BASE_DIR = Path(__file__).parent.parent

# ── Constants ────────────────────────────────────────────────────────────────

# The nutritional columns we use as input signals for classification.
# We intentionally exclude calories because it alone doesn't determine healthiness
# (e.g. avocado is calorie-dense but healthy).
FEATURE_COLS = [
    "calories", "protein", "fat", "saturated_fat", "trans_fat",
    "carbohydrate", "sugar", "fiber", "sodium",
    "is_processed", "is_drink",
]

# ── Helper functions ─────────────────────────────────────────────────────────

def load_dataset(path):
    """Load a nutrition CSV and return a clean DataFrame.

    The raw CSV has verbose column headers with units (e.g. 'calories (kcal/100g)').
    We rename them to short names so the rest of the code stays readable.
    Rows with a missing label are dropped — we can't learn from unlabelled samples.
    """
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
    """Build a small feedforward neural network for binary classification.

    Architecture: Input → 8 neurons → 4 neurons → 1 output
    - ReLU activation in hidden layers: turns off negative signals (like a switch).
    - Sigmoid activation at output: squashes the result to [0, 1], read as probability.
    - Binary crossentropy loss: standard loss function for yes/no problems.
    - Adam optimiser: an adaptive learning-rate variant of gradient descent.
    """
    model = Sequential([
        Input(shape=(n_features,)),
        Dense(8, activation="relu"),
        Dense(4, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def print_metrics(name, y_true, y_pred):
    """Print confusion matrix, F1-score, and a full classification report.

    The confusion matrix shows:
        [[TN  FP]
         [FN  TP]]
    F1-score balances precision and recall — better than plain accuracy when
    the dataset is imbalanced (more healthy items than unhealthy ones).
    """
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_true, y_pred))
    print(f"F1-Score : {f1_score(y_true, y_pred, zero_division=0):.2f}")
    print(classification_report(y_true, y_pred, zero_division=0,
                                target_names=["Unhealthy", "Healthy"]))


# ── Step 1: Load data ────────────────────────────────────────────────────────

def main():
    df = load_dataset(BASE_DIR / "dataset/nutritions.csv")
    print(f"Loaded {len(df)} samples — "
          f"Healthy: {df['label'].sum()}  "
          f"Unhealthy: {(df['label'] == 0).sum()}")

    # Separate features (X) and labels (y).
    # X is a 2-D matrix: rows = food items, columns = nutritional values.
    # y is a 1-D array: 1 = healthy, 0 = unhealthy.
    X = df[FEATURE_COLS].values
    y = df["label"].values

    # ── Step 2: Cross-validation ─────────────────────────────────────────────
    #
    # With only ~100 samples, a single train/test split is unreliable —
    # results depend heavily on which samples happen to land in the test set.
    #
    # Stratified K-Fold fixes this by:
    #   • Splitting data into 5 equal folds.
    #   • Taking turns using each fold as the test set (5 rounds total).
    #   • "Stratified" means each fold keeps the same healthy/unhealthy ratio.
    #
    # We average the F1-scores across all 5 rounds for a stable estimate.

    print("\n" + "="*50)
    print("  STEP 2 — 5-Fold Cross-Validation")
    print("="*50)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_f1_scores, dl_f1_scores = [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # StandardScaler transforms each feature to mean=0, std=1.
        # This is critical for the neural network (gradient descent is sensitive
        # to feature scale) but optional for Random Forest (tree splits are
        # scale-invariant). We apply it to both for consistency.
        # Important: fit ONLY on training data, then apply the same transform to test.
        # Fitting on test data would be "data leakage" — peeking at the future.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # — Random Forest —
        # Trains 100 decision trees on random subsets of the data,
        # then takes a majority vote. The randomness reduces overfitting.
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        rf_f1 = f1_score(y_test, rf.predict(X_test), zero_division=0)
        rf_f1_scores.append(rf_f1)

        # — Neural Network —
        # Trained for 50 passes (epochs) over the training data.
        # We call the model directly (instead of .predict) to avoid a
        # TensorFlow retracing warning when building new models in a loop.
        dl = build_neural_network(X_train_scaled.shape[1])
        dl.fit(X_train_scaled, y_train, epochs=50, verbose=0)
        dl_probs = dl(X_test_scaled, training=False).numpy().flatten()
        dl_preds = (dl_probs > 0.5).astype(int)  # probability → 0/1 label
        dl_f1 = f1_score(y_test, dl_preds, zero_division=0)
        dl_f1_scores.append(dl_f1)

        print(f"  Fold {fold}  |  RF F1: {rf_f1:.2f}  |  DL F1: {dl_f1:.2f}")

    print(f"\n  Random Forest  — mean F1: {np.mean(rf_f1_scores):.2f} "
          f"± {np.std(rf_f1_scores):.2f}")
    print(f"  Neural Network — mean F1: {np.mean(dl_f1_scores):.2f} "
          f"± {np.std(dl_f1_scores):.2f}")

    # ── Step 3: Final evaluation on a held-out test set ──────────────────────
    #
    # Cross-validation tells us the expected performance, but the models trained
    # inside the CV loop are discarded after each fold. Here we train one final
    # pair of models on 80% of the data and evaluate them on the remaining 20%.
    # These final models are also reused in Step 4 for comfort-food prediction.

    print("\n" + "="*50)
    print("  STEP 3 — Final Held-Out Evaluation (80/20 split)")
    print("="*50)

    # stratify=y ensures the 80/20 split preserves the healthy/unhealthy ratio.
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=42, stratify=y
    )
    X_train_f, X_test_f = X[idx_train], X[idx_test]
    y_train_f, y_test_f = y[idx_train], y[idx_test]

    scaler_final = StandardScaler()
    X_train_fs = scaler_final.fit_transform(X_train_f)
    X_test_fs  = scaler_final.transform(X_test_f)

    rf_final = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_final.fit(X_train_f, y_train_f)
    rf_preds_f = rf_final.predict(X_test_f)

    dl_final = build_neural_network(X_train_fs.shape[1])
    dl_final.fit(X_train_fs, y_train_f, epochs=50, verbose=0)
    dl_preds_f = (dl_final(X_test_fs, training=False).numpy().flatten() > 0.5).astype(int)

    print_metrics("Random Forest — held-out test", y_test_f, rf_preds_f)
    print_metrics("Neural Network — held-out test", y_test_f, dl_preds_f)

    # ── Step 4: Comfort foods ────────────────────────────────────────────────
    #
    # We apply the trained models to a separate set of comfort foods that were
    # not seen during training at all. This tests real-world generalisation.
    # We do NOT compute metrics here because the focus is on seeing what the
    # models predict, not on measuring accuracy.

    print("\n" + "="*50)
    print("  STEP 4 — Comfort Foods Prediction")
    print("="*50)

    df_cf = load_dataset(BASE_DIR / "dataset/comfort_foods.csv")
    X_cf = df_cf[FEATURE_COLS].values
    X_cf_scaled = scaler_final.transform(X_cf)   # use the same scaler from Step 3

    rf_cf_preds = rf_final.predict(X_cf)
    dl_cf_preds = (dl_final(X_cf_scaled, training=False).numpy().flatten() > 0.5).astype(int)

    result = pd.DataFrame({
        "food":    df_cf["english"].values,
        "rf_pred": ["Healthy" if p else "Unhealthy" for p in rf_cf_preds],
        "dl_pred": ["Healthy" if p else "Unhealthy" for p in dl_cf_preds],
    })
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
