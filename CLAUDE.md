# CLAUDE.md

## Project
Machine Learning Project #1 — classifying off-the-shelf food as healthy (1) or unhealthy (0)
based on nutrition facts. ~100 manually collected samples. 

## Structure
```
poc/
├── dataset/          # CSVs (nutritions.csv = train/test, comfort_foods.csv = unseen prediction)
├── results/          # saved plots (.png) and script stdout logs (.txt)
├── scripts/          # all Python scripts
│   ├── main.py           # primary script: CV + final evaluation + comfort foods
│   ├── exp1_datasize.py  # experiment: effect of training data size
│   ├── exp2_smote.py     # experiment: class imbalance with/without SMOTE
│   └── exp3_feature_importance.py  # experiment: which features matter most
├── run_all.sh        # runs all scripts and saves stdout to results/
└── REFERENCES.md     # project requirements (cleaned up from assignment PDF)
```

## How to run
```bash
uv run scripts/main.py          # run single script from project root
./run_all.sh                    # run all scripts, logs saved to results/
```

## Models
- **Random Forest** (`sklearn`): 100 trees, `random_state=42`, no scaling needed
- **Neural Network** (`tensorflow/keras`): Input → Dense(8, relu) → Dense(4, relu) → Dense(1, sigmoid)

## Data
- Features: calories, protein, fat, saturated_fat, trans_fat, carbohydrate, sugar, fiber, sodium, is_processed, is_drink
- Labels: 1 = healthy, 0 = unhealthy
- Preprocessing: StandardScaler (fit on train only), drop rows with missing label

## Conventions
- All paths use `BASE_DIR = Path(__file__).parent.parent` — always run from project root
- `random_state=42` everywhere for reproducibility
- Neural network `.predict()` inside loops replaced with direct `model(X, training=False)` to avoid TensorFlow retracing warnings
- Comfort foods table uses `"Healthy"` / `"Unhealthy"` strings, not raw 0/1
