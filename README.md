# Healthy Food Classifier

Classify off-the-shelf food as **healthy (1)** or **unhealthy (0)** based on nutrition facts.
130 manually collected samples from TFDA and commercial package labels.

## Structure
```
poc/
├── dataset/                      # see dataset/README.md for full documentation
│   ├── nutritions.csv            # 130 samples for training and testing
│   └── comfort_foods.csv         # held-out set for unseen prediction
├── results/                      # saved plots (.png) and stdout logs (.txt)
├── scripts/
│   ├── main.py                   # CV + final evaluation + comfort foods
│   ├── exp1_datasize.py          # effect of training data size on F1
│   ├── exp2_smote.py             # class imbalance with/without SMOTE
│   └── exp3_feature_importance.py  # which features matter most (sugar & fat)
├── run_all.sh                    # run all scripts, logs saved to results/
└── REFERENCES.md                 # project requirements
```

## Setup
```bash
uv sync
```

## Usage
```bash
uv run scripts/main.py    # run main classifier
./run_all.sh              # run all scripts and save output to results/
```

## Models
| Model | Library | Notes |
|---|---|---|
| Random Forest | scikit-learn | 100 trees, no feature scaling required |
| Neural Network | TensorFlow/Keras | Input → Dense(8) → Dense(4) → Dense(1, sigmoid) |

## Experiments
| Script | Research Question |
|---|---|
| `exp1_datasize.py` | How does F1 change as training data grows? |
| `exp2_smote.py` | Does SMOTE improve results on imbalanced data? |
| `exp3_feature_importance.py` | How much do sugar and fat contribute individually? |
