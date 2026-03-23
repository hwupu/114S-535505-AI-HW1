# Dataset — Healthy Food Classifier

## Overview
130 food items manually curated from the Taiwan Food and Drug Administration (TFDA) Food Nutrient Database and commercial package labels. Balanced dataset: **65 Healthy (label=1)** and **65 Unhealthy (label=0)**.

## Files
| File | Description |
|---|---|
| `nutritions.csv` | Main dataset used for training and testing |
| `comfort_foods.csv` | Held-out set of comfort foods used for unseen prediction only |

## Features
All nutritional values are normalized to **100g** (solids) or **100ml** (liquids).

| Feature | Type | Unit | Description |
|---|---|---|---|
| calories | continuous | kcal | Total energy |
| protein | continuous | g | Protein content |
| fat | continuous | g | Total fat |
| saturated_fat | continuous | g | Saturated fat |
| trans_fat | continuous | g | Trans fat |
| carbohydrate | continuous | g | Total carbohydrates |
| sugar | continuous | g | Sugar content |
| fiber | continuous | g | Dietary fiber |
| sodium | continuous | mg | Sodium content |
| is_processed | boolean | 0/1 | Whether the item is a processed product |
| is_drink | boolean | 0/1 | Whether the item is a liquid |

## Label
| Value | Meaning |
|---|---|
| 1 | Healthy |
| 0 | Unhealthy |

## Design Notes

**`is_processed`** acts as a proxy for ingredient quality that nutritional values alone cannot capture (e.g. presence of additives vs. whole food sources).

**`is_drink`** differentiates liquids from solids, since beverages have distinct nutrient density profiles that would otherwise appear misleadingly low per 100ml.

**Near-neighbor pairs** are intentionally included to challenge the classifier's decision boundary — items with similar caloric or nutrient profiles but opposing labels (e.g. plain water vs. sugar-sweetened energy drinks).

**Full spectrum coverage** spans raw vegetables and fruits at one extreme, to ultra-processed items like instant noodles and fast-food burgers at the other, ensuring the model generalises across modern diet patterns.
