# Playstore Install Tier Prediction

Predict which of five install tiers a Google Play app lands in, using only what its store listing shows.

## Problem

Each app is labeled with an ordinal tier from its install count: under 1K, 1K to 100K, 100K to 1M, 1M to 100M, 100M and above. The headline model sees only launch-time features (category, price, size, rating, name shape, update recency). A second model adds one post-launch signal, log review count, to measure exactly how much engagement information is worth. Review counts grow with installs, so a model that quietly uses them while claiming to predict from the listing is circular. Quantifying that gap is the point of this project.

## Results

Stratified 5-fold cross-validation, seed 42, on 9,659 cleaned apps. A majority-class dummy scores 0.099 macro-F1 and a logistic regression 0.463, so the floor is well below both models.

| Model | Macro-F1 | Accuracy | Log loss | Quadratic kappa |
|---|---|---|---|---|
| LightGBM, launch-time features | 0.526 | 0.592 | 1.121 | 0.735 |
| LightGBM, plus engagement | 0.826 | 0.849 | 0.604 | 0.943 |

The single engagement feature adds 0.30 macro-F1. That is the optimism a leaky model would fake, and the honest cold-start number is the first row.

![Confusion matrix](reports/figures/confusion_matrix.png)

The launch-time model's errors sit almost entirely in adjacent tiers, which is the failure mode an ordinal target prefers.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py
python train.py                  # or run notebooks/01_install_tier_prediction.ipynb
```

## Structure

```
data/raw/            downloaded csv (gitignored, recreated by the script)
notebooks/           the narrated analysis, executed top to bottom
reports/figures/     saved plots used above
scripts/             data download with schema validation
src/                 config, cleaning, features, evaluation (all canonical logic)
train.py             headless reproduction of the full pipeline
```

## Data

The 10,841-row Google Play Store apps dataset collected by [Lavanya Gupta on Kaggle](https://www.kaggle.com/datasets/lava18/google-play-store-apps), fetched from a credential-free GitHub mirror. A 2.3M-row successor by [Gautham Prakash](https://github.com/gauthamp10/Google-Playstore-Dataset) exists and re-running this pipeline on it is the natural next step.
