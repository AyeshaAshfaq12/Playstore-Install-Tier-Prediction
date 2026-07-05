"""Reproduce the full pipeline headless: data check, CV metrics, model, figures."""
from __future__ import annotations

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src import config, data, evaluate, features


def ensure_data() -> None:
    """Run the download script; it validates and skips if the csv is present."""
    script = config.PROJECT_ROOT / "scripts" / "download_data.py"
    subprocess.run([sys.executable, str(script)], check=True)


def main() -> None:
    """Cross-validate both feature sets, then save the final model and figures."""
    np.random.seed(config.SEED)
    ensure_data()

    df = data.clean(data.load_raw())
    df["tier"] = data.make_target(df)
    feat = features.build_features(df)
    X_lt, y = features.get_xy(feat, "launch_time")
    X_en, _ = features.get_xy(feat, "with_engagement")

    lgbm = LGBMClassifier(**config.LGBM_PARAMS)
    res_lt = evaluate.cross_validate(lgbm, X_lt, y)
    res_en = evaluate.cross_validate(lgbm, X_en, y)
    table = pd.DataFrame(
        [
            evaluate.metrics_row("LightGBM launch-time", res_lt),
            evaluate.metrics_row("LightGBM with engagement", res_en),
        ]
    )
    print(table.to_string(index=False))

    evaluate.plot_tier_distribution(y, config.FIGURES_DIR / "tier_distribution.png")
    evaluate.plot_confusion(y, res_lt["oof_pred"], config.FIGURES_DIR / "confusion_matrix.png")

    final = LGBMClassifier(**config.LGBM_PARAMS).fit(X_lt, y)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / "lgbm_launch_time.txt"
    final.booster_.save_model(str(model_path))
    evaluate.plot_shap(final, X_lt, config.FIGURES_DIR / "shap_summary.png")

    print(f"model saved to {model_path}")
    print("train.py complete: metrics table above, model and three figures written")


if __name__ == "__main__":
    main()
