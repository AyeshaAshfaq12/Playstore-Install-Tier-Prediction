"""Model evaluation: seeded stratified CV, confusion matrix, and SHAP plots."""
from __future__ import annotations

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold

from src import config


def cross_validate(model: BaseEstimator, X: pd.DataFrame, y: pd.Series) -> dict:
    """Stratified 5-fold CV of a classifier.

    Returns mean macro_f1, accuracy, log_loss, and qwk across folds, plus
    out-of-fold predictions ('oof_pred') and probabilities ('oof_proba').
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    labels = np.sort(y.unique())
    oof_pred = np.empty(len(y), dtype=int)
    oof_proba = np.empty((len(y), len(labels)))
    folds: dict[str, list[float]] = {"macro_f1": [], "accuracy": [], "log_loss": [], "qwk": []}
    for train_idx, val_idx in skf.split(X, y):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = fitted.predict_proba(X.iloc[val_idx])
        pred = labels[proba.argmax(axis=1)]
        oof_pred[val_idx], oof_proba[val_idx] = pred, proba
        y_val = y.iloc[val_idx]
        folds["macro_f1"].append(f1_score(y_val, pred, average="macro"))
        folds["accuracy"].append(accuracy_score(y_val, pred))
        folds["log_loss"].append(log_loss(y_val, proba, labels=labels))
        folds["qwk"].append(cohen_kappa_score(y_val, pred, weights="quadratic"))
    result: dict = {name: float(np.mean(vals)) for name, vals in folds.items()}
    result["oof_pred"], result["oof_proba"] = oof_pred, oof_proba
    return result


def metrics_row(name: str, result: dict) -> dict:
    """Flatten a cross_validate result into one row for a comparison table."""
    return {
        "model": name,
        "macro_f1": round(result["macro_f1"], 4),
        "accuracy": round(result["accuracy"], 4),
        "log_loss": round(result["log_loss"], 4),
        "qwk": round(result["qwk"], 4),
    }


def plot_tier_distribution(y: pd.Series, path: Path) -> None:
    """Save a bar chart of apps per install tier to path."""
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([config.TIER_LABELS[i] for i in counts.index], counts.values, color="#4C72B0")
    ax.set_xlabel("Install tier")
    ax.set_ylabel("Apps")
    ax.set_title("Install tier distribution")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true: pd.Series, y_pred: np.ndarray, path: Path) -> None:
    """Save a row-normalized confusion matrix heatmap to path."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
        xticklabels=config.TIER_LABELS, yticklabels=config.TIER_LABELS, ax=ax,
    )
    ax.set_xlabel("Predicted tier")
    ax.set_ylabel("True tier")
    ax.set_title("Install tier confusion matrix (row-normalized)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_shap(model: BaseEstimator, X: pd.DataFrame, path: Path) -> None:
    """Save a SHAP summary bar plot for a fitted tree model to path."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
    plt.figure()
    shap.summary_plot(
        shap_values, X, plot_type="bar", class_names=config.TIER_LABELS, show=False
    )
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close("all")


class SoftVoteClassifier(BaseEstimator, ClassifierMixin):
    """Soft-vote blend: average the predicted probabilities of its estimators.

    Uses deepcopy instead of sklearn clone because CatBoost's constructor
    copies list parameters (cat_features), which fails clone's identity check.
    """

    def __init__(self, estimators: list[BaseEstimator]):
        self.estimators = estimators

    def __sklearn_clone__(self) -> "SoftVoteClassifier":
        """Return an unfitted copy without sklearn's parameter identity check."""
        return SoftVoteClassifier([copy.deepcopy(est) for est in self.estimators])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SoftVoteClassifier":
        """Fit a fresh copy of every estimator on the same training data."""
        self.classes_ = np.sort(np.unique(y))
        self.fitted_ = [copy.deepcopy(est).fit(X, y) for est in self.estimators]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return the unweighted mean of the estimators' probabilities."""
        return np.mean([est.predict_proba(X) for est in self.fitted_], axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the class with the highest blended probability."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
