"""Modeling core for the mortgage cost-benefit app.

Keeps the logic of the Case 3 Shiny app (70/30 stratified split, one-hot
dummies, standardised inputs, TEST confusion matrix as the cost reference,
positive class = approval) and extends it with Gradient Boosting, AUC-ROC,
hyper-parameter tuning, and a cost-optimal decision threshold.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from itertools import product

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 123

# scikit-learn 1.8+ announces a future rename of `penalty`; behaviour is unchanged, so keep output clean.
warnings.filterwarnings("ignore", message=".*penalty.*")
warnings.filterwarnings("ignore", category=FutureWarning)
DATA_PATH = Path(__file__).parent / "loan_ds.csv"

CAT_COLS = ["Gender", "Married", "Dependents", "Education", "Area"]
NUM_COLS = ["Applicant_Income", "Coapplicant_Income", "Loan_Amount", "Term", "Credit_History"]
TARGET = "Status"

# Case 3 defaults (present-value, 30-year mortgage)
DEFAULT_COST_FN = 85_000    # denying a creditworthy applicant
DEFAULT_COST_FP = 255_000   # approving an applicant who later defaults

MODEL_NAMES = {"lr": "Logistic Regression", "rf": "Random Forest", "gb": "Gradient Boosting"}

# ---- Hyper-parameters: exactly three per model -------------------------------------
HP_SPECS = {
    "lr": {
        "C": dict(label="C (inverse regularisation strength)", options=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
                  default=100.0,
                  help="Smaller C = stronger shrinkage. C=100 is close to the unpenalised glm used in the case."),
        "penalty": dict(label="Penalty", options=["l2", "l1"], default="l2",
                        help="l1 can switch weak variables off; l2 shrinks all coefficients."),
        "class_weight": dict(label="Class weight", options=["none", "balanced"], default="none",
                             help="'balanced' makes errors on the rarer class count more."),
    },
    "rf": {
        "n_estimators": dict(label="Number of trees", options=[100, 200, 300, 500], default=300,
                             help="More trees = more stable, slower."),
        "max_depth": dict(label="Maximum tree depth", options=["None", 3, 5, 8], default="None",
                          help="Shallower trees are simpler and overfit less."),
        "min_samples_leaf": dict(label="Minimum samples per leaf", options=[1, 3, 5, 10, 20], default=1,
                                 help="Larger leaves smooth the model (the case calls this nodesize)."),
    },
    "gb": {
        "n_estimators": dict(label="Number of boosting rounds", options=[50, 100, 200, 300], default=100,
                             help="More rounds fit the training data more closely."),
        "learning_rate": dict(label="Learning rate", options=[0.01, 0.03, 0.1, 0.3], default=0.1,
                              help="Small steps need more rounds but usually generalise better."),
        "max_depth": dict(label="Tree depth", options=[1, 2, 3, 4], default=3,
                          help="Depth 1 = additive stumps; deeper = more interactions."),
    },
}

# Small grids used by the 'find optimal parameters' search (kept fast on a phone/free server)
SEARCH_GRIDS = {
    "lr": {"C": [0.01, 0.1, 1.0, 10.0, 100.0], "penalty": ["l2", "l1"], "class_weight": ["none", "balanced"]},
    "rf": {"n_estimators": [100, 300], "max_depth": ["None", 3, 5], "min_samples_leaf": [1, 5, 10]},
    "gb": {"n_estimators": [50, 100, 200], "learning_rate": [0.03, 0.1, 0.3], "max_depth": [1, 2, 3]},
}


def default_params() -> dict:
    return {m: {k: v["default"] for k, v in spec.items()} for m, spec in HP_SPECS.items()}


# ---- Data ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH).dropna()
    df["Dependents"] = df["Dependents"].astype(str)
    return df


def make_split(df: pd.DataFrame):
    X, y = df[CAT_COLS + NUM_COLS], df[TARGET].astype(int)
    return train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CAT_COLS),
         ("num", StandardScaler(), NUM_COLS)]
    )


def build_estimator(model: str, p: dict):
    if model == "lr":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(C=float(p["C"]), penalty=p["penalty"], solver="liblinear",
                                     class_weight=None if p["class_weight"] == "none" else "balanced",
                                     max_iter=2000, random_state=SEED)
    elif model == "rf":
        md = None if str(p["max_depth"]) == "None" else int(p["max_depth"])
        clf = RandomForestClassifier(n_estimators=int(p["n_estimators"]), max_depth=md,
                                     min_samples_leaf=int(p["min_samples_leaf"]),
                                     random_state=SEED, n_jobs=1)
    else:
        clf = GradientBoostingClassifier(n_estimators=int(p["n_estimators"]),
                                         learning_rate=float(p["learning_rate"]),
                                         max_depth=int(p["max_depth"]), random_state=SEED)
    return Pipeline([("prep", _preprocessor()), ("clf", clf)])


# ---- Costs / metrics ----------------------------------------------------------------
def optimal_threshold(cost_fn: float, cost_fp: float) -> float:
    """Approve when P(good) > C_FP / (C_FP + C_FN). With 255k/85k this is 0.75."""
    return cost_fp / (cost_fp + cost_fn)


def confusion(y_true, y_hat):
    y_true, y_hat = np.asarray(y_true), np.asarray(y_hat)
    tp = int(((y_true == 1) & (y_hat == 1)).sum())
    tn = int(((y_true == 0) & (y_hat == 0)).sum())
    fp = int(((y_true == 0) & (y_hat == 1)).sum())
    fn = int(((y_true == 1) & (y_hat == 0)).sum())
    return tp, fp, fn, tn


def total_cost(y_true, y_hat, cost_fn, cost_fp) -> float:
    _, fp, fn, _ = confusion(y_true, y_hat)
    return fn * cost_fn + fp * cost_fp


def metrics_for(y_true, proba, threshold, cost_fn, cost_fp) -> dict:
    y_hat = (np.asarray(proba) >= threshold).astype(int)
    tp, fp, fn, tn = confusion(y_true, y_hat)
    return {
        "Accuracy": accuracy_score(y_true, y_hat),
        "Precision": precision_score(y_true, y_hat, zero_division=0),
        "Recall": recall_score(y_true, y_hat, zero_division=0),
        "F1": f1_score(y_true, y_hat, zero_division=0),
        "AUC-ROC": roc_auc_score(y_true, proba),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Cost": fn * cost_fn + fp * cost_fp,
        "Cost per applicant": (fn * cost_fn + fp * cost_fp) / len(y_true),
    }


def naive_policies(y_true, cost_fn, cost_fp) -> dict:
    y = np.asarray(y_true)
    return {"Approve everyone": int((y == 0).sum()) * cost_fp,
            "Deny everyone": int((y == 1).sum()) * cost_fn}


def bootstrap_costs(y_true, probas: dict, thresholds: dict, cost_fn, cost_fp, n_boot=1000, seed=SEED):
    """Paired bootstrap of test-set cost per applicant for each model."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for m, p in probas.items():
        yh = (np.asarray(p) >= thresholds[m]).astype(int)
        fp = ((y == 0) & (yh == 1)).astype(float)
        fn = ((y == 1) & (yh == 0)).astype(float)
        cost = fp * cost_fp + fn * cost_fn
        out[m] = cost[idx].mean(axis=1)
    return out


# ---- Fit / tune ---------------------------------------------------------------------
def fit_model(model: str, params: dict, X_tr, y_tr):
    est = build_estimator(model, params)
    est.fit(X_tr, y_tr)
    return est


def cost_scorer(threshold: float, cost_fn: float, cost_fp: float):
    def _score(estimator, X, y):
        p = estimator.predict_proba(X)[:, 1]
        yh = (p >= threshold).astype(int)
        return -total_cost(y, yh, cost_fn, cost_fp) / len(y)   # higher is better
    return _score


def tune_model(model: str, X_tr, y_tr, threshold: float, cost_fn: float, cost_fp: float, folds: int = 5):
    """Grid search on the TRAINING data only, minimising expected cost per applicant at the chosen threshold."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    best, best_score, results = None, -np.inf, []
    keys = list(SEARCH_GRIDS[model].keys())
    for combo in product(*[SEARCH_GRIDS[model][k] for k in keys]):
        p = dict(zip(keys, combo))
        scores = []
        for tr_idx, va_idx in cv.split(X_tr, y_tr):
            est = build_estimator(model, p)
            est.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
            scores.append(cost_scorer(threshold, cost_fn, cost_fp)(est, X_tr.iloc[va_idx], y_tr.iloc[va_idx]))
        s = float(np.mean(scores))
        results.append({**p, "cv_cost_per_applicant": -s})
        if s > best_score:
            best, best_score = p, s
    res = pd.DataFrame(results).sort_values("cv_cost_per_applicant").reset_index(drop=True)
    return best, -best_score, res


def roc_points(y_true, proba):
    fpr, tpr, _ = roc_curve(y_true, proba)
    return fpr, tpr


def feature_names(est) -> list[str]:
    return list(est.named_steps["prep"].get_feature_names_out())


def permutation_importance_auc(est, X, y, n_rep=5, seed=SEED) -> pd.DataFrame:
    """Drop in test AUC when one ORIGINAL variable is shuffled (comparable across models)."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, est.predict_proba(X)[:, 1])
    rows = []
    for col in CAT_COLS + NUM_COLS:
        drops = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            drops.append(base - roc_auc_score(y, est.predict_proba(Xp)[:, 1]))
        rows.append({"Variable": col, "AUC drop": float(np.mean(drops))})
    return pd.DataFrame(rows).sort_values("AUC drop", ascending=False)


def cv_cost(model: str, params: dict, X, y, threshold: float, cost_fn: float, cost_fp: float, folds: int = 5):
    """Cross-validated expected cost per applicant on the TRAINING data (mean, standard error)."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    scorer = cost_scorer(threshold, cost_fn, cost_fp)
    vals = []
    for tr_idx, va_idx in cv.split(X, y):
        est = build_estimator(model, params)
        est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        vals.append(-scorer(est, X.iloc[va_idx], y.iloc[va_idx]))
    vals = np.array(vals)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals)))


def cost_curve(y_true, proba, cost_fn, cost_fp, grid=None):
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    y = np.asarray(y_true)
    out = []
    for t in grid:
        yh = (np.asarray(proba) >= t).astype(int)
        out.append(total_cost(y, yh, cost_fn, cost_fp))
    return grid, np.array(out)
