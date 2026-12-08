# shared setup for all my additions: same data, split, cv and scoring for every model
# every notebook imports from here, so every model is set up and scored the same way

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (train_test_split, KFold, cross_val_score,
                                     GridSearchCV, RandomizedSearchCV)
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

from catboost import CatBoostRegressor


# folders (worked out from where this file lives, so it works from any notebook)
ROOT = Path(__file__).resolve().parents[2]            # uhpc-paper-replication/
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "my_additions" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FILES = {"CS": "uhpc_compressive_strength_1.csv",
         "FS": "uhpc_flexural_strength_1.csv"}

# the 17 inputs, in file order
FEATURES = ["C", "SF", "QP", "FA", "SL", "MK", "S", "QS", "W", "SP",
            "Age", "L", "D", "BV", "PPV", "GV", "SSV"]

# 5-fold cv, used on the training set only
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# seeds for the 10 repeat splits
REPEAT_SEEDS = list(range(10))


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_data(target):
    """load one dataset and scale it like the authors. target is "CS" or "FS".
    returns the scaled inputs Xs and the target y (scaler fitted on all rows, as in the paper)."""
    df = pd.read_csv(DATA_DIR / FILES[target], encoding="utf-8-sig")
    assert df.columns[0] == "C", "first column should be C (byte-order mark problem)"
    X = df[FEATURES].values
    y = df[target].values
    Xs = StandardScaler().fit_transform(X)
    return Xs, y


def paper_split(Xs, y):
    """the paper's 80/20 split"""
    return train_test_split(Xs, y, test_size=0.2, random_state=42)


# ---------------------------------------------------------------------------
# the baseline to beat
# ---------------------------------------------------------------------------

def catboost_paper(target):
    """catboost with the paper's settings"""
    if target == "CS":
        return CatBoostRegressor(depth=5, iterations=800, learning_rate=0.2,
                                 verbose=0, allow_writing_files=False)
    return CatBoostRegressor(depth=4, iterations=1000, learning_rate=0.05,
                             verbose=0, allow_writing_files=False)


# ---------------------------------------------------------------------------
# tuning (only ever looks at the training set)
# ---------------------------------------------------------------------------

def tune(model, grid, target, n_iter=None, n_jobs=-1):
    """pick settings with 5-fold cv on the training set only. the test set is never touched here.
    n_iter=None -> try every combination (GridSearchCV)
    n_iter=30   -> try 30 random combinations (RandomizedSearchCV)
    returns (best settings, cv r2 of those settings)"""
    Xs, y = load_data(target)
    x_train, _, y_train, _ = paper_split(Xs, y)      # "_" = the test part, thrown away on purpose

    if n_iter is None:
        search = GridSearchCV(model, grid, cv=kf, scoring="r2", n_jobs=n_jobs)
    else:
        search = RandomizedSearchCV(model, grid, n_iter=n_iter, cv=kf, scoring="r2",
                                    n_jobs=n_jobs, random_state=0)
    search.fit(x_train, y_train)
    return search.best_params_, search.best_score_


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def score_paper_split(model, target):
    """cv on the training set, fit on the full training set, test once.
    returns a dict with cv mean/sd, train r2, test r2, rmse, mae."""
    Xs, y = load_data(target)
    x_train, x_test, y_train, y_test = paper_split(Xs, y)

    cv = cross_val_score(clone(model), x_train, y_train, cv=kf, scoring="r2")

    fitted = clone(model).fit(x_train, y_train)
    pred_train = fitted.predict(x_train)
    pred_test = fitted.predict(x_test)

    return {"CV_R2": cv.mean(),
            "CV_sd": cv.std(),
            "Train_R2": r2_score(y_train, pred_train),
            "Test_R2": r2_score(y_test, pred_test),
            "Test_RMSE": root_mean_squared_error(y_test, pred_test),
            "Test_MAE": mean_absolute_error(y_test, pred_test)}


def repeat_splits(model, target):
    """10 repeat splits: same settings, retrained on each new 80/20 split.
    returns the 10 test r2 values."""
    Xs, y = load_data(target)
    idx = np.arange(len(y))
    scores = []
    for s in REPEAT_SEEDS:
        tr, te = train_test_split(idx, test_size=0.2, random_state=s)
        fitted = clone(model).fit(Xs[tr], y[tr])
        scores.append(r2_score(y[te], fitted.predict(Xs[te])))
    return np.array(scores)


def catboost_repeat(target, recompute=False):
    """catboost on the 10 repeat splits. saved once to csv and reused,
    so every model is compared against exactly the same numbers."""
    path = RESULTS_DIR / f"catboost_10splits_{target}.csv"
    if path.exists() and not recompute:
        return pd.read_csv(path)["Test_R2"].values
    scores = repeat_splits(catboost_paper(target), target)
    pd.DataFrame({"seed": REPEAT_SEEDS, "Test_R2": scores}).to_csv(path, index=False)
    return scores


# ---------------------------------------------------------------------------
# one full results-table row
# ---------------------------------------------------------------------------

def to_json(obj):
    """json text that also copes with numpy numbers (np.int64 etc.) and tuples"""
    return json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def slug(name):
    """turn a model name into a safe file name, e.g. "Poly2 + Ridge" -> "poly2_ridge" """
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def full_row(name, model, target, params=None):
    """everything the results table needs for one model:
    cv, train, test, 10-split mean and sd, and wins vs catboost.
    saves the row and the 10 split scores to csv and returns the row."""
    print(f"[{target}] {name}: paper split ...")
    row = {"model": name, "target": target}
    row.update(score_paper_split(model, target))

    print(f"[{target}] {name}: 10 repeat splits ...")
    splits = repeat_splits(model, target)
    cat = catboost_repeat(target)

    row["Split10_mean"] = splits.mean()
    row["Split10_sd"] = splits.std()
    row["Wins_vs_CatBoost"] = int((splits > cat).sum())
    row["Train_Test_gap"] = row["Train_R2"] - row["Test_R2"]
    row["params"] = to_json(params) if params is not None else ""

    # save
    out = RESULTS_DIR / target
    out.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(out / f"{slug(name)}.csv", index=False)
    pd.DataFrame({"seed": REPEAT_SEEDS, "Test_R2": splits, "CatBoost_R2": cat}).to_csv(
        out / f"{slug(name)}_splits.csv", index=False)
    return row


def show_rows(rows):
    """rows (list of dicts) -> neat table, best test r2 first"""
    cols = ["model", "CV_R2", "CV_sd", "Train_R2", "Test_R2", "Test_RMSE", "Test_MAE",
            "Split10_mean", "Split10_sd", "Wins_vs_CatBoost", "Train_Test_gap"]
    return pd.DataFrame(rows)[cols].sort_values("Test_R2", ascending=False).round(4)


# ---------------------------------------------------------------------------
# best settings, so later notebooks (learning curves) can reuse them
# ---------------------------------------------------------------------------

PARAMS_FILE = RESULTS_DIR / "best_params.json"


def save_params(key, params):
    """store the chosen settings under a key like "RF_CS" """
    allp = json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
    allp[key] = json.loads(to_json(params))
    PARAMS_FILE.write_text(json.dumps(allp, indent=2))


def load_params(key):
    return json.loads(PARAMS_FILE.read_text())[key]
