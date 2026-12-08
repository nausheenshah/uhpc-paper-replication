# neural network helpers for the network tuning (06) and learning curves (07) notebooks
# one "config" dict describes a whole network + training setup, so each tuning step
# just changes one entry of the dict

import json

import numpy as np
import keras
from scikeras.wrappers import KerasRegressor

from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score

from protocol import load_data, paper_split, kf, RESULTS_DIR, to_json


# the paper's network, exactly (step 0)
PAPER_NN = {
    "hidden": [500, 500, 500, 500],   # 4 x dense(500, relu)
    "output_activation": "relu",      # relu output = can never predict below 0
    "scale_y": False,                 # train on raw mpa values
    "early_stopping": False,
    "patience": 25,                   # only used when early_stopping is on
    "epochs": 250,
    "batch_size": 5,
    "l2": 0.0,                        # no weight decay
    "dropout": 0.0,                   # no dropout
    "lr": 1e-3,                       # adam default
    "reduce_lr": False,               # no learning-rate scheduler
}

# seeds for repeating each step's final setting (42 first = same as the paper's code)
NN_SEEDS = [42, 1, 2]


def build_nn(hidden=(500, 500, 500, 500), output_activation="relu", l2=0.0, dropout=0.0, lr=1e-3):
    """the keras network itself"""
    reg = keras.regularizers.l2(l2) if l2 > 0 else None
    layers = [keras.Input(shape=(17,))]                       # 17 ingredients go in
    for units in hidden:
        layers.append(keras.layers.Dense(units, activation="relu", kernel_regularizer=reg))
        if dropout > 0:
            layers.append(keras.layers.Dropout(dropout))       # randomly switch off some neurons while training
    layers.append(keras.layers.Dense(1, activation=output_activation))   # 1 number comes out: strength
    model = keras.Sequential(layers)
    model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=lr))
    return model


def make_nn(cfg, seed=42):
    """config dict -> an sklearn-style model (so cross_val_score, clone etc. all work)"""
    callbacks = []
    validation_split = 0.0
    if cfg["early_stopping"]:
        # keras takes the LAST 15% of the rows as validation; our training rows are already shuffled
        validation_split = 0.15
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg["patience"], restore_best_weights=True))
    if cfg["reduce_lr"]:
        # halve the learning rate when the loss stops improving for 10 epochs
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss" if cfg["early_stopping"] else "loss", factor=0.5, patience=10))

    net = KerasRegressor(
        model=build_nn,
        model__hidden=tuple(cfg["hidden"]),
        model__output_activation=cfg["output_activation"],
        model__l2=cfg["l2"],
        model__dropout=cfg["dropout"],
        model__lr=cfg["lr"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=0,
        random_state=seed,
    )
    if cfg["scale_y"]:
        # train on (y - mean) / sd, predictions are converted back to mpa automatically
        return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())
    return net


def epochs_used(fitted):
    """how many epochs a fitted network really used (best epoch when early stopping is on)"""
    net = fitted.regressor_ if isinstance(fitted, TransformedTargetRegressor) else fitted
    hist = net.history_
    if "val_loss" in hist:
        return int(np.argmin(hist["val_loss"]) + 1)
    return len(hist["loss"])


# ---------------------------------------------------------------------------
# cv + test for one config, with a cache so finished runs are never repeated
# (handy if the kernel dies halfway through a long search)
# ---------------------------------------------------------------------------

def _cache_path(target):
    return RESULTS_DIR / f"nn_cache_{target}.json"


def _load_cache(target):
    p = _cache_path(target)
    return json.loads(p.read_text()) if p.exists() else {}


def _save_cache(target, cache):
    _cache_path(target).write_text(json.dumps(cache, indent=1))


def _cached(target, key, work):
    """return the saved result for key, or run work() and save it"""
    cache = _load_cache(target)
    if key in cache:
        return cache[key]
    out = work()
    cache = _load_cache(target)        # re-read in case it changed
    cache[key] = out
    _save_cache(target, cache)
    return out


def run_cv(cfg, target, seed=42):
    """5-fold cv on the training set for one config and one seed"""
    def work():
        Xs, y = load_data(target)
        x_train, _, y_train, _ = paper_split(Xs, y)
        cv = cross_val_score(make_nn(cfg, seed), x_train, y_train, cv=kf, scoring="r2")
        return {"cv_mean": float(cv.mean()), "cv_sd": float(cv.std())}
    return _cached(target, to_json({"cfg": cfg, "seed": seed, "part": "cv"}), work)


def run_test(cfg, target, seed=42):
    """fit on the full training set, score the test set once"""
    def work():
        Xs, y = load_data(target)
        x_train, x_test, y_train, y_test = paper_split(Xs, y)
        fitted = make_nn(cfg, seed).fit(x_train, y_train)
        return {"train_r2": float(r2_score(y_train, fitted.predict(x_train))),
                "test_r2": float(r2_score(y_test, fitted.predict(x_test))),
                "epochs_used": epochs_used(fitted)}
    return _cached(target, to_json({"cfg": cfg, "seed": seed, "part": "test"}), work)
