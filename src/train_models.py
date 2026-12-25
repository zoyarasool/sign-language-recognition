"""STEP 3 - Feature selection, tuning (grouped cross-validation), final training, test predictions.

Models (all use MediaPipe landmark features):
  majority  - baseline 1: always predicts the most frequent letter
  lr        - baseline 2: Logistic Regression (simple linear model)
  rf        - candidate:  Random Forest
  mlp       - candidate:  small neural network (MLP)
The test sets are only used once, after tuning, to write reports/predictions_<model>.csv.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import *
from features import FEATURE_SETS, augment, build_features

COLS = [f"c{i}" for i in range(63)]


def arr(df):
    return df[COLS].to_numpy(dtype=np.float32).reshape(-1, 21, 3)


def cv_score(factory, L, y, groups, fs):
    """Mean macro-F1 over GroupKFold; whole sessions / hands are held out, augmentation only on train folds."""
    scores = []
    for tr, va in GroupKFold(n_splits=5).split(L, y, groups):
        rng = np.random.default_rng(SEED)
        La, ya = augment(L[tr], y[tr], rng)
        m = factory()
        m.fit(build_features(La, fs), ya)
        pred = m.predict(build_features(L[va], fs))
        scores.append(f1_score(y[va], pred, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def fit_final(factory, L, y, fs):
    La, ya = augment(L, y, np.random.default_rng(SEED))
    m = factory()
    m.fit(build_features(La, fs), ya)
    return m


def predict_rows(model, fs, df):
    """Predict every row of df; images without a detected hand get the prediction 'none' (= wrong)."""
    pred = np.array(["none"] * len(df), dtype=object)
    conf = np.zeros(len(df))
    det = df["detected"].to_numpy(dtype=bool)
    if det.any():
        p = model.predict_proba(build_features(arr(df[det]), fs))
        pred[det] = np.asarray(model.classes_)[p.argmax(1)]
        conf[det] = p.max(1)
    out = df[["path", "label", "source", "split"]].rename(columns={"split": "test_set"}).copy()
    out["pred"] = pred
    out["conf"] = conf
    return out


def factories():
    grid = {"majority": [("-", lambda: DummyClassifier(strategy="most_frequent"))], "lr": [], "rf": [], "mlp": []}
    for C in (0.1, 1, 10):
        grid["lr"].append((f"C={C}", lambda C=C: make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=1000))))
    for n in (200, 400):
        for d in (None, 20):
            grid["rf"].append((f"n_estimators={n}, max_depth={d}", lambda n=n, d=d: RandomForestClassifier(
                n_estimators=n, max_depth=d, n_jobs=-1, random_state=SEED)))
    for a in (1e-4, 1e-2):
        grid["mlp"].append((f"hidden=(128,64), alpha={a}", lambda a=a: make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=a, max_iter=400,
                                            random_state=SEED))))
    return grid


def main():
    df = pd.read_csv(DATA_DIR / "landmarks.csv")
    pool = df[(df.split == "train") & (df.detected == 1)].reset_index(drop=True)
    L, y, groups = arr(pool), pool["label"].to_numpy(), pool["group"].to_numpy()
    print(f"Training pool: {len(pool)} images, {len(set(groups))} groups (hands / sessions)\n")

    # ---- 1. feature selection (record of every feature set tried) ----
    print("== Feature selection (Random Forest, 5-fold grouped CV, macro-F1) ==")
    rf_fast = lambda: RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=SEED)
    rows = []
    for fs in FEATURE_SETS:
        t = time.time()
        mean, std = cv_score(rf_fast, L, y, groups, fs)
        n_feat = build_features(L[:2], fs).shape[1]
        rows.append(dict(feature_set=fs, n_features=n_feat, cv_macro_f1=mean, cv_std=std))
        print(f"  {fs:22s} {n_feat:4d} features  F1 = {mean:.4f} +- {std:.4f}   ({time.time() - t:.0f}s)")
    fsel = pd.DataFrame(rows)
    fsel.to_csv(REPORTS_DIR / "feature_selection.csv", index=False)
    best_fs = fsel.sort_values("cv_macro_f1", ascending=False).iloc[0]["feature_set"]
    print(f"  -> chosen feature set: {best_fs}\n")

    # ---- 2. tuning with grouped cross-validation ----
    print("== Hyper-parameter tuning (grouped 5-fold CV) ==")
    cv_rows, best = [], {}
    for name, options in factories().items():
        for params, factory in options:
            t = time.time()
            mean, std = cv_score(factory, L, y, groups, best_fs)
            cv_rows.append(dict(model=name, params=params, cv_macro_f1=mean, cv_std=std))
            print(f"  {name:9s} {params:38s} F1 = {mean:.4f} +- {std:.4f}  ({time.time() - t:.0f}s)")
            if name not in best or mean > best[name][0]:
                best[name] = (mean, params, factory)
    pd.DataFrame(cv_rows).to_csv(REPORTS_DIR / "cv_results.csv", index=False)

    # ---- 3. final training + one-time test predictions ----
    print("\n== Final training and test predictions ==")
    tests = df[df.split.isin(["test_static", "test_webcam"])].reset_index(drop=True)
    for name, (mean, params, factory) in best.items():
        model = fit_final(factory, L, y, best_fs)
        predict_rows(model, best_fs, tests).to_csv(REPORTS_DIR / f"predictions_{name}.csv", index=False)
        joblib.dump({"model": model, "feature_set": best_fs, "name": name, "params": params,
                     "classes": [str(c) for c in model.classes_]}, MODELS_DIR / f"{name}.joblib")
        print(f"  {name:9s} trained with {params}  (CV F1 {mean:.4f})")

    candidates = {k: v for k, v in best.items() if k != "majority"}
    winner = max(candidates, key=lambda k: candidates[k][0])
    joblib.dump(joblib.load(MODELS_DIR / f"{winner}.joblib"), MODELS_DIR / "best_landmark_model.joblib")
    json.dump({"best_model_by_cv": winner, "feature_set": best_fs,
               "cv_macro_f1": candidates[winner][0], "params": candidates[winner][1]},
              open(REPORTS_DIR / "model_selection.json", "w"), indent=2)
    print(f"\nBest model chosen by cross-validation (not by the test set): {winner}")
    print("Saved models/best_landmark_model.joblib - the live app uses it.")
    print("Next: python src\\eval_yolo.py, then python src\\evaluate.py")


if __name__ == "__main__":
    main()
