"""Train the moving-sign model (MLP on 30-step landmark sequences).

Test = round 2. The model for the live app is then refitted on ALL clips.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.neural_network import MLPClassifier

from config import MODELS_DIR, REPORTS_DIR, SEED
from words_common import CLIPS_DIR, STEPS, clip_features

MODEL_PATH = MODELS_DIR / "words_model.joblib"


def augment(x, rng):
    """Small random changes to one STEPS x 132 sample (training data only)."""
    speed, shift = rng.uniform(0.85, 1.15), rng.uniform(-3, 3)
    idx = np.clip(np.round((np.arange(STEPS) - STEPS / 2) * speed + STEPS / 2 + shift), 0, STEPS - 1)
    y = x[idx.astype(int)].copy()
    move, scale = rng.normal(0, 0.08, 2), rng.uniform(0.9, 1.1)
    for base in (0, 66):
        present = y[:, base:base + 1]
        y[:, base + 1:base + 3] = (y[:, base + 1:base + 3] * scale + move) * present
        y[:, base + 3:base + 66] += rng.normal(0, 0.01, (STEPS, 63)) * present
    return y.astype(np.float32)


def load(clips_dir):
    rows = [(p.parts[-3], p.parts[-2], int(p.stem[1:].split("_")[0]), clip_features(dict(np.load(p))))
            for p in sorted(clips_dir.glob("*/*/r*.npz"))]
    if not rows:
        return None
    persons, signs, rounds, x = zip(*rows)
    return np.array(persons), np.array(signs), np.array(rounds), np.stack(x)


def fit(x, y, copies=4):
    rng = np.random.default_rng(SEED)
    xa = np.stack([v for s in x for v in [s] + [augment(s, rng) for _ in range(copies)]])
    ya = np.repeat(y, copies + 1)
    model = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=0.01, batch_size=64,
                          max_iter=200, random_state=SEED)
    return model.fit(xa.reshape(len(xa), -1), ya)


def train(clips_dir=CLIPS_DIR, model_path=MODEL_PATH, reports_dir=REPORTS_DIR):
    data = load(clips_dir)
    if data is None or len(set(data[1])) < 2:
        print("Record at least 2 different signs first.")
        return
    persons, signs, rounds, x = data
    print(f"Training on {len(signs)} clips, {len(set(signs))} signs, signers: {sorted(set(persons))}")

    test = rounds == 2
    if test.any() and len(set(signs[~test])) > 1:
        model = fit(x[~test], signs[~test])
        pred = model.predict(x[test].reshape(int(test.sum()), -1))
        true = signs[test]
        correct = pred == true
        rng = np.random.default_rng(SEED)
        low, high = np.percentile([rng.choice(correct, len(correct)).mean() for _ in range(2000)],
                                  [2.5, 97.5])
        values, counts = np.unique(signs[~test], return_counts=True)
        lines = [f"train clips: {int((~test).sum())}   test clips: {int(test.sum())}",
                 f"test accuracy : {correct.mean():.3f}   (95% CI {low:.3f} - {high:.3f})",
                 f"test macro-F1 : {f1_score(true, pred, average='macro', zero_division=0):.3f}",
                 f"majority baseline accuracy : {np.mean(true == values[counts.argmax()]):.3f}"]
        lines += [f"accuracy for signer {p}: {correct[persons[test] == p].mean():.3f}"
                  for p in sorted(set(persons[test]))]
        print("\n".join(lines))

        reports_dir.mkdir(parents=True, exist_ok=True)
        labels = sorted(set(signs))
        report = classification_report(true, pred, labels=labels, zero_division=0)
        (reports_dir / "words_results.txt").write_text("\n".join(lines) + "\n\n" + report, encoding="utf-8")
        pd.DataFrame(dict(person=persons[test], true=true, pred=pred)).to_csv(
            reports_dir / "words_predictions.csv", index=False)
        fig, ax = plt.subplots(figsize=(10, 9))
        ConfusionMatrixDisplay.from_predictions(true, pred, labels=labels, normalize="true",
                                                include_values=False, xticks_rotation=90,
                                                cmap="Blues", ax=ax)
        ax.set_title("Moving signs - test round")
        fig.tight_layout()
        fig.savefig(reports_dir / "words_confusion_matrix.png", dpi=150)
        plt.close(fig)
    else:
        print("No round 2 clips yet, so no test score. The model is still trained.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fit(x, signs)}, model_path)
    print("Model saved. You can open Live now.")


if __name__ == "__main__":
    train()
