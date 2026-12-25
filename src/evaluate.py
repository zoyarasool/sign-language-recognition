"""STEP 6 - Build the results table, domain-shift table, confusion matrix, error analysis and figures.

Reads reports/predictions_*.csv (one file per model) and writes to reports/:
  results_table.csv / results_table.md      all models in one table (+ domain shift)
  confusion_matrix_<model>.png              normalised confusion matrix on the webcam test set
  per_class_f1_<model>.png, domain_shift.png, failure_examples_<model>.png, top_confusions_<model>.csv
"""
import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from config import *

TEST_SETS = (("test_static", "static"), ("test_webcam", "webcam"))


def load_predictions():
    return {f.stem.replace("predictions_", ""): pd.read_csv(f)
            for f in sorted(REPORTS_DIR.glob("predictions_*.csv"))}


def score(df):
    labels = sorted(set(df["label"]))      # letters that really occur in this test set
    return (len(df), accuracy_score(df["label"], df["pred"]),
            f1_score(df["label"], df["pred"], labels=labels, average="macro", zero_division=0))


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def error_analysis(name, sub):
    y, p = sub["label"].to_numpy(), sub["pred"].to_numpy()
    labels = LETTERS + sorted(set(p) - set(LETTERS))
    cm = confusion_matrix(y, p, labels=labels)[:len(LETTERS)]
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), [l.upper() for l in labels], fontsize=8)
    ax.set_yticks(range(len(LETTERS)), [l.upper() for l in LETTERS], fontsize=8)
    ax.set_xlabel("Predicted (NONE = no hand found)")
    ax.set_ylabel("True letter")
    ax.set_title(f"Confusion matrix (row-normalised) - {name} - webcam test set")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"confusion_matrix_{name}.png", dpi=150)
    plt.close(fig)

    pairs = [(LETTERS[i], labels[j], int(cm[i, j])) for i in range(len(LETTERS))
             for j in range(len(labels)) if labels[j] != LETTERS[i] and cm[i, j] > 0]
    top = pd.DataFrame(sorted(pairs, key=lambda t: -t[2])[:15], columns=["true", "predicted_as", "count"])
    top.to_csv(REPORTS_DIR / f"top_confusions_{name}.csv", index=False)

    present = sorted(set(y))
    f1s = f1_score(y, p, labels=present, average=None, zero_division=0)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar([l.upper() for l in present], f1s, color="#3b7ea1")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title(f"Per-letter F1 - {name} - webcam test set")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"per_class_f1_{name}.png", dpi=150)
    plt.close(fig)

    wrong = sub[sub["label"] != sub["pred"]]
    if len(wrong):
        pick = wrong.sample(n=min(12, len(wrong)), random_state=SEED)
        fig, axes = plt.subplots(3, 4, figsize=(10, 8))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, r in zip(axes.ravel(), pick.itertuples()):
            img = cv2.imread(r.path)
            if img is not None:
                ax.imshow(img[:, :, ::-1])
            ax.set_title(f"true {r.label.upper()} -> {str(r.pred).upper()} ({r.conf:.2f})", fontsize=9)
        fig.suptitle(f"Failure examples - {name}")
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / f"failure_examples_{name}.png", dpi=130)
        plt.close(fig)
    return top


def main():
    preds = load_predictions()
    if not preds:
        print("No predictions found. Run train_models.py first.")
        return

    scores = {(m, ts): score(df[df.test_set == ts]) for m, df in preds.items()
              for ts, _ in TEST_SETS if (df.test_set == ts).any()}
    rows = []
    for m in preds:
        r = {"model": m}
        for ts, short in TEST_SETS:
            if (m, ts) in scores:
                n, acc, f1 = scores[(m, ts)]
                r.update({f"{short}_n": n, f"{short}_acc": round(acc, 4), f"{short}_f1": round(f1, 4)})
        if (m, "test_static") in scores and (m, "test_webcam") in scores:
            r["f1_drop_static_to_webcam"] = round(scores[(m, "test_static")][2] - scores[(m, "test_webcam")][2], 4)
        rows.append(r)
    table = pd.DataFrame(rows).sort_values("webcam_f1", ascending=False)
    table.to_csv(REPORTS_DIR / "results_table.csv", index=False)
    md = to_markdown(table)
    lat = REPORTS_DIR / "latency.csv"
    if lat.exists():
        md += "\n\nSpeed on this CPU:\n\n" + to_markdown(pd.read_csv(lat))
    (REPORTS_DIR / "results_table.md").write_text(md, encoding="utf-8")
    print(md)

    # domain-shift chart (static vs webcam F1)
    plot = table.dropna(subset=["static_f1", "webcam_f1"])
    if len(plot):
        x = np.arange(len(plot))
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(x - 0.2, plot["static_f1"], 0.4, label="Kaggle test (new hand)")
        ax.bar(x + 0.2, plot["webcam_f1"], 0.4, label="Webcam test (new sessions)")
        ax.set_xticks(x, plot["model"], rotation=20)
        ax.set_ylabel("Macro F1")
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.set_title("Domain shift: static vs webcam test data")
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "domain_shift.png", dpi=150)
        plt.close(fig)

    # error analysis for every real model (not the majority baseline)
    for m, df in preds.items():
        if m == "majority":
            continue
        sub = df[df.test_set == "test_webcam"]
        if len(sub):
            top = error_analysis(m, sub)
            print(f"\nTop confusions for {m} (webcam test):")
            print(top.head(8).to_string(index=False) if len(top) else "  no errors")
    print("\nFigures and tables saved in", REPORTS_DIR)


if __name__ == "__main__":
    main()
