"""STEP 4 - Evaluate a YOLO classification model on the SAME test sets as the landmark models.

Default: the first informal model (runs/alphabets/weights/best.pt, trained on Kaggle only).
Usage:  python src\\eval_yolo.py
        python src\\eval_yolo.py --weights runs\\alphabets_v2\\weights\\best.pt --name yolo_v2
"""
import argparse

import pandas as pd
from ultralytics import YOLO

from config import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(YOLO_WEIGHTS))
    ap.add_argument("--name", default="yolo_kaggle_only")
    args = ap.parse_args()

    man = pd.read_csv(DATA_DIR / "manifest.csv")
    tests = man[man.split.isin(["test_static", "test_webcam"])].reset_index(drop=True)
    model = YOLO(args.weights)

    preds, confs = [], []
    paths = tests["path"].tolist()
    for i in range(0, len(paths), 32):
        for r in model(paths[i:i + 32], verbose=False):
            preds.append(str(r.names[r.probs.top1]).lower())
            confs.append(float(r.probs.top1conf))
        print(f"  {min(i + 32, len(paths))}/{len(paths)}")

    out = tests[["path", "label", "source", "split"]].rename(columns={"split": "test_set"}).copy()
    out["pred"], out["conf"] = preds, confs
    out.to_csv(REPORTS_DIR / f"predictions_{args.name}.csv", index=False)
    print("Saved", REPORTS_DIR / f"predictions_{args.name}.csv")


if __name__ == "__main__":
    main()
