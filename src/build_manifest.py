"""STEP 1 - Build the data manifest and the leakage-safe train / test split.

Split strategy (no data leakage):
  * Kaggle images are split by PERSON (hand id): hand5 = static test set, hands 1-4 = training pool.
  * Webcam images are split by CAPTURE SESSION (not by image!). Images in one session are taken
    ~0.15 s apart, so they are almost duplicates; a random split would leak. For every letter the
    LAST session is the webcam test set, all earlier sessions go to the training pool.
  * Letters with only one session (e.g. y) have no webcam test images; they are used for training only.
Model tuning uses GroupKFold cross-validation inside the training pool, so the test sets stay untouched.

Output: data/manifest.csv
"""
import re

import pandas as pd

from config import *


def kaggle_rows():
    rows = []
    for letter in LETTERS:
        for f in sorted((KAGGLE_DIR / letter).glob("*")):
            if f.suffix.lower() not in IMG_EXT:
                continue
            m = re.match(r"(hand\d+)_", f.name)
            hand = m.group(1) if m else "handX"
            rows.append(dict(path=str(f), label=letter, source="kaggle",
                             group=f"kaggle_{hand}",
                             split="test_static" if hand == TEST_HAND else "train"))
    return rows


def webcam_rows():
    rows, info = [], []
    for letter in LETTERS:
        d = WEBCAM_DIR / letter
        if not d.is_dir():
            continue
        files = []
        for f in d.glob("*"):
            m = re.search(r"_(\d+)\.\w+$", f.name)
            if f.suffix.lower() in IMG_EXT and m:
                files.append((int(m.group(1)), f))
        files.sort()
        sessions, last = [], None
        for ts, f in files:
            if last is None or ts - last > SESSION_GAP_MS:
                sessions.append([])
            sessions[-1].append(f)
            last = ts
        n = len(sessions)
        for i, s in enumerate(sessions):
            split = "test_webcam" if (n >= 2 and i == n - 1) else "train"
            info.append(dict(letter=letter, session=i + 1, images=len(s), split=split))
            for f in s:
                rows.append(dict(path=str(f), label=letter, source="webcam",
                                 group=f"webcam_{letter}_s{i + 1}", split=split))
    return rows, info


def main():
    rows = kaggle_rows()
    w_rows, info = webcam_rows()
    rows += w_rows
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "manifest.csv", index=False)
    pd.DataFrame(info).to_csv(REPORTS_DIR / "webcam_sessions.csv", index=False)

    print("Images per source / split:")
    print(df.groupby(["source", "split"]).size().unstack(fill_value=0))
    print("\nWebcam sessions per letter (images):")
    for letter in LETTERS:
        s = [f"{r['images']}({r['split']})" for r in info if r["letter"] == letter]
        print(f"  {letter}: {', '.join(s) if s else 'NO WEBCAM DATA'}")
    print("\nSaved:", DATA_DIR / "manifest.csv")


if __name__ == "__main__":
    main()
