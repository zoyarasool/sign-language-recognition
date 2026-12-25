"""STEP 2 - Run MediaPipe Hands on every image in the manifest and save the 21 landmarks.

Output: data/landmarks.csv (63 numbers per image: c0..c62) and reports/detection_rates.csv
Images where MediaPipe finds no hand are kept in the file with detected=0 (they count as errors
at test time, so the system-level accuracy is honest).
"""
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from config import *
from features import landmarks_to_array


def main():
    man = pd.read_csv(DATA_DIR / "manifest.csv")
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                     model_complexity=1, min_detection_confidence=0.2)
    flat = np.full((len(man), 63), np.nan, dtype=np.float32)
    detected = np.zeros(len(man), dtype=int)

    for i, path in enumerate(man["path"]):
        img = cv2.imread(path)
        if img is not None:
            for frac in PAD_FRACS:          # retry with more border when the hand fills the whole image
                pad = int(frac * max(img.shape[:2]))
                big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                H, W = big.shape[:2]
                res = hands.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
                if res.multi_hand_landmarks:
                    flat[i] = landmarks_to_array(res.multi_hand_landmarks[0].landmark, W, H).reshape(-1)
                    detected[i] = 1
                    break
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(man)} images done")
    hands.close()

    out = man.copy()
    out["detected"] = detected
    for k in range(63):
        out[f"c{k}"] = flat[:, k]
    out.to_csv(DATA_DIR / "landmarks.csv", index=False)

    rate = out.groupby(["source", "split"])["detected"].agg(["mean", "sum", "count"]).reset_index()
    rate.columns = ["source", "split", "detection_rate", "detected", "images"]
    rate.to_csv(REPORTS_DIR / "detection_rates.csv", index=False)
    print("\nHand detection rate:")
    print(rate.to_string(index=False))
    print("\nPer-letter misses (letters with most undetected images):")
    miss = out[out.detected == 0].groupby("label").size().sort_values(ascending=False).head(10)
    print(miss.to_string() if len(miss) else "  none")
    print("\nSaved:", DATA_DIR / "landmarks.csv")


if __name__ == "__main__":
    main()
