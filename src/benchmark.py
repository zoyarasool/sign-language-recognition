"""STEP 5 - Speed test (ms per frame / FPS) of the landmark pipeline and the YOLO classifier on this CPU.

Success criterion from Assignment 3: at least 20 FPS (50 ms per frame) on a normal laptop.
Webcam crops are placed on a 640x480 canvas so MediaPipe sees a realistic full frame.
Output: reports/latency.csv
"""
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from ultralytics import YOLO

from config import *
from features import build_features, landmarks_to_array

N, WARMUP = 150, 5


def to_frame(img):
    canvas = np.zeros((480, 640, 3), np.uint8)
    h, w = img.shape[:2]
    canvas[80:80 + min(h, 400), 320:320 + min(w, 320)] = img[:400, :320]
    return canvas


def main():
    man = pd.read_csv(DATA_DIR / "manifest.csv")
    sub = man[man.split == "test_webcam"]
    sub = sub.sample(n=min(N, len(sub)), random_state=SEED)
    imgs = [cv2.imread(p) for p in sub["path"]]
    frames = [to_frame(i) for i in imgs if i is not None]

    bundle = joblib.load(MODELS_DIR / "best_landmark_model.joblib")
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=1,
                                     min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def landmark_pipeline(frame):
        H, W = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            L = landmarks_to_array(res.multi_hand_landmarks[0].landmark, W, H)[None]
            bundle["model"].predict_proba(build_features(L, bundle["feature_set"]))

    yolo = YOLO(YOLO_WEIGHTS)
    rows = []
    for name, fn, inputs in (("mediapipe_landmarks+" + bundle["name"], landmark_pipeline, frames),
                             ("yolov8n-cls", lambda im: yolo(im, verbose=False), imgs)):
        for x in inputs[:WARMUP]:
            fn(x)
        times = []
        for x in inputs:
            t = time.perf_counter()
            fn(x)
            times.append((time.perf_counter() - t) * 1000)
        ms = float(np.mean(times))
        rows.append(dict(pipeline=name, frames=len(times), ms_per_frame=round(ms, 1), fps=round(1000 / ms, 1)))
    hands.close()

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "latency.csv", index=False)
    print(out.to_string(index=False))
    print("\nTarget: >= 20 FPS (<= 50 ms per frame). Saved", REPORTS_DIR / "latency.csv")


if __name__ == "__main__":
    main()
