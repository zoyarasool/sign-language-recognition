"""Helpers shared by live_app.py and live_test.py."""
import cv2
import joblib
import mediapipe as mp
import numpy as np

from config import MODELS_DIR
from features import build_features, landmarks_to_array

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def load_bundle(path=None):
    return joblib.load(path or MODELS_DIR / "best_landmark_model.joblib")


def open_camera(index=0):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def make_hands():
    return mp_hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=1,
                          min_detection_confidence=0.5, min_tracking_confidence=0.5)


def predict_hand(bundle, hand_landmarks, w, h, top=3):
    """Returns [(letter, probability), ...] best first."""
    L = landmarks_to_array(hand_landmarks.landmark, w, h)[None]
    proba = bundle["model"].predict_proba(build_features(L, bundle["feature_set"]))[0]
    order = np.argsort(proba)[::-1][:top]
    classes = bundle["classes"]
    return [(classes[i], float(proba[i])) for i in order]
