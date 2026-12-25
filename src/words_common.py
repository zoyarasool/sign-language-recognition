"""Shared code for the moving signs (J, Z and daily-life words): camera, landmarks, features.

A sign is a 2-second clip. From each frame we keep MediaPipe Holistic landmarks
(shoulders + both hands). Only these numbers are saved, never video.
"""
import time

import cv2
import mediapipe as mp
import numpy as np

from config import ROOT, WEBCAM_DIR

WORDS_FILE = ROOT / "words.txt"
CLIPS_DIR = WEBCAM_DIR / "words"         # my_data/words/<person>/<sign>/r<round>_<nn>.npz
CLIP_SECONDS = 2.0
STEPS = 30                              # every clip is resampled to 30 time steps
REST_Y = 1.0                            # a wrist this far below the shoulders is resting, not signing
WINDOW = "Sign Language"

mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils


def load_words():
    lines = [l.strip().lower() for l in WORDS_FILE.read_text(encoding="utf-8").splitlines()]
    return [l for l in lines if l and not l.startswith("#")]


def pretty(sign):
    return sign.replace("_", " ").upper()


def make_holistic():
    return mp_holistic.Holistic(static_image_mode=False, model_complexity=1,
                                min_detection_confidence=0.5, min_tracking_confidence=0.5)


def _array(landmarks, n, w, h):
    """n x 3 array in pixels, or all NaN when that part was not detected."""
    if landmarks is None:
        return np.full((n, 3), np.nan, np.float32)
    return np.array([[p.x * w, p.y * h, p.z * w] for p in landmarks.landmark], np.float32)


def grab(cap, holistic):
    """One camera frame: returns (frame with hands drawn, (pose, left hand, right hand))."""
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera not working. Close other apps that use the camera.")
    result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    h, w = frame.shape[:2]
    lm = (_array(result.pose_landmarks, 33, w, h),
          _array(result.left_hand_landmarks, 21, w, h),
          _array(result.right_hand_landmarks, 21, w, h))
    for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
        mp_draw.draw_landmarks(frame, hand, mp_holistic.HAND_CONNECTIONS)
    return frame, lm


def text(view, msg, pos, size=0.8, colour=(255, 255, 255)):
    cv2.putText(view, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), int(size * 2) + 4)
    cv2.putText(view, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, size, colour, int(size * 2) + 1)


def show(frame, lines, colour=(255, 255, 255)):
    """Mirror the frame, write the lines on it, return the key pressed."""
    view = cv2.flip(frame, 1)
    for i, msg in enumerate(lines):
        text(view, msg, (20, 40 + 38 * i), 0.8, colour)
    cv2.imshow(WINDOW, view)
    return cv2.waitKey(1) & 0xFF


def record_clip(cap, holistic, title, ready_seconds=1.2):
    """Get-ready pause, then 2 seconds of signing. Returns the clip, or None if q was pressed."""
    start = time.time()
    while time.time() - start < ready_seconds:
        frame, _ = grab(cap, holistic)
        if show(frame, [title, "GET READY - hands down"], (0, 255, 255)) == ord("q"):
            return None
    start, times, frames = time.time(), [], []
    while time.time() - start < CLIP_SECONDS:
        frame, lm = grab(cap, holistic)
        times.append(time.time() - start)
        frames.append(lm)
        if show(frame, [title, "SIGN NOW"], (0, 255, 0)) == ord("q"):
            return None
    return clip_to_arrays(times, frames)


def clip_to_arrays(times, frames):
    pose, left, right = (np.stack([f[i] for f in frames]) for i in range(3))
    return dict(t=np.array(times, np.float32), pose=pose, left=left, right=right)


def hand_visible(clip):
    """Fraction of frames in which at least one hand was detected."""
    return float(np.mean(~np.isnan(clip["left"][:, 0, 0]) | ~np.isnan(clip["right"][:, 0, 0])))


def clip_features(clip):
    """One clip -> STEPS x 132 numbers.

    Per hand: present flag, wrist position relative to the shoulders, and the hand shape.
    Distances are divided by shoulder width, so distance from the camera does not matter.
    """
    t, pose = clip["t"], clip["pose"]
    idx = np.abs(t[:, None] - np.linspace(t[0], t[-1], STEPS)[None]).argmin(axis=0)

    shoulders = pose[:, [11, 12], :2]
    seen = ~np.isnan(shoulders).any(axis=(1, 2))
    if seen.any():                                  # one steady reference for the whole clip
        centre = np.median(shoulders[seen].mean(axis=1), axis=0)
        width = np.median(np.linalg.norm(shoulders[seen, 0] - shoulders[seen, 1], axis=1))
    else:
        centre, width = np.array([320.0, 300.0]), 200.0
    width = max(float(width), 1.0)

    out = np.zeros((STEPS, 2 * 66), np.float32)
    for k, side in enumerate(("left", "right")):
        base = k * 66
        for row, i in enumerate(idx):
            hand = clip[side][i]
            if np.isnan(hand).any() or (hand[0, 1] - centre[1]) / width > REST_Y:
                continue
            size = max(float(np.linalg.norm(hand[9, :2] - hand[0, :2])), 1.0)
            out[row, base] = 1.0
            out[row, base + 1:base + 3] = (hand[0, :2] - centre) / width
            out[row, base + 3:base + 66] = ((hand - hand[0]) / size).ravel() * 0.5
    return out
