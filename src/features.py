"""Landmark -> feature conversion shared by training, evaluation and the live app.

Raw input: an array (n, 21, 3) of MediaPipe hand landmarks in pixel-proportional units
(x*width, y*height, z*width) so that non-square frames are not distorted.
"""
from itertools import combinations

import numpy as np

PAIRS = list(combinations(range(21), 2))
_I = np.array([p[0] for p in PAIRS])
_J = np.array([p[1] for p in PAIRS])
FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]

# Feature sets that were tried (Task 1: record of tried / dropped features)
FEATURE_SETS = ["coords", "coords+dist", "coords+dist+angles"]


def landmarks_to_array(landmark_list, w, h):
    """MediaPipe landmark list -> (21, 3) float32 array in pixel-proportional units."""
    return np.array([[l.x * w, l.y * h, l.z * w] for l in landmark_list], dtype=np.float32)


def normalize_batch(L):
    """Move the wrist to the origin and divide by the wrist->middle-finger-base distance.

    This removes hand position and hand size (distance from camera). Rotation is deliberately
    kept, because letters such as G/H and P/Q differ mainly by the direction the hand points.
    """
    L = L - L[:, 0:1, :]
    s = np.linalg.norm(L[:, 9, :], axis=1)
    s = np.where(s < 1e-6, 1.0, s)
    return L / s[:, None, None]


def distance_features(Ln):
    d = Ln[:, _I, :] - Ln[:, _J, :]
    return np.linalg.norm(d, axis=2)                      # (n, 210)


def angle_features(Ln):
    feats = []
    for f in FINGERS:
        chain = [0] + f
        for a, b, c in zip(chain, chain[1:], chain[2:]):
            v1 = Ln[:, b] - Ln[:, a]
            v2 = Ln[:, c] - Ln[:, b]
            cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
            feats.append(cos)
    return np.stack(feats, 1)                             # (n, 15)


def build_features(L_raw, feature_set):
    Ln = normalize_batch(np.asarray(L_raw, dtype=np.float32))
    parts = [Ln.reshape(len(Ln), -1)]                     # 63 normalised coordinates
    if "dist" in feature_set:
        parts.append(distance_features(Ln))
    if "angles" in feature_set:
        parts.append(angle_features(Ln))
    return np.concatenate(parts, axis=1)


def mirror(L_raw):
    M = L_raw.copy()
    M[:, :, 0] = -M[:, :, 0]
    return M


def augment(L_raw, y, rng):
    """Training-only augmentation: original + mirrored (left hand) + small rotation and jitter."""
    L_raw = np.asarray(L_raw, dtype=np.float32)
    n = len(L_raw)
    th = rng.uniform(-np.deg2rad(12), np.deg2rad(12), n)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    R = L_raw.copy()
    x = R[:, :, 0] - R[:, 0:1, 0]
    yy = R[:, :, 1] - R[:, 0:1, 1]
    R[:, :, 0] = c * x - s * yy
    R[:, :, 1] = s * x + c * yy
    hand = np.linalg.norm(L_raw[:, 9, :2] - L_raw[:, 0, :2], axis=1)
    R = R + rng.normal(0, 0.02, R.shape).astype(np.float32) * hand[:, None, None]
    L_aug = np.concatenate([L_raw, mirror(L_raw), R], axis=0)
    y_aug = np.concatenate([y, y, y], axis=0)
    return L_aug, y_aug
