"""LIVE DEMO - shows the predicted ASL letter on the webcam. No fixed box: the hand can be anywhere.

Run:  python src\\live_app.py          (press q or ESC to quit)
How it works: MediaPipe finds the hand -> 21 landmarks -> features -> trained classifier.
The big letter is the "stable" prediction (majority of the last 7 frames) so it does not flicker.
"""
import argparse
import time
from collections import Counter, deque

import cv2

from live_common import load_bundle, make_hands, mp_draw, mp_hands, open_camera, predict_hand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="path to a .joblib model (default: best_landmark_model)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--min-conf", type=float, default=0.5)
    args = ap.parse_args()

    bundle = load_bundle(args.model)
    hands = make_hands()
    cap = open_camera(args.camera)
    history = deque(maxlen=7)
    fps, prev = 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera not working")
            break
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))   # un-mirrored frame, same as training data

        top3 = []
        if res.multi_hand_landmarks:
            hl = res.multi_hand_landmarks[0]
            top3 = predict_hand(bundle, hl, w, h)
            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
            history.append(top3[0][0] if top3[0][1] >= args.min_conf else None)
        else:
            history.append(None)

        votes = Counter(x for x in history if x)
        stable = None
        if votes:
            letter, count = votes.most_common(1)[0]
            if count >= 4:
                stable = letter

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now

        view = cv2.flip(frame, 1)                      # mirror only for display, text drawn after flipping
        if stable:
            cv2.putText(view, stable.upper(), (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 4.5, (0, 255, 0), 10)
        else:
            msg = "No hand" if not res.multi_hand_landmarks else "..."
            cv2.putText(view, msg, (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
        if top3:
            line = "  ".join(f"{l.upper()} {p * 100:.0f}%" for l, p in top3)
            cv2.putText(view, line, (30, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(view, f"{fps:.0f} FPS   q = quit", (30, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("ASL Alphabet - Live", view)

        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
