"""Live system: static letters (automatic) and moving signs (press SPACE), in one window.

m = switch LETTERS <-> WORDS    SPACE = make a word sign    q = back to the menu
"""
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

from live_common import load_bundle, make_hands, mp_draw, mp_hands, open_camera, predict_hand
from train_words import MODEL_PATH
from words_common import (WINDOW, clip_features, grab, make_holistic, pretty, record_clip, text)

MIN_CONF = 0.5


def live():
    letters = load_bundle()
    words = joblib.load(MODEL_PATH)["model"] if MODEL_PATH.exists() else None
    hands, holistic = make_hands(), make_holistic()
    cap = open_camera()
    mode, history, answer = "LETTERS", deque(maxlen=7), []

    while True:
        if mode == "LETTERS":
            ok, frame = cap.read()
            if not ok:
                print("Camera not working")
                break
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            letter = None
            if res.multi_hand_landmarks:
                hl = res.multi_hand_landmarks[0]
                h, w = frame.shape[:2]
                best, prob = predict_hand(letters, hl, w, h)[0]
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                letter = best if prob >= MIN_CONF else None
            history.append(letter)
            view = cv2.flip(frame, 1)
            votes = Counter(x for x in history if x)
            if votes and votes.most_common(1)[0][1] >= 4:
                text(view, votes.most_common(1)[0][0].upper(), (30, 170), 4.0, (0, 255, 0))
        else:
            frame, _ = grab(cap, holistic)
            view = cv2.flip(frame, 1)
            if not answer:
                text(view, "SPACE = make a sign", (30, 90), 1.0)
            else:
                best, prob = answer[0]
                sure = prob >= MIN_CONF
                label = "NO HAND SEEN" if best is None else pretty(best) if sure else "NOT SURE"
                text(view, label, (30, 130), 1.8, (0, 255, 0) if sure else (0, 0, 255))
                if best is not None:
                    line = "  ".join(f"{pretty(s)} {p * 100:.0f}%" for s, p in answer)
                    text(view, line, (20, view.shape[0] - 60), 0.6)

        text(view, f"MODE: {mode}", (30, 35), 0.8, (0, 255, 255))
        text(view, "m = letters/words   q = menu", (20, view.shape[0] - 20), 0.6)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            if words is None:
                print("No words model yet: record signs, then choose Train.")
                continue
            mode, answer = ("WORDS" if mode == "LETTERS" else "LETTERS"), []
            history.clear()
        if key == ord(" ") and mode == "WORDS":
            clip = record_clip(cap, holistic, "Your turn", ready_seconds=1.0)
            if clip is None:
                break
            x = clip_features(clip)
            if np.all(x[:, [0, 66]] == 0):
                answer = [(None, 0.0)]
            else:
                proba = words.predict_proba(x.reshape(1, -1))[0]
                answer = [(words.classes_[i], proba[i]) for i in np.argsort(proba)[::-1][:3]]

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    holistic.close()


if __name__ == "__main__":
    live()
