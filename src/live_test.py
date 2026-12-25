"""LIVE ACCURACY TEST - measures the real accuracy on the live camera, letter by letter.

Run:  python src\\live_test.py --person zoya --condition daylight
      python src\\live_test.py --person sister --condition room_light
      python src\\live_test.py --summary            (prints the table of all saved live tests)

How to use: show a letter with your hand, press that letter key on the keyboard. After 2 seconds
the script checks 60 camera frames. A frame is correct only if the prediction equals the letter;
frames with no hand found count as WRONG. Press ESC when you are done. Results are appended to
reports/live_test_results.csv (use them in the report as the live / domain-shift evidence).
"""
import argparse
import time
from datetime import datetime

import cv2
import pandas as pd

from config import LETTERS, REPORTS_DIR
from live_common import load_bundle, make_hands, mp_draw, mp_hands, open_camera, predict_hand

CSV = REPORTS_DIR / "live_test_results.csv"


def summary():
    if not CSV.exists():
        print("No live test results yet.")
        return
    df = pd.read_csv(CSV)
    for keys in (["condition", "person"], ["condition"], []):
        g = df.groupby(keys) if keys else [("ALL", df)]
        print("\n== by", keys or "all", "==")
        for k, d in g:
            print(f"{str(k):35s} letters tested: {d.letter.nunique():2d}   frames: {int(d.frames.sum()):5d}   "
                  f"frame accuracy: {100 * d.correct.sum() / d.frames.sum():.1f}%")
    worst = df.groupby("letter").apply(lambda d: 100 * d.correct.sum() / d.frames.sum())
    print("\nLowest letters:", ", ".join(f"{l.upper()} {a:.0f}%" for l, a in worst.sort_values().head(5).items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", default="unknown")
    ap.add_argument("--condition", default="unspecified", help="e.g. daylight / room_light")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary()
        return

    bundle = load_bundle()
    hands = make_hands()
    cap = open_camera(args.camera)

    rows, active, start, n, correct, no_hand, wrong_as = [], None, 0.0, 0, 0, 0, {}
    last_msg = "Press a letter key (a-y, no j) to test it. ESC = finish"

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera not working")
            break
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pred, conf = None, 0.0
        if res.multi_hand_landmarks:
            hl = res.multi_hand_landmarks[0]
            pred, conf = predict_hand(bundle, hl, w, h, top=1)[0]
            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if active is None and 97 <= key <= 122 and chr(key) in LETTERS:
            active, start, n, correct, no_hand, wrong_as = chr(key), time.time(), 0, 0, 0, {}

        if active is not None:
            if time.time() - start < 2.0:
                msg = f"Get ready: show {active.upper()}"
            else:
                n += 1
                if pred is None:
                    no_hand += 1
                elif pred == active:
                    correct += 1
                else:
                    wrong_as[pred] = wrong_as.get(pred, 0) + 1
                msg = f"Testing {active.upper()}: {n}/{args.frames}   correct so far {100 * correct / n:.0f}%"
                if n >= args.frames:
                    acc = 100 * correct / n
                    rows.append(dict(timestamp=datetime.now().isoformat(timespec="seconds"), person=args.person,
                                     condition=args.condition, letter=active, frames=n, correct=correct,
                                     no_hand=no_hand, accuracy=round(acc, 1), wrong_as=str(wrong_as)))
                    last_msg = f"{active.upper()}: {acc:.0f}% correct   (press next letter, ESC to finish)"
                    print(last_msg, wrong_as if wrong_as else "")
                    active = None
                    msg = last_msg
        else:
            msg = last_msg

        view = cv2.flip(frame, 1)
        cv2.putText(view, msg, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if pred:
            cv2.putText(view, f"{pred.upper()} {conf * 100:.0f}%", (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)
        cv2.imshow("ASL live accuracy test", view)

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    if rows:
        new = pd.DataFrame(rows)
        if CSV.exists():
            new = pd.concat([pd.read_csv(CSV), new], ignore_index=True)
        new.to_csv(CSV, index=False)
        print("\nSaved", CSV)
        summary()


if __name__ == "__main__":
    main()
