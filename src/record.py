"""Record sign clips. Round 1 and round 2 of 10 clips each; round 2 is used for testing.

SPACE = record 10 clips of the sign on screen    r = delete the last 10 and redo
s     = skip this sign                           q = back to the menu
"""
import shutil

import cv2
import numpy as np

from live_common import open_camera
from words_common import (CLIPS_DIR, grab, hand_visible, make_holistic, pretty, record_clip, show)

ROUNDS = 2
CLIPS = 10


def block_files(person, sign, rnd):
    return [CLIPS_DIR / person / sign / f"r{rnd}_{n:02d}.npz" for n in range(CLIPS)]


def progress(person, signs):
    """{sign: number of saved clips}"""
    return {s: len(list((CLIPS_DIR / person / s).glob("*.npz"))) for s in signs}


def delete_sign(person, sign):
    shutil.rmtree(CLIPS_DIR / person / sign, ignore_errors=True)


def record(person, signs):
    queue = [(r, s) for r in range(1, ROUNDS + 1) for s in signs
             if not all(f.exists() for f in block_files(person, s, r))]
    if not queue:
        print("All these signs are already recorded.")
        return
    holistic = make_holistic()
    cap = open_camera()
    i, last = 0, None
    while i < len(queue):
        rnd, sign = queue[i]
        title = f"{pretty(sign)}   round {rnd}/{ROUNDS}   ({i + 1}/{len(queue)})"
        frame, _ = grab(cap, holistic)
        key = show(frame, [title, "SPACE=record  s=skip  r=redo last  q=menu",
                           "Keep shoulders and hands in view"])
        if key == ord("q"):
            break
        if key == ord("s"):
            i += 1
        elif key == ord("r") and last:
            i, files = last
            for f in files:
                f.unlink(missing_ok=True)
            last = None
        elif key == ord(" "):
            files = block_files(person, sign, rnd)
            files[0].parent.mkdir(parents=True, exist_ok=True)
            stopped = False
            for n, path in enumerate(files):
                while not path.exists() and not stopped:      # repeats a clip with no visible hand
                    clip = record_clip(cap, holistic, f"{title}  clip {n + 1}/{CLIPS}")
                    if clip is None:
                        stopped = True
                    elif hand_visible(clip) >= 0.3:
                        np.savez_compressed(path, **clip)
                    else:
                        print(f"{pretty(sign)} clip {n + 1}: hand not seen, recording it again")
                if stopped:
                    break
            if stopped:
                break
            last = (i, files)
            i += 1
    if i >= len(queue) and last:                              # chance to redo the final block
        while True:
            frame, _ = grab(cap, holistic)
            key = show(frame, ["DONE!", "r = redo last 10    q = menu"], (0, 255, 0))
            if key == ord("q"):
                break
            if key == ord("r"):
                for f in last[1]:
                    f.unlink(missing_ok=True)
                print("Deleted the last 10 clips. Choose Record again to redo them.")
                break
    cap.release()
    cv2.destroyAllWindows()
    holistic.close()
