import cv2
import time
from pathlib import Path

SAVE_DIR = Path(r"D:\Projects\Sign Lang\my_data")

# Same box as in live_alphabets.py (must match)
X1, Y1, X2, Y2 = 320, 80, 600, 360

READY_SECONDS = 2.0   # time to get your hand ready
IMAGES_PER_LETTER = 40
GAP_SECONDS = 0.15    # time between two saved images

cap = cv2.VideoCapture(0)

active = None   # letter currently being captured
count = 0
start_time = 0.0
last_save = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working")
        break

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC to quit
        break

    # Press a letter key (a-z) to start capturing that letter
    if active is None and 97 <= key <= 122:
        active = chr(key)
        count = 0
        start_time = time.time()

    # Crop the clean ROI before drawing anything on the frame
    roi = frame[Y1:Y2, X1:X2].copy()
    message = "Press a letter key (a-z) to start. ESC to quit."

    if active is not None:
        now = time.time()
        if now - start_time < READY_SECONDS:
            message = f"Get ready for {active.upper()} ..."
        else:
            message = f"Capturing {active.upper()}: {count}/{IMAGES_PER_LETTER}"
            if now - last_save >= GAP_SECONDS:
                out_dir = SAVE_DIR / active
                out_dir.mkdir(parents=True, exist_ok=True)
                filename = out_dir / f"me_{active}_{int(now * 1000)}.jpg"
                cv2.imwrite(str(filename), roi)
                count += 1
                last_save = now
                if count >= IMAGES_PER_LETTER:
                    active = None

    cv2.rectangle(frame, (X1, Y1), (X2, Y2), (0, 255, 0), 2)
    cv2.putText(frame, message, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("Collect Data", frame)

cap.release()
cv2.destroyAllWindows()