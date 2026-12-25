from pathlib import Path
import shutil
import random
import re

SRC = Path(r"D:\Projects\Sign Lang\Dataset\asl_dataset")
DST = Path(r"D:\Projects\Sign Lang\yolo_data")
LETTERS = "abcdefghijklmnopqrstuvwxyz"

random.seed(42)

for letter in LETTERS:
    files = sorted((SRC / letter).glob("*"))
    files = [f for f in files if f.suffix.lower() in (".jpeg", ".jpg", ".png")]

    # Group files by hand id (hand1, hand2, ...) from the file name
    hand_ids = sorted({m.group(1) for f in files
                       if (m := re.match(r"(hand\d+)_", f.name))})

    if len(hand_ids) >= 2:
        # Use the last hand id for validation (new person = honest test)
        val_id = hand_ids[-1]
        val = [f for f in files if f.name.startswith(val_id + "_")]
        train = [f for f in files if not f.name.startswith(val_id + "_")]
    else:
        random.shuffle(files)
        cut = int(len(files) * 0.8)
        train, val = files[:cut], files[cut:]

    for split, items in (("train", train), ("val", val)):
        out = DST / split / letter
        out.mkdir(parents=True, exist_ok=True)
        for f in items:
            shutil.copy(f, out / f.name)

    print(letter, "train:", len(train), "val:", len(val))

print("Done. Output folder:", DST)