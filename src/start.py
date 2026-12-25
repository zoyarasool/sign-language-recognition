"""The one menu for everything. Double-click START.bat in the project folder."""
from words_common import load_words, pretty

MENU = """
==========  SIGN LANGUAGE SYSTEM  ==========
  1  Record signs
  2  Train
  3  Live (letters + words)
  4  Show what is recorded
  5  Delete one sign (to record it again)
  0  Exit
"""


def ask_person():
    name = input("Who is signing? (e.g. sister): ").strip().lower().replace(" ", "_")
    return "".join(c for c in name if c.isalnum() or c == "_")


def pick_signs(words):
    for n, w in enumerate(words, 1):
        print(f"  {n:2d} {pretty(w)}")
    raw = input("Numbers to record (e.g. 1 3 4), or Enter for all: ").split()
    return [words[int(r) - 1] for r in raw if r.isdigit() and 0 < int(r) <= len(words)] if raw else words


def main():
    while True:
        print(MENU)
        choice = input("Choose: ").strip()
        words = load_words()
        if choice == "0":
            break
        if choice == "2":
            from train_words import train
            train()
        elif choice == "3":
            from live import live
            live()
        elif choice in ("1", "4", "5"):
            from record import CLIPS, ROUNDS, delete_sign, progress, record
            person = ask_person()
            if not person:
                continue
            if choice == "1":
                signs = pick_signs(words)
                if signs:
                    print("A camera window opens. Click it, then press SPACE.")
                    record(person, signs)
            elif choice == "4":
                for sign, count in progress(person, words).items():
                    print(f"  {pretty(sign):15s} {count:3d} / {ROUNDS * CLIPS}")
            else:
                sign = input("Sign to delete (e.g. water): ").strip().lower().replace(" ", "_")
                if sign in words and input(f"Delete {person}'s {pretty(sign)} clips? (y/n): ").lower() == "y":
                    delete_sign(person, sign)
                    print("Deleted.")


if __name__ == "__main__":
    main()
