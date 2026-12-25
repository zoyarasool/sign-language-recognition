# Real-Time American Sign Language Recognition

A webcam system that reads American Sign Language (ASL) and shows the answer on screen.
Data Science semester project, BS Software Engineering, National University of Technology

## What it recognises
| Mode | Signs | How |
|---|---|---|
| Letters | 24 static letters (A-Y without J) | automatic |
| Moving signs | J, Z, hello, thank you, please, sorry, yes, no, help, water, food, stop | press SPACE, then sign for 2 seconds |

## How it works
* **Letters:** MediaPipe Hands finds 21 hand points, they are turned into 288 features, and an MLP predicts the letter.
  The result is a vote over the last 7 frames.
* **Moving signs:** MediaPipe Holistic records shoulder and hand points for 2 seconds (30 steps), and a second MLP predicts the sign.

## Results
**Letters** (macro-F1)

| Model | New person, studio images | Our webcam images |
|---|---|---|
| Logistic Regression | 0.928 | 0.700 |
| Random Forest | 0.913 | 0.831 |
| **MLP (used)** | 0.926 | 0.832 |
| YOLOv8n-cls (pixels) | 0.915 | 0.260 |

* Live letter test, 2 signers: 98.3% of 2,940 frames correct.
* Speed: about 37 frames per second on a laptop CPU.

**Moving signs:** 95.8% accuracy on 120 test clips (12 signs, one signer).

## Limits
* Few signers: two for letters, one for moving signs. It may work worse for other people.
* A rule that ignores a resting hand was added after looking at test errors, so the moving-sign score is somewhat optimistic.
* The signs were not checked by a fluent ASL user.
* Signs are recognised one at a time, not as continuous sentences.

## Setup (Windows, Python 3.10)
```powershell
python -m venv venv_asl
.\venv_asl\Scripts\python.exe -m pip install -r requirements.txt
```

## Use the system
Double-click `START.bat`, then choose:

1. Record moving signs (2 rounds of 10 clips per sign; round 2 is the test set)
2. Train the moving-sign model
3. Live (key `m` switches between letters and moving signs)

The list of signs that can be recorded is in `words.txt`.

## Train again without photos
```powershell
.\venv_asl\Scripts\python.exe src\train_models.py   # letters, from data\landmarks.csv
.\venv_asl\Scripts\python.exe src\train_words.py    # moving signs, from my_data\words
```

## Full letter pipeline (needs the images)
Put the Kaggle dataset [ayuraj/asl-dataset](https://www.kaggle.com/datasets/ayuraj/asl-dataset) in `Dataset\asl_dataset`
and webcam images in `my_data\<letter>`. Then run, in order:
`build_manifest.py`, `extract_landmarks.py`, `train_models.py`, `eval_yolo.py`, `benchmark.py`, `evaluate.py` (all in `src`).

Live letter accuracy test:
```powershell
.\venv_asl\Scripts\python.exe src\live_test.py --person NAME --condition daylight
```

## Folders
```
src/              all code
models/           trained letter and moving-sign models
data/             hand points of the letter images
my_data/words/    hand and shoulder points of the recorded signs (numbers only, no video)
reports/          result tables and figures
runs/             first YOLOv8n-cls model
```
Our photos and the Kaggle images are not included in this repository.

## How data leakage is avoided
* Kaggle images are split by person (hands 1-4 train, hand 5 test).
* Webcam images are split by capture session; the last session of each letter is the test set.
* Random seeds are fixed.

## Group 1
| Name | Registration no. |
|---|---|
| Zoya Rasool | F24608056 |
| Areeba Zeb | F24608022 |
| Mataiba Rehman | F24608007 |
| Emaan Shakeel | F24608001 |
| Farkhunda Latif | F24608060 |
