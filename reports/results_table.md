| model | static_n | static_acc | static_f1 | webcam_n | webcam_acc | webcam_f1 | f1_drop_static_to_webcam |
|---|---|---|---|---|---|---|---|
| mlp | 240 | 0.9292 | 0.9265 | 891 | 0.8541 | 0.8315 | 0.095 |
| rf | 240 | 0.9208 | 0.9129 | 891 | 0.8597 | 0.8312 | 0.0818 |
| lr | 240 | 0.9292 | 0.9277 | 891 | 0.7486 | 0.7 | 0.2278 |
| yolo_kaggle_only | 240 | 0.9167 | 0.9153 | 891 | 0.3187 | 0.2598 | 0.6555 |
| majority | 240 | 0.0417 | 0.0033 | 891 | 0.0449 | 0.0038 | -0.0005 |

Speed on this CPU:

| pipeline | frames | ms_per_frame | fps |
|---|---|---|---|
| mediapipe_landmarks+mlp | 150 | 27.0 | 37.1 |
| yolov8n-cls | 150 | 11.5 | 86.7 |