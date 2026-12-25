# Player Re-Identification System

Track players through a sports video and keep the same ID when they leave the frame or pass behind another player. YOLOv11 detects, DeepSORT with MobileNet embeddings re-identifies.

## What is in this repository

| File | What it is |
|---|---|
| `player_tracking.py` | The tracking script: YOLOv11 inference, DeepSORT tracking, a colour per class, annotated video out. |
| `requirements.txt` | OpenCV, Ultralytics, deep-sort-realtime. |

## What is not in this repository

- `yolov11_players.pt`, the trained detector, and `data/input.mp4`, the clip it runs on. The script expects both at those paths.
- An evaluation harness, and with it any ID-recovery or mismatch number. No accuracy figure is reproducible from these files, and none is claimed here.

## Run it

```bash
pip install -r requirements.txt
python player_tracking.py
```

Put the weights at `yolov11_players.pt` and the clip at `data/input.mp4`. The annotated video is written to `output_tracked.mp4`. Press `q` or Esc to stop.

## How it works

1. YOLOv11 runs on every frame and returns boxes with class and confidence. Boxes below 0.5 confidence, or smaller than 0.01% of the frame, are dropped.
2. DeepSORT is initialised with `max_age=60`, `n_init=3` and MobileNet embeddings, so a track survives 60 frames of absence and needs 3 hits before it is confirmed.
3. Confirmed tracks are drawn with a per-class colour and their track ID.

## Requirements

Python 3.8 or newer, a CUDA GPU for real-time speed (CPU works, slower), and OpenCV-compatible video codecs.
