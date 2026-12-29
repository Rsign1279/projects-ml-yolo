# YOLO detection and classification (Projects copy)

Ultralytics YOLO training and live detection scripts.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Rsign1279/projects-ml-yolo.git
cd projects-ml-yolo
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python YOLLLOOOOO.py
python yolo_detect.py
```

## Notes

- `YOLLLOOOOO.py` downloads its dataset with `kagglehub` (set up Kaggle credentials first) and trains a `yolov8s-cls` model.
- `yolo_detect.py` is for a Raspberry Pi (needs `picamera2`, installed with `sudo apt install python3-picamera2`, and a serial device). Example: `python yolo_detect.py --model best.pt --source usb0`.

## Files

- `YOLLLOOOOO.py`
- `yolo_detect.py`
