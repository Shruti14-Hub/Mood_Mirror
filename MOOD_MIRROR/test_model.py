import os
import sys
import time
import json

import cv2
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# --- Find model (supports .h5/.keras files or SavedModel dir) ---
_model_candidates = [
    "emotion_model.keras", "emotion_model.h5",
    "./emotion_model.keras", "./emotion_model.h5",
    "saved_model", "./saved_model", "emotion_model"
]
_model_path = None
# allow passing model path as first CLI arg
if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    _model_path = sys.argv[1]
else:
    for p in _model_candidates:
        if os.path.exists(p):
            _model_path = p
            break

if _model_path is None:
    print("Error: model file/directory not found. Checked:", ", ".join(_model_candidates))
    print("Pass a model path as first argument or place your model in project folder with one of the above names.")
    sys.exit(1)

model = load_model(_model_path)

# --- Load label mapping (if created during training) ---
_label_candidates = [
    "label_map.json", "labels.json", "labels.txt",
    "classes.txt", "label_map.txt", "labels.npy"
]
labels = None
for lp in _label_candidates:
    if os.path.exists(lp):
        try:
            if lp.endswith(".json"):
                with open(lp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Accept either list or dict mapping indices -> label
                if isinstance(data, list):
                    labels = data
                elif isinstance(data, dict):
                    # try to convert dict of "0": "Angry" or 0: "Angry"
                    # sort by numeric key
                    items = sorted(data.items(), key=lambda kv: int(kv[0]))
                    labels = [v for k, v in items]
            elif lp.endswith(".npy"):
                labels = list(np.load(lp, allow_pickle=True))
            else:  # txt
                with open(lp, "r", encoding="utf-8") as f:
                    labels = [line.strip() for line in f if line.strip()]
        except Exception:
            labels = None
        break

if labels is None:
    # fallback default (matches many FER datasets)
    labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# --- Determine model input shape (H, W, C) ---
def parse_input_shape(shape):
    # shape may be e.g. (None, 48, 48, 1) or (None, 1, 48, 48) or (48,48,1)
    s = tuple(shape)
    # drop leading None if present
    if len(s) == 4 and s[0] is None:
        s = s[1:]
    if len(s) == 3:
        if s[0] in (1, 3) and (s[1] > 1 and s[2] > 1):
            # (C, H, W)
            c, h, w = s
        elif s[2] in (1, 3) and (s[0] > 1 and s[1] > 1):
            # (H, W, C)
            h, w, c = s
        else:
            # default assume H,W,C
            h, w, c = s
    elif len(s) == 2:
        h, w = s
        c = 1
    else:
        # fallback to 48x48x1
        h, w, c = 48, 48, 1
    # ensure ints
    return int(h), int(w), int(c)

try:
    input_shape = model.input_shape
except Exception:
    # try first layer
    try:
        input_shape = model.layers[0].input_shape
    except Exception:
        input_shape = (None, 48, 48, 1)

H, W, C = parse_input_shape(input_shape)

# --- Haar cascade: prefer OpenCV packaged path ---
cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
if not os.path.exists(cascade_path):
    # fallback to local file if present
    cascade_path = "haarcascade_frontalface_default.xml"


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)



cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera error!")
    sys.exit(1)

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera read failed")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_color = frame[y:y+h, x:x+w]
        roi_gray = gray[y:y+h, x:x+w]

        # Prepare ROI according to model input channels
        if C == 1:
            roi = cv2.resize(roi_gray, (W, H), interpolation=cv2.INTER_AREA)
            roi = roi.reshape(1, H, W, 1).astype("float32") / 255.0
        else:
            # model expects color images
            # ensure ROI is in BGR (OpenCV) and resize
            roi = cv2.resize(roi_color, (W, H), interpolation=cv2.INTER_AREA)
            roi = roi.reshape(1, H, W, 3).astype("float32") / 255.0

        # Predict
        preds = model.predict(roi)
        index = int(np.argmax(preds))
        emotion = labels[index] if index < len(labels) else str(index)
        confidence = float(preds[0][index]) * 100.0

        # Draw
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        label_text = f"{emotion} ({confidence:.1f}%)"
        cv2.putText(frame, label_text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # FPS
    current_time = time.time()
    fps = 1.0 / max(1e-6, (current_time - prev_time))
    prev_time = current_time
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Emotion Detection (aligned with training)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
