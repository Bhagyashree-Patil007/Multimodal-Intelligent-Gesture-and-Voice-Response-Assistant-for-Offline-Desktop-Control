"""Capture normalized 21-landmark hand samples for ML training.

Example:
    python capture_dataset.py --label open_palm --count 100
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import platform

import cv2
import mediapipe as mp

from assistant.ml_pipeline import DEFAULT_DATASET_PATH, FEATURE_COUNT, normalize_landmarks
from config import SETTINGS


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture hand landmark samples to CSV.")
    parser.add_argument("--label", required=True, help="Gesture class label (e.g. open_palm, fist).")
    parser.add_argument("--count", type=int, default=100, help="Number of samples to record.")
    parser.add_argument("--camera", type=int, default=SETTINGS.camera_index, help="Camera index.")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH, help="Output CSV path.")
    args = parser.parse_args()

    label = args.label.strip().lower()
    if not label:
        raise SystemExit("ERROR: --label must not be empty.")
    if args.count < 1:
        raise SystemExit("ERROR: --count must be >= 1.")

    out: Path = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    fresh = not out.exists()

    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else 0
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Webcam index {args.camera} is unavailable.")

    captured = 0
    try:
        with out.open("a", newline="", encoding="utf-8") as handle, mp.solutions.hands.Hands(
            max_num_hands=1, model_complexity=0
        ) as hands:
            writer = csv.writer(handle)
            if fresh:
                writer.writerow(["label"] + [f"v{i}" for i in range(FEATURE_COUNT)])

            while captured < args.count:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if results.multi_hand_landmarks:
                    lm = results.multi_hand_landmarks[0].landmark
                    vec = normalize_landmarks(lm)
                    writer.writerow([label] + vec)
                    captured += 1

                cv2.putText(
                    frame,
                    f"Label: {label} | {captured}/{args.count} (press Q to stop)",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 100),
                    2,
                )
                cv2.imshow("Gesture Dataset Capture", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved {captured} samples for '{label}' to {out}")


if __name__ == "__main__":
    main()
