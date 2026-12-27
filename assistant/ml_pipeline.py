"""Gesture dataset validation, training, evaluation, and model loading pipeline.

Supports lightweight scikit-learn classifiers (SVM and Random Forest) over
normalized 21-landmark hand vectors (63 features). Gracefully falls back when
optional `scikit-learn` (requirements-ml.txt) is not installed.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np

from config import PROJECT_ROOT

logger = logging.getLogger("assistant.ml")

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "gesture_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "gesture_classifier.joblib"
FEATURE_COUNT = 63


def normalize_landmarks(landmarks) -> list[float]:
    """Convert 21 MediaPipe hand landmarks into a translation/scale-normalized 63-float vector."""
    root = landmarks[0]
    scale = max(
        max(abs(pt.x - root.x) for pt in landmarks),
        max(abs(pt.y - root.y) for pt in landmarks),
        1e-6,
    )
    vector: list[float] = []
    for pt in landmarks:
        vector.extend(
            [
                float((pt.x - root.x) / scale),
                float((pt.y - root.y) / scale),
                float((pt.z - root.z) / scale),
            ]
        )
    return vector


@dataclass(frozen=True)
class DatasetSummary:
    path: Path
    total_samples: int
    skipped_rows: int
    class_counts: dict[str, int]
    X: np.ndarray
    y: np.ndarray


def load_and_validate_dataset(dataset_path: Path | str = DEFAULT_DATASET_PATH) -> DatasetSummary:
    """Load and validate a landmark CSV dataset safely."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Collect samples with capture_dataset.py first."
        )

    expected_cols = [f"v{i}" for i in range(FEATURE_COUNT)]
    rows: list[list[float]] = []
    labels: list[str] = []
    skipped = 0
    counts: dict[str, int] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError("Dataset CSV must contain a 'label' column and v0..v62 features.")
        missing_cols = [col for col in expected_cols if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Dataset CSV is missing feature columns: {missing_cols[:5]}...")

        for row in reader:
            label = str(row.get("label", "")).strip()
            if not label:
                skipped += 1
                continue
            try:
                vec = [float(row[col]) for col in expected_cols]
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not np.all(np.isfinite(vec)):
                skipped += 1
                continue
            rows.append(vec)
            labels.append(label)
            counts[label] = counts.get(label, 0) + 1

    if len(rows) < 10 or len(counts) < 2:
        raise ValueError(
            f"Need at least 10 valid samples across >= 2 labels (got {len(rows)} samples, "
            f"{len(counts)} labels)."
        )

    return DatasetSummary(
        path=path,
        total_samples=len(rows),
        skipped_rows=skipped,
        class_counts=dict(sorted(counts.items())),
        X=np.asarray(rows, dtype=np.float32),
        y=np.asarray(labels),
    )


def _require_sklearn():
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            precision_recall_fscore_support,
        )
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except ImportError as exc:
        raise RuntimeError(
            "Optional ML dependencies are not installed. "
            "Install them with: python -m pip install -r requirements-ml.txt"
        ) from exc
    return {
        "joblib": joblib,
        "RandomForestClassifier": RandomForestClassifier,
        "accuracy_score": accuracy_score,
        "classification_report": classification_report,
        "confusion_matrix": confusion_matrix,
        "precision_recall_fscore_support": precision_recall_fscore_support,
        "train_test_split": train_test_split,
        "make_pipeline": make_pipeline,
        "StandardScaler": StandardScaler,
        "SVC": SVC,
    }


def train_and_evaluate(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    *,
    model_type: str = "svm",
    test_size: float = 0.25,
    random_state: int = 42,
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Train and evaluate a lightweight SVM or Random Forest gesture classifier."""
    sk = _require_sklearn()
    summary = load_and_validate_dataset(dataset_path)

    model_key = model_type.strip().lower()
    if model_key not in {"svm", "rf", "random_forest"}:
        raise ValueError("model_type must be 'svm' or 'rf'.")

    # Ensure stratify only when every class has >= 2 samples.
    stratify = summary.y if min(summary.class_counts.values()) >= 2 else None
    X_train, X_test, y_train, y_test = sk["train_test_split"](
        summary.X,
        summary.y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    if model_key == "svm":
        clf = sk["make_pipeline"](
            sk["StandardScaler"](),
            sk["SVC"](probability=True, class_weight="balanced", random_state=random_state),
        )
        canonical_type = "svm"
    else:
        clf = sk["RandomForestClassifier"](
            n_estimators=150,
            class_weight="balanced",
            random_state=random_state,
        )
        canonical_type = "random_forest"

    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    labels_sorted = sorted(summary.class_counts.keys())
    acc = float(sk["accuracy_score"](y_test, preds))
    precision, recall, f1, _ = sk["precision_recall_fscore_support"](
        y_test, preds, average="weighted", zero_division=0
    )
    cm = sk["confusion_matrix"](y_test, preds, labels=labels_sorted).tolist()
    report_text = sk["classification_report"](y_test, preds, zero_division=0)

    metrics: dict[str, Any] = {
        "model_type": canonical_type,
        "dataset_path": str(summary.path),
        "total_samples": summary.total_samples,
        "skipped_rows": summary.skipped_rows,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "labels": labels_sorted,
        "class_counts": summary.class_counts,
        "accuracy": round(acc, 4),
        "weighted_precision": round(float(precision), 4),
        "weighted_recall": round(float(recall), 4),
        "weighted_f1": round(float(f1), 4),
        "confusion_matrix": cm,
        "classification_report": report_text,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sk["joblib"].dump(clf, out)
        meta_path = out.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {k: v for k, v in metrics.items() if k != "classification_report"},
                indent=2,
            ),
            encoding="utf-8",
        )
        metrics["saved_model_path"] = str(out)
        metrics["metadata_path"] = str(meta_path)

    return metrics


class TrainedGestureModel:
    """Wrapper around an optional saved scikit-learn gesture classifier."""

    def __init__(self, model: Any, metadata: dict[str, Any]) -> None:
        self.model = model
        self.metadata = metadata
        self.labels = list(metadata.get("labels", []))

    def predict(self, hand_landmarks) -> tuple[str | None, float]:
        vec = np.asarray([normalize_landmarks(hand_landmarks.landmark)], dtype=np.float32)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vec)[0]
            idx = int(np.argmax(probs))
            return str(self.model.classes_[idx]), round(float(probs[idx]), 3)
        pred = self.model.predict(vec)[0]
        return str(pred), 0.75


def load_trained_gesture_model(
    model_path: Path | str | None = DEFAULT_MODEL_PATH,
) -> TrainedGestureModel | None:
    """Load a trained gesture model if present and dependencies are installed.

    Returns None cleanly so callers fall back to rule-based gesture recognition.
    """
    if model_path is None:
        return None
    path = Path(model_path)
    if not path.exists() or not path.is_file():
        return None
    try:
        import joblib

        model = joblib.load(path)
        meta_path = path.with_suffix(".meta.json")
        metadata = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else {}
        )
        logger.info("Loaded trained gesture model from %s", path)
        return TrainedGestureModel(model, metadata)
    except Exception as exc:
        logger.warning(
            "Could not load optional gesture model at %s; using rule-based fallback (%s)",
            path,
            exc,
        )
        return None
