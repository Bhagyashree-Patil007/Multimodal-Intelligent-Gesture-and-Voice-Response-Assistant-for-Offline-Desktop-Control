"""Train and evaluate a lightweight SVM or Random Forest gesture classifier.

Requires optional ML dependencies:
    python -m pip install -r requirements-ml.txt

Example:
    python evaluate_dataset.py --model svm
    python evaluate_dataset.py --model rf --save models/gesture_classifier.joblib
"""
from __future__ import annotations

import argparse
from pathlib import Path

from assistant.ml_pipeline import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    train_and_evaluate,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate, train, and evaluate gesture classifier.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Dataset CSV path.")
    parser.add_argument(
        "--model",
        choices=("svm", "rf"),
        default="svm",
        help="Lightweight classifier type: svm or rf (Random Forest).",
    )
    parser.add_argument("--test-size", type=float, default=0.25, help="Holdout split fraction.")
    parser.add_argument(
        "--save",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Destination path for saved model (.joblib).",
    )
    parser.add_argument("--no-save", action="store_true", help="Evaluate without writing model file.")
    args = parser.parse_args()

    try:
        metrics = train_and_evaluate(
            args.dataset,
            model_type=args.model,
            test_size=args.test_size,
            save_path=None if args.no_save else args.save,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    print("\n=== Gesture Classifier Evaluation ===")
    print(f"Model type:        {metrics['model_type']}")
    print(f"Valid samples:     {metrics['total_samples']} (skipped: {metrics['skipped_rows']})")
    print(f"Train / Test:      {metrics['train_samples']} / {metrics['test_samples']}")
    print(f"Classes:           {metrics['class_counts']}")
    print(f"Holdout accuracy:  {metrics['accuracy']:.4f}")
    print(f"Weighted P/R/F1:   {metrics['weighted_precision']:.4f} / {metrics['weighted_recall']:.4f} / {metrics['weighted_f1']:.4f}")
    print("\nConfusion Matrix (labels order:", metrics["labels"], "):")
    for row in metrics["confusion_matrix"]:
        print(" ", row)
    print("\nClassification Report:")
    print(metrics["classification_report"])
    if "saved_model_path" in metrics:
        print(f"Saved model to:    {metrics['saved_model_path']}")
        print(f"Saved metadata to: {metrics['metadata_path']}")


if __name__ == "__main__":
    main()
