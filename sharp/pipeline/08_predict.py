#!/usr/bin/env python3
"""
08_predict.py – Score neighbourhood regions with the trained LightGBM classifier.

Loads the feature matrix (step 06) and the trained model (step 07), computes
BGC probability for every region, and writes a prediction TSV.

Input:
  --features    results/features.parquet     (step 06)
  --model       models/classifier.lgb        (step 07)

Output schema (predictions.tsv):
  region_id         str   – neighbourhood region identifier
  bgc_probability   float – posterior probability of being a BGC (0.0–1.0)
  predicted_label   int   – 1 if bgc_probability ≥ threshold, else 0

Usage:
    python 08_predict.py \\
        --features results/features.parquet \\
        --model    models/classifier.lgb \\
        --output   results/predictions.tsv \\
        --threshold 0.5

Module usage:
    from pipeline.predict import main
    main(["--features", "results/features.parquet", "--model", "models/classifier.lgb"])
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("08_predict")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def load_model(model_path: Path):
    """Load a LightGBM Booster from a saved model file.

    Args:
        model_path: Path to the ``classifier.lgb`` file produced by step 07.

    Returns:
        lightgbm.Booster instance ready for prediction.

    Raises:
        SystemExit: If lightgbm is not installed or the file is missing.
    """
    try:
        import lightgbm as lgb
    except ImportError:
        log.error("lightgbm not installed – run: pip install lightgbm")
        sys.exit(1)

    if not model_path.exists():
        log.error("Model file not found: %s", model_path)
        sys.exit(1)

    model = lgb.Booster(model_file=str(model_path))
    log.info("Loaded model from %s (%d trees)", model_path, model.num_trees())
    return model


def predict_regions(
    features_path: Path,
    model,
    threshold: float,
) -> pd.DataFrame:
    """Score all regions in the feature matrix.

    Features present in the model but absent from the Parquet are filled with 0.
    Extra columns in the Parquet (not in the model) are dropped with a warning.

    Args:
        features_path: Path to features.parquet from step 06.
        model:         Loaded LightGBM Booster.
        threshold:     Probability cut-off for the positive (BGC) class.

    Returns:
        DataFrame with columns: region_id, bgc_probability, predicted_label.
    """
    if not features_path.exists():
        log.error("Features file not found: %s", features_path)
        sys.exit(1)

    feat_df = pd.read_parquet(str(features_path))
    region_ids = feat_df["region_id"].tolist()

    # Align features to those the model was trained on
    model_features: list[str] = model.feature_name()
    feat_cols_present = [c for c in model_features if c in feat_df.columns]
    feat_cols_missing = [c for c in model_features if c not in feat_df.columns]

    if feat_cols_missing:
        log.warning(
            "%d model features not found in parquet (filling with 0): %s …",
            len(feat_cols_missing),
            feat_cols_missing[:5],
        )

    X = feat_df[feat_cols_present].fillna(0.0).values.astype(np.float32)

    if feat_cols_missing:
        # Pad missing columns with zeros in correct positions
        missing_matrix = np.zeros((len(X), len(feat_cols_missing)), dtype=np.float32)
        present_idx = [model_features.index(c) for c in feat_cols_present]
        X_full = np.zeros((len(X), len(model_features)), dtype=np.float32)
        X_full[:, present_idx] = X
        X = X_full

    probs = model.predict(X, num_iteration=model.best_iteration)
    labels = (probs >= threshold).astype(int)

    result = pd.DataFrame({
        "region_id": region_ids,
        "bgc_probability": np.round(probs, 6),
        "predicted_label": labels,
    })
    log.info(
        "Predicted %d regions: %d BGC candidates (threshold=%.2f)",
        len(result),
        int(labels.sum()),
        threshold,
    )
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for BGC probability prediction.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the generated predictions.tsv file.
    """
    parser = argparse.ArgumentParser(
        description="Score regions with the trained LightGBM classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--features", type=Path, required=True, metavar="PARQUET",
                        help="features.parquet from step 06.")
    parser.add_argument("--model", type=Path,
                        default=Path("models/classifier.lgb"),
                        metavar="LGB", help="Trained classifier from step 07.")
    parser.add_argument("--output", type=Path,
                        default=Path("results/predictions.tsv"),
                        metavar="TSV", help="Output predictions TSV.")
    parser.add_argument("--threshold", type=float, default=0.5, metavar="P",
                        help="Probability threshold for positive (BGC) label.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity.")
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    model = load_model(args.model)
    pred_df = predict_regions(args.features, model, args.threshold)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(str(args.output), sep="\t", index=False)

    elapsed = time.perf_counter() - t0
    log.info("Wrote %d predictions → %s | %.1f s", len(pred_df), args.output, elapsed)
    return args.output


if __name__ == "__main__":
    main()
