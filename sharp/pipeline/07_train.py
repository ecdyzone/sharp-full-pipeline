#!/usr/bin/env python3
"""
07_train.py – Train a LightGBM binary classifier (BGC vs. non-BGC) with k-fold CV.

Inputs:
  --features    results/features.parquet     (step 06)
  --labels      data/labels.tsv             (region_id TAB label, label ∈ {0,1})

Outputs written to --model-dir (default: models/):
  classifier.lgb           – best LightGBM booster (by mean val AUC-ROC)
  cv_results.tsv           – per-fold metrics
  feature_importance.tsv   – mean gain/split importance across all folds

Label file format:
  Tab-separated, two columns: region_id and label (0 = non-BGC, 1 = BGC).
  A header row is auto-detected (if the first row's second field is not 0 or 1).
  Regions in features.parquet without a label are silently skipped.

Training protocol:
  • Stratified k-fold cross-validation (--folds, default 5).
  • LightGBM native API with early stopping on validation AUC
    (patience --early-stopping, default 50 rounds).
  • Class imbalance handled via scale_pos_weight = n_neg / n_pos.
  • Best fold model (highest mean val AUC) is saved as classifier.lgb.

Usage:
    python 07_train.py \\
        --features  results/features.parquet \\
        --labels    data/labels.tsv \\
        --model-dir models/

Module usage:
    from pipeline.train import main
    main(["--features", "results/features.parquet", "--labels", "data/labels.tsv"])
"""

import argparse
import csv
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
log = logging.getLogger("07_train")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_labels(labels_path: Path) -> dict[str, int]:
    """Parse a region-id → binary-label mapping from a TSV file.

    Auto-detects whether a header row is present by checking if the second
    field of the first row is numeric.

    Args:
        labels_path: Path to TSV with columns region_id, label.

    Returns:
        dict mapping region_id (str) → label (int, 0 or 1).

    Raises:
        SystemExit: If the file is missing or contains no valid rows.
    """
    if not labels_path.exists():
        log.error("Labels file not found: %s", labels_path)
        sys.exit(1)

    mapping: dict[str, int] = {}
    skipped = 0
    with labels_path.open(newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for i, row in enumerate(reader):
            if len(row) < 2:
                continue
            rid, raw_label = row[0].strip(), row[1].strip()
            if raw_label not in ("0", "1"):
                if i == 0:
                    log.debug("Skipping header row: %s", row)
                    continue
                log.warning("Row %d: invalid label %r – skipping", i + 1, raw_label)
                skipped += 1
                continue
            mapping[rid] = int(raw_label)

    if skipped:
        log.warning("Skipped %d rows with invalid labels.", skipped)
    if not mapping:
        log.error("No valid label rows found in %s", labels_path)
        sys.exit(1)

    n_pos = sum(v for v in mapping.values())
    n_neg = len(mapping) - n_pos
    log.info(
        "Loaded %d labels: %d positive (BGC), %d negative (non-BGC)",
        len(mapping), n_pos, n_neg,
    )
    return mapping


def load_features(features_path: Path, labels: dict[str, int]) -> tuple:
    """Load and align feature matrix with label vector.

    Regions present in features but absent from labels are dropped.  Regions
    in labels but absent from features generate a warning.

    Args:
        features_path: Path to features.parquet from step 06.
        labels:        dict region_id → {0, 1} from :func:`load_labels`.

    Returns:
        Tuple (X, y, feature_names, region_ids) where:
          X             – np.ndarray shape (N, F), float32
          y             – np.ndarray shape (N,), int
          feature_names – list[str] of F feature column names
          region_ids    – list[str] of N region IDs
    """
    if not features_path.exists():
        log.error("Features file not found: %s", features_path)
        sys.exit(1)

    feat_df = pd.read_parquet(str(features_path))

    # Merge with labels
    label_df = pd.DataFrame(
        list(labels.items()), columns=["region_id", "label"]
    )
    merged = feat_df.merge(label_df, on="region_id", how="inner")

    n_missing = len(labels) - len(merged)
    if n_missing > 0:
        log.warning(
            "%d labelled regions not found in features.parquet (they will be skipped).",
            n_missing,
        )

    feature_cols = [c for c in merged.columns if c not in ("region_id", "label")]
    X = merged[feature_cols].fillna(0.0).values.astype(np.float32)
    y = merged["label"].values.astype(int)
    region_ids = merged["region_id"].tolist()

    log.info(
        "Training matrix: %d samples × %d features | %d positive, %d negative",
        X.shape[0], X.shape[1], int(y.sum()), int((y == 0).sum()),
    )
    return X, y, feature_cols, region_ids


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def build_lgb_params(n_pos: int, n_neg: int, seed: int) -> dict:
    """Build LightGBM training hyper-parameters.

    Args:
        n_pos: Number of positive (BGC) training samples in this fold.
        n_neg: Number of negative (non-BGC) training samples in this fold.
        seed:  Random seed for reproducibility.

    Returns:
        dict of LightGBM parameters.
    """
    scale_pos = max(1.0, n_neg / max(n_pos, 1))
    return {
        "objective": "binary",
        "metric": ["binary_logloss", "auc"],
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "min_child_samples": max(5, n_pos // 10),
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "scale_pos_weight": scale_pos,
        "n_jobs": -1,
        "seed": seed,
        "verbosity": -1,
    }


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_folds: int,
    early_stopping: int,
    num_boost_round: int,
    seed: int,
) -> tuple:
    """Run stratified k-fold cross-validation with LightGBM.

    Args:
        X:              Feature matrix, shape (N, F).
        y:              Binary label vector, shape (N,).
        feature_names:  Names for the F feature columns.
        n_folds:        Number of CV folds.
        early_stopping: Rounds without improvement before stopping.
        num_boost_round: Maximum number of boosting rounds per fold.
        seed:           Random seed.

    Returns:
        Tuple (cv_rows, importances, best_model) where:
          cv_rows      – list[dict] with per-fold metrics
          importances  – dict feature → {"gain": list, "split": list}
          best_model   – the LightGBM Booster with highest mean val AUC-ROC
    """
    try:
        import lightgbm as lgb
        from sklearn.metrics import (
            average_precision_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        from sklearn.model_selection import StratifiedKFold
    except ImportError as exc:
        log.error("Missing dependency: %s  (pip install lightgbm scikit-learn)", exc)
        sys.exit(1)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cv_rows: list[dict] = []
    importances: dict[str, dict] = {f: {"gain": [], "split": []} for f in feature_names}
    best_auc = -1.0
    best_model = None

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        n_pos_tr = int(y_tr.sum())
        n_neg_tr = int((y_tr == 0).sum())
        params = build_lgb_params(n_pos_tr, n_neg_tr, seed)

        dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_names, free_raw_data=False)
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, free_raw_data=False)

        callbacks = [
            lgb.early_stopping(stopping_rounds=early_stopping, verbose=False),
            lgb.log_evaluation(period=0),
        ]
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=callbacks,
        )

        prob_val = model.predict(X_val, num_iteration=model.best_iteration)
        pred_val = (prob_val >= 0.5).astype(int)

        auc = roc_auc_score(y_val, prob_val) if len(np.unique(y_val)) > 1 else float("nan")
        ap = average_precision_score(y_val, prob_val) if len(np.unique(y_val)) > 1 else float("nan")
        f1 = f1_score(y_val, pred_val, zero_division=0)
        prec = precision_score(y_val, pred_val, zero_division=0)
        rec = recall_score(y_val, pred_val, zero_division=0)

        cv_rows.append({
            "fold": fold_idx,
            "n_train": len(y_tr),
            "n_val": len(y_val),
            "n_pos_train": n_pos_tr,
            "n_pos_val": int(y_val.sum()),
            "auc_roc": round(auc, 4),
            "average_precision": round(ap, 4),
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "best_iteration": model.best_iteration,
        })

        # Accumulate feature importances
        gain_arr = model.feature_importance(importance_type="gain")
        split_arr = model.feature_importance(importance_type="split")
        for feat, g, s in zip(feature_names, gain_arr, split_arr):
            importances[feat]["gain"].append(float(g))
            importances[feat]["split"].append(float(s))

        log.info(
            "Fold %d/%d – AUC=%.4f AP=%.4f F1=%.4f best_iter=%d "
            "(n_train=%d n_val=%d n_pos_train=%d n_pos_val=%d)",
            fold_idx, n_folds, auc, ap, f1,
            model.best_iteration, len(y_tr), len(y_val), n_pos_tr, int(y_val.sum()),
        )

        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_model = model

    if best_model is None:
        log.error("All folds had NaN AUC – check label distribution.")
        sys.exit(1)

    log.info("Best fold val AUC-ROC: %.4f", best_auc)
    return cv_rows, importances, best_model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for LightGBM training.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the saved classifier.lgb file.
    """
    parser = argparse.ArgumentParser(
        description="Train a LightGBM BGC/non-BGC classifier with stratified k-fold CV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--features", type=Path, required=True, metavar="PARQUET",
                        help="features.parquet from step 06.")
    parser.add_argument("--labels", type=Path, required=True, metavar="TSV",
                        help="TSV: region_id TAB label (0/1).")
    parser.add_argument("--model-dir", type=Path, default=Path("models"),
                        metavar="DIR", help="Directory for output model and metrics.")
    parser.add_argument("--folds", type=int, default=5, metavar="K",
                        help="Number of stratified CV folds.")
    parser.add_argument("--num-boost-round", type=int, default=500, metavar="N",
                        help="Maximum LightGBM boosting rounds per fold.")
    parser.add_argument("--early-stopping", type=int, default=50, metavar="N",
                        help="Early stopping patience (rounds without val AUC improvement).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity.")
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()
    args.model_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    labels = load_labels(args.labels)
    X, y, feature_names, _region_ids = load_features(args.features, labels)

    if len(np.unique(y)) < 2:
        log.error("Only one class present in labels – need both 0 and 1 to train.")
        sys.exit(1)

    # --- Cross-validation ---
    cv_rows, importances, best_model = run_cv(
        X, y, feature_names,
        n_folds=args.folds,
        early_stopping=args.early_stopping,
        num_boost_round=args.num_boost_round,
        seed=args.seed,
    )

    # --- Save model ---
    model_path = args.model_dir / "classifier.lgb"
    best_model.save_model(str(model_path))
    log.info("Saved best model → %s", model_path)

    # --- Save CV results ---
    cv_path = args.model_dir / "cv_results.tsv"
    cv_df = pd.DataFrame(cv_rows)
    mean_row = cv_df.mean(numeric_only=True).to_dict()
    mean_row["fold"] = "mean"
    cv_df = pd.concat([cv_df, pd.DataFrame([mean_row])], ignore_index=True)
    cv_df.to_csv(str(cv_path), sep="\t", index=False)
    log.info("Saved CV results → %s", cv_path)

    # --- Save feature importances ---
    imp_rows = []
    for feat, vals in importances.items():
        imp_rows.append({
            "feature": feat,
            "gain_mean": round(float(np.mean(vals["gain"])), 4),
            "gain_std": round(float(np.std(vals["gain"])), 4),
            "split_mean": round(float(np.mean(vals["split"])), 4),
            "split_std": round(float(np.std(vals["split"])), 4),
        })
    imp_df = pd.DataFrame(imp_rows).sort_values("gain_mean", ascending=False)
    imp_path = args.model_dir / "feature_importance.tsv"
    imp_df.to_csv(str(imp_path), sep="\t", index=False)
    log.info("Saved feature importance → %s", imp_path)

    # --- Summary ---
    mean_auc = float(pd.DataFrame(cv_rows)["auc_roc"].mean())
    mean_f1 = float(pd.DataFrame(cv_rows)["f1"].mean())
    elapsed = time.perf_counter() - t0
    log.info(
        "Training complete | mean val AUC=%.4f mean F1=%.4f | %.1f s",
        mean_auc, mean_f1, elapsed,
    )
    return model_path


if __name__ == "__main__":
    main()
