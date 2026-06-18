#!/usr/bin/env python3
"""
07_train.py – Train a LightGBM binary classifier (BGC vs. non-BGC) with k-fold CV.

Inputs:
  --features    results/features.parquet     (step 06; KG features + emb_* mean pool)
  --labels      data/labels.tsv             (region_id TAB label, label ∈ {0,1})

Optional feature-engineering inputs (recompute richer features at train time):
  --embeddings  results/embeddings.parquet  (step 05; per-protein ESM-2 vectors)
  --domains     results/domains.tsv         (step 04; per-protein Pfam hits)
  --anchors     results/anchors.tsv         (merge step; SARP size classes)
  --neighborhoods results/neighborhoods.tsv (step 03; region → anchor map)
  --groups      data/region_groups.tsv      (region_id TAB genome_id; grouped CV)

Outputs written to --model-dir (default: models/):
  classifier.lgb           – best LightGBM booster (by mean val AUC-ROC)
  cv_results.tsv           – per-fold metrics
  feature_importance.tsv   – mean gain/split importance across all folds

Label file format:
  Tab-separated, two columns: region_id and label (0 = non-BGC, 1 = BGC).
  A header row is auto-detected (if the first row's second field is not 0 or 1).
  Regions in features.parquet without a label are silently skipped.

Feature engineering (when optional inputs are supplied):
  • Embeddings: mean ⊕ max pooling per region (richer than mean alone), plus
    mean_embedding_norm (L2 norm of the mean vector). Replaces step-06 emb_* cols.
  • Domains: TF-IDF weighting per region
        tf  = count of a Pfam accession in the region
        idf = log(N_regions / regions_containing_that_accession)
    (IDF is unsupervised — fit over all regions, never sees labels.)
  • Interactions: has_large_sarp × n_core_domains (large regulator + biosynthetic
    core = strong BGC signal) and n_core_domains × kg_domain_pagerank_mean.

Training protocol:
  • Stratified k-fold CV (--folds, default 5); StratifiedGroupKFold by genome when
    --groups is supplied, so regions from one genome never leak across folds.
  • LightGBM native API with early stopping on validation AUC.
  • Class imbalance: scale_pos_weight = n_neg / n_pos per fold; when the imbalance
    ratio exceeds 1:20, an alpha-balanced focal-loss objective is available (--focal).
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
import math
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

# Curated set of "core" biosynthetic Pfam accessions used to count biosynthetic
# machinery per region (PKS/NRPS/terpene/RiPP cores). Used for n_core_domains and
# the has_large_sarp × n_core_domains interaction feature. Version suffixes are
# stripped before matching, so bare accessions are stored here.
CORE_PFAM: set[str] = {
    "PF00109",  # Beta-ketoacyl synthase, N-terminal (PKS)
    "PF02801",  # Beta-ketoacyl synthase, C-terminal (PKS)
    "PF00501",  # AMP-binding enzyme (NRPS adenylation)
    "PF00668",  # Condensation domain (NRPS)
    "PF00550",  # Phosphopantetheine attachment (PCP/ACP)
    "PF00698",  # Acyl transferase (PKS AT)
    "PF08659",  # Ketoreductase (PKS KR)
    "PF00106",  # short-chain dehydrogenase/reductase (KR-like)
    "PF08240",  # Alcohol dehydrogenase GroES-like
    "PF03936",  # Terpene synthase, metal-binding
    "PF00432",  # Prenyltransferase / squalene synthase
    "PF05147",  # Lanthionine synthetase C (RiPP)
    "PF04738",  # Thiopeptide-type bacteriocin biosynthesis
    "PF00067",  # Cytochrome P450 (tailoring)
    "PF00743",  # Flavin-binding monooxygenase (tailoring)
    "PF13439",  # Glycosyltransferase (tailoring)
    "PF00201",  # UDP-glucoronosyl/UDP-glucosyl transferase (tailoring)
}


# ---------------------------------------------------------------------------
# Feature engineering (optional, when raw upstream inputs are supplied)
# ---------------------------------------------------------------------------


def pool_embeddings(emb_path: Path) -> pd.DataFrame:
    """Pool per-protein ESM-2 vectors into per-region mean ⊕ max features.

    Mean pooling captures the *average* functional signal of a region; max
    pooling captures the *strongest* per-dimension activation (a single highly
    diagnostic protein, e.g. a megasynthase, is preserved rather than diluted).
    Concatenating both is strictly more expressive than mean alone.

    Args:
        emb_path: Path to embeddings.parquet (columns protein_id, region_id, vec).

    Returns:
        DataFrame with region_id, emb_mean_0…emb_mean_{D-1},
        emb_max_0…emb_max_{D-1}, and mean_embedding_norm.
    """
    emb_df = pd.read_parquet(str(emb_path))
    mat = np.vstack(emb_df["vec"].values)
    D = mat.shape[1]
    wide = pd.DataFrame(mat, columns=[f"_d{i}" for i in range(D)], index=emb_df.index)
    wide["region_id"] = emb_df["region_id"].values

    grouped = wide.groupby("region_id")
    mean_df = grouped.mean()
    max_df = grouped.max()

    mean_df.columns = [f"emb_mean_{i}" for i in range(D)]
    max_df.columns = [f"emb_max_{i}" for i in range(D)]

    out = mean_df.join(max_df)
    # L2 norm of the mean vector: proxy for how far a region sits from the bulk
    # of the embedding distribution (novel / divergent chemistry tends to be larger).
    out["mean_embedding_norm"] = np.linalg.norm(mean_df.values, axis=1)
    out = out.reset_index()
    log.info(
        "Pooled embeddings: %d regions × (%d mean ⊕ %d max + 1 norm) features",
        len(out), D, D,
    )
    return out


def tfidf_domains(dom_path: Path, min_df: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TF-IDF encode Pfam domains per region and count core biosynthetic domains.

    One-hot encoding ignores how often a domain recurs in a region and treats a
    ubiquitous housekeeping domain the same as a rare biosynthetic one. TF-IDF
    fixes both: term frequency rewards repeated catalytic domains (tandem PKS
    modules), inverse document frequency down-weights domains seen in almost
    every region. IDF is unsupervised (computed over all regions, never labels),
    so it introduces no target leakage.

    Args:
        dom_path: Path to domains.tsv (columns protein_id, region_id, domain_acc, …).
        min_df:   Drop domains occurring in fewer than this many regions (rare-noise
                  filter and dimensionality control).

    Returns:
        Tuple (tfidf_df, core_df):
          tfidf_df – region_id + dom_tfidf_<ACC> columns.
          core_df  – region_id + n_core_domains (count of CORE_PFAM hits in region).
    """
    dom_df = pd.read_csv(dom_path, sep="\t", dtype=str)
    # Strip Pfam version suffix (PF00501.2 → PF00501)
    dom_df["domain_acc"] = dom_df["domain_acc"].str.split(".").str[0]

    regions = dom_df["region_id"].unique().tolist()
    n_regions = len(regions)

    # Document frequency: number of distinct regions each domain appears in
    doc_freq = dom_df.groupby("domain_acc")["region_id"].nunique()
    keep = doc_freq[doc_freq >= min_df].index
    dom_kept = dom_df[dom_df["domain_acc"].isin(keep)]
    log.info(
        "TF-IDF vocabulary: %d / %d domains kept (min_df=%d) over %d regions",
        len(keep), doc_freq.shape[0], min_df, n_regions,
    )

    # Term frequency: count of each domain per region
    tf = (
        dom_kept.groupby(["region_id", "domain_acc"])
        .size()
        .unstack(fill_value=0)
    )
    # IDF vector
    idf = {acc: math.log(n_regions / doc_freq[acc]) for acc in tf.columns}
    tfidf = tf.mul(pd.Series(idf), axis=1)
    tfidf.columns = [f"dom_tfidf_{c}" for c in tfidf.columns]
    tfidf = tfidf.reset_index()

    # Core biosynthetic domain count per region
    dom_df["is_core"] = dom_df["domain_acc"].isin(CORE_PFAM).astype(int)
    core_df = (
        dom_df.groupby("region_id")["is_core"]
        .sum()
        .rename("n_core_domains")
        .reset_index()
    )
    return tfidf, core_df


def large_sarp_flag(
    anchors_path: Path | None,
    neighborhoods_path: Path | None,
) -> pd.DataFrame | None:
    """Derive a per-region binary flag for the presence of a large SARP anchor.

    Large SARPs (>450 aa, e.g. AfsR-type) carry an extra ATPase/TPR module and
    typically act as pathway-specific activators of complete BGCs, whereas small
    SARPs can be standalone regulators. Knowing a region is anchored by a *large*
    SARP is therefore informative beyond the anchor's mere presence.

    Args:
        anchors_path:       anchors.tsv (protein_id, sarp_type, …); None disables.
        neighborhoods_path: neighborhoods.tsv (region_id, anchor_ids); None disables.

    Returns:
        DataFrame with region_id, has_large_sarp (0/1), or None if inputs missing.
    """
    if anchors_path is None or neighborhoods_path is None:
        return None
    if not anchors_path.exists() or not neighborhoods_path.exists():
        log.warning("anchors/neighborhoods not found – skipping has_large_sarp feature.")
        return None

    anchors = pd.read_csv(anchors_path, sep="\t", dtype=str)
    large_ids = set(
        anchors.loc[anchors["sarp_type"] == "large", "protein_id"].tolist()
    )

    neigh = pd.read_csv(neighborhoods_path, sep="\t", dtype=str)
    rows: list[dict] = []
    for _, r in neigh.iterrows():
        anchor_field = str(r.get("anchor_ids", "") or "")
        region_anchors = anchor_field.split("||") if anchor_field else []
        has_large = int(any(a in large_ids for a in region_anchors))
        rows.append({"region_id": str(r["region_id"]), "has_large_sarp": has_large})
    out = pd.DataFrame(rows)
    log.info(
        "has_large_sarp: %d / %d regions anchored by a large SARP",
        int(out["has_large_sarp"].sum()), len(out),
    )
    return out


def engineer_features(
    feat_df: pd.DataFrame,
    emb_path: Path | None,
    dom_path: Path | None,
    anchors_path: Path | None,
    neighborhoods_path: Path | None,
) -> pd.DataFrame:
    """Enrich the step-06 feature matrix with improved feature representations.

    When the corresponding raw inputs are supplied, this:
      • replaces step-06 mean-only emb_* columns with mean ⊕ max pooling + norm,
      • adds TF-IDF domain columns and n_core_domains,
      • adds has_large_sarp and two biologically-motivated interaction terms.

    Any input left as None is skipped, so the function degrades gracefully to the
    original behaviour (returns feat_df unchanged when all inputs are None).

    Args:
        feat_df:            features.parquet contents (must contain region_id).
        emb_path:           embeddings.parquet path or None.
        dom_path:           domains.tsv path or None.
        anchors_path:       anchors.tsv path or None.
        neighborhoods_path: neighborhoods.tsv path or None.

    Returns:
        Enriched feature DataFrame keyed by region_id.
    """
    out = feat_df.copy()

    # --- Embeddings: mean ⊕ max, replacing the step-06 mean-only columns ---
    if emb_path is not None and emb_path.exists():
        old_emb_cols = [c for c in out.columns if c.startswith("emb_")]
        if old_emb_cols:
            out = out.drop(columns=old_emb_cols)
            log.info("Dropped %d step-06 mean-only emb_* columns.", len(old_emb_cols))
        pooled = pool_embeddings(emb_path)
        out = out.merge(pooled, on="region_id", how="left")

    # --- Domains: TF-IDF + core-domain count ---
    n_core_available = False
    if dom_path is not None and dom_path.exists():
        tfidf_df, core_df = tfidf_domains(dom_path)
        out = out.merge(tfidf_df, on="region_id", how="left")
        out = out.merge(core_df, on="region_id", how="left")
        n_core_available = True

    # --- Large-SARP flag ---
    large_df = large_sarp_flag(anchors_path, neighborhoods_path)
    if large_df is not None:
        out = out.merge(large_df, on="region_id", how="left")

    # Fill NaNs introduced by left-merges (regions absent from a given source)
    out = out.fillna(0.0)

    # --- Interaction features ---
    if n_core_available and "has_large_sarp" in out.columns:
        # Large pathway-specific activator AND rich biosynthetic core → strong BGC.
        out["large_sarp_x_core_domains"] = (
            out["has_large_sarp"] * out["n_core_domains"]
        )
    if n_core_available and "kg_domain_pagerank_mean" in out.columns:
        # Biosynthetic core that is also central in the BGC knowledge graph.
        out["core_x_kg_pagerank"] = (
            out["n_core_domains"] * out["kg_domain_pagerank_mean"]
        )

    log.info("Feature engineering complete: %d total columns.", out.shape[1])
    return out


# ---------------------------------------------------------------------------
# Class-imbalance: focal-loss objective (optional)
# ---------------------------------------------------------------------------


def _focal_grad(p: np.ndarray, y: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    """Analytic gradient of the alpha-balanced binary focal loss wrt raw margin z.

    For p = sigmoid(z) and label y ∈ {0,1}, with derivations:
      y=1:  α (1-p)^γ [ γ p ln p − (1-p) ]
      y=0:  (1-α) p^γ [ p − γ (1-p) ln(1-p) ]

    Args:
        p:     Predicted probabilities sigmoid(z).
        y:     Binary labels.
        alpha: Class-balance weight for the positive class.
        gamma: Focusing parameter (γ=0 reduces to weighted log-loss).

    Returns:
        Per-sample gradient array.
    """
    eps = 1e-12
    p = np.clip(p, eps, 1.0 - eps)
    grad_pos = alpha * (1.0 - p) ** gamma * (gamma * p * np.log(p) - (1.0 - p))
    grad_neg = (1.0 - alpha) * p ** gamma * (p - gamma * (1.0 - p) * np.log(1.0 - p))
    return np.where(y == 1, grad_pos, grad_neg)


def focal_objective(alpha: float, gamma: float):
    """Build a LightGBM custom objective for alpha-balanced binary focal loss.

    The gradient is analytic (see :func:`_focal_grad`); the Hessian is obtained by
    central finite differencing of that gradient, floored to a small positive value
    for numerical stability. LightGBM then operates on the raw margin, so callers
    must apply sigmoid to predictions before computing probabilistic metrics.

    Args:
        alpha: Positive-class weight (≈ fraction of negatives, e.g. 0.75–0.9).
        gamma: Focusing parameter (2.0 is the Lin et al. 2017 default).

    Returns:
        Callable fobj(preds, dataset) → (grad, hess) for lgb.train.
    """
    def fobj(preds: np.ndarray, dataset) -> tuple[np.ndarray, np.ndarray]:
        y = dataset.get_label()
        p = 1.0 / (1.0 + np.exp(-preds))
        grad = _focal_grad(p, y, alpha, gamma)
        h = 1e-4
        p_up = 1.0 / (1.0 + np.exp(-(preds + h)))
        p_dn = 1.0 / (1.0 + np.exp(-(preds - h)))
        hess = (_focal_grad(p_up, y, alpha, gamma) - _focal_grad(p_dn, y, alpha, gamma)) / (2.0 * h)
        hess = np.maximum(hess, 1e-6)
        return grad, hess

    return fobj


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


def load_groups(groups_path: Path | None, region_ids: list[str]) -> np.ndarray | None:
    """Load a region_id → genome group mapping for grouped cross-validation.

    Args:
        groups_path: TSV with columns region_id, genome_id (header optional);
                     None disables grouped CV.
        region_ids:  Ordered region IDs of the training matrix rows.

    Returns:
        np.ndarray of group labels aligned to region_ids, or None if unavailable.
        Regions absent from the mapping fall back to their own region_id as a
        singleton group (conservative: they never co-occur across folds).
    """
    if groups_path is None:
        return None
    if not groups_path.exists():
        log.warning("Groups file not found (%s) – falling back to ungrouped CV.", groups_path)
        return None

    gdf = pd.read_csv(groups_path, sep="\t", dtype=str, header=None)
    # Auto-detect header
    if gdf.iloc[0, 0].lower() in ("region_id", "region"):
        gdf = gdf.iloc[1:]
    mapping = dict(zip(gdf.iloc[:, 0], gdf.iloc[:, 1]))
    groups = np.array([mapping.get(rid, rid) for rid in region_ids])
    log.info("Loaded CV groups: %d regions → %d distinct genomes",
             len(groups), len(set(groups)))
    return groups


def load_features(
    features_path: Path,
    labels: dict[str, int],
    emb_path: Path | None = None,
    dom_path: Path | None = None,
    anchors_path: Path | None = None,
    neighborhoods_path: Path | None = None,
) -> tuple:
    """Load, optionally enrich, and align the feature matrix with the label vector.

    Regions present in features but absent from labels are dropped.  Regions
    in labels but absent from features generate a warning.

    Args:
        features_path:      Path to features.parquet from step 06.
        labels:             dict region_id → {0, 1} from :func:`load_labels`.
        emb_path:           Optional embeddings.parquet for mean⊕max pooling.
        dom_path:           Optional domains.tsv for TF-IDF encoding.
        anchors_path:       Optional anchors.tsv for has_large_sarp.
        neighborhoods_path: Optional neighborhoods.tsv (region→anchor map).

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

    # Optional feature engineering before the label join
    if any(p is not None for p in (emb_path, dom_path, anchors_path)):
        feat_df = engineer_features(
            feat_df, emb_path, dom_path, anchors_path, neighborhoods_path
        )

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
    groups: np.ndarray | None = None,
    focal: str = "off",
    focal_gamma: float = 2.0,
    imbalance_threshold: int = 20,
) -> tuple:
    """Run (optionally grouped) stratified k-fold cross-validation with LightGBM.

    Args:
        X:               Feature matrix, shape (N, F).
        y:               Binary label vector, shape (N,).
        feature_names:   Names for the F feature columns.
        n_folds:         Number of CV folds.
        early_stopping:  Rounds without improvement before stopping.
        num_boost_round: Maximum number of boosting rounds per fold.
        seed:            Random seed.
        groups:          Optional per-sample genome group labels. When provided,
                         StratifiedGroupKFold prevents any genome from appearing in
                         both train and validation folds (no cross-genome leakage).
        focal:           'off' (scale_pos_weight only), 'on' (always focal), or
                         'auto' (focal when imbalance ratio > imbalance_threshold).
        focal_gamma:     Focusing parameter for focal loss.
        imbalance_threshold: neg:pos ratio above which 'auto' switches to focal.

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
        from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    except ImportError as exc:
        log.error("Missing dependency: %s  (pip install lightgbm scikit-learn)", exc)
        sys.exit(1)

    # Decide whether focal loss is active (global imbalance drives 'auto')
    global_ratio = (y == 0).sum() / max(int(y.sum()), 1)
    use_focal = focal == "on" or (focal == "auto" and global_ratio > imbalance_threshold)
    if focal == "auto":
        log.info(
            "Imbalance ratio neg:pos = %.1f:1 (threshold %d) → focal loss %s",
            global_ratio, imbalance_threshold, "ENABLED" if use_focal else "disabled",
        )
    if use_focal:
        log.info("Using alpha-balanced focal-loss objective (gamma=%.1f).", focal_gamma)

    # Choose splitter: grouped (leakage-safe) when group labels are available
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y, groups)
        log.info("Cross-validation: StratifiedGroupKFold (%d folds, grouped by genome).", n_folds)
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y)
        log.warning(
            "Cross-validation: StratifiedKFold (%d folds, NOT grouped). "
            "Supply --groups to prevent cross-genome leakage in multi-genome training.",
            n_folds,
        )

    cv_rows: list[dict] = []
    importances: dict[str, dict] = {f: {"gain": [], "split": []} for f in feature_names}
    best_auc = -1.0
    best_model = None

    for fold_idx, (train_idx, val_idx) in enumerate(split_iter, start=1):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        n_pos_tr = int(y_tr.sum())
        n_neg_tr = int((y_tr == 0).sum())
        params = build_lgb_params(n_pos_tr, n_neg_tr, seed)

        fobj = None
        if use_focal:
            # scale_pos_weight and focal both rescale the positive class; using
            # both would double-count, so drop scale_pos_weight under focal and
            # fold the imbalance into focal's alpha instead.
            params.pop("scale_pos_weight", None)
            params["objective"] = None  # custom objective supplied via fobj
            alpha = n_neg_tr / max(n_pos_tr + n_neg_tr, 1)
            fobj = focal_objective(alpha=alpha, gamma=focal_gamma)

        dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_names, free_raw_data=False)
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, free_raw_data=False)

        callbacks = [
            lgb.early_stopping(stopping_rounds=early_stopping, verbose=False),
            lgb.log_evaluation(period=0),
        ]

        if fobj is not None:
            # Custom objective: drive early stopping with a custom AUC feval on
            # the sigmoid of the raw margin.
            def _focal_auc(preds, dataset):
                yv = dataset.get_label()
                pv = 1.0 / (1.0 + np.exp(-preds))
                score = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
                return "auc", score, True

            model = lgb.train(
                params, dtrain, num_boost_round=num_boost_round,
                valid_sets=[dval], valid_names=["val"],
                fobj=fobj, feval=_focal_auc, callbacks=callbacks,
            )
            raw_val = model.predict(X_val, num_iteration=model.best_iteration)
            prob_val = 1.0 / (1.0 + np.exp(-raw_val))
        else:
            model = lgb.train(
                params, dtrain, num_boost_round=num_boost_round,
                valid_sets=[dval], valid_names=["val"], callbacks=callbacks,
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
    # Optional feature-engineering inputs (enrich features at train time)
    parser.add_argument("--embeddings", type=Path, default=None, metavar="PARQUET",
                        help="embeddings.parquet (step 05) for mean⊕max pooling.")
    parser.add_argument("--domains", type=Path, default=None, metavar="TSV",
                        help="domains.tsv (step 04) for TF-IDF domain encoding.")
    parser.add_argument("--anchors", type=Path, default=None, metavar="TSV",
                        help="anchors.tsv (merge step) for has_large_sarp feature.")
    parser.add_argument("--neighborhoods", type=Path, default=None, metavar="TSV",
                        help="neighborhoods.tsv (step 03); region→anchor map for has_large_sarp.")
    parser.add_argument("--groups", type=Path, default=None, metavar="TSV",
                        help="region_id TAB genome_id; enables StratifiedGroupKFold.")
    parser.add_argument("--folds", type=int, default=5, metavar="K",
                        help="Number of stratified CV folds.")
    parser.add_argument("--num-boost-round", type=int, default=500, metavar="N",
                        help="Maximum LightGBM boosting rounds per fold.")
    parser.add_argument("--early-stopping", type=int, default=50, metavar="N",
                        help="Early stopping patience (rounds without val AUC improvement).")
    parser.add_argument("--focal", default="auto", choices=["off", "auto", "on"],
                        help="Focal-loss objective: 'auto' enables it above the imbalance "
                             "threshold; 'on'/'off' force it.")
    parser.add_argument("--focal-gamma", type=float, default=2.0, metavar="G",
                        help="Focal-loss focusing parameter.")
    parser.add_argument("--imbalance-threshold", type=int, default=20, metavar="R",
                        help="neg:pos ratio above which --focal=auto switches to focal loss.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity.")
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()
    args.model_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data (with optional feature engineering) ---
    labels = load_labels(args.labels)
    X, y, feature_names, region_ids = load_features(
        args.features, labels,
        emb_path=args.embeddings,
        dom_path=args.domains,
        anchors_path=args.anchors,
        neighborhoods_path=args.neighborhoods,
    )
    groups = load_groups(args.groups, region_ids)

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
        groups=groups,
        focal=args.focal,
        focal_gamma=args.focal_gamma,
        imbalance_threshold=args.imbalance_threshold,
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
