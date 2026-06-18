#!/usr/bin/env python3
"""
09a_filter.py – Filter BGC predictions and enrich with neighbourhood metadata.

Takes raw predictions from step 08 and applies quality filters to produce a
curated set of BGC candidates ready for evaluation and reporting.

Inputs:
  --predictions   results/predictions.tsv    (step 08)
  --neighborhoods results/neighborhoods.tsv  (step 03)

Filters applied (all configurable):
  --threshold      minimum bgc_probability   (default 0.5)
  --min-proteins   minimum n_proteins        (default 3)
  --min-len        minimum region length (bp)(default 3 000)

Output schema (bgc_candidates.tsv):
  region_id        str   – neighbourhood region identifier
  contig           str   – sequence name
  start            int   – 0-based start coordinate (bp)
  end              int   – 0-based end coordinate (bp)
  region_len       int   – end − start (bp)
  n_proteins       int   – number of coding sequences in region
  anchor_ids       str   – anchor protein/hepta IDs (||-separated)
  bgc_probability  float – BGC posterior probability from classifier
  predicted_label  int   – 1 (always 1 in output, by definition of filtering)
  rank             int   – rank by bgc_probability (1 = most confident)

Usage:
    python 09a_filter.py \\
        --predictions   results/predictions.tsv \\
        --neighborhoods results/neighborhoods.tsv \\
        --output        results/bgc_candidates.tsv \\
        --threshold     0.5 \\
        --min-proteins  3 \\
        --min-len       3000

Module usage:
    from pipeline.filter import main
    main(["--predictions", "results/predictions.tsv",
          "--neighborhoods", "results/neighborhoods.tsv"])
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("09a_filter")

# Columns written to bgc_candidates.tsv (in this order)
CANDIDATE_COLUMNS = [
    "region_id",
    "contig",
    "start",
    "end",
    "region_len",
    "n_proteins",
    "anchor_ids",
    "bgc_probability",
    "predicted_label",
    "rank",
]


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------


def filter_candidates(
    pred_df: pd.DataFrame,
    neigh_df: pd.DataFrame,
    threshold: float,
    min_proteins: int,
    min_len: int,
) -> pd.DataFrame:
    """Join predictions with neighbourhood metadata and apply quality filters.

    Args:
        pred_df:      DataFrame with columns region_id, bgc_probability, predicted_label.
        neigh_df:     DataFrame with columns from neighborhoods.tsv.
        threshold:    Minimum bgc_probability to retain a candidate.
        min_proteins: Minimum number of proteins in the neighbourhood.
        min_len:      Minimum region length in base pairs.

    Returns:
        Filtered and ranked DataFrame with CANDIDATE_COLUMNS.
    """
    # Coerce numeric types in neighborhoods
    neigh_df = neigh_df.copy()
    neigh_df["start"] = neigh_df["start"].astype(int)
    neigh_df["end"] = neigh_df["end"].astype(int)
    neigh_df["n_proteins"] = neigh_df["n_proteins"].astype(int)
    neigh_df["region_len"] = neigh_df["end"] - neigh_df["start"]

    # Step 1: keep only positive predictions above threshold
    positive = pred_df[
        (pred_df["predicted_label"] == 1) &
        (pred_df["bgc_probability"] >= threshold)
    ].copy()
    log.info(
        "After probability filter (≥%.2f): %d / %d regions",
        threshold, len(positive), len(pred_df),
    )

    # Step 2: merge with neighbourhood metadata
    merged = positive.merge(neigh_df, on="region_id", how="inner")
    n_after_join = len(merged)
    if n_after_join < len(positive):
        log.warning(
            "%d predicted regions not found in neighborhoods.tsv (dropped).",
            len(positive) - n_after_join,
        )

    # Step 3: size filters
    before = len(merged)
    merged = merged[merged["n_proteins"] >= min_proteins]
    log.info(
        "After min_proteins filter (≥%d): %d / %d regions",
        min_proteins, len(merged), before,
    )

    before = len(merged)
    merged = merged[merged["region_len"] >= min_len]
    log.info(
        "After min_len filter (≥%d bp): %d / %d regions",
        min_len, len(merged), before,
    )

    if merged.empty:
        log.warning("No BGC candidates passed all filters.")
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)

    # Step 4: rank by probability (descending)
    merged = merged.sort_values("bgc_probability", ascending=False)
    merged["rank"] = range(1, len(merged) + 1)

    # Ensure anchor_ids column exists (may be absent if neigh_df is minimal)
    if "anchor_ids" not in merged.columns:
        merged["anchor_ids"] = ""

    return merged[CANDIDATE_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for BGC candidate filtering.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the generated bgc_candidates.tsv file.
    """
    parser = argparse.ArgumentParser(
        description="Filter BGC predictions and enrich with neighbourhood metadata.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--predictions", type=Path, required=True, metavar="TSV",
                        help="predictions.tsv from step 08.")
    parser.add_argument("--neighborhoods", type=Path, required=True, metavar="TSV",
                        help="neighborhoods.tsv from step 03.")
    parser.add_argument("--output", type=Path,
                        default=Path("results/bgc_candidates.tsv"),
                        metavar="TSV", help="Output BGC candidates TSV.")
    parser.add_argument("--threshold", type=float, default=0.5, metavar="P",
                        help="Minimum bgc_probability to retain a candidate.")
    parser.add_argument("--min-proteins", type=int, default=3, metavar="N",
                        help="Minimum number of proteins in the neighbourhood.")
    parser.add_argument("--min-len", type=int, default=3000, metavar="BP",
                        help="Minimum region length in base pairs.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity.")
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    for p in [args.predictions, args.neighborhoods]:
        if not p.exists():
            log.error("Required input not found: %s", p)
            sys.exit(1)

    pred_df = pd.read_csv(args.predictions, sep="\t", dtype={"region_id": str})
    neigh_df = pd.read_csv(args.neighborhoods, sep="\t", dtype=str)

    candidates = filter_candidates(
        pred_df, neigh_df,
        threshold=args.threshold,
        min_proteins=args.min_proteins,
        min_len=args.min_len,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(str(args.output), sep="\t", index=False)

    elapsed = time.perf_counter() - t0
    log.info(
        "Wrote %d BGC candidates → %s | %.1f s",
        len(candidates), args.output, elapsed,
    )
    return args.output


if __name__ == "__main__":
    main()
