#!/usr/bin/env python3
"""
09b_evaluate.py – Evaluate BGC candidates against ground-truth and/or antiSMASH.

Two independent evaluation modes (both optional, independently triggered):

  1. Ground-truth evaluation (--ground-truth)
     Accepts a TSV of known BGC coordinates for the analysed genome.
     Computes TP, FP, FN, precision, recall, F1 using coordinate overlap ≥ threshold.
     Format: contig TAB start TAB end TAB bgc_id  (0-based half-open, no header required)

  2. antiSMASH comparison (--antismash)
     Accepts an antiSMASH cluster summary TSV (any version) with at minimum
     three columns: Sequence (contig), Start, End.  S(H)ARP candidates are
     compared to antiSMASH clusters by coordinate overlap.
     Jaccard index is computed for pairs whose overlap ≥ min_overlap.

A candidate is classified as:
  TP       – overlaps a ground-truth BGC by ≥ min_overlap Jaccard
  FP       – no sufficiently overlapping ground-truth BGC
  Unknown  – ground-truth evaluation not requested

Output files (written to --outdir):
  evaluation_report.tsv   – per-candidate detail (region_id, match, overlap, result, …)
  evaluation_summary.tsv  – aggregate metrics (TP, FP, FN, precision, recall, F1)
  antismash_comparison.tsv – (if --antismash supplied) overlap matrix

Usage:
    python 09b_evaluate.py \\
        --candidates    results/bgc_candidates.tsv \\
        --ground-truth  data/ground_truth.tsv \\
        --antismash     data/antismash_clusters.tsv \\
        --outdir        results/evaluation/ \\
        --min-overlap   0.3

Ground-truth TSV format (tab-separated, header optional):
    contig   start   end   bgc_id
    CP003887 234567  258900  BGC0000001
    ...

antiSMASH TSV format (tab-separated, header required):
    Must contain columns named Sequence (or Contig), Start, End.
    Other columns (e.g. Product, BGC_type) are carried through.

Module usage:
    from pipeline.evaluate import main
    main(["--candidates", "results/bgc_candidates.tsv",
          "--ground-truth", "data/ground_truth.tsv"])
"""

import argparse
import csv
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
log = logging.getLogger("09b_evaluate")


# ---------------------------------------------------------------------------
# Overlap utilities
# ---------------------------------------------------------------------------


def jaccard(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Compute the Jaccard index (intersection / union) for two intervals.

    All coordinates are 0-based half-open: [start, end).

    Args:
        a_start, a_end: Interval A.
        b_start, b_end: Interval B.

    Returns:
        Jaccard index in [0, 1]; 0.0 if the intervals do not overlap.
    """
    inter_start = max(a_start, b_start)
    inter_end = min(a_end, b_end)
    inter = max(0, inter_end - inter_start)
    if inter == 0:
        return 0.0
    union = (a_end - a_start) + (b_end - b_start) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Ground-truth evaluation
# ---------------------------------------------------------------------------


def load_ground_truth(gt_path: Path) -> pd.DataFrame:
    """Load a ground-truth BGC coordinate file.

    Auto-detects whether a header row is present by checking if the second
    field of the first row is numeric.

    Args:
        gt_path: Path to TSV with columns contig, start, end[, bgc_id].

    Returns:
        DataFrame with columns: contig (str), start (int), end (int), bgc_id (str).

    Raises:
        SystemExit: If the file cannot be parsed.
    """
    rows: list[dict] = []
    with gt_path.open(newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for i, row in enumerate(reader):
            if len(row) < 3:
                continue
            contig, raw_start, raw_end = row[0], row[1], row[2]
            bgc_id = row[3] if len(row) > 3 else f"GT_{i}"
            # Skip header
            if not raw_start.lstrip("-").isdigit():
                if i == 0:
                    continue
                log.warning("Skipping non-numeric row %d: %s", i + 1, row)
                continue
            rows.append({
                "contig": contig.strip(),
                "start": int(raw_start),
                "end": int(raw_end),
                "bgc_id": bgc_id.strip(),
            })

    if not rows:
        log.error("No valid rows found in ground-truth file: %s", gt_path)
        sys.exit(1)

    gt_df = pd.DataFrame(rows)
    log.info("Loaded %d ground-truth BGCs from %s", len(gt_df), gt_path)
    return gt_df


def evaluate_against_ground_truth(
    candidates: pd.DataFrame,
    ground_truth: pd.DataFrame,
    min_overlap: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare candidates to ground-truth BGCs using Jaccard coordinate overlap.

    Args:
        candidates:   bgc_candidates.tsv DataFrame.
        ground_truth: Ground-truth DataFrame (contig, start, end, bgc_id).
        min_overlap:  Minimum Jaccard index to count as a match.

    Returns:
        Tuple (report_df, summary_df):
          report_df   – per-candidate detail with evaluation columns appended.
          summary_df  – single-row aggregate metrics.
    """
    report_rows: list[dict] = []

    for _, cand in candidates.iterrows():
        c_contig = str(cand["contig"])
        c_start = int(cand["start"])
        c_end = int(cand["end"])

        # Find ground-truth BGCs on the same contig
        same_contig_gt = ground_truth[ground_truth["contig"] == c_contig]

        best_jac = 0.0
        best_match = ""
        for _, gt in same_contig_gt.iterrows():
            jac = jaccard(c_start, c_end, int(gt["start"]), int(gt["end"]))
            if jac > best_jac:
                best_jac = jac
                best_match = str(gt["bgc_id"])

        result = "TP" if best_jac >= min_overlap else "FP"
        report_rows.append({
            "region_id": cand["region_id"],
            "contig": c_contig,
            "start": c_start,
            "end": c_end,
            "bgc_probability": cand["bgc_probability"],
            "match_bgc_id": best_match,
            "jaccard_overlap": round(best_jac, 4),
            "evaluation": result,
        })

    report_df = pd.DataFrame(report_rows)

    # FNs: ground-truth BGCs not matched by any TP candidate
    matched_gt_ids: set = set(
        r["match_bgc_id"] for r in report_rows if r["evaluation"] == "TP"
    )
    n_tp = int((report_df["evaluation"] == "TP").sum())
    n_fp = int((report_df["evaluation"] == "FP").sum())
    n_fn = sum(1 for gid in ground_truth["bgc_id"] if gid not in matched_gt_ids)

    prec = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0.0
    rec = n_tp / (n_tp + n_fn) if (n_tp + n_fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    summary_df = pd.DataFrame([{
        "n_candidates": len(candidates),
        "n_ground_truth": len(ground_truth),
        "n_tp": n_tp,
        "n_fp": n_fp,
        "n_fn": n_fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "min_overlap_threshold": min_overlap,
    }])

    log.info(
        "GT evaluation: TP=%d FP=%d FN=%d | precision=%.4f recall=%.4f F1=%.4f",
        n_tp, n_fp, n_fn, prec, rec, f1,
    )
    return report_df, summary_df


# ---------------------------------------------------------------------------
# antiSMASH comparison
# ---------------------------------------------------------------------------


def load_antismash(antismash_path: Path) -> pd.DataFrame:
    """Load an antiSMASH cluster summary TSV.

    Accepts antiSMASH tabular output.  The file must have a header row and
    contain at minimum one column named Sequence (or Contig), Start, End.

    Args:
        antismash_path: Path to antiSMASH cluster TSV.

    Returns:
        DataFrame with normalised columns: contig, start, end, plus all original columns.

    Raises:
        SystemExit: If required columns are missing.
    """
    df = pd.read_csv(antismash_path, sep="\t", dtype=str)

    # Normalise column names
    col_map: dict[str, str] = {}
    for col in df.columns:
        low = col.lower()
        if low in ("sequence", "contig", "seq_id", "seqid"):
            col_map[col] = "contig"
        elif low in ("start",):
            col_map[col] = "start"
        elif low in ("end", "stop"):
            col_map[col] = "end"
    df = df.rename(columns=col_map)

    for req in ("contig", "start", "end"):
        if req not in df.columns:
            log.error(
                "antiSMASH TSV missing required column '%s'. "
                "Available: %s",
                req, list(df.columns),
            )
            sys.exit(1)

    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    log.info("Loaded %d antiSMASH clusters from %s", len(df), antismash_path)
    return df


def compare_with_antismash(
    candidates: pd.DataFrame,
    antismash: pd.DataFrame,
    min_overlap: float,
) -> pd.DataFrame:
    """Cross-tabulate S(H)ARP candidates against antiSMASH clusters by overlap.

    For each pair (S(H)ARP candidate, antiSMASH cluster) on the same contig,
    computes Jaccard overlap.  Only pairs with overlap ≥ min_overlap are kept.

    Args:
        candidates: bgc_candidates.tsv DataFrame.
        antismash:  antiSMASH cluster DataFrame (normalised columns).
        min_overlap: Minimum Jaccard index to include a pair.

    Returns:
        DataFrame of overlapping pairs, sorted by jaccard_overlap descending.
    """
    rows: list[dict] = []
    for _, cand in candidates.iterrows():
        same = antismash[antismash["contig"] == str(cand["contig"])]
        for _, asrow in same.iterrows():
            jac = jaccard(
                int(cand["start"]), int(cand["end"]),
                int(asrow["start"]), int(asrow["end"]),
            )
            if jac >= min_overlap:
                row: dict = {
                    "sharp_region_id": cand["region_id"],
                    "sharp_contig": cand["contig"],
                    "sharp_start": cand["start"],
                    "sharp_end": cand["end"],
                    "sharp_probability": cand["bgc_probability"],
                    "as_start": asrow["start"],
                    "as_end": asrow["end"],
                    "jaccard_overlap": round(jac, 4),
                }
                # carry through optional antiSMASH columns
                for col in ("Product", "BGC_type", "product", "bgc_type"):
                    if col in asrow.index:
                        row[f"as_{col.lower()}"] = asrow[col]
                rows.append(row)

    comp_df = pd.DataFrame(rows).sort_values(
        "jaccard_overlap", ascending=False
    ).reset_index(drop=True)

    n_matched_sharp = comp_df["sharp_region_id"].nunique() if not comp_df.empty else 0
    log.info(
        "antiSMASH comparison: %d S(H)ARP candidates match ≥1 antiSMASH cluster "
        "at Jaccard ≥ %.2f (%d overlapping pairs total)",
        n_matched_sharp, min_overlap, len(comp_df),
    )
    return comp_df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for BGC candidate evaluation.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the evaluation output directory.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate BGC candidates against ground truth and/or antiSMASH.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--candidates", type=Path, required=True, metavar="TSV",
                        help="bgc_candidates.tsv from step 09a.")
    parser.add_argument("--ground-truth", type=Path, default=None, metavar="TSV",
                        help="Known BGC coordinates TSV (contig, start, end[, bgc_id]).")
    parser.add_argument("--antismash", type=Path, default=None, metavar="TSV",
                        help="antiSMASH cluster summary TSV for comparison.")
    parser.add_argument("--outdir", type=Path, default=Path("results/evaluation"),
                        metavar="DIR", help="Output directory.")
    parser.add_argument("--min-overlap", type=float, default=0.3, metavar="J",
                        help="Minimum Jaccard index to count as a match.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity.")
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    if not args.candidates.exists():
        log.error("Candidates file not found: %s", args.candidates)
        sys.exit(1)

    if args.ground_truth is None and args.antismash is None:
        log.error(
            "At least one of --ground-truth or --antismash must be supplied."
        )
        sys.exit(1)

    args.outdir.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(args.candidates, sep="\t", dtype=str)
    candidates["start"] = candidates["start"].astype(int)
    candidates["end"] = candidates["end"].astype(int)
    candidates["bgc_probability"] = candidates["bgc_probability"].astype(float)
    log.info("Loaded %d BGC candidates from %s", len(candidates), args.candidates)

    # --- Ground-truth evaluation ---
    summary_path = args.outdir / "evaluation_summary.tsv"
    report_path = args.outdir / "evaluation_report.tsv"

    if args.ground_truth is not None:
        gt_df = load_ground_truth(args.ground_truth)
        report_df, summary_df = evaluate_against_ground_truth(
            candidates, gt_df, args.min_overlap
        )
        report_df.to_csv(str(report_path), sep="\t", index=False)
        summary_df.to_csv(str(summary_path), sep="\t", index=False)
        log.info("Saved evaluation report → %s", report_path)
        log.info("Saved evaluation summary → %s", summary_path)
    else:
        # Write a stub report marking everything as Unknown
        stub = candidates[["region_id", "contig", "start", "end",
                            "bgc_probability"]].copy()
        stub["match_bgc_id"] = ""
        stub["jaccard_overlap"] = 0.0
        stub["evaluation"] = "Unknown"
        stub.to_csv(str(report_path), sep="\t", index=False)
        log.info("No ground truth provided – candidates marked as Unknown → %s",
                 report_path)

    # --- antiSMASH comparison ---
    if args.antismash is not None:
        as_df = load_antismash(args.antismash)
        comp_df = compare_with_antismash(candidates, as_df, args.min_overlap)
        comp_path = args.outdir / "antismash_comparison.tsv"
        comp_df.to_csv(str(comp_path), sep="\t", index=False)
        log.info("Saved antiSMASH comparison → %s", comp_path)

    elapsed = time.perf_counter() - t0
    log.info("Evaluation complete → %s | %.1f s", args.outdir, elapsed)
    return args.outdir


if __name__ == "__main__":
    main()
