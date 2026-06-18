#!/usr/bin/env python3
"""
merge_anchors.py – Merge SARP and heptarepeat anchor files into a single table.

Concatenates anchors_sarp.tsv and anchors_hepta.tsv, then deduplicates
anchors that are within 500 bp of each other on the same contig, keeping
the anchor with the highest hmm_score in each cluster.

Usage:
    python pipeline/merge_anchors.py \\
        --sarp   results/anchors_sarp.tsv \\
        --hepta  results/anchors_hepta.tsv \\
        --output results/anchors.tsv \\
        --window 500

Module usage:
    from pipeline.merge_anchors import main
    main(["--sarp", "anchors_sarp.tsv", "--hepta", "anchors_hepta.tsv",
          "--output", "anchors.tsv"])
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("merge_anchors")

ANCHOR_COLUMNS = [
    "contig", "start", "end", "strand",
    "protein_id", "sarp_type", "hmm_score", "e_value",
]


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_anchors(tsv_path: Path) -> list[dict]:
    """Load an anchor TSV into a list of row dicts.

    Rows with missing or malformed numeric fields are skipped with a warning.

    Args:
        tsv_path: Path to a TSV file with ANCHOR_COLUMNS header.

    Returns:
        List of row dicts (all values remain strings as in the file).
    """
    rows: list[dict] = []
    if not tsv_path.exists():
        log.warning("Anchor file not found, skipping: %s", tsv_path)
        return rows

    with tsv_path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for i, row in enumerate(reader, start=2):
            # Validate required numeric fields
            try:
                int(row["start"])
                int(row["end"])
                float(row["hmm_score"])
            except (KeyError, ValueError) as exc:
                log.warning("Skipping malformed row %d in %s: %s", i, tsv_path.name, exc)
                continue
            rows.append(dict(row))

    log.info("Loaded %d anchors from %s", len(rows), tsv_path)
    return rows


def write_anchors(rows: list[dict], output: Path) -> int:
    """Write merged and deduplicated anchors to a TSV.

    Args:
        rows:   List of anchor dicts with ANCHOR_COLUMNS keys.
        output: Destination TSV path.

    Returns:
        Number of rows written.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=ANCHOR_COLUMNS, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def deduplicate_anchors(anchors: list[dict], window: int) -> list[dict]:
    """Deduplicate overlapping anchors using a greedy sweep-line algorithm.

    Anchors on the same contig whose start positions differ by less than
    *window* bp are clustered together. The cluster representative is the
    anchor with the highest hmm_score.  Ties are broken by lowest e_value.

    Algorithm:
        1. Sort by (contig, start).
        2. Walk linearly; open a new cluster when the current anchor's start
           exceeds the cluster boundary (last start + window).
        3. Emit the best anchor from each closed cluster.

    Args:
        anchors: List of anchor dicts (may be unsorted).
        window:  Maximum inter-anchor distance (in bp) to consider duplicate.

    Returns:
        Deduplicated list sorted by (contig, start).
    """
    if not anchors:
        return []

    # Sort: contig alphabetically, then by genomic start
    sorted_anchors = sorted(anchors, key=lambda r: (r["contig"], int(r["start"])))

    result: list[dict] = []
    cluster: list[dict] = [sorted_anchors[0]]
    cluster_ref_start = int(sorted_anchors[0]["start"])

    def _best(cluster_rows: list[dict]) -> dict:
        """Return the highest-scoring anchor from a cluster.

        Args:
            cluster_rows: Non-empty list of anchor dicts in one cluster.

        Returns:
            The anchor dict with the maximum hmm_score (ties broken by e_value).
        """
        return max(
            cluster_rows,
            key=lambda r: (float(r["hmm_score"]), -float(r["e_value"])),
        )

    for anchor in sorted_anchors[1:]:
        same_contig = anchor["contig"] == cluster[0]["contig"]
        within_window = int(anchor["start"]) - cluster_ref_start < window

        if same_contig and within_window:
            cluster.append(anchor)
            # Extend cluster boundary to the furthest start seen
            cluster_ref_start = max(cluster_ref_start, int(anchor["start"]))
        else:
            result.append(_best(cluster))
            cluster = [anchor]
            cluster_ref_start = int(anchor["start"])

    result.append(_best(cluster))  # flush final cluster

    n_removed = len(anchors) - len(result)
    log.info(
        "Deduplication: %d anchors in → %d out (removed %d within %d bp)",
        len(anchors),
        len(result),
        n_removed,
        window,
    )
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for anchor merging.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the merged anchors.tsv output file.
    """
    parser = argparse.ArgumentParser(
        description="Merge and deduplicate SARP + heptarepeat anchor files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sarp",
        type=Path,
        default=Path("results/anchors_sarp.tsv"),
        metavar="TSV",
        help="SARP anchor TSV from 02a_detect_sarp.py.",
    )
    parser.add_argument(
        "--hepta",
        type=Path,
        default=Path("results/anchors_hepta.tsv"),
        metavar="TSV",
        help="Heptarepeat anchor TSV from 02b_detect_heptarepeats.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/anchors.tsv"),
        metavar="TSV",
        help="Merged output anchor TSV.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=500,
        metavar="BP",
        help="Maximum distance (bp) between anchors to consider duplicates.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    sarp_rows  = load_anchors(args.sarp)
    hepta_rows = load_anchors(args.hepta)

    all_anchors = sarp_rows + hepta_rows
    if not all_anchors:
        log.warning("No anchors from either source. Output will be empty.")

    log.info(
        "Combined: %d SARP + %d heptarepeat = %d anchors before deduplication",
        len(sarp_rows),
        len(hepta_rows),
        len(all_anchors),
    )

    deduped = deduplicate_anchors(all_anchors, args.window)
    n_written = write_anchors(deduped, args.output)

    elapsed = time.perf_counter() - t0
    log.info(
        "Summary: %d anchors written to %s | wall time: %.1f s",
        n_written,
        args.output,
        elapsed,
    )
    return args.output


if __name__ == "__main__":
    main()
