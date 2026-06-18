#!/usr/bin/env python3
"""
02b_detect_heptarepeats.py – Detect afsR-box heptameric repeat motifs via FIMO.

Runs FIMO (part of the MEME Suite) against a genome FASTA using the afsR-box
PWM, then parses and filters the results into the shared anchor TSV schema.

Usage:
    python pipeline/02b_detect_heptarepeats.py \\
        --genome genome.fasta \\
        --motif  data/motifs/afsR_box.meme \\
        --outdir results/fimo/ \\
        --output results/anchors_hepta.tsv \\
        --pvalue 1e-4

Module usage:
    from pipeline.detect_heptarepeats import main
    main(["--genome", "genome.fasta", "--motif", "afsR_box.meme",
          "--outdir", "results/fimo/", "--output", "anchors_hepta.tsv"])
"""

import argparse
import csv
import logging
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("02b_detect_heptarepeats")

ANCHOR_COLUMNS = [
    "contig", "start", "end", "strand",
    "protein_id", "sarp_type", "hmm_score", "e_value",
]


# ---------------------------------------------------------------------------
# FIMO
# ---------------------------------------------------------------------------


def run_fimo(genome: Path, motif: Path, outdir: Path, pvalue: float) -> Path:
    """Run FIMO to scan *genome* for *motif* occurrences.

    Writes results to *outdir*/fimo.tsv.  Passing --thresh applies the
    p-value cut-off directly within FIMO so the output is already filtered.

    Args:
        genome: Input genome FASTA (all contigs concatenated or split).
        motif:  MEME-format motif file.
        outdir: Output directory for FIMO files.
        pvalue: P-value threshold (--thresh argument).

    Returns:
        Path to the fimo.tsv output file.

    Raises:
        subprocess.CalledProcessError: On FIMO failure.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "fimo",
        "--thresh", str(pvalue),
        "--oc", str(outdir),
        "--verbosity", "1",
        str(motif),
        str(genome),
    ]
    log.info("Running FIMO: %s", " ".join(cmd))
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        log.error(
            "FIMO failed (exit %d).\nstderr:\n%s",
            exc.returncode,
            exc.stderr.strip(),
        )
        raise
    log.debug("FIMO stdout:\n%s", result.stdout[:2000])

    tsv_path = outdir / "fimo.tsv"
    if not tsv_path.exists():
        raise FileNotFoundError(f"FIMO did not produce expected output: {tsv_path}")
    return tsv_path


# ---------------------------------------------------------------------------
# FIMO TSV parsing
# ---------------------------------------------------------------------------


def parse_fimo_tsv(tsv_path: Path, pvalue_threshold: float) -> list[dict]:
    """Parse FIMO's fimo.tsv output into structured hit records.

    FIMO TSV columns (tab-separated, '#'-prefixed comment lines):
        motif_id | motif_alt_id | sequence_name | start | stop |
        strand | score | p-value | q-value | matched_sequence

    FIMO uses 1-based, inclusive coordinates; this function converts to
    0-based half-open intervals [start, end) to match Bakta's GBK convention.

    Args:
        tsv_path:         Path to fimo.tsv.
        pvalue_threshold: Maximum p-value to keep.

    Returns:
        List of dicts with keys:
            'contig' (str), 'start' (int, 0-based), 'end' (int, 0-based),
            'strand' (str), 'score' (float), 'pvalue' (float).
    """
    hits: list[dict] = []

    with tsv_path.open(newline="") as fh:
        for line in fh:
            # Skip comment/header lines
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            # Header row
            if parts[0].lower() in ("motif_id", "motif_alt_id"):
                continue
            try:
                contig = parts[2]
                start_1based = int(parts[3])
                stop_1based  = int(parts[4])
                strand       = parts[5] if parts[5] in ("+", "-") else "+"
                score        = float(parts[6])
                pvalue       = float(parts[7])
            except (ValueError, IndexError) as exc:
                log.warning("Malformed FIMO line (skipping): %s | %s", exc, line.strip())
                continue

            if pvalue > pvalue_threshold:
                continue

            hits.append({
                "contig": contig,
                "start":  start_1based - 1,      # → 0-based
                "end":    stop_1based,            # 0-based exclusive (= 1-based stop)
                "strand": strand,
                "score":  score,
                "pvalue": pvalue,
            })

    log.info(
        "FIMO: %d hits pass p-value ≤ %g in %s", len(hits), pvalue_threshold, tsv_path
    )
    return hits


# ---------------------------------------------------------------------------
# Anchor record construction
# ---------------------------------------------------------------------------


def hits_to_anchors(hits: list[dict]) -> list[dict]:
    """Convert FIMO hits to the shared anchor TSV schema.

    The 'protein_id' field is synthesised from the genomic coordinates
    (since heptarepeat hits are not CDS features).  'sarp_type' is set to
    'heptarepeat'.  'hmm_score' and 'e_value' are populated from the FIMO
    score and p-value respectively.

    Args:
        hits: List of dicts from parse_fimo_tsv.

    Returns:
        List of dicts with keys matching ANCHOR_COLUMNS.
    """
    anchors: list[dict] = []
    for h in hits:
        protein_id = f"hepta_{h['contig']}_{h['start']}_{h['end']}"
        anchors.append({
            "contig":     h["contig"],
            "start":      h["start"],
            "end":        h["end"],
            "strand":     h["strand"],
            "protein_id": protein_id,
            "sarp_type":  "heptarepeat",
            "hmm_score":  f"{h['score']:.4f}",
            "e_value":    f"{h['pvalue']:.2e}",
        })
    return anchors


def write_anchors(rows: list[dict], output: Path) -> int:
    """Write anchor records to a TSV file.

    Args:
        rows:   List of dicts with keys matching ANCHOR_COLUMNS.
        output: Destination TSV path.

    Returns:
        Number of rows written.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=ANCHOR_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for heptarepeat detection.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the output anchors_hepta.tsv file.
    """
    parser = argparse.ArgumentParser(
        description="Detect afsR-box heptameric repeat motifs via FIMO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--genome",
        type=Path,
        required=True,
        metavar="FASTA",
        help="Input genome FASTA.",
    )
    parser.add_argument(
        "--motif",
        type=Path,
        default=Path("data/motifs/afsR_box.meme"),
        metavar="MEME",
        help="MEME-format afsR-box motif file.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/fimo"),
        metavar="DIR",
        help="Directory for FIMO output files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/anchors_hepta.tsv"),
        metavar="TSV",
        help="Output anchor TSV.",
    )
    parser.add_argument(
        "--pvalue",
        type=float,
        default=1e-4,
        help="P-value threshold for FIMO (--thresh).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    for path, label in [(args.genome, "--genome"), (args.motif, "--motif")]:
        if not path.exists():
            log.error("%s file not found: %s", label, path)
            sys.exit(1)

    try:
        tsv_path = run_fimo(args.genome, args.motif, args.outdir, args.pvalue)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        log.error("%s", exc)
        sys.exit(1)

    hits    = parse_fimo_tsv(tsv_path, args.pvalue)
    anchors = hits_to_anchors(hits)

    # Sort by contig, then start
    anchors.sort(key=lambda r: (r["contig"], int(r["start"])))

    n_written = write_anchors(anchors, args.output)
    elapsed   = time.perf_counter() - t0
    log.info(
        "Summary: %d heptarepeat anchors written to %s | wall time: %.1f s",
        n_written,
        args.output,
        elapsed,
    )
    return args.output


if __name__ == "__main__":
    main()
