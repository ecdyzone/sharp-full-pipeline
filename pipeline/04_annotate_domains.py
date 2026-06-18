#!/usr/bin/env python3
"""
04_annotate_domains.py – Annotate neighbourhood proteins with Pfam domains.

Runs hmmscan against Pfam-A.hmm (or a pre-pressed database) and parses
the domain-table output to produce a tidy per-protein domain table.
Only the best hit per (protein, domain) pair (by independent E-value) is kept.
Region IDs are joined in from the neighbourhood_proteins.faa FASTA headers.

Usage:
    python pipeline/04_annotate_domains.py \\
        --proteins results/neighborhoods/neighborhood_proteins.faa \\
        --pfam-hmm /path/to/Pfam-A.hmm \\
        --outdir   results/domains/ \\
        --evalue   1e-5 \\
        --threads  8

Module usage:
    from pipeline.annotate_domains import main
    main(["--proteins", "neighborhood_proteins.faa",
          "--pfam-hmm", "Pfam-A.hmm", "--outdir", "results/domains/"])
"""

import argparse
import csv
import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("04_annotate_domains")

DOMAIN_COLUMNS = [
    "protein_id", "region_id",
    "domain_acc", "domain_name",
    "e_value", "score",
    "ali_start", "ali_end",
]


# ---------------------------------------------------------------------------
# Region ID extraction from FASTA headers
# ---------------------------------------------------------------------------


def load_region_map(faa_path: Path) -> dict[str, str]:
    """Parse region_id attributes from the neighbourhood protein FASTA headers.

    Bakta-style headers produced by step 03 have the format:
        >PROTEIN_ID region_id=REGION_ID

    Args:
        faa_path: Path to neighborhood_proteins.faa.

    Returns:
        Dictionary mapping protein_id → region_id.
    """
    from Bio import SeqIO  # lazy import

    region_map: dict[str, str] = {}
    for record in SeqIO.parse(str(faa_path), "fasta"):
        region_id = None
        for part in record.description.split():
            if part.startswith("region_id="):
                region_id = part.split("=", 1)[1]
                break
        region_map[record.id] = region_id or "unknown"
    log.info(
        "Loaded region_id for %d proteins from %s", len(region_map), faa_path
    )
    return region_map


# ---------------------------------------------------------------------------
# Pfam database preparation
# ---------------------------------------------------------------------------


def ensure_pressed(hmm_path: Path) -> None:
    """Run hmmpress on *hmm_path* if index files are absent or outdated.

    Checks for the .h3i index file as a proxy for a fully pressed database.

    Args:
        hmm_path: Path to a plain-text Pfam-A.hmm (or similar) file.
    """
    index_path = hmm_path.parent / (hmm_path.name + ".h3i")
    if index_path.exists():
        log.info("Pfam database already pressed: %s", hmm_path)
        return
    log.info("Pressing Pfam database with hmmpress: %s", hmm_path)
    cmd = ["hmmpress", "-f", str(hmm_path)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        log.error(
            "hmmpress failed (exit %d).\nstderr:\n%s",
            exc.returncode,
            exc.stderr.strip(),
        )
        raise


# ---------------------------------------------------------------------------
# hmmscan
# ---------------------------------------------------------------------------


def run_hmmscan(
    proteins: Path,
    hmm: Path,
    domtblout: Path,
    evalue: float,
    threads: int,
) -> None:
    """Run hmmscan against the Pfam database.

    Args:
        proteins:  Path to the query protein FASTA.
        hmm:       Path to the pressed Pfam HMM database.
        domtblout: Destination for the domain table output.
        evalue:    E-value cut-off applied to both sequence and domain levels.
        threads:   CPU threads.

    Raises:
        subprocess.CalledProcessError: On hmmscan failure.
    """
    cmd = [
        "hmmscan",
        "--domtblout", str(domtblout),
        "--cpu", str(threads),
        "-E", str(evalue),
        "--domE", str(evalue),
        "--noali",
        str(hmm),
        str(proteins),
    ]
    log.info("Running hmmscan (Pfam): %s", " ".join(cmd))
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        log.error(
            "hmmscan failed (exit %d).\nstderr:\n%s",
            exc.returncode,
            exc.stderr.strip(),
        )
        raise
    log.debug("hmmscan stdout (first 2k):\n%s", result.stdout[:2000])


# ---------------------------------------------------------------------------
# domtblout parsing
# ---------------------------------------------------------------------------


def parse_domtblout(path: Path, evalue_threshold: float) -> list[dict]:
    """Parse hmmscan domain-table output and keep best hit per (protein, domain).

    Column layout is identical to 02a_detect_sarp.py; see that module for the
    full field descriptions.  Here we keep per-domain details rather than
    collapsing to one best hit per protein.

    Strategy: for each (protein_id, domain_acc) pair, retain the record with
    the lowest independent E-value (column 12).

    Args:
        path:             Path to the domtblout file.
        evalue_threshold: Maximum i-Evalue to retain.

    Returns:
        List of dicts with keys matching DOMAIN_COLUMNS (minus region_id,
        which is joined later).
    """
    # Key: (protein_id, domain_acc) → best hit dict
    best: dict[tuple[str, str], dict] = {}

    with path.open() as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 23:
                continue
            try:
                hmm_name   = parts[0]
                hmm_acc    = parts[1].split(".")[0]  # strip version suffix e.g. PF00001.23
                protein_id = parts[3]
                i_evalue   = float(parts[12])
                dom_score  = float(parts[13])
                ali_start  = int(parts[17])
                ali_end    = int(parts[18])
            except (ValueError, IndexError) as exc:
                log.warning("Malformed domtblout line: %s", exc)
                continue

            if i_evalue > evalue_threshold:
                continue

            key = (protein_id, hmm_acc)
            if key not in best or i_evalue < best[key]["e_value_raw"]:
                best[key] = {
                    "protein_id":  protein_id,
                    "region_id":   "unknown",   # filled in later
                    "domain_acc":  hmm_acc,
                    "domain_name": hmm_name,
                    "e_value":     f"{i_evalue:.2e}",
                    "e_value_raw": i_evalue,
                    "score":       f"{dom_score:.2f}",
                    "ali_start":   ali_start,
                    "ali_end":     ali_end,
                }

    hits = list(best.values())
    log.info(
        "domtblout: %d unique (protein, domain) hits (i-Evalue ≤ %g)",
        len(hits),
        evalue_threshold,
    )
    return hits


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for Pfam domain annotation.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the output domains.tsv file.
    """
    parser = argparse.ArgumentParser(
        description="Annotate neighbourhood proteins with Pfam domains via hmmscan.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--proteins", type=Path, required=True, metavar="FAA",
        help="Neighbourhood protein FASTA (neighborhood_proteins.faa).",
    )
    parser.add_argument(
        "--pfam-hmm", type=Path, required=True, metavar="HMM",
        help="Pfam-A.hmm file (will be pressed if not already indexed).",
    )
    parser.add_argument(
        "--outdir", type=Path, default=Path("results/domains"), metavar="DIR",
        help="Output directory.",
    )
    parser.add_argument(
        "--evalue", type=float, default=1e-5,
        help="E-value cut-off for hmmscan (sequence and domain levels).",
    )
    parser.add_argument(
        "--threads", type=int, default=4,
        help="CPU threads for hmmscan.",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    for path, label in [(args.proteins, "--proteins"), (args.pfam_hmm, "--pfam-hmm")]:
        if not path.exists():
            log.error("%s not found: %s", label, path)
            sys.exit(1)

    args.outdir.mkdir(parents=True, exist_ok=True)

    # Load region_id map from FASTA headers
    region_map = load_region_map(args.proteins)

    # Ensure Pfam is pressed
    try:
        ensure_pressed(args.pfam_hmm)
    except subprocess.CalledProcessError:
        sys.exit(1)

    # Run hmmscan in a temp dir; keep raw domtblout as audit artefact in outdir
    raw_domtbl = args.outdir / "domains_raw.domtblout"
    with tempfile.TemporaryDirectory(prefix="sharp_pfam_") as tmp:
        tmp_domtbl = Path(tmp) / "domains_raw.domtblout"
        try:
            run_hmmscan(args.proteins, args.pfam_hmm, tmp_domtbl, args.evalue, args.threads)
        except subprocess.CalledProcessError:
            sys.exit(1)
        # Copy to outdir for audit
        raw_domtbl.write_bytes(tmp_domtbl.read_bytes())

    hits = parse_domtblout(raw_domtbl, args.evalue)

    # Join region_id from region_map
    for hit in hits:
        hit["region_id"] = region_map.get(hit["protein_id"], "unknown")

    # Sort by region_id, then protein_id, then e_value
    hits.sort(key=lambda h: (h["region_id"], h["protein_id"], h["e_value_raw"]))

    # Write output (drop internal e_value_raw key)
    output_tsv = args.outdir / "domains.tsv"
    with output_tsv.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=DOMAIN_COLUMNS, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(hits)

    elapsed = time.perf_counter() - t0
    log.info(
        "Summary: %d domain annotations written to %s | wall time: %.1f s",
        len(hits),
        output_tsv,
        elapsed,
    )
    return output_tsv


if __name__ == "__main__":
    main()
