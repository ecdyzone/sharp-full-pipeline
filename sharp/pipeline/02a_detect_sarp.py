#!/usr/bin/env python3
"""
02a_detect_sarp.py – Detect SARP regulatory proteins via hmmscan.

Searches annotated proteins against the SARP HMM database and classifies
each hit by protein architecture:
    small  – HTH-BTAD only          (< 250 aa)
    medium – HTH-BTAD + NB-ARC      (250–450 aa)
    large  – HTH-BTAD + TPR/AAA/LuxR (> 450 aa)

Genomic coordinates (contig, start, end, strand) are sourced from the
companion GenBank file produced by Bakta.

Usage:
    python pipeline/02a_detect_sarp.py \\
        --proteins results/annotation/annotated.faa \\
        --gbk      results/annotation/annotated.gbk \\
        --hmm      models/sarp_models.hmm \\
        --output   results/anchors_sarp.tsv \\
        --evalue   1e-5

Module usage:
    from pipeline.detect_sarp import main
    main(["--proteins", "annotated.faa", "--gbk", "annotated.gbk",
          "--hmm", "models/sarp_models.hmm", "--output", "anchors_sarp.tsv"])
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
log = logging.getLogger("02a_detect_sarp")

# Protein-length thresholds for SARP size classification
SMALL_THRESHOLD = 250
LARGE_THRESHOLD = 450


# ---------------------------------------------------------------------------
# GenBank coordinate extraction
# ---------------------------------------------------------------------------


def load_protein_coordinates(gbk_path: Path) -> dict[str, dict]:
    """Build a protein_id → genomic coordinate map from a Bakta GenBank file.

    Iterates all CDS features across all contigs and extracts location
    information from 'protein_id' and 'locus_tag' qualifiers.

    Args:
        gbk_path: Path to the annotated .gbk file (may contain multiple records).

    Returns:
        Dictionary mapping protein_id (str) → dict with keys:
            'contig' (str), 'start' (int, 0-based), 'end' (int, 0-based),
            'strand' (str, '+' or '-').
    """
    from Bio import SeqIO  # lazy import: biopython only needed at runtime

    coords: dict[str, dict] = {}
    for record in SeqIO.parse(str(gbk_path), "genbank"):
        contig = record.id
        for feature in record.features:
            if feature.type != "CDS":
                continue
            qualifiers = feature.qualifiers
            # Prefer 'protein_id', fall back to 'locus_tag'
            prot_id = (
                qualifiers.get("protein_id", [None])[0]
                or qualifiers.get("locus_tag", [None])[0]
            )
            if not prot_id:
                continue
            coords[prot_id] = {
                "contig": contig,
                "start": int(feature.location.start),  # 0-based
                "end": int(feature.location.end),       # 0-based exclusive
                "strand": "+" if feature.location.strand == 1 else "-",
            }
    log.info("Loaded coordinates for %d CDS features from %s", len(coords), gbk_path)
    return coords


# ---------------------------------------------------------------------------
# FASTA protein length extraction
# ---------------------------------------------------------------------------


def load_protein_lengths(faa_path: Path) -> dict[str, int]:
    """Read protein lengths from a FASTA file.

    Args:
        faa_path: Path to the protein FASTA (e.g. annotated.faa).

    Returns:
        Dictionary mapping sequence ID to sequence length.
    """
    from Bio import SeqIO  # lazy import

    lengths: dict[str, int] = {}
    for record in SeqIO.parse(str(faa_path), "fasta"):
        lengths[record.id] = len(record.seq)
    log.info("Loaded lengths for %d proteins from %s", len(lengths), faa_path)
    return lengths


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
    """Run hmmscan against the SARP HMM database.

    Args:
        proteins:  Path to the query protein FASTA.
        hmm:       Path to the pressed SARP HMM database.
        domtblout: Output path for the domain table (--domtblout).
        evalue:    Sequence-level E-value threshold (-E flag).
        threads:   Number of CPU threads (--cpu).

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
    log.info("Running hmmscan: %s", " ".join(cmd))
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        log.error(
            "hmmscan failed (exit %d).\nstderr:\n%s",
            exc.returncode,
            exc.stderr.strip(),
        )
        raise
    log.debug("hmmscan stdout:\n%s", result.stdout[:2000])


# ---------------------------------------------------------------------------
# domtblout parsing
# ---------------------------------------------------------------------------


def parse_domtblout(path: Path, evalue_threshold: float) -> dict[str, dict]:
    """Parse hmmscan --domtblout output and aggregate best hits per protein.

    domtblout column layout (space-separated, '#' lines are comments):
        0  target name (HMM profile name)
        1  target accession
        2  tlen (HMM consensus length)
        3  query name (protein ID)
        4  query accession
        5  qlen (protein length)
        6  full-seq E-value
        7  full-seq score
        8  full-seq bias
        9  domain #
       10  total domains
       11  c-Evalue
       12  i-Evalue
       13  domain score
       14  domain bias
       15  hmm from / 16 hmm to
       17  ali from / 18 ali to
       19  env from / 20 env to
       21  accuracy
       22+ description of target

    A protein may match multiple SARP HMM sub-models.  We keep the single
    best (lowest full-seq E-value) hit per protein_id.

    Args:
        path:             Path to the domtblout file.
        evalue_threshold: Maximum full-sequence E-value to retain.

    Returns:
        Dictionary mapping protein_id → dict with keys:
            'hmm_name' (str), 'protein_len' (int), 'hmm_score' (float),
            'e_value' (float), 'all_hmm_names' (set[str]).
    """
    # protein_id → best-hit dict
    best: dict[str, dict] = {}

    with path.open() as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 23:
                continue
            try:
                seq_evalue = float(parts[6])
                seq_score = float(parts[7])
                protein_id = parts[3]
                protein_len = int(parts[5])
                hmm_name = parts[0]
            except (ValueError, IndexError) as exc:
                log.warning("Malformed domtblout line (skipping): %s", exc)
                continue

            if seq_evalue > evalue_threshold:
                continue

            if protein_id not in best or seq_evalue < best[protein_id]["e_value"]:
                best[protein_id] = {
                    "hmm_name": hmm_name,
                    "protein_len": protein_len,
                    "hmm_score": seq_score,
                    "e_value": seq_evalue,
                    "all_hmm_names": {hmm_name},
                }
            else:
                best[protein_id]["all_hmm_names"].add(hmm_name)

    log.info(
        "domtblout: %d proteins pass E-value ≤ %g", len(best), evalue_threshold
    )
    return best


# ---------------------------------------------------------------------------
# SARP classification
# ---------------------------------------------------------------------------


def classify_sarp(protein_len: int, hmm_names: set[str]) -> str:
    """Classify a SARP hit into small / medium / large based on length and domains.

    Classification rules (from the S(H)ARP specification):
        small  – HTH-BTAD only          : protein_len < 250 aa
        medium – HTH-BTAD + NB-ARC      : 250 ≤ protein_len ≤ 450 aa
        large  – HTH-BTAD + TPR/AAA/LuxR: protein_len > 450 aa

    The domain heuristic is a secondary annotation; the primary filter is
    protein length because the SARP HMM database may not resolve all sub-models.

    Args:
        protein_len: Number of amino acid residues in the full protein.
        hmm_names:   Set of HMM profile names matched by this protein.

    Returns:
        One of 'small', 'medium', or 'large'.
    """
    if protein_len < SMALL_THRESHOLD:
        return "small"
    elif protein_len <= LARGE_THRESHOLD:
        return "medium"
    else:
        return "large"


# ---------------------------------------------------------------------------
# TSV output
# ---------------------------------------------------------------------------

ANCHOR_COLUMNS = [
    "contig", "start", "end", "strand",
    "protein_id", "sarp_type", "hmm_score", "e_value",
]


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
    """CLI and module entry point for SARP detection.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the output anchors_sarp.tsv file.
    """
    parser = argparse.ArgumentParser(
        description="Detect SARP proteins via hmmscan and output anchor coordinates.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--proteins",
        type=Path,
        required=True,
        metavar="FAA",
        help="Annotated protein FASTA (Bakta annotated.faa).",
    )
    parser.add_argument(
        "--gbk",
        type=Path,
        required=True,
        metavar="GBK",
        help="Annotated GenBank file for coordinate look-up.",
    )
    parser.add_argument(
        "--hmm",
        type=Path,
        required=True,
        metavar="HMM",
        help="SARP HMM database (models/sarp_models.hmm).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/anchors_sarp.tsv"),
        metavar="TSV",
        help="Output anchor TSV.",
    )
    parser.add_argument(
        "--evalue",
        type=float,
        default=1e-5,
        help="E-value cut-off for hmmscan.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for hmmscan.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    for path, label in [
        (args.proteins, "--proteins"),
        (args.gbk, "--gbk"),
        (args.hmm, "--hmm"),
    ]:
        if not path.exists():
            log.error("%s file not found: %s", label, path)
            sys.exit(1)

    # Load coordinate map from GBK
    coord_map = load_protein_coordinates(args.gbk)

    # Run hmmscan in a temporary directory
    with tempfile.TemporaryDirectory(prefix="sharp_sarp_") as tmp:
        domtblout = Path(tmp) / "sarp_hits.domtblout"
        try:
            run_hmmscan(args.proteins, args.hmm, domtblout, args.evalue, args.threads)
        except subprocess.CalledProcessError:
            sys.exit(1)

        hits = parse_domtblout(domtblout, args.evalue)

    # Build output rows
    rows: list[dict] = []
    n_no_coords = 0
    for protein_id, hit in hits.items():
        if protein_id not in coord_map:
            log.warning("No genomic coordinates for protein %s — skipping", protein_id)
            n_no_coords += 1
            continue
        coord = coord_map[protein_id]
        sarp_type = classify_sarp(hit["protein_len"], hit["all_hmm_names"])
        rows.append({
            "contig":     coord["contig"],
            "start":      coord["start"],
            "end":        coord["end"],
            "strand":     coord["strand"],
            "protein_id": protein_id,
            "sarp_type":  sarp_type,
            "hmm_score":  f"{hit['hmm_score']:.2f}",
            "e_value":    f"{hit['e_value']:.2e}",
        })

    if n_no_coords:
        log.warning(
            "%d SARP hits had no GenBank coordinates and were excluded.", n_no_coords
        )

    # Sort by contig, then start position
    rows.sort(key=lambda r: (r["contig"], int(r["start"])))

    n_written = write_anchors(rows, args.output)
    elapsed = time.perf_counter() - t0
    log.info(
        "Summary: %d SARP anchors written to %s | wall time: %.1f s",
        n_written,
        args.output,
        elapsed,
    )
    return args.output


if __name__ == "__main__":
    main()
