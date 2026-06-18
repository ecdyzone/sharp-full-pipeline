#!/usr/bin/env python3
"""
03_extract_neighborhood.py – Extract genomic neighbourhoods around BGC anchors.

For each anchor in anchors.tsv, expands a window of ±20 genes OR ±20 000 bp
(whichever is larger) around the anchor's genomic position.  Overlapping
windows from anchors within 5 kb of each other are merged into a single region.

Outputs:
    neighborhoods.tsv          – region metadata
    neighborhood_proteins.faa  – protein FASTA (header includes region_id)
    neighborhood_dna.fna       – raw nucleotide FASTA per region

Usage:
    python pipeline/03_extract_neighborhood.py \\
        --anchors results/anchors.tsv \\
        --gbk     results/annotation/annotated.gbk \\
        --outdir  results/neighborhoods/ \\
        --genes   20 \\
        --kbp     20 \\
        --cluster-dist 5000

Module usage:
    from pipeline.extract_neighborhood import main
    main(["--anchors", "anchors.tsv", "--gbk", "annotated.gbk",
          "--outdir", "results/neighborhoods/"])
"""

import argparse
import csv
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("03_extract_neighborhood")

NEIGHBORHOOD_TSV_COLUMNS = [
    "region_id", "contig", "start", "end", "n_proteins", "anchor_ids",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_anchors(tsv_path: Path) -> list[dict]:
    """Load anchor records from a TSV file.

    Args:
        tsv_path: Path to the merged anchors TSV.

    Returns:
        List of dicts with at minimum keys: contig, start, end, protein_id.
    """
    anchors: list[dict] = []
    with tsv_path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            try:
                row["start"] = int(row["start"])
                row["end"]   = int(row["end"])
            except (KeyError, ValueError) as exc:
                log.warning("Skipping malformed anchor row: %s", exc)
                continue
            anchors.append(row)
    log.info("Loaded %d anchors from %s", len(anchors), tsv_path)
    return anchors


def load_gbk(gbk_path: Path) -> dict:
    """Parse a Bakta GenBank file into a contig-id keyed dictionary.

    Args:
        gbk_path: Path to the multi-record GenBank file.

    Returns:
        Dictionary mapping contig ID → SeqRecord.
    """
    from Bio import SeqIO  # lazy import

    records: dict = {}
    for rec in SeqIO.parse(str(gbk_path), "genbank"):
        records[rec.id] = rec
    log.info("Loaded %d contig records from %s", len(records), gbk_path)
    return records


# ---------------------------------------------------------------------------
# CDS feature helpers
# ---------------------------------------------------------------------------


def get_sorted_cds(record) -> list:
    """Return all CDS features of a SeqRecord sorted by genomic start.

    Args:
        record: A BioPython SeqRecord (one contig).

    Returns:
        List of FeatureLocation-capable Feature objects sorted by .location.start.
    """
    return sorted(
        [f for f in record.features if f.type == "CDS"],
        key=lambda f: int(f.location.start),
    )


def find_anchor_cds_index(cds_list: list, anchor_mid: int) -> int:
    """Find the index of the CDS closest to the anchor midpoint.

    Uses a linear scan; for the expected number of CDS features per contig
    (typically < 10 000) this is fast enough.

    Args:
        cds_list:   Sorted list of CDS features.
        anchor_mid: Midpoint of the anchor interval (0-based).

    Returns:
        Index into cds_list of the nearest CDS, or 0 if cds_list is empty.
    """
    if not cds_list:
        return 0
    best_idx = 0
    best_dist = abs(int(cds_list[0].location.start) - anchor_mid)
    for i, feat in enumerate(cds_list):
        feat_mid = (int(feat.location.start) + int(feat.location.end)) // 2
        dist = abs(feat_mid - anchor_mid)
        if dist < best_dist:
            best_dist = dist
            best_idx = i
    return best_idx


def get_protein_id(feature) -> str | None:
    """Extract the protein identifier from a CDS feature's qualifiers.

    Args:
        feature: A BioPython SeqFeature of type CDS.

    Returns:
        protein_id string, or None if neither qualifier is present.
    """
    q = feature.qualifiers
    return (
        q.get("protein_id", [None])[0]
        or q.get("locus_tag", [None])[0]
    )


# ---------------------------------------------------------------------------
# Window computation
# ---------------------------------------------------------------------------


def compute_window(
    record,
    cds_list: list,
    anchor_start: int,
    anchor_end: int,
    n_genes: int,
    kbp: int,
) -> tuple[int, int]:
    """Compute the neighbourhood window around one anchor.

    Expands both a gene-count window (±n_genes CDS) and a distance window
    (±kbp × 1000 bp) from the anchor midpoint, then returns the union.

    Args:
        record:       SeqRecord for the anchor's contig.
        cds_list:     Sorted list of CDS features on this contig.
        anchor_start: 0-based anchor start coordinate.
        anchor_end:   0-based anchor end coordinate.
        n_genes:      Number of genes to expand in each direction.
        kbp:          Kilobase pairs to expand in each direction.

    Returns:
        (window_start, window_end) as 0-based half-open coordinates clamped
        to the contig length.
    """
    contig_len = len(record.seq)
    anchor_mid = (anchor_start + anchor_end) // 2

    # Gene-based window
    if cds_list:
        idx = find_anchor_cds_index(cds_list, anchor_mid)
        lo_idx = max(0, idx - n_genes)
        hi_idx = min(len(cds_list) - 1, idx + n_genes)
        gene_start = int(cds_list[lo_idx].location.start)
        gene_end   = int(cds_list[hi_idx].location.end)
    else:
        gene_start = anchor_start
        gene_end   = anchor_end

    # Distance-based window
    kb_start = max(0, anchor_mid - kbp * 1000)
    kb_end   = min(contig_len, anchor_mid + kbp * 1000)

    # Union → largest window
    win_start = max(0, min(gene_start, kb_start))
    win_end   = min(contig_len, max(gene_end, kb_end))
    return win_start, win_end


# ---------------------------------------------------------------------------
# Window clustering
# ---------------------------------------------------------------------------


def cluster_windows(
    windows: list[tuple[str, int, int, str]],
    cluster_dist: int,
) -> list[list[tuple[str, int, int, str]]]:
    """Merge overlapping or nearby windows on the same contig.

    A greedy sweep-line groups windows whose start coordinates are within
    *cluster_dist* bp of the current cluster boundary.

    Args:
        windows:      List of (contig, start, end, anchor_id) tuples, unsorted.
        cluster_dist: Maximum gap between windows to merge (bp).

    Returns:
        List of clusters; each cluster is a list of (contig, start, end, anchor_id).
    """
    if not windows:
        return []

    sorted_wins = sorted(windows, key=lambda w: (w[0], w[1]))
    clusters: list[list] = [[sorted_wins[0]]]

    for win in sorted_wins[1:]:
        contig, start, end, _ = win
        last_cluster = clusters[-1]
        last_contig  = last_cluster[0][0]
        last_end     = max(w[2] for w in last_cluster)

        if contig == last_contig and start - last_end <= cluster_dist:
            last_cluster.append(win)
        else:
            clusters.append([win])

    return clusters


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def extract_proteins_in_window(
    record, cds_list: list, win_start: int, win_end: int
) -> list[tuple[str, str]]:
    """Collect protein sequences for CDS features within a window.

    Args:
        record:    SeqRecord for the contig.
        cds_list:  Sorted list of CDS features.
        win_start: Window start (0-based).
        win_end:   Window end (0-based, exclusive).

    Returns:
        List of (protein_id, amino_acid_sequence) tuples.
    """
    proteins: list[tuple[str, str]] = []
    for feat in cds_list:
        f_start = int(feat.location.start)
        f_end   = int(feat.location.end)
        if f_end < win_start:
            continue
        if f_start > win_end:
            break
        prot_id = get_protein_id(feat)
        if not prot_id:
            continue
        translation = feat.qualifiers.get("translation", [None])[0]
        if translation:
            proteins.append((prot_id, translation))
        else:
            # Translate on-the-fly if no precomputed translation
            try:
                seq = feat.extract(record.seq)
                aa = str(seq.translate(to_stop=True))
                if aa:
                    proteins.append((prot_id, aa))
            except Exception as exc:
                log.debug("Could not translate %s: %s", prot_id, exc)
    return proteins


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> dict[str, Path]:
    """CLI and module entry point for neighbourhood extraction.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Dictionary mapping output name → Path.
    """
    parser = argparse.ArgumentParser(
        description="Extract gene neighbourhoods around BGC anchors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--anchors", type=Path, required=True, metavar="TSV",
                        help="Merged anchor TSV (anchors.tsv).")
    parser.add_argument("--gbk", type=Path, required=True, metavar="GBK",
                        help="Bakta-annotated GenBank file.")
    parser.add_argument("--outdir", type=Path, default=Path("results/neighborhoods"),
                        metavar="DIR", help="Output directory.")
    parser.add_argument("--genes", type=int, default=20,
                        help="Genes to expand in each direction.")
    parser.add_argument("--kbp", type=int, default=20,
                        help="Kilobase pairs to expand in each direction.")
    parser.add_argument("--cluster-dist", type=int, default=5000, metavar="BP",
                        help="Maximum gap between windows to merge into one region.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    from Bio import SeqIO           # lazy import
    from Bio.Seq import Seq         # lazy import
    from Bio.SeqRecord import SeqRecord  # lazy import

    for path, label in [(args.anchors, "--anchors"), (args.gbk, "--gbk")]:
        if not path.exists():
            log.error("%s not found: %s", label, path)
            sys.exit(1)

    anchors = load_anchors(args.anchors)
    gbk_records = load_gbk(args.gbk)

    args.outdir.mkdir(parents=True, exist_ok=True)

    # Build per-contig CDS lists once
    cds_cache: dict[str, list] = {}
    for contig_id, rec in gbk_records.items():
        cds_cache[contig_id] = get_sorted_cds(rec)

    # Compute per-anchor windows
    raw_windows: list[tuple[str, int, int, str]] = []
    skipped = 0
    for anchor in anchors:
        contig = anchor["contig"]
        if contig not in gbk_records:
            log.warning("Contig %s not in GBK — skipping anchor %s",
                        contig, anchor.get("protein_id", "?"))
            skipped += 1
            continue
        record   = gbk_records[contig]
        cds_list = cds_cache[contig]
        win_s, win_e = compute_window(
            record, cds_list,
            anchor["start"], anchor["end"],
            args.genes, args.kbp,
        )
        raw_windows.append((contig, win_s, win_e, anchor["protein_id"]))

    if skipped:
        log.warning("Skipped %d anchors with unknown contigs.", skipped)

    # Cluster overlapping windows
    clusters = cluster_windows(raw_windows, args.cluster_dist)
    log.info(
        "Clustered %d anchor windows → %d regions", len(raw_windows), len(clusters)
    )

    # Output paths
    nbr_tsv  = args.outdir / "neighborhoods.tsv"
    prot_faa = args.outdir / "neighborhood_proteins.faa"
    dna_fna  = args.outdir / "neighborhood_dna.fna"

    nbr_rows: list[dict]         = []
    all_proteins: list[SeqRecord] = []
    all_dna: list[SeqRecord]      = []

    for cluster in clusters:
        contig    = cluster[0][0]
        reg_start = min(w[1] for w in cluster)
        reg_end   = max(w[2] for w in cluster)
        anchor_ids = ",".join(sorted({w[3] for w in cluster}))
        region_id  = f"{contig}_{reg_start}_{reg_end}"

        record   = gbk_records[contig]
        cds_list = cds_cache[contig]
        proteins = extract_proteins_in_window(record, cds_list, reg_start, reg_end)

        # Protein FASTA records
        for prot_id, aa_seq in proteins:
            sr = SeqRecord(
                Seq(aa_seq),
                id=prot_id,
                description=f"region_id={region_id}",
            )
            all_proteins.append(sr)

        # DNA FASTA record
        dna_seq = record.seq[reg_start:reg_end]
        dna_sr  = SeqRecord(
            dna_seq,
            id=region_id,
            description=f"contig={contig} start={reg_start} end={reg_end}",
        )
        all_dna.append(dna_sr)

        nbr_rows.append({
            "region_id":  region_id,
            "contig":     contig,
            "start":      reg_start,
            "end":        reg_end,
            "n_proteins": len(proteins),
            "anchor_ids": anchor_ids,
        })

    # Write outputs
    with nbr_tsv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=NEIGHBORHOOD_TSV_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(nbr_rows)

    SeqIO.write(all_proteins, str(prot_faa), "fasta")
    SeqIO.write(all_dna,      str(dna_fna),  "fasta")

    elapsed = time.perf_counter() - t0
    log.info(
        "Summary: %d regions | %d proteins | DNA written | "
        "output dir: %s | wall time: %.1f s",
        len(nbr_rows),
        len(all_proteins),
        args.outdir,
        elapsed,
    )
    return {
        "neighborhoods_tsv":         nbr_tsv,
        "neighborhood_proteins_faa": prot_faa,
        "neighborhood_dna_fna":      dna_fna,
    }


if __name__ == "__main__":
    main()
