#!/usr/bin/env python3
"""
build_kg.py – Build a knowledge graph from MIBiG 4.0 and optional BGC Atlas data.

Node types:
    bgc    – biosynthetic gene cluster (from MIBiG or BGC Atlas)
    domain – Pfam domain accession
    class  – biosynthetic class (e.g. Polyketide, NRP, Terpene …)

Edge relations:
    bgc  –HAS_DOMAIN→  domain  (weight = domain occurrence count in that BGC)
    bgc  –HAS_CLASS→   class   (weight = 1.0, or 0.5 for BGC Atlas entries)
    domain –CO_OCCURS→ domain  (weight = number of BGCs in which both co-occur)

Usage:
    python build_kg.py \\
        --mibig   /path/to/mibig_json_4.0/ \\
        --bgcatlas bgc_atlas.tsv \\   # optional
        --output  models/kg.gpickle

Module usage:
    from setup.build_kg import main
    main(["--mibig", "/path/to/mibig/", "--output", "models/kg.gpickle"])
"""

import argparse
import json
import logging
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("build_kg")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_mibig_entry(json_path: Path) -> dict | None:
    """Parse one MIBiG JSON file into a lightweight structured record.

    Supports both MIBiG 3.x and 4.x JSON layouts (top-level key may be
    'cluster' or the data may sit at the root).

    Args:
        json_path: Path to a single MIBiG JSON entry file.

    Returns:
        Dictionary with keys:
            'bgc_id'   (str)       – MIBiG accession or stem of filename.
            'classes'  (list[str]) – biosynthetic class labels.
            'domains'  (list[str]) – Pfam accessions from gene annotations.
            'organism' (str)       – organism name.
        Returns None if the file cannot be parsed.
    """
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Skipping %s — %s", json_path.name, exc)
        return None

    # MIBiG 3.x wraps everything under 'cluster'; 4.x may differ
    cluster = data.get("cluster", data)

    bgc_id: str = (
        cluster.get("mibig_accession")
        or cluster.get("accession")
        or json_path.stem
    )

    # biosynthetic class(es)
    raw_classes = cluster.get(
        "biosyn_class",
        cluster.get("biosynthetic_class", []),
    )
    classes: list[str] = (
        [raw_classes] if isinstance(raw_classes, str) else list(raw_classes)
    )

    organism: str = cluster.get("organism_name", "")

    # Pfam domains from gene annotations
    domains: list[str] = []
    genes_block = cluster.get("genes", {})
    for annotation in genes_block.get("annotations", []):
        for domain in annotation.get("domains", []):
            if isinstance(domain, str):
                acc = domain
            elif isinstance(domain, dict):
                acc = domain.get("accession") or domain.get("name", "")
            else:
                continue
            if acc:
                domains.append(acc.strip())

    return {
        "bgc_id": bgc_id,
        "classes": classes,
        "domains": domains,
        "organism": organism,
    }


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_graph(
    records: list[dict],
    bgcatlas_path: Path | None = None,
) -> nx.Graph:
    """Construct a NetworkX graph from parsed MIBiG records.

    Nodes carry a 'type' attribute (bgc / domain / class).
    Edges carry a 'relation' label and a numeric 'weight'.

    Args:
        records:        List of dicts produced by parse_mibig_entry.
        bgcatlas_path:  Optional BGC Atlas TSV path for predicted BGCs.

    Returns:
        Populated NetworkX Graph.
    """
    G: nx.Graph = nx.Graph()
    # accumulate co-occurrence counts before adding edges to avoid O(n²) updates
    cooccur: dict[tuple[str, str], int] = defaultdict(int)

    for rec in records:
        bgc_node = rec["bgc_id"]
        G.add_node(bgc_node, type="bgc", organism=rec["organism"], source="mibig")

        # ── class edges ─────────────────────────────────────────────────────
        for cls in rec["classes"]:
            if not cls:
                continue
            cls_node = f"CLASS:{cls}"
            if not G.has_node(cls_node):
                G.add_node(cls_node, type="class", name=cls)
            G.add_edge(bgc_node, cls_node, relation="HAS_CLASS", weight=1.0)

        # ── domain edges + co-occurrence accumulation ───────────────────────
        domain_counts: dict[str, int] = defaultdict(int)
        for d in rec["domains"]:
            domain_counts[d] += 1

        unique_domains = list(domain_counts.keys())

        for dom, cnt in domain_counts.items():
            dom_node = f"DOMAIN:{dom}"
            if not G.has_node(dom_node):
                G.add_node(dom_node, type="domain", accession=dom)
            if G.has_edge(bgc_node, dom_node):
                G[bgc_node][dom_node]["weight"] += float(cnt)
            else:
                G.add_edge(
                    bgc_node, dom_node, relation="HAS_DOMAIN", weight=float(cnt)
                )

        # accumulate pairwise domain co-occurrences
        for i, d1 in enumerate(unique_domains):
            for d2 in unique_domains[i + 1 :]:
                key = (min(d1, d2), max(d1, d2))
                cooccur[key] += 1

    # ── CO_OCCURS edges ──────────────────────────────────────────────────────
    for (d1, d2), cnt in cooccur.items():
        n1, n2 = f"DOMAIN:{d1}", f"DOMAIN:{d2}"
        # both domain nodes must already exist; guard defensively
        if G.has_node(n1) and G.has_node(n2):
            G.add_edge(n1, n2, relation="CO_OCCURS", weight=float(cnt))

    # ── Optional BGC Atlas integration ──────────────────────────────────────
    if bgcatlas_path and bgcatlas_path.exists():
        _integrate_bgcatlas(G, bgcatlas_path)
    elif bgcatlas_path:
        log.warning("BGC Atlas file not found, skipping: %s", bgcatlas_path)

    return G


def _integrate_bgcatlas(G: nx.Graph, tsv_path: Path) -> None:
    """Add predicted BGC nodes from a BGC Atlas TSV into the graph.

    Expected TSV columns (flexible): bgc_id | class | contig_id | start | end
    (column names are matched case-insensitively, first column used as fallback id).

    Args:
        G:        NetworkX Graph to mutate in place.
        tsv_path: Path to the BGC Atlas TSV file.
    """
    import pandas as pd

    log.info("Integrating BGC Atlas from %s", tsv_path)
    try:
        atlas = pd.read_csv(tsv_path, sep="\t", dtype=str)
    except Exception as exc:
        log.warning("Could not read BGC Atlas TSV: %s", exc)
        return

    # Normalise column names
    atlas.columns = [c.lower().strip() for c in atlas.columns]
    id_col = next(
        (c for c in ["bgc_id", "bgc_accession", "accession"] if c in atlas.columns),
        atlas.columns[0],
    )
    cls_col = next(
        (c for c in ["class", "biosynthetic_class", "type"] if c in atlas.columns),
        None,
    )

    n_added = 0
    for _, row in atlas.iterrows():
        bgc_id = f"ATLAS:{row[id_col]}"
        G.add_node(bgc_id, type="bgc", source="bgc_atlas", confidence="low")
        if cls_col and pd.notna(row.get(cls_col)):
            cls = str(row[cls_col])
            cls_node = f"CLASS:{cls}"
            if not G.has_node(cls_node):
                G.add_node(cls_node, type="class", name=cls)
            G.add_edge(bgc_id, cls_node, relation="HAS_CLASS", weight=0.5)
        n_added += 1

    log.info("BGC Atlas: added %d predicted BGC nodes (confidence=low)", n_added)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for knowledge graph construction.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the saved .gpickle file.
    """
    parser = argparse.ArgumentParser(
        description="Build S(H)ARP knowledge graph from MIBiG + optional BGC Atlas.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mibig",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory containing MIBiG JSON files (one per BGC).",
    )
    parser.add_argument(
        "--bgcatlas",
        type=Path,
        default=None,
        metavar="TSV",
        help="Optional BGC Atlas TSV with predicted BGCs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/kg.gpickle"),
        metavar="GPICKLE",
        help="Destination path for the serialised NetworkX graph.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    if not args.mibig.is_dir():
        log.error("--mibig must be a directory: %s", args.mibig)
        sys.exit(1)

    json_files = sorted(args.mibig.glob("*.json"))
    log.info("Found %d MIBiG JSON files in %s", len(json_files), args.mibig)
    if not json_files:
        log.error("No .json files found; aborting.")
        sys.exit(1)

    records: list[dict] = []
    for jf in json_files:
        rec = parse_mibig_entry(jf)
        if rec is not None:
            records.append(rec)
    log.info("Parsed %d valid MIBiG records (skipped %d)", len(records), len(json_files) - len(records))

    G = build_graph(records, args.bgcatlas)

    n_bgc = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "bgc")
    n_dom = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "domain")
    n_cls = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "class")
    n_edges = G.number_of_edges()

    log.info(
        "Graph: %d nodes total (%d BGC, %d domain, %d class), %d edges",
        G.number_of_nodes(),
        n_bgc,
        n_dom,
        n_cls,
        n_edges,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as fh:
        pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = time.perf_counter() - t0
    log.info(
        "Summary: %d nodes, %d edges written to %s | wall time: %.1f s",
        G.number_of_nodes(),
        n_edges,
        args.output,
        elapsed,
    )
    return args.output


if __name__ == "__main__":
    main()
