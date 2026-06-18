#!/usr/bin/env python3
"""
06_extract_kg_features.py – Extract knowledge-graph and embedding features per region.

For each neighbourhood region (from step 03), combines three feature families:

  1. Structural metadata
       region_len    – end − start (bp)
       n_proteins    – protein count

  2. Knowledge-graph (KG) features (derived from Pfam domains in the KG)
       kg_domain_pagerank_mean   – mean PageRank of the region's DOMAIN:* nodes
       kg_domain_degree_mean     – mean degree of those nodes in the full KG
       kg_max_co_occur_weight    – max CO_OCCURS edge weight between any domain pair
       kg_n_bgc_neighbors        – # BGC nodes sharing ≥1 domain with this region
       kg_class_<X>              – binary: any neighbouring BGC belongs to class X

  3. Embedding features (ESM-2, mean-pooled per region)
       emb_0 … emb_{D-1}

Output schema (features.parquet):
  region_id (str), region_len (int), n_proteins (int),
  kg_domain_pagerank_mean (float), kg_domain_degree_mean (float),
  kg_max_co_occur_weight (float), kg_n_bgc_neighbors (int),
  kg_class_<X> (int, binary) ...,
  emb_<i> (float) ...

Usage:
    python 06_extract_kg_features.py \\
        --neighborhoods results/neighborhoods.tsv \\
        --domains       results/domains.tsv \\
        --embeddings    results/embeddings.parquet \\
        --kg            models/kg.gpickle \\
        --output        results/features.parquet

Module usage:
    from pipeline.extract_kg_features import main
    main(["--neighborhoods", "results/neighborhoods.tsv", ...])
"""

import argparse
import logging
import pickle
import sys
import time
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("06_extract_kg_features")


# ---------------------------------------------------------------------------
# KG helpers
# ---------------------------------------------------------------------------


def load_kg(kg_path: Path) -> nx.Graph:
    """Load the knowledge graph from a pickle file.

    Args:
        kg_path: Path to kg.gpickle produced by setup/build_kg.py.

    Returns:
        NetworkX Graph.

    Raises:
        SystemExit: If the file cannot be unpickled.
    """
    try:
        with kg_path.open("rb") as fh:
            G = pickle.load(fh)
    except Exception as exc:
        log.error("Failed to load KG from %s: %s", kg_path, exc)
        sys.exit(1)
    log.info("Loaded KG: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
    return G


def compute_kg_stats(G: nx.Graph) -> dict:
    """Pre-compute node-level KG statistics for fast per-region feature extraction.

    Domain nodes have IDs of the form ``DOMAIN:{pfam_accession}``; class nodes
    ``CLASS:{name}``; BGC nodes use their MIBiG accession (or ``ATLAS:{id}``).

    Args:
        G: NetworkX graph from build_kg.py.

    Returns:
        dict with keys:

        pagerank (dict[node, float])
            PageRank score for every node, weighted by edge weight.
        degree (dict[node, int])
            Raw degree (number of neighbours) for every node.
        bgc_nodes (set[str])
            All BGC node IDs.
        class_labels (list[str])
            Sorted unique class *labels* (stripped of ``CLASS:`` prefix).
        bgc_domains (dict[str, set[str]])
            BGC node → set of DOMAIN:* node IDs it owns.
        bgc_classes (dict[str, set[str]])
            BGC node → set of raw class labels (stripped).
        domain_bgcs (dict[str, set[str]])
            DOMAIN:* node → set of BGC nodes it belongs to.
    """
    log.info("Computing KG PageRank …")
    pagerank = nx.pagerank(G, weight="weight")
    degree = dict(G.degree())

    bgc_nodes: set[str] = {
        n for n, d in G.nodes(data=True) if d.get("type") == "bgc"
    }
    class_labels: list[str] = sorted(
        d.get("name", n.replace("CLASS:", ""))
        for n, d in G.nodes(data=True)
        if d.get("type") == "class"
    )

    bgc_domains: dict[str, set] = {b: set() for b in bgc_nodes}
    bgc_classes: dict[str, set] = {b: set() for b in bgc_nodes}
    domain_bgcs: dict[str, set] = {}

    for u, v, data in G.edges(data=True):
        rel = data.get("relation", "")
        if rel == "HAS_DOMAIN":
            # one endpoint is a BGC, the other is DOMAIN:*
            if u in bgc_nodes:
                bgc, dom = u, v
            else:
                bgc, dom = v, u
            bgc_domains[bgc].add(dom)
            domain_bgcs.setdefault(dom, set()).add(bgc)
        elif rel == "HAS_CLASS":
            if u in bgc_nodes:
                bgc, cls_node = u, v
            else:
                bgc, cls_node = v, u
            cls_label = G.nodes[cls_node].get("name", cls_node.replace("CLASS:", ""))
            bgc_classes[bgc].add(cls_label)

    log.info(
        "KG stats: %d BGC nodes, %d class labels, %d domain nodes in domain_bgcs index",
        len(bgc_nodes),
        len(class_labels),
        len(domain_bgcs),
    )
    return {
        "pagerank": pagerank,
        "degree": degree,
        "bgc_nodes": bgc_nodes,
        "class_labels": class_labels,
        "bgc_domains": bgc_domains,
        "bgc_classes": bgc_classes,
        "domain_bgcs": domain_bgcs,
    }


def extract_kg_features(
    domain_accs: list[str],
    G: nx.Graph,
    stats: dict,
) -> dict:
    """Compute KG-derived scalar features for a single region.

    Args:
        domain_accs: Pfam accessions found in the region (e.g. ``["PF00501"]``).
        G:           Full knowledge graph.
        stats:       Pre-computed stats dict from :func:`compute_kg_stats`.

    Returns:
        dict mapping feature name → numeric value.  Missing KG data yields zeros.
    """
    feats: dict = {}
    all_classes = stats["class_labels"]

    # Map accessions → DOMAIN:* node IDs; keep only those present in the KG
    dom_nodes = [f"DOMAIN:{acc}" for acc in domain_accs if f"DOMAIN:{acc}" in G]

    # --- PageRank and degree ---
    if dom_nodes:
        feats["kg_domain_pagerank_mean"] = float(
            np.mean([stats["pagerank"].get(d, 0.0) for d in dom_nodes])
        )
        feats["kg_domain_degree_mean"] = float(
            np.mean([stats["degree"].get(d, 0) for d in dom_nodes])
        )
    else:
        feats["kg_domain_pagerank_mean"] = 0.0
        feats["kg_domain_degree_mean"] = 0.0

    # --- Max CO_OCCURS edge weight among all domain pairs in region ---
    max_co = 0.0
    for da, db in combinations(dom_nodes, 2):
        if G.has_edge(da, db):
            w = G[da][db].get("weight", 0.0)
            if w > max_co:
                max_co = w
    feats["kg_max_co_occur_weight"] = max_co

    # --- BGC neighbours (BGCs that share ≥1 domain with this region) ---
    bgc_set: set = set()
    for d in dom_nodes:
        bgc_set |= stats["domain_bgcs"].get(d, set())
    feats["kg_n_bgc_neighbors"] = len(bgc_set)

    # --- Biosyn class binary features ---
    observed_classes: set = set()
    for b in bgc_set:
        observed_classes |= stats["bgc_classes"].get(b, set())
    for cls in all_classes:
        col = "kg_class_" + cls.replace(" ", "_").replace("-", "_").lower()
        feats[col] = int(cls in observed_classes)

    return feats


# ---------------------------------------------------------------------------
# Embedding aggregation
# ---------------------------------------------------------------------------


def aggregate_embeddings(emb_df: pd.DataFrame) -> pd.DataFrame:
    """Mean-pool ESM-2 protein embeddings to produce one vector per region.

    Args:
        emb_df: DataFrame with columns ``protein_id``, ``region_id``,
                ``vec`` (list[float] of length D).

    Returns:
        DataFrame with ``region_id`` and ``emb_0`` … ``emb_{D-1}`` columns.
    """
    log.info("Aggregating %d protein embeddings …", len(emb_df))
    vec_matrix = np.vstack(emb_df["vec"].values)  # shape (N, D)
    D = vec_matrix.shape[1]
    emb_cols = [f"emb_{i}" for i in range(D)]

    emb_wide = pd.DataFrame(vec_matrix, columns=emb_cols, index=emb_df.index)
    emb_wide["region_id"] = emb_df["region_id"].values
    region_emb = emb_wide.groupby("region_id")[emb_cols].mean().reset_index()
    log.info("Mean-pooled to %d region embeddings (dim=%d)", len(region_emb), D)
    return region_emb


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for KG + embedding feature extraction.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the generated features.parquet file.
    """
    parser = argparse.ArgumentParser(
        description="Extract KG and ESM-2 embedding features per neighbourhood region.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--neighborhoods", type=Path, required=True, metavar="TSV",
        help="neighborhoods.tsv from step 03.",
    )
    parser.add_argument(
        "--domains", type=Path, required=True, metavar="TSV",
        help="domains.tsv from step 04.",
    )
    parser.add_argument(
        "--embeddings", type=Path, required=True, metavar="PARQUET",
        help="embeddings.parquet from step 05.",
    )
    parser.add_argument(
        "--kg", type=Path, required=True, metavar="GPICKLE",
        help="kg.gpickle from setup/build_kg.py.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/features.parquet"),
        metavar="PARQUET", help="Output feature matrix (Parquet).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    # --- Validate inputs ---
    for p in [args.neighborhoods, args.domains, args.embeddings, args.kg]:
        if not p.exists():
            log.error("Required input not found: %s", p)
            sys.exit(1)

    # --- Load ---
    log.info("Loading neighborhoods …")
    neigh_df = pd.read_csv(args.neighborhoods, sep="\t", dtype=str)
    log.info("Loading domains …")
    dom_df = pd.read_csv(args.domains, sep="\t", dtype=str)
    log.info("Loading embeddings …")
    emb_df = pd.read_parquet(str(args.embeddings))
    G = load_kg(args.kg)

    # --- KG statistics ---
    stats = compute_kg_stats(G)

    # --- Build per-region domain list (drop duplicate accessions) ---
    region_domains: dict[str, list] = (
        dom_df.groupby("region_id")["domain_acc"]
        .apply(lambda s: list(set(s.tolist())))
        .to_dict()
    )

    # --- KG features per region ---
    log.info("Extracting KG features for %d regions …", len(neigh_df))
    kg_rows: list[dict] = []
    for _, row in neigh_df.iterrows():
        rid = str(row["region_id"])
        domain_accs = region_domains.get(rid, [])
        feats = extract_kg_features(domain_accs, G, stats)
        feats["region_id"] = rid
        feats["region_len"] = int(row["end"]) - int(row["start"])
        feats["n_proteins"] = int(row["n_proteins"])
        kg_rows.append(feats)

    kg_feat_df = pd.DataFrame(kg_rows)

    # --- Embedding features ---
    region_emb_df = aggregate_embeddings(emb_df)

    # --- Merge all feature families ---
    feat_df = kg_feat_df.merge(region_emb_df, on="region_id", how="left")

    # Fill missing embedding dims with 0 (regions that had no proteins embedded)
    emb_cols = [c for c in feat_df.columns if c.startswith("emb_")]
    if emb_cols:
        feat_df[emb_cols] = feat_df[emb_cols].fillna(0.0)

    # Ensure region_id is first column
    ordered_cols = ["region_id"] + [c for c in feat_df.columns if c != "region_id"]
    feat_df = feat_df[ordered_cols]

    # --- Write ---
    args.output.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(str(args.output), index=False, engine="pyarrow")

    elapsed = time.perf_counter() - t0
    log.info(
        "Wrote %d regions × %d features → %s | %.1f s",
        len(feat_df),
        len(feat_df.columns) - 1,
        args.output,
        elapsed,
    )
    return args.output


if __name__ == "__main__":
    main()
