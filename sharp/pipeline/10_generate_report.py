#!/usr/bin/env python3
"""
10_generate_report.py – Generate a Jinja2 HTML report for predicted BGC candidates.

Produces an index page listing all candidates and one detail page per BGC,
including domain architecture SVG, Pfam annotation table, and optional
ground-truth evaluation results.

Inputs:
  --candidates    results/bgc_candidates.tsv        (step 09a, required)
  --neighborhoods results/neighborhoods.tsv         (step 03, required)
  --domains       results/domains.tsv               (step 04, required)
  --eval-report   results/evaluation/evaluation_report.tsv  (step 09b, optional)
  --eval-summary  results/evaluation/evaluation_summary.tsv (step 09b, optional)
  --cv-results    models/cv_results.tsv             (step 07, optional)
  --templates     templates/                        (Jinja2 template directory)
  --genome-name   STRING                            (display label, default: "Unknown")

Output:
  --outdir  report/          (default)
    index.html               – sortable table of all BGC candidates
    bgc_<safe_region_id>.html – detail page per candidate

Domain architecture SVG is rendered inline: one lane per unique protein,
domains shown as coloured rectangles labelled with Pfam accession.

Usage:
    python 10_generate_report.py \\
        --candidates    results/bgc_candidates.tsv \\
        --neighborhoods results/neighborhoods.tsv \\
        --domains       results/domains.tsv \\
        --eval-report   results/evaluation/evaluation_report.tsv \\
        --eval-summary  results/evaluation/evaluation_summary.tsv \\
        --cv-results    models/cv_results.tsv \\
        --genome-name   "Streptomyces coelicolor A3(2)" \\
        --outdir        report/

Module usage:
    from pipeline.generate_report import main
    main(["--candidates", "results/bgc_candidates.tsv",
          "--neighborhoods", "results/neighborhoods.tsv",
          "--domains", "results/domains.tsv"])
"""

import argparse
import hashlib
import logging
import math
import re
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("10_generate_report")


# ---------------------------------------------------------------------------
# SVG domain architecture
# ---------------------------------------------------------------------------

# Palette of 20 visually distinct hex colours for domain colouring
_DOMAIN_PALETTE = [
    "#0ea5e9", "#f97316", "#22c55e", "#a855f7", "#ec4899",
    "#eab308", "#14b8a6", "#ef4444", "#64748b", "#8b5cf6",
    "#06b6d4", "#f59e0b", "#10b981", "#6366f1", "#f43f5e",
    "#84cc16", "#0891b2", "#d97706", "#059669", "#7c3aed",
]

_SARP_COLOUR = "#dc2626"   # red for SARP anchors
_HEPTA_COLOUR = "#b45309"  # amber for heptarepeat anchors


def _domain_colour(domain_acc: str) -> str:
    """Return a deterministic palette colour for a Pfam accession.

    Args:
        domain_acc: Pfam accession string (e.g. ``"PF00501"``).

    Returns:
        Hex colour string.
    """
    idx = int(hashlib.md5(domain_acc.encode()).hexdigest(), 16) % len(_DOMAIN_PALETTE)
    return _DOMAIN_PALETTE[idx]


def build_domain_svg(
    region_id: str,
    dom_df: pd.DataFrame,
    protein_order: list[str],
    svg_width: int = 900,
    row_height: int = 28,
    margin_left: int = 220,
    margin_right: int = 20,
    margin_top: int = 16,
    margin_bottom: int = 12,
) -> str:
    """Render an SVG domain architecture diagram for one BGC region.

    Each protein occupies one horizontal lane.  Pfam domains are drawn as
    coloured rectangles, labelled with their accession.  The x-axis is scaled
    so that the longest protein (by max ali_end) spans the full track width.

    Args:
        region_id:   Identifier for the region (used in SVG ``id`` attributes).
        dom_df:      DataFrame of Pfam annotations for this region
                     (columns: protein_id, domain_acc, domain_name, ali_start, ali_end).
        protein_order: Ordered list of protein IDs to display as lanes.
        svg_width:   Total SVG width in pixels.
        row_height:  Height of each protein lane in pixels.
        margin_left: Left margin reserved for protein ID labels.
        margin_right: Right margin.
        margin_top:   Top margin.
        margin_bottom: Bottom margin.

    Returns:
        SVG XML string (no xml declaration, starts with ``<svg …>``).
    """
    if dom_df.empty or not protein_order:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="40">'
            '<text x="10" y="25" font-size="13" fill="#94a3b8">'
            "No domain annotations available.</text></svg>"
        )

    # Determine global coordinate scale
    track_width = svg_width - margin_left - margin_right
    dom_df = dom_df.copy()
    dom_df["ali_start"] = pd.to_numeric(dom_df["ali_start"], errors="coerce").fillna(0).astype(int)
    dom_df["ali_end"] = pd.to_numeric(dom_df["ali_end"], errors="coerce").fillna(0).astype(int)

    global_max = int(dom_df["ali_end"].max()) if not dom_df.empty else 1
    if global_max <= 0:
        global_max = 1

    def scale(pos: int) -> float:
        return margin_left + (pos / global_max) * track_width

    n_rows = len(protein_order)
    svg_height = margin_top + n_rows * row_height + margin_bottom

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{svg_width}" height="{svg_height}" '
        f'style="font-family:monospace;font-size:10px;overflow:visible">',
    ]

    # Background stripe for even rows
    for i in range(n_rows):
        y_top = margin_top + i * row_height
        if i % 2 == 0:
            lines.append(
                f'<rect x="0" y="{y_top}" width="{svg_width}" height="{row_height}" '
                f'fill="#f1f5f9" rx="0"/>'
            )

    # Per-protein rows
    for row_idx, prot_id in enumerate(protein_order):
        y_mid = margin_top + row_idx * row_height + row_height // 2
        y_top = y_mid - 8

        # Protein label (truncated)
        label = prot_id if len(prot_id) <= 28 else prot_id[:25] + "…"
        lines.append(
            f'<text x="{margin_left - 6}" y="{y_mid + 3}" '
            f'text-anchor="end" fill="#334155" font-size="10">{label}</text>'
        )

        # Backbone line
        prot_doms = dom_df[dom_df["protein_id"] == prot_id]
        prot_max = int(prot_doms["ali_end"].max()) if not prot_doms.empty else global_max
        x_end = scale(prot_max)
        lines.append(
            f'<line x1="{scale(0)}" y1="{y_mid}" x2="{x_end}" y2="{y_mid}" '
            f'stroke="#94a3b8" stroke-width="2"/>'
        )

        # Domain rectangles
        for _, dom in prot_doms.iterrows():
            x1 = scale(int(dom["ali_start"]))
            x2 = scale(int(dom["ali_end"]))
            box_w = max(x2 - x1, 6)
            colour = _domain_colour(str(dom["domain_acc"]))
            acc = str(dom["domain_acc"])
            name = str(dom["domain_name"])
            title_text = f"{acc} – {name}"

            lines.append(
                f'<rect x="{x1:.1f}" y="{y_top}" width="{box_w:.1f}" height="16" '
                f'fill="{colour}" rx="3" opacity="0.88">'
                f'<title>{title_text}</title></rect>'
            )
            # Label inside box if wide enough (>50 px)
            if box_w > 50:
                label_x = x1 + box_w / 2
                disp = acc if box_w < 80 else acc
                lines.append(
                    f'<text x="{label_x:.1f}" y="{y_top + 11}" '
                    f'text-anchor="middle" fill="#fff" font-size="9">{disp}</text>'
                )

    # x-axis ticks
    tick_y = margin_top + n_rows * row_height + 4
    n_ticks = min(6, max(2, track_width // 80))
    for ti in range(n_ticks + 1):
        pos = int(ti * global_max / n_ticks)
        x = scale(pos)
        lines.append(
            f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" '
            f'y2="{tick_y}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="{tick_y + 10}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="9">{pos} aa</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Safe filename helper
# ---------------------------------------------------------------------------


def safe_filename(region_id: str) -> str:
    """Convert a region_id to a safe filesystem/URL component.

    Replaces any non-alphanumeric character (except ``_`` and ``-``) with ``_``.

    Args:
        region_id: Raw region identifier from the pipeline.

    Returns:
        Sanitised string suitable for use in filenames and HTML ``href`` attributes.
    """
    return re.sub(r"[^\w\-]", "_", region_id)


# ---------------------------------------------------------------------------
# KG class extraction (best-effort, no KG required)
# ---------------------------------------------------------------------------


def infer_kg_classes(region_id: str, feat_df: pd.DataFrame | None) -> list[str]:
    """Extract predicted biosynthetic class labels from the feature matrix.

    Looks for ``kg_class_*`` binary columns in features.parquet; returns the
    names (with the prefix stripped) of all classes that are set to 1.

    Args:
        region_id: Region to look up.
        feat_df:   Optional features DataFrame; returns empty list if None.

    Returns:
        Sorted list of predicted class label strings.
    """
    if feat_df is None:
        return []
    row = feat_df[feat_df["region_id"] == region_id]
    if row.empty:
        return []
    cls_cols = [c for c in feat_df.columns if c.startswith("kg_class_")]
    r = row.iloc[0]
    return sorted(
        c.replace("kg_class_", "").replace("_", " ").capitalize()
        for c in cls_cols
        if int(r.get(c, 0)) == 1
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for HTML report generation.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the output report directory.
    """
    try:
        from jinja2 import Environment, FileSystemLoader, select_autoescape
    except ImportError:
        log.error("jinja2 not installed – run: pip install jinja2")
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="Generate a Jinja2 HTML report for predicted BGC candidates.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--candidates", type=Path, required=True, metavar="TSV",
                        help="bgc_candidates.tsv from step 09a.")
    parser.add_argument("--neighborhoods", type=Path, required=True, metavar="TSV",
                        help="neighborhoods.tsv from step 03.")
    parser.add_argument("--domains", type=Path, required=True, metavar="TSV",
                        help="domains.tsv from step 04.")
    parser.add_argument("--eval-report", type=Path, default=None, metavar="TSV",
                        help="evaluation_report.tsv from step 09b (optional).")
    parser.add_argument("--eval-summary", type=Path, default=None, metavar="TSV",
                        help="evaluation_summary.tsv from step 09b (optional).")
    parser.add_argument("--cv-results", type=Path, default=None, metavar="TSV",
                        help="cv_results.tsv from step 07 (optional).")
    parser.add_argument("--features", type=Path, default=None, metavar="PARQUET",
                        help="features.parquet from step 06 (optional; used for class labels).")
    parser.add_argument("--templates", type=Path,
                        default=Path(__file__).parent.parent / "templates",
                        metavar="DIR", help="Jinja2 template directory.")
    parser.add_argument("--genome-name", type=str, default="Unknown genome",
                        metavar="NAME", help="Display name for the analysed genome.")
    parser.add_argument("--outdir", type=Path, default=Path("report"),
                        metavar="DIR", help="Output directory for HTML files.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity.")
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    # --- Validate required inputs ---
    for p in [args.candidates, args.neighborhoods, args.domains]:
        if not p.exists():
            log.error("Required input not found: %s", p)
            sys.exit(1)
    if not args.templates.exists():
        log.error("Templates directory not found: %s", args.templates)
        sys.exit(1)

    # --- Load data ---
    log.info("Loading data …")
    cand_df = pd.read_csv(args.candidates, sep="\t", dtype=str)
    neigh_df = pd.read_csv(args.neighborhoods, sep="\t", dtype=str)
    dom_df = pd.read_csv(args.domains, sep="\t", dtype=str)

    # Optional inputs
    eval_report_df: pd.DataFrame | None = None
    if args.eval_report and args.eval_report.exists():
        eval_report_df = pd.read_csv(args.eval_report, sep="\t", dtype=str)
        log.info("Loaded evaluation report: %d rows", len(eval_report_df))

    eval_summary: dict | None = None
    if args.eval_summary and args.eval_summary.exists():
        s = pd.read_csv(args.eval_summary, sep="\t").iloc[0].to_dict()
        eval_summary = {k: v for k, v in s.items()}
        log.info("Loaded evaluation summary: %s", eval_summary)

    cv_results: list[dict] | None = None
    if args.cv_results and args.cv_results.exists():
        cv_df = pd.read_csv(args.cv_results, sep="\t")
        cv_results = cv_df.to_dict(orient="records")
        log.info("Loaded CV results: %d rows", len(cv_results))

    feat_df: pd.DataFrame | None = None
    if args.features and args.features.exists():
        feat_df = pd.read_parquet(str(args.features))
        log.info("Loaded features for KG class extraction: %d rows", len(feat_df))

    # --- Set up Jinja2 ---
    env = Environment(
        loader=FileSystemLoader(str(args.templates)),
        autoescape=select_autoescape(["html"]),
    )

    # Custom filter: format integers with commas
    def _commaify(value):
        try:
            return f"{int(value):,}"
        except (ValueError, TypeError):
            return str(value)

    env.filters["commaify"] = _commaify

    args.outdir.mkdir(parents=True, exist_ok=True)
    run_date = date.today().isoformat()

    # --- Prepare candidate records for index ---
    # Merge neighbourhood metadata into candidates
    neigh_sub = neigh_df[["region_id", "contig", "start", "end", "n_proteins", "anchor_ids"]].copy()
    merged_cands = cand_df.merge(neigh_sub, on="region_id", how="left", suffixes=("", "_neigh"))

    # Resolve contig/start/end (prefer candidates, fall back to neighborhoods)
    for col in ("contig", "start", "end", "n_proteins"):
        if col not in merged_cands.columns and f"{col}_neigh" in merged_cands.columns:
            merged_cands[col] = merged_cands[f"{col}_neigh"]

    # Ensure numeric types
    for col in ("start", "end", "n_proteins"):
        if col in merged_cands.columns:
            merged_cands[col] = pd.to_numeric(merged_cands[col], errors="coerce").fillna(0)

    if "region_len" not in merged_cands.columns:
        merged_cands["region_len"] = merged_cands["end"] - merged_cands["start"]

    if "rank" not in merged_cands.columns:
        merged_cands = merged_cands.sort_values("bgc_probability", ascending=False)
        merged_cands["rank"] = range(1, len(merged_cands) + 1)

    merged_cands["bgc_probability"] = pd.to_numeric(
        merged_cands["bgc_probability"], errors="coerce"
    ).fillna(0.0)

    # Evaluation result per candidate
    eval_by_region: dict[str, dict] = {}
    if eval_report_df is not None:
        for _, row in eval_report_df.iterrows():
            eval_by_region[str(row["region_id"])] = row.to_dict()

    # Add evaluation + safe_region_id to each candidate
    cand_records: list[dict] = []
    for _, row in merged_cands.iterrows():
        rec = row.to_dict()
        rid = str(rec["region_id"])
        rec["safe_region_id"] = safe_filename(rid)
        ev = eval_by_region.get(rid)
        rec["evaluation"] = ev["evaluation"] if ev else "Unknown"
        cand_records.append(rec)

    # --- Render index page ---
    log.info("Rendering index.html …")
    index_tmpl = env.get_template("index.html.j2")
    index_html = index_tmpl.render(
        genome_name=args.genome_name,
        run_date=run_date,
        n_candidates=len(cand_records),
        n_regions=len(neigh_df),
        candidates=cand_records,
        eval_summary=eval_summary,
        cv_results=cv_results,
    )
    (args.outdir / "index.html").write_text(index_html, encoding="utf-8")
    log.info("Wrote %s/index.html", args.outdir)

    # --- Render per-BGC detail pages ---
    detail_tmpl = env.get_template("bgc_detail.html.j2")
    dom_by_region: dict[str, pd.DataFrame] = {
        rid: grp for rid, grp in dom_df.groupby("region_id")
    }

    rendered = 0
    for rec in cand_records:
        rid = str(rec["region_id"])
        region_doms = dom_by_region.get(rid, pd.DataFrame())

        # Determine protein order for SVG (sorted by first domain start position)
        if not region_doms.empty:
            prot_order = (
                region_doms
                .assign(ali_start_num=pd.to_numeric(region_doms["ali_start"], errors="coerce").fillna(0))
                .groupby("protein_id")["ali_start_num"]
                .min()
                .sort_values()
                .index.tolist()
            )
        else:
            prot_order = []

        # Build SVG
        domain_svg = build_domain_svg(rid, region_doms, prot_order)

        # KG class labels (best-effort)
        kg_classes = infer_kg_classes(rid, feat_df)

        # Evaluation detail for this region
        eval_detail = eval_by_region.get(rid)

        dom_records = (
            region_doms.to_dict(orient="records") if not region_doms.empty else []
        )

        detail_html = detail_tmpl.render(
            genome_name=args.genome_name,
            run_date=run_date,
            region=rec,
            domains=dom_records,
            domain_svg=domain_svg,
            kg_classes=kg_classes,
            evaluation=eval_detail,
        )
        out_file = args.outdir / f"bgc_{rec['safe_region_id']}.html"
        out_file.write_text(detail_html, encoding="utf-8")
        rendered += 1

    elapsed = time.perf_counter() - t0
    log.info(
        "Report complete: index.html + %d detail pages → %s | %.1f s",
        rendered, args.outdir, elapsed,
    )
    return args.outdir


if __name__ == "__main__":
    main()
