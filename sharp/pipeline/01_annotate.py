#!/usr/bin/env python3
"""
01_annotate.py – Genome annotation wrapper around Bakta.

Runs Bakta on an input genome FASTA and verifies that the expected output
files (annotated.faa, annotated.gbk, annotated.gff) are produced.

Usage:
    python pipeline/01_annotate.py \\
        --genome  genome.fasta \\
        --db      /path/to/bakta_db \\
        --outdir  results/annotation/ \\
        --prefix  annotated \\
        --threads 8

Module usage:
    from pipeline.annotate import main
    main(["--genome", "genome.fasta", "--db", "/db", "--outdir", "results/"])
"""

import argparse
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
log = logging.getLogger("01_annotate")

# Extensions that Bakta generates (relative to outdir/prefix)
EXPECTED_SUFFIXES: list[str] = [".faa", ".gbk", ".gff3"]


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------


def run_bakta(
    genome: Path,
    db: Path,
    outdir: Path,
    prefix: str,
    threads: int,
    extra_args: list[str],
) -> None:
    """Invoke Bakta via subprocess and stream progress through logging.

    Args:
        genome:     Path to the raw genome FASTA.
        db:         Path to the Bakta database directory.
        outdir:     Output directory for Bakta results.
        prefix:     Filename prefix for all Bakta outputs.
        threads:    Number of CPU threads to pass to Bakta.
        extra_args: Additional flags forwarded verbatim to Bakta.

    Raises:
        subprocess.CalledProcessError: On non-zero exit from Bakta.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "bakta",
        "--db", str(db),
        "--output", str(outdir),
        "--prefix", prefix,
        "--threads", str(threads),
        "--force",          # overwrite if previous partial run exists
        *extra_args,
        str(genome),
    ]
    log.info("Running Bakta: %s", " ".join(cmd))
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        log.error(
            "Bakta failed (exit %d).\nstderr:\n%s",
            exc.returncode,
            exc.stderr.strip(),
        )
        raise
    if result.stderr:
        for line in result.stderr.splitlines():
            log.debug("[bakta] %s", line)


def verify_outputs(outdir: Path, prefix: str) -> dict[str, Path]:
    """Check that all expected Bakta output files exist.

    Bakta writes .gff3 files; this function also checks for a .gff symlink/alias
    created by some versions, but always returns the .gff3 path.

    Args:
        outdir: Bakta output directory.
        prefix: Filename prefix used in the Bakta run.

    Returns:
        Dictionary mapping extension → resolved Path for each expected file.

    Raises:
        FileNotFoundError: If any expected output file is missing.
    """
    found: dict[str, Path] = {}
    missing: list[str] = []

    for suffix in EXPECTED_SUFFIXES:
        candidate = outdir / f"{prefix}{suffix}"
        # Bakta sometimes writes .gff instead of .gff3; accept either
        if suffix == ".gff3" and not candidate.exists():
            candidate = outdir / f"{prefix}.gff"
        if candidate.exists():
            found[suffix] = candidate
        else:
            missing.append(str(candidate))

    if missing:
        raise FileNotFoundError(
            f"Bakta run appears incomplete. Missing files:\n  "
            + "\n  ".join(missing)
        )
    return found


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> dict[str, Path]:
    """CLI and module entry point for genome annotation.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Dictionary mapping file suffix to absolute Path for each output.
    """
    parser = argparse.ArgumentParser(
        description="Annotate a genome FASTA with Bakta.",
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
        "--db",
        type=Path,
        required=True,
        metavar="DIR",
        help="Bakta database directory.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/annotation"),
        metavar="DIR",
        help="Output directory.",
    )
    parser.add_argument(
        "--prefix",
        default="annotated",
        help="Filename prefix for Bakta outputs.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for Bakta.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    args, extra = parser.parse_known_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    if not args.genome.exists():
        log.error("Genome file not found: %s", args.genome)
        sys.exit(1)
    if not args.db.exists():
        log.error("Bakta database not found: %s", args.db)
        sys.exit(1)

    try:
        run_bakta(args.genome, args.db, args.outdir, args.prefix, args.threads, extra)
        outputs = verify_outputs(args.outdir, args.prefix)
    except subprocess.CalledProcessError:
        sys.exit(1)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        sys.exit(1)

    elapsed = time.perf_counter() - t0
    log.info(
        "Summary: annotation complete. Outputs: %s | wall time: %.1f s",
        {k: str(v) for k, v in outputs.items()},
        elapsed,
    )
    return outputs


if __name__ == "__main__":
    main()
