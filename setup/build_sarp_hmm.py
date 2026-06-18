#!/usr/bin/env python3
"""
build_sarp_hmm.py – Build an HMM profile database from reference SARP proteins.

Run once before the main pipeline. Calls hmmbuild (constructs the profile) and
hmmpress (indexes it for fast hmmscan searches).

Usage:
    python build_sarp_hmm.py \\
        --input  data/sarp_references.faa \\
        --output models/sarp_models.hmm

Module usage:
    from setup.build_sarp_hmm import main
    main(["--input", "data/sarp_references.faa", "--output", "models/sarp_models.hmm"])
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
log = logging.getLogger("build_sarp_hmm")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def count_sequences(fasta_path: Path) -> int:
    """Count the number of sequences in a FASTA file.

    Args:
        fasta_path: Path to the FASTA file.

    Returns:
        Number of '>' header lines found.
    """
    return sum(1 for line in fasta_path.open() if line.startswith(">"))


def run_subprocess(cmd: list[str], step_name: str) -> subprocess.CompletedProcess:
    """Run an external command and raise on failure, logging stderr on error.

    Args:
        cmd:       Command list passed to subprocess.run.
        step_name: Human-readable label for log messages.

    Returns:
        CompletedProcess instance.

    Raises:
        subprocess.CalledProcessError: If the command exits with non-zero status.
    """
    log.info("Running %s: %s", step_name, " ".join(cmd))
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        log.error(
            "%s failed (exit %d).\nstderr:\n%s",
            step_name,
            exc.returncode,
            exc.stderr.strip(),
        )
        raise
    log.debug("%s stdout:\n%s", step_name, result.stdout.strip())
    return result


def run_hmmbuild(input_faa: Path, output_hmm: Path) -> None:
    """Construct an HMM profile from a reference multi-FASTA using hmmbuild.

    The profile captures the conserved SARP HTH-BTAD architecture present
    across all sequences in *input_faa*.

    Args:
        input_faa:  Path to the reference SARP protein FASTA (multi-sequence).
        output_hmm: Destination path for the resulting .hmm file.
    """
    output_hmm.parent.mkdir(parents=True, exist_ok=True)
    run_subprocess(["hmmbuild", str(output_hmm), str(input_faa)], "hmmbuild")


def run_hmmpress(hmm_path: Path) -> None:
    """Index an HMM file for fast hmmscan lookups using hmmpress.

    Creates four auxiliary binary files (.h3f, .h3i, .h3m, .h3p) alongside
    the .hmm file. The -f flag forces overwrite of existing index files.

    Args:
        hmm_path: Path to the .hmm file produced by hmmbuild.
    """
    run_subprocess(["hmmpress", "-f", str(hmm_path)], "hmmpress")


def parse_hmm_stats(hmm_path: Path) -> dict:
    """Extract model-level statistics from a plain-text .hmm file.

    Iterates through the file to find HMMER3 headers (counting models) and
    LENG fields (collecting profile lengths).

    Args:
        hmm_path: Path to the .hmm file.

    Returns:
        Dictionary with keys:
            'n_models' (int): number of HMM profiles in the file.
            'lengths'  (list[int]): consensus length of each profile.
    """
    stats: dict = {"n_models": 0, "lengths": []}
    with hmm_path.open() as fh:
        for line in fh:
            if line.startswith("HMMER3"):
                stats["n_models"] += 1
            elif line.startswith("LENG"):
                try:
                    stats["lengths"].append(int(line.split()[1]))
                except (IndexError, ValueError):
                    pass
    return stats


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for SARP HMM database construction.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the generated .hmm file.
    """
    parser = argparse.ArgumentParser(
        description="Build a SARP HMM profile database from reference sequences.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/sarp_references.faa"),
        metavar="FAA",
        help="Multi-sequence FASTA of reference SARP proteins.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/sarp_models.hmm"),
        metavar="HMM",
        help="Output HMM profile file.",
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

    # --- Validate input ---
    if not args.input.exists():
        log.error("Input file not found: %s", args.input)
        sys.exit(1)

    n_seqs = count_sequences(args.input)
    log.info("Input: %d sequences in %s", n_seqs, args.input)

    if n_seqs == 0:
        log.error("No sequences found in input FASTA. Aborting.")
        sys.exit(1)

    # --- Build and press ---
    try:
        run_hmmbuild(args.input, args.output)
        run_hmmpress(args.output)
    except subprocess.CalledProcessError:
        sys.exit(1)

    # --- Report stats ---
    stats = parse_hmm_stats(args.output)
    elapsed = time.perf_counter() - t0
    log.info(
        "Summary: %d input sequences → %d HMM model(s), "
        "consensus length(s)=%s | output: %s | wall time: %.1f s",
        n_seqs,
        stats["n_models"],
        stats["lengths"],
        args.output,
        elapsed,
    )
    return args.output


if __name__ == "__main__":
    main()
