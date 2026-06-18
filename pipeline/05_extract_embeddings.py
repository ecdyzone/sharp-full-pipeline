#!/usr/bin/env python3
"""
05_extract_embeddings.py – Generate ESM-2 protein embeddings for each neighbourhood.

Loads ESM-2 (esm2_t33_650M_UR50D preferred; esm2_t6_8M_UR50D as CPU fallback),
computes per-residue representations, and applies mean pooling to produce a single
fixed-length embedding vector per protein.  Region IDs are parsed from the FASTA
headers written by step 03.

Output: embeddings.parquet
    Columns: protein_id (str), region_id (str), vec (list[float])

Usage:
    python pipeline/05_extract_embeddings.py \\
        --proteins results/neighborhoods/neighborhood_proteins.faa \\
        --output   results/embeddings.parquet \\
        --batch-size 16 \\
        --max-len    1022 \\
        --model      large

Module usage:
    from pipeline.extract_embeddings import main
    main(["--proteins", "neighborhood_proteins.faa",
          "--output", "results/embeddings.parquet"])
"""

import argparse
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("05_extract_embeddings")


# ---------------------------------------------------------------------------
# FASTA parsing
# ---------------------------------------------------------------------------


def load_sequences(faa_path: Path, max_len: int) -> list[tuple[str, str, str]]:
    """Read protein sequences and extract their region IDs.

    Sequences exceeding *max_len* residues are truncated with a warning;
    ESM-2 has a hard context limit of 1022 amino acids.

    FASTA header format expected (from step 03):
        >PROTEIN_ID region_id=REGION_ID [description …]

    Args:
        faa_path: Path to neighborhood_proteins.faa.
        max_len:  Maximum sequence length (residues) before truncation.

    Returns:
        List of (protein_id, region_id, sequence) triples.
    """
    from Bio import SeqIO

    seqs: list[tuple[str, str, str]] = []
    n_truncated = 0

    for record in SeqIO.parse(str(faa_path), "fasta"):
        region_id = "unknown"
        for part in record.description.split():
            if part.startswith("region_id="):
                region_id = part.split("=", 1)[1]
                break

        seq = str(record.seq)
        if len(seq) > max_len:
            log.warning(
                "Truncating %s from %d → %d residues (ESM-2 limit).",
                record.id, len(seq), max_len,
            )
            seq = seq[:max_len]
            n_truncated += 1

        seqs.append((record.id, region_id, seq))

    log.info(
        "Loaded %d sequences from %s (%d truncated to ≤%d aa)",
        len(seqs), faa_path, n_truncated, max_len,
    )
    return seqs


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_esm_model(model_size: str) -> tuple:
    """Load an ESM-2 model and return model, alphabet, repr_layer, embed_dim, device.

    Attempts to load the requested model; if 'large' fails (e.g. OOM on CPU),
    automatically falls back to the 8M parameter model.

    Model specifications:
        large – esm2_t33_650M_UR50D: 33 layers, 1280-d embeddings
        small – esm2_t6_8M_UR50D:   6 layers,  320-d embeddings

    Args:
        model_size: 'large' or 'small'.

    Returns:
        Tuple of (model, alphabet, repr_layer, embed_dim, device_str).

    Raises:
        ImportError: If the 'esm' (fair-esm) package is not installed.
        RuntimeError: If no suitable model can be loaded.
    """
    try:
        import esm  # fair-esm
    except ImportError as exc:
        raise ImportError(
            "fair-esm is not installed. Run: pip install fair-esm"
        ) from exc

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Using device: %s", device)

    def _try_large():
        log.info("Loading ESM-2 650M (esm2_t33_650M_UR50D) …")
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        return model.eval().to(device), alphabet, 33, 1280

    def _try_small():
        log.info("Loading ESM-2 8M (esm2_t6_8M_UR50D) …")
        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        return model.eval().to(device), alphabet, 6, 320

    if model_size == "large":
        try:
            model, alphabet, repr_layer, embed_dim = _try_large()
            log.info("ESM-2 650M loaded (embed_dim=%d).", embed_dim)
        except (RuntimeError, Exception) as exc:
            log.warning(
                "Could not load 650M model (%s); falling back to 8M.", exc
            )
            model, alphabet, repr_layer, embed_dim = _try_small()
            log.info("ESM-2 8M loaded (embed_dim=%d).", embed_dim)
    else:
        model, alphabet, repr_layer, embed_dim = _try_small()
        log.info("ESM-2 8M loaded (embed_dim=%d).", embed_dim)

    return model, alphabet, repr_layer, embed_dim, device


# ---------------------------------------------------------------------------
# Embedding computation
# ---------------------------------------------------------------------------


def embed_batch(
    model,
    batch_converter,
    batch_data: list[tuple[str, str]],
    repr_layer: int,
    device: str,
) -> list[list[float]]:
    """Compute mean-pooled embeddings for one batch of (label, sequence) pairs.

    Tokens at positions 0 (BOS) and -1 (EOS) are excluded from pooling so
    that only residue-level representations contribute to the protein vector.

    Args:
        model:           ESM-2 model (eval mode, on device).
        batch_converter: Alphabet batch converter from esm.pretrained.
        batch_data:      List of (label, sequence) tuples.
        repr_layer:      Which transformer layer to extract (e.g. 33 for 650M).
        device:          Torch device string ('cuda' or 'cpu').

    Returns:
        List of embedding vectors; each vector is a plain Python list of floats
        with length == embed_dim.
    """
    import torch

    _, strs, tokens = batch_converter(batch_data)
    tokens = tokens.to(device)

    with torch.no_grad():
        out = model(tokens, repr_layers=[repr_layer], return_contacts=False)

    representations = out["representations"][repr_layer]  # (B, L+2, D)

    embeddings: list[list[float]] = []
    for i, (_, seq) in enumerate(batch_data):
        seq_len = len(seq)
        # Slice residue tokens only: indices 1 … seq_len (inclusive)
        vec = representations[i, 1 : seq_len + 1].mean(dim=0)
        embeddings.append(vec.cpu().tolist())

    return embeddings


def run_inference(
    sequences: list[tuple[str, str, str]],
    model,
    alphabet,
    repr_layer: int,
    embed_dim: int,
    device: str,
    batch_size: int,
) -> list[dict]:
    """Run ESM-2 inference over all sequences in batches.

    Args:
        sequences:  List of (protein_id, region_id, sequence) triples.
        model:      ESM-2 model.
        alphabet:   ESM-2 alphabet object.
        repr_layer: Representation layer index.
        embed_dim:  Expected embedding dimensionality (used for validation).
        device:     Torch device string.
        batch_size: Number of sequences to process per forward pass.

    Returns:
        List of dicts with keys: protein_id, region_id, vec.
    """
    batch_converter = alphabet.get_batch_converter()
    records: list[dict] = []
    n_batches = (len(sequences) + batch_size - 1) // batch_size

    for b_idx in range(n_batches):
        batch = sequences[b_idx * batch_size : (b_idx + 1) * batch_size]
        batch_data = [(prot_id, seq) for prot_id, _, seq in batch]
        region_ids = [rid for _, rid, _ in batch]

        log.info(
            "Embedding batch %d/%d (%d sequences) …",
            b_idx + 1, n_batches, len(batch),
        )

        try:
            vecs = embed_batch(model, batch_converter, batch_data, repr_layer, device)
        except RuntimeError as exc:
            # OOM or similar — try one-by-one as fallback
            log.warning(
                "Batch embedding failed (%s); retrying sequences individually.", exc
            )
            vecs = []
            for item in batch_data:
                try:
                    v = embed_batch(model, batch_converter, [item], repr_layer, device)
                    vecs.extend(v)
                except RuntimeError as inner_exc:
                    log.error(
                        "Could not embed %s: %s — inserting zero vector.", item[0], inner_exc
                    )
                    vecs.append([0.0] * embed_dim)

        for (prot_id, _, _), region_id, vec in zip(batch, region_ids, vecs):
            records.append({
                "protein_id": prot_id,
                "region_id":  region_id,
                "vec":        vec,
            })

    return records


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """CLI and module entry point for ESM-2 embedding extraction.

    Args:
        argv: Argument list (uses sys.argv when None).

    Returns:
        Path to the output embeddings.parquet file.
    """
    parser = argparse.ArgumentParser(
        description="Extract ESM-2 protein embeddings for neighbourhood proteins.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--proteins", type=Path, required=True, metavar="FAA",
        help="Neighbourhood protein FASTA (neighborhood_proteins.faa).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/embeddings.parquet"),
        metavar="PARQUET", help="Output Parquet file.",
    )
    parser.add_argument(
        "--model", default="large", choices=["large", "small"],
        help="ESM-2 model size: large=650M (GPU recommended), small=8M (CPU).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, metavar="N",
        help="Proteins per forward pass.",
    )
    parser.add_argument(
        "--max-len", type=int, default=1022, metavar="AA",
        help="Truncate sequences to this many residues (ESM-2 limit: 1022).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(args.log_level)

    t0 = time.perf_counter()

    if not args.proteins.exists():
        log.error("--proteins file not found: %s", args.proteins)
        sys.exit(1)

    if args.max_len > 1022:
        log.warning(
            "--max-len %d exceeds ESM-2 hard limit of 1022; clamping.", args.max_len
        )
        args.max_len = 1022

    sequences = load_sequences(args.proteins, args.max_len)
    if not sequences:
        log.error("No sequences loaded. Aborting.")
        sys.exit(1)

    try:
        model, alphabet, repr_layer, embed_dim, device = load_esm_model(args.model)
    except (ImportError, RuntimeError) as exc:
        log.error("Could not load ESM-2 model: %s", exc)
        sys.exit(1)

    records = run_inference(
        sequences, model, alphabet, repr_layer, embed_dim, device, args.batch_size
    )

    # Write Parquet
    try:
        import pandas as pd
    except ImportError as exc:
        log.error("pandas is required: pip install pandas pyarrow | %s", exc)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_parquet(str(args.output), index=False, engine="pyarrow")

    elapsed = time.perf_counter() - t0
    log.info(
        "Summary: %d protein embeddings (dim=%d) written to %s | wall time: %.1f s",
        len(records),
        embed_dim,
        args.output,
        elapsed,
    )
    return args.output


if __name__ == "__main__":
    main()
