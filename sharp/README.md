# S(H)ARP – Silent BGC Hunter via SARP Regulatory Proteins

**iGEM USP S(H)ARP 2026** | Dry-lab bioinformatics pipeline

S(H)ARP predicts silent Biosynthetic Gene Clusters (BGCs) in *Streptomyces* genomes
by combining two complementary signals:

1. **SARP anchor detection** – SARP regulatory proteins (HTH-BTAD domain family)
   found by HMM profile search.
2. **heptameric repeat anchor detection** – afsR-box motifs (TCGAGXG) found by
   FIMO motif scanning in intergenic regions upstream of candidate BGC promoters.

Around each anchor, a ±20-gene / ±20 kb neighbourhood is extracted.  These
neighbourhoods are then annotated with Pfam domains and represented as ESM-2
mean-pooled embeddings for downstream classification.

---

## Repository layout

```
sharp/
├── setup/
│   ├── build_sarp_hmm.py          # Step 00a – build SARP HMM database
│   └── build_kg.py                # Step 00b – build MIBiG knowledge graph
├── pipeline/
│   ├── 01_annotate.py             # Step 01 – Bakta genome annotation
│   ├── 02a_detect_sarp.py         # Step 02a – SARP protein detection
│   ├── 02b_detect_heptarepeats.py # Step 02b – afsR-box motif detection
│   ├── merge_anchors.py           # Step 02c – merge & deduplicate anchors
│   ├── 03_extract_neighborhood.py # Step 03 – extract gene neighbourhoods
│   ├── 04_annotate_domains.py     # Step 04 – Pfam domain annotation
│   └── 05_extract_embeddings.py   # Step 05 – ESM-2 embeddings
├── data/
│   ├── sarp_references.faa        # Reference SARP proteins (populate before use)
│   └── motifs/
│       └── afsR_box.meme          # afsR-box heptameric repeat PWM (MEME format)
├── models/                        # Generated at runtime (not committed)
├── requirements.txt
└── README.md
```

---

## External dependencies

Install via your system package manager or Conda before running the pipeline:

| Tool | Version | Purpose |
|------|---------|---------|
| [Bakta](https://github.com/oschwengers/bakta) | ≥ 1.9 | Genome annotation |
| [HMMER](http://hmmer.org/) | ≥ 3.3 | HMM profile search (hmmbuild, hmmscan, hmmpress) |
| [MEME Suite](https://meme-suite.org/) | ≥ 5.5 | Motif scanning (fimo) |

Recommended install via Conda:

```bash
conda install -c bioconda bakta hmmer meme
```

Python packages are listed in `requirements.txt`.  For PyTorch, install the
CUDA-enabled build matching your GPU driver before the other packages:

```bash
# CUDA 12.x (adjust index URL for other versions)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Setup & Running

Complete command sequence from a raw `genome.fasta` to `embeddings.parquet`:

### 0. Populate reference SARP sequences

Replace `data/sarp_references.faa` with real SARP protein sequences before
running setup.  Recommended UniProt entries:

- AfsR – P28369 (*S. coelicolor* A3(2))
- ActII-ORF4 – P16543 (*S. coelicolor*)
- RedD – P16539 (*S. coelicolor*)
- DnrI – P19261 (*S. peucetius*)
- SanG – Q8GGC5 (*S. ansochromogenes*)
- TylR – Q54291 (*S. fradiae*)

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the SARP HMM database  *(run once)*

```bash
python setup/build_sarp_hmm.py \
    --input  data/sarp_references.faa \
    --output models/sarp_models.hmm
```

### 3. Build the knowledge graph  *(run once, optional but recommended)*

```bash
python setup/build_kg.py \
    --mibig   /path/to/mibig_json_4.0/ \
    --bgcatlas /path/to/bgc_atlas.tsv \   # optional
    --output  models/kg.gpickle
```

### 4. Annotate the genome with Bakta

```bash
python pipeline/01_annotate.py \
    --genome  genome.fasta \
    --db      /path/to/bakta_db \
    --outdir  results/annotation/ \
    --prefix  annotated \
    --threads 8
```

Outputs: `results/annotation/annotated.faa`, `annotated.gbk`, `annotated.gff3`

### 5. Detect SARP protein anchors

```bash
python pipeline/02a_detect_sarp.py \
    --proteins results/annotation/annotated.faa \
    --gbk      results/annotation/annotated.gbk \
    --hmm      models/sarp_models.hmm \
    --output   results/anchors_sarp.tsv \
    --evalue   1e-5 \
    --threads  8
```

### 6. Detect afsR-box heptameric repeat anchors

```bash
python pipeline/02b_detect_heptarepeats.py \
    --genome genome.fasta \
    --motif  data/motifs/afsR_box.meme \
    --outdir results/fimo/ \
    --output results/anchors_hepta.tsv \
    --pvalue 1e-4
```

### 7. Merge and deduplicate anchors

```bash
python pipeline/merge_anchors.py \
    --sarp   results/anchors_sarp.tsv \
    --hepta  results/anchors_hepta.tsv \
    --output results/anchors.tsv \
    --window 500
```

### 8. Extract gene neighbourhoods

```bash
python pipeline/03_extract_neighborhood.py \
    --anchors      results/anchors.tsv \
    --gbk          results/annotation/annotated.gbk \
    --outdir       results/neighborhoods/ \
    --genes        20 \
    --kbp          20 \
    --cluster-dist 5000
```

Outputs:
- `results/neighborhoods/neighborhoods.tsv`
- `results/neighborhoods/neighborhood_proteins.faa`
- `results/neighborhoods/neighborhood_dna.fna`

### 9. Annotate Pfam domains

```bash
python pipeline/04_annotate_domains.py \
    --proteins results/neighborhoods/neighborhood_proteins.faa \
    --pfam-hmm /path/to/Pfam-A.hmm \
    --outdir   results/domains/ \
    --evalue   1e-5 \
    --threads  8
```

Output: `results/domains/domains.tsv`

> Pfam-A.hmm can be downloaded from the InterPro FTP:
> `wget https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz && gunzip Pfam-A.hmm.gz`

### 10. Extract ESM-2 protein embeddings

```bash
# GPU (recommended)
python pipeline/05_extract_embeddings.py \
    --proteins   results/neighborhoods/neighborhood_proteins.faa \
    --output     results/embeddings.parquet \
    --model      large \
    --batch-size 16 \
    --max-len    1022

# CPU fallback (uses the 8M parameter model)
python pipeline/05_extract_embeddings.py \
    --proteins   results/neighborhoods/neighborhood_proteins.faa \
    --output     results/embeddings.parquet \
    --model      small \
    --batch-size 4
```

Output: `results/embeddings.parquet`
  - `protein_id` (string)
  - `region_id`  (string)
  - `vec`        (list[float], length 1280 for large model / 320 for small)

---

## Using scripts as Python modules

Every script exposes a `main(argv)` function and is importable:

```python
from pipeline.extract_embeddings import main as embed
embed(["--proteins", "neighborhood_proteins.faa",
       "--output", "results/embeddings.parquet",
       "--model", "large"])
```

---

## Nextflow integration

Each script can be wrapped as a Nextflow process using its CLI interface.
Example process for step 05:

```nextflow
process EXTRACT_EMBEDDINGS {
    input:
        path proteins
    output:
        path "embeddings.parquet"
    script:
    """
    python ${projectDir}/pipeline/05_extract_embeddings.py \
        --proteins ${proteins} \
        --output   embeddings.parquet \
        --model    large \
        --batch-size ${params.esm_batch_size}
    """
}
```

---

## Notes

- Steps 06–10 (KG features, training, prediction, evaluation, reporting)
  are implemented in a separate session.
- The `models/` directory is generated at runtime; add it to `.gitignore`
  or use DVC/Git-LFS for large model files.
- All scripts log a `Summary:` line at INFO level with record counts,
  output paths, and wall-clock time for easy pipeline monitoring.
