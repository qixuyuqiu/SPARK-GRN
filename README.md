# SPARK-GRN

SPARK-GRN ranks directed transcription factor (TF) to target gene (TG) pairs.
This release contains the SPARK-GRN benchmark runs for two fixed five-fold
designs and the scripts and source tables for Figures 5 and 6.

- [Partition index](data/partitions.csv): one row per fit, including the split, configuration, seed and sample counts.
- [Reference results](reference_results/By_Suite.csv): the archived server results, not outputs from a new training run.
- [Figure 5: A549](figures/Figure5_A549_NR3C1/plot_figure5.R) and [Figure 6: PBMC](figures/Figure6_PBMC_EBF1/plot_figure6.R).

## Benchmark coverage

| Suite | Inputs | Settings | TG folds | TF folds |
| --- | --- | ---: | ---: | ---: |
| BEELINE | RNA | 44 | 220 | 220 |
| Paired_Multiomics | RNA and ATAC | 4 | 20 | 20 |
| Unpaired_Multiomics | RNA and ATAC | 2 | 10 | 10 |
| BEAR-GRN | RNA and ATAC, KO references | 6 | 30 | 30 |
| **Total** | | **56** | **280** | **280** |

Each setting has one fixed partition for target-gene holdout
(`held_out_target`, TG) and another for TF holdout (`held_out_tf`, TF).
Each partition has five folds, each with its own training, validation and test sets.
The two designs are evaluated separately.

- **BEELINE:** hESC, hHEP, mDC, mESC, mHSC-E, mHSC-GM and mHSC-L. Each has
  specific and non-specific ChIP-seq and STRING references at TFs+500 and TFs+1000.
  The two additional mESC settings use LOF/GOF references.
- **Paired RNA-ATAC:** 3T3, A549, GM12878 and K562.
- **Unpaired RNA-ATAC:** hESC and mESC. The modalities share gene identifiers, not cell identifiers.
- **BEAR-GRN KO:** K562, E7.5_rep1, E7.5_rep2, E8.5_rep1, E8.5_rep2 and Naive_mESC.
  The `rep1` and `rep2` labels identify different samples, not different data partitions.

## Run the benchmarks

Run commands from this directory with Python 3.10 or later. The reported
environment used PyTorch 2.5.1, CUDA 12.1, cuDNN 9.1.0 and PyTorch Geometric 2.7.0.
Install the PyTorch build appropriate for your GPU before installing the
remaining dependencies. For the reported CUDA environment:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Train all 560 fits and write the result tables:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -u run_benchmarks.py train --workers 5
```

Five folds of the same setting and holdout design run concurrently on one GPU.
Use fewer workers if memory is limited. To select a subset, combine `--suite`,
`--dataset` and `--holdout TG` or `--holdout TF`. Examples:

```bash
python -B run_benchmarks.py train --suite BEELINE --holdout TG
python -B run_benchmarks.py train --suite Paired_Multiomics --dataset A549 --holdout TF
python -B run_benchmarks.py train --suite Unpaired_Multiomics --holdout TG
python -B run_benchmarks.py train --suite BEAR-GRN --holdout TF
```

`plan` lists the selected jobs. `summarize` collects existing complete jobs
with the same filters and output directory. The default output directory is
`results/`. Rerunning the same command resumes completed fits. Choose a fresh
`--out` directory if you change inputs, the environment or the model.

Training uses at most 200 epochs and early-stopping patience of 20 epochs.
The checkpoint with the highest validation macro per-TF average precision is
restored before scoring the test pairs. The RNA message-passing graph uses only
positive training pairs. Held-out genes retain their molecular profiles.

## Data format

All paths in [manifest.json](manifest.json) are relative to this directory.
The input matrices are already preprocessed. No external data directories or
additional split generation are required.

| Path | Contents |
| --- | --- |
| `data/features/<feature>/part_*.npz` | Ordered gene blocks with `genes`, `rna` and, for multi-omics, `atac`. Matrices are genes by cells. Concatenate parts along axis 0 in manifest order. |
| `data/folds/<id>.npz` | Arrays `train`, `validation`, `test`, `validation_nodes` and `test_nodes`. |
| `data/configs/<id>.json` | Model parameters, training parameters and seed for that fold. |
| `data/partitions.csv` | Index linking each fit to its inputs and row counts. |

Each split row is `[TF index, target index, label]`. The first two columns
are zero-based indices into the same ordered gene vector. A 1 denotes a
reference-positive pair; a 0 denotes an unlabeled pair, not a confirmed
non-interaction. The two node arrays contain held-out gene indices. The
loader joins the feature blocks automatically; a block is not a separate fold.

## Results

The three CSVs in `reference_results/` are the original SPARK-GRN benchmark
summaries: [560 fold measurements](reference_results/By_Fold.csv),
[112 setting-by-design means](reference_results/By_Condition.csv) and
[8 suite-by-design means](reference_results/By_Suite.csv).
New outputs go to `results/runs/<id>/`, including the checkpoint, training history,
test scores in the original test-row order and run log. Full-run summaries go to
`results/tables/`; filtered summaries go to `results/tables_subset/`.

The primary metric, `macro_tf_ap`, is the mean of average precision over TFs
with at least one positive and one unlabeled test pair. `macro_tf_auroc` and
`macro_tf_prevalence` use the same TFs. Scores are averaged across the five
folds within a setting, then equally across settings within each suite and
holdout design. Global metrics pool candidate pairs within each fold.

## Figures 5 and 6

These R scripts plot the supplied case-study tables. They do not train the
benchmark model or recompute the upstream biological analyses. Each script
reads its own six CSV files in `source_data/` and writes the figure next to
the script. Use R with grid, Cairo graphics, the Arial font, ragg and svglite.

```bash
Rscript -e 'install.packages(c("ragg", "svglite"), repos="https://cloud.r-project.org")'
Rscript figures/Figure5_A549_NR3C1/plot_figure5.R
Rscript figures/Figure6_PBMC_EBF1/plot_figure6.R
```

Each command produces a PNG preview, PDF, SVG and TIFF. Use `--preview`
to export only the PNG.

