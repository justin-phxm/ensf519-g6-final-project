# ENSF 519 Group 6 — Diabetes classification with missing measurements

Justin Pham, Josh Jipp, Braden Huang, and Burton Jong compare a baseline MLP, a missingness-aware MLP, and a denoising autoencoder classifier. Each model starts from scratch. The experiment measures how held-out classification changes as clinical measurements become unavailable.

## Run the notebook

From the project root, install [uv](https://docs.astral.sh/uv/) and run:

```bash
uv sync --locked
uv run --locked jupyter lab
```

Open [diabetes_experiment.ipynb](diabetes_experiment.ipynb) with the project's Python 3 kernel and choose **Run All Cells**. The notebook downloads the Kaggle data on first use, prints the split and shape audit, trains all three models, and saves the evidence in `outputs/final/`. It selects CUDA, Apple MPS, or CPU in that order. For a one-epoch CPU check, set the first cell's mode to `smoke`. Set it to `evidence` to review a completed run and regenerate the figures and tables. Set `RUN_DIR` to the run you want to reopen. Each new training run needs a new directory.

## Reproduce from the command line

The CLI and notebook use the same training and evaluation functions. On TALC, run from an allocated compute node with your project environment.

```bash
uv run --locked python scripts/download_data.py
uv run --locked diabetes-train --smoke
uv run --locked diabetes-train --run-dir outputs/final
uv run --locked diabetes-train --evidence-only --run-dir outputs/final
uv run --locked diabetes-train --verify-reload --run-dir outputs/final
```

The first command can also be run separately to cache the dataset before connecting to a compute node. `--verify-reload` uses the original device type by default. You can supply `--device cpu`, `cuda`, or `mps` when needed. Small numerical differences across devices can change tied rankings or predictions near 0.5. The run manifest records the environment and settings.

## Data and comparison

The [Kaggle Diabetes dataset](https://www.kaggle.com/datasets/datascikhan/diabetes) contains 100,000 rows and 209 columns. The downloader checks the SHA-256 of `diabetes_large_dataset.csv`:

```text
7d5244a465ee15c120b06fb79c7ed800f7bf0343272dae3d6b58979e5bc9693c
```

There are 97,980 labeled rows, of which 27,407 (28.0%) are positive for `diabetes_status`. With the default seed, the train, validation, and test counts are 58,788, 19,596, and 19,596. The experiment follows the data audit's clinical feature set. It keeps age, sex, and 55 numeric clinical measurements after excluding identifiers, diagnosis proxies, composite scores, and derived measurements flagged by the audit. This yields 58 encoded columns. Preprocessing fits on training rows, and the split checks for patient or record overlap.

To regenerate the exploratory missingness, formula, and leakage-ablation tables after downloading the CSV, run `uv run --locked python -m diabetes_g6.audit`. Its gradient-boosting scores document the feature audit. The three neural networks use the notebook's shared train, validation, and test split.

Natural missing values are imputed and flagged for the two mask-aware models. Synthetic masking hides only eligible observed measurements and zero-fills them for every model. The two mask-aware models train at 20% added missingness. The autoencoder first reconstructs hidden values, then fine-tunes the encoder with a binary classifier. The baseline receives no training augmentation. Held-out results compare shared masks at 0%, 10%, 20%, and 40% over three fixed seeds. Recall and F1 use a threshold of 0.5.

## Use the results in the report

| File in the run directory | Contents |
| --- | --- |
| `run.json` | Dataset checksum, split and feature audit, tensor shapes, settings, device, selected epochs, parameter counts, training times |
| `baseline.pt`, `mlp.pt`, `dae.pt` | Selected trained model weights and checkpoint metadata |
| `preprocessor.joblib`, `split_indices.npz` | Fitted transformations and CSV row indices for exact replay |
| `history.csv`, `training_curves.pdf` | Training and validation losses, including reconstruction |
| `test_metrics.csv`, `metrics_summary.csv` | Raw scores per mask draw and their means and standard deviations |
| `main_table.csv`, `results_rows.tex`, `robustness.pdf` | Main comparison table and held-out AP figure |

Compile [report/ENSF519_FinalReport.tex](report/ENSF519_FinalReport.tex) from within `report/`, for example with `latexmk -pdf ENSF519_FinalReport.tex`. It reads the table and figures from `../outputs/final/` when available. If your full run uses a different directory, update `\evidencedir` in the report. Replace the pending interpretation, TA feedback, and contribution text before submitting. Check that the main report, including figures and tables, fits within four pages.

## Manual D2L ZIP checklist

- Include the notebook, `src/`, `scripts/download_data.py`, this README, `pyproject.toml`, `uv.lock`, and `.python-version`.
- Include the completed full run directory with all three trained checkpoints, the fitted preprocessor, split indices, manifest, and evidence. The run directory is Git-ignored, so add it explicitly when creating the ZIP.
- The provided Kaggle downloader supplies the dataset and verifies its checksum. The downloaded CSV is about 110 MB and is kept outside the ZIP. The rubric describes download links for datasets over 200 MB, so confirm that course staff accepts the Kaggle downloader for this file.
- Submit the group report and individual reflections as their own PDFs.

## Attribution

The baseline and tensor checks follow the conventions used in ENSF 519 Assignment 1. The training histories, validation workflow, and reporting follow Assignment 4. The model code uses PyTorch, preprocessing and metrics use scikit-learn, and figures use Matplotlib.

The [denoising autoencoder paper](https://doi.org/10.1145/1390156.1390294) and [VIME](https://papers.neurips.cc/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html) motivate reconstruction and tabular corruption. [Olisah et al.](https://pubmed.ncbi.nlm.nih.gov/35429810/) provide diabetes preprocessing context on different datasets. The proposal cited the [Diabetes EDA 100% notebook](https://www.kaggle.com/code/lalit7881/diabetes-eda-100).

OpenAI Codex assisted with the notebook, experiment code, and report draft. Verification used the Kaggle checksum, the full-data audit, smoke training, checkpoint replay, and report compilation.
