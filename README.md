# ENSF 519 Group 6 — Diabetes classification with missing measurements

This experiment compares a baseline MLP, a missingness-aware MLP, and a denoising autoencoder classifier and measures how held-out performance changes as different clinical measurements are hidden.

## 1. Set up the environment and data

Install [uv](https://docs.astral.sh/uv/). Run these commands from the project root, the `ensf519-g6-final-project/` directory containing `pyproject.toml`:

```bash
uv sync --locked
uv run --locked python scripts/download_data.py
```

The second command downloads the public CSV from Kaggle to `data/raw/diabetes_large_dataset.csv`. If the CSV is already available, place it at that path and run the same command to verify it. The download requires internet access on first use.

## 2. Reproduce the saved results

The saved `final/` folder is provided in the D2L submission. Extract the code ZIP, then open a terminal in the project root (the folder containing `pyproject.toml`). Create the parent directory:

```bash
mkdir -p outputs
```

Copy the entire submitted `final/` folder into `outputs/`. If `final/` is next to the project folder, run `cp -R ../final outputs/`. Check that `outputs/final/run.json` exists. The files needed to replay the saved run are shown below. Keep any accompanying figures and CSVs in the same folder.

```text
outputs/final/
├── baseline.pt
├── mlp.pt
├── dae.pt
├── preprocessor.joblib
├── split_indices.npz
├── run.json
├── history.csv
└── test_metrics.csv
```

After completing the setup and dataset download in Section 1, run these commands from the project root:

```bash
uv run --locked diabetes-train --verify-reload --device cpu --run-dir outputs/final
uv run --locked diabetes-train --evidence-only --run-dir outputs/final
```

The first command loads the fitted preprocessing and three checkpoints, repeats held-out evaluation, and checks the 36 saved metric rows. The second reads the saved metrics and regenerates `main_table.csv`, `metrics_summary.csv`, `training_curves.pdf`, and `robustness.pdf` in the run directory. It can run without the dataset or checkpoints if `run.json`, `history.csv`, and `test_metrics.csv` are available. Substitute a different path for `outputs/final` if your saved run lives elsewhere.

## 3. Train a fresh run

### Notebook

```bash
uv run --locked jupyter lab
```

Open [diabetes_experiment.ipynb](diabetes_experiment.ipynb) in the project's Python 3 kernel. Leave the imports in place and set these three variables in the first code cell:

```python
MODE = "full"
FEATURE_SET = "reported"
RUN_DIR = Path("outputs/retrain")
```

Choose **Run All Cells**. The notebook summarizes the prepared dataset and splits, checks input shapes, trains all three models, and writes the checkpoints, metrics, and figures to `RUN_DIR`. Choose a fresh directory for every training run. The notebook selects CUDA, Apple MPS, or CPU in that order.

Set `MODE = "smoke"` for a one-epoch CPU check on a stratified sample. Set `MODE = "plot"` and point `RUN_DIR` to an existing run to regenerate its plots and tables.

### Command line

```bash
uv run --locked diabetes-train --feature-set reported --run-dir outputs/retrain
```

This uses the same training and evaluation functions as the notebook. For a one-epoch CPU check, run `uv run --locked diabetes-train --smoke --run-dir outputs/smoke`. The original run used Apple MPS. A fresh run uses the same feature policy, split, and seeds, and scores or timing may vary across devices and software versions.

## Dataset and feature policies

The [Kaggle Diabetes dataset](https://www.kaggle.com/datasets/datascikhan/diabetes) contains 100,000 rows and 209 columns. The binary target is `diabetes_status`. Of the 97,980 valid labels, 27,407 (28.0%) are positive. The default stratified split uses 58,788 training rows, 19,596 validation rows, and 19,596 test rows. Preprocessing fits on training rows only.

The downloader verifies this SHA-256 for `diabetes_large_dataset.csv`:

```text
7d5244a465ee15c120b06fb79c7ed800f7bf0343272dae3d6b58979e5bc9693c
```

- **`reported` (default)** reproduces the paper's feature selection from commit `30fcc73` using 367 encoded inputs, including 55 maskable clinical measurements.
- **`clinical` (optional follow-up)** trains the neural networks on 55 clinical measurements plus age and sex, yielding 58 encoded inputs. The paper's neural-network results and saved checkpoints all use `reported`. To try the reduced configuration, set `FEATURE_SET = "clinical"` in the notebook or pass `--feature-set clinical` on the CLI, and use a fresh run directory.

The baseline trains without simulated masking. The missingness-aware MLP and autoencoder train at 20% added missingness. All models evaluate on the same held-out rows and shared masks at 0%, 10%, 20%, and 40%. Recall and F1 use a threshold of 0.5.

## Exploratory data audit

Run the audit from the project root after downloading the dataset.

```bash
uv run --locked python -m diabetes_g6.audit
```

The audit checks labels, duplicates, missing values, and whether some fields can be calculated from other measurements. It uses a stratified 80/20 split and gradient boosting to see how removing or restoring feature groups changes ROC-AUC. The `clinical + age/sex` row in `outputs/audit_ablation.csv` is one of those comparisons. Its 57 columns are original fields. The optional neural-network configuration one-hot encodes sex, producing 58 inputs.

The audit writes its CSVs to `outputs/audit_*.csv`. You can run it independently of neural-network training and checkpoint replay.

## Attribution

- The dataset comes from Kaggle. The proposal used the [Diabetes EDA 100% notebook](https://www.kaggle.com/code/lalit7881/diabetes-eda-100) for initial exploration.
- [Vincent et al.](https://doi.org/10.1145/1390156.1390294), [VIME](https://papers.neurips.cc/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html), and the ENSF 519 Week 12 lecture motivated reconstruction pretraining and tabular corruption. [Olisah et al.](https://pubmed.ncbi.nlm.nih.gov/35429810/) provide context for diabetes classification and imputation.
- The project follows ENSF 519 Assignment 1 for MLP and tensor-check conventions and Assignment 4 for validation and training histories. The group trained all classifiers from scratch using PyTorch. Preprocessing and metrics use scikit-learn, and plots use Matplotlib.
- OpenAI Codex assisted with the notebook, experiment code, and report draft. Verification included the Kaggle checksum, the full-data audit, smoke training, checkpoint replay, and report compilation.
