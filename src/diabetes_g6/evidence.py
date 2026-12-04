"""Generate report tables and publication-ready figures from saved run artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib.figure import Figure

MODEL_LABELS = {
    "baseline": "Baseline MLP",
    "mlp": "Missingness-aware MLP",
    "dae": "Denoising autoencoder",
}
MODEL_COLORS = {"baseline": "#4B5563", "mlp": "#0072B2", "dae": "#D55E00"}
MODEL_MARKERS = {"baseline": "o", "mlp": "s", "dae": "^"}
METRICS = ["average_precision", "roc_auc", "recall", "f1"]


def write_evidence(run_dir: Path) -> pd.DataFrame:
    """Regenerate figures, metrics summaries, and IEEE table rows without training."""
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(run_dir / "test_metrics.csv")
    history = pd.read_csv(run_dir / "history.csv")
    models = [name for name in MODEL_LABELS if name in manifest["models"]]
    rates = manifest["mask_rates"]
    scenarios = metrics.groupby(["mask_rate", "mask_seed"])
    if not scenarios["mask_sha256"].nunique().eq(1).all():
        raise ValueError("Models must be evaluated using the same mask in each scenario.")
    expected = {(rate, seed) for rate in rates for seed in manifest["test_mask_seeds"]}
    for name in models:
        tested = metrics.loc[metrics["model"] == name, ["mask_rate", "mask_seed"]]
        if len(tested) != len(expected) or set(tested.itertuples(index=False, name=None)) != expected:
            raise ValueError(f"{name} does not have exactly one result per test scenario.")

    grouped = metrics.groupby(["model", "mask_rate"])[METRICS]
    averaged = grouped.agg(["mean", "std"])
    averaged.columns = ["_".join(col) for col in averaged.columns]
    averaged.to_csv(run_dir / "metrics_summary.csv")

    rows = []
    latex_rows = []
    for name in models:
        results = averaged.loc[name]
        values = results.loc[rates, "average_precision_mean"].tolist()
        drop = values[0] - values[-1]
        meta = manifest["models"][name]
        minutes = meta["training_seconds"] / 60
        rows.append({
            "model": MODEL_LABELS[name], **{f"ap_{rate:.0%}": ap for rate, ap in zip(rates, values)},
            "ap_drop": drop, "parameters": meta["parameters"], "training_minutes": minutes,
        })
        fields = [MODEL_LABELS[name], *(f"{ap:.3f}" for ap in values), f"{drop:.3f}",
                  f"{meta['parameters']:,}", f"{minutes:.2f}"]
        latex_rows.append(" & ".join(fields) + r" \\")
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "main_table.csv", index=False)
    (run_dir / "results_rows.tex").write_text(
        r"\newcommand{\experimentresults}{%" + "\n" + "\n".join(latex_rows) + "\n}\n",
        encoding="utf-8",
    )

    with matplotlib.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        robustness_plot(averaged, models, rates, run_dir, manifest["config"]["smoke"])
        training_plot(history, models, run_dir, manifest["config"]["smoke"])
    return table


def robustness_plot(
    averaged: pd.DataFrame, models: list[str], rates: list[float], run_dir: Path, smoke: bool
) -> None:
    fig = Figure(figsize=(3.5, 2.7), layout="constrained")
    ax = fig.subplots()
    for name in models:
        values = averaged.loc[name].loc[rates]
        ax.errorbar(
            [100 * rate for rate in rates], values["average_precision_mean"],
            yerr=values["average_precision_std"], marker=MODEL_MARKERS[name], capsize=3,
            color=MODEL_COLORS[name], linewidth=1.3, markersize=4, label=MODEL_LABELS[name],
        )
    ax.set(
        xlabel="Clinical measurements masked (%)", ylabel="Held-out average precision",
        xticks=[100 * rate for rate in rates],
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    if smoke:
        fig.suptitle("Smoke run")
    fig.savefig(run_dir / "robustness.pdf")


def training_plot(history: pd.DataFrame, models: list[str], run_dir: Path, smoke: bool) -> None:
    panels = [(name, "classification") for name in models]
    if "dae" in models:
        panels.append(("dae", "reconstruction"))
    fig = Figure(figsize=(7.15, 3.35 if len(panels) > 2 else 2.5), layout="constrained")
    axes = fig.subplots((len(panels) + 1) // 2, 2, squeeze=False).flat
    for (name, phase), ax in zip(panels, axes):
        rows = history[(history["model"] == name) & (history["phase"] == phase)]
        ax.plot(rows["epoch"], rows["train_loss"], color="#0072B2", marker=".",
                linewidth=1.3, label="Training")
        ax.plot(rows["epoch"], rows["validation_loss"], color="#D55E00", marker=".",
                linewidth=1.3, linestyle="--", label="Validation")
        ax.set(
            title=MODEL_LABELS[name] if phase == "classification" else "Autoencoder pretraining",
            xlabel="Epoch", ylabel="Classification loss" if phase == "classification" else "Reconstruction MSE",
        )
        if len(rows) == 1:
            epoch = int(rows["epoch"].iloc[0])
            ax.set(xticks=[epoch], xlim=(epoch - 0.5, epoch + 0.5))
        else:
            ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=10, frameon=False)
    for ax in axes:
        ax.set_visible(False)
    if smoke:
        fig.suptitle("Smoke run")
    fig.savefig(run_dir / "training_curves.pdf")
