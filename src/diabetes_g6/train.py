from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from diabetes_g6.data import (
    FEATURE_SETS, REPORTED_FEATURE_SET, PreparedData, Split, download_dataset, encode,
    fingerprint, prepare_data,
)
from diabetes_g6.evidence import write_evidence
from diabetes_g6.models import BaselineMLP, DenoisingAutoencoderClassifier, MaskedFeatureMLP

MODELS = {"baseline": BaselineMLP, "mlp": MaskedFeatureMLP, "dae": DenoisingAutoencoderClassifier}
RATES = (0.0, 0.1, 0.2, 0.4)
VALIDATION_SEED = 519
TEST_SEEDS = (520, 521, 522)
THRESHOLD = 0.5


@dataclass(frozen=True)
class TrainingConfig:
    """Settings shared by the notebook and command line."""

    seed: int = 42
    epochs: int = 30
    pretrain_epochs: int = 10
    patience: int = 5
    batch_size: int = 512
    train_mask_rate: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    device: str = "auto"
    smoke: bool = False

    def __post_init__(self) -> None:
        if min(self.epochs, self.pretrain_epochs, self.patience, self.batch_size) < 1:
            raise ValueError("Epochs, patience, and batch size must be positive.")
        if not 0 < self.train_mask_rate < 1:
            raise ValueError("Training mask rate must be strictly between zero and one.")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Learning rate must be positive and weight decay nonnegative.")


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_mask(
    natural: torch.Tensor, eligible: torch.Tensor, rate: float, generator: torch.Generator
) -> torch.Tensor:
    """Draw synthetic masks on CPU, only for observed eligible measurements."""
    if rate == 0:
        return torch.zeros_like(natural)
    draws = torch.rand(natural.shape, generator=generator)
    return (draws < rate) & eligible & ~natural


def scenario_mask(split: Split, eligible: torch.Tensor, rate: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return sample_mask(torch.from_numpy(split.missing), eligible, rate, generator)


def check_shapes(data: PreparedData) -> dict:
    """Exercise the model interfaces on a real batch before fitting."""
    split = data.splits["train"]
    x = torch.from_numpy(split.x[:8])
    natural = torch.from_numpy(split.missing[:8])
    y = torch.from_numpy(split.y[:8])
    eligible = torch.from_numpy(data.eligible)
    synthetic = sample_mask(natural, eligible, 1.0, torch.Generator())
    if not torch.equal(synthetic, eligible & ~natural):
        raise ValueError("The mask must cover only observed, eligible features.")
    masked = x.masked_fill(synthetic, 0.0)
    unavailable = natural | synthetic
    shapes = {"features": list(x.shape), "mask": list(unavailable.shape), "labels": list(y.shape)}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for name, model_type in MODELS.items():
            model = model_type(x.shape[1]).eval()
            logits = model(masked, unavailable)
            if logits.shape != y.shape or not torch.isfinite(logits).all():
                raise ValueError(f"Unexpected output from {name}.")
            shapes[f"{name}_logits"] = list(logits.shape)
            if isinstance(model, DenoisingAutoencoderClassifier):
                reconstruction = model.reconstruct(masked, unavailable)
                if reconstruction.shape != x.shape or not torch.isfinite(reconstruction).all():
                    raise ValueError("Unexpected reconstruction output.")
                shapes["dae_reconstruction"] = list(reconstruction.shape)
    return shapes


def data_loader(
    split: Split, batch_size: int, generator: torch.Generator | None = None
) -> DataLoader:
    dataset = TensorDataset(*(torch.from_numpy(array) for array in (split.x, split.missing, split.y)))
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=generator is not None,
        generator=generator if generator is not None else torch.Generator().manual_seed(0),
    )


@torch.no_grad()
def predict(
    model: nn.Module, split: Split, synthetic: torch.Tensor, device: torch.device, batch_size: int
) -> torch.Tensor:
    model.eval()
    x = torch.from_numpy(split.x)
    natural = torch.from_numpy(split.missing)
    logits = []
    for start in range(0, len(x), batch_size):
        batch = slice(start, start + batch_size)
        hide = synthetic[batch]
        values = x[batch].masked_fill(hide, 0.0).to(device)
        unavailable = (natural[batch] | hide).to(device)
        logits.append(model(values, unavailable).cpu())
    return torch.cat(logits)


def reconstruction_epoch(
    model: DenoisingAutoencoderClassifier,
    batches: Iterable[tuple[tuple[torch.Tensor, ...], torch.Tensor]],
    device: torch.device, optimizer: torch.optim.Optimizer | None = None,
) -> float:
    model.train(optimizer is not None)
    total_loss = 0.0
    total_hidden = 0
    with torch.set_grad_enabled(optimizer is not None):
        for (x, natural, _), hide in batches:
            hidden = int(hide.sum())
            if hidden == 0:
                continue
            unavailable = (natural | hide).to(device)
            x, hide = x.to(device), hide.to(device)
            reconstructed = model.reconstruct(x.masked_fill(hide, 0.0), unavailable)
            squared_errors = (reconstructed - x).square().masked_fill(~hide, 0.0)
            loss = squared_errors.sum() / hidden
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * hidden
            total_hidden += hidden
    if total_hidden == 0:
        raise ValueError("No observed measurements were hidden for reconstruction.")
    return total_loss / total_hidden


def cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit(
    name: str, data: PreparedData, config: TrainingConfig, device: torch.device
) -> tuple[dict, list[dict]]:
    """Fit one model and return its best validation checkpoint and epoch history."""
    torch.manual_seed(config.seed)
    input_dim = len(data.eligible)
    model = MODELS[name](input_dim).to(device)
    train, validation = (data.splits[key] for key in ("train", "validation"))
    shuffle_rng = torch.Generator().manual_seed(config.seed)
    mask_rng = torch.Generator().manual_seed(config.seed + 1)
    eligible = torch.from_numpy(data.eligible)
    train_loader = data_loader(train, config.batch_size, shuffle_rng)
    val_loader = data_loader(validation, config.batch_size)
    val_masks = [scenario_mask(validation, eligible, rate, VALIDATION_SEED) for rate in RATES]
    y_validation = torch.from_numpy(validation.y)
    loss_fn = nn.BCEWithLogitsLoss()
    learning = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    history = []
    best_epochs = {}
    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "mps":
        torch.mps.synchronize()
    started = perf_counter()

    def record(phase: str, epoch: int, train_loss: float, val_loss: float, val_ap=None) -> None:
        if not np.isfinite([train_loss, val_loss]).all() or (
            val_ap is not None and not np.isfinite(val_ap)
        ):
            raise ValueError(f"Nonfinite loss or validation score for {name} during {phase}.")
        history.append({"model": name, "phase": phase, "epoch": epoch, "train_loss": train_loss,
                        "validation_loss": val_loss, "validation_ap": val_ap})
        print(f"{name:8s} {phase:14s} {epoch:02d}  train {train_loss:.4f}  val {val_loss:.4f}")

    def reconstruction_batches():
        for batch in train_loader:
            yield batch, sample_mask(batch[1], eligible, config.train_mask_rate, mask_rng)

    if isinstance(model, DenoisingAutoencoderClassifier):
        optimizer = torch.optim.AdamW(
            [*model.encoder.parameters(), *model.decoder.parameters()], **learning
        )
        val_hide = scenario_mask(validation, eligible, config.train_mask_rate, VALIDATION_SEED)
        best_loss = float("inf")
        best_state = cpu_state(model)
        for epoch in range(1, config.pretrain_epochs + 1):
            train_loss = reconstruction_epoch(
                model, reconstruction_batches(), device, optimizer=optimizer
            )
            val_batches = zip(val_loader, val_hide.split(config.batch_size), strict=True)
            val_loss = reconstruction_epoch(model, val_batches, device)
            record("reconstruction", epoch, train_loss, val_loss)
            if val_loss < best_loss:
                best_loss, best_state = val_loss, cpu_state(model)
                best_epochs["reconstruction"] = epoch
            if epoch - best_epochs["reconstruction"] >= config.patience:
                break
        model.load_state_dict(best_state)
        model.decoder.requires_grad_(False)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **learning)
    best_ap = -float("inf")
    best_state = cpu_state(model)
    rate = 0.0 if name == "baseline" else config.train_mask_rate
    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, natural, y in train_loader:
            hide = sample_mask(natural, eligible, rate, mask_rng)
            values = x.masked_fill(hide, 0.0).to(device)
            unavailable = (natural | hide).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(values, unavailable), y.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
        val_logits = [predict(model, validation, mask, device, config.batch_size) for mask in val_masks]
        val_loss = float(np.mean([loss_fn(logits, y_validation).item() for logits in val_logits]))
        val_ap = float(np.mean([
            average_precision_score(validation.y, logits.sigmoid().numpy()) for logits in val_logits
        ]))
        record("classification", epoch, total_loss / len(train.y), val_loss, val_ap)
        if val_ap > best_ap:
            best_ap, best_state = val_ap, cpu_state(model)
            best_epochs["classification"] = epoch
        if epoch - best_epochs["classification"] >= config.patience:
            break

    checkpoint = {
        "model": name, "input_dim": input_dim, "model_state_dict": best_state,
        "best_epochs": best_epochs, "parameters": sum(p.numel() for p in model.parameters()),
        "classification_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_seconds": perf_counter() - started,
    }
    return checkpoint, history


def evaluate(
    run_dir: Path, split: Split, manifest: dict, device: torch.device
) -> pd.DataFrame:
    """Load selected checkpoints and evaluate each on shared test scenarios."""
    audit = manifest["data"]
    eligible = torch.zeros(len(audit["encoded_features"]), dtype=torch.bool)
    eligible[audit["eligible_encoded_indices"]] = True
    models = {}
    for name in manifest["models"]:
        checkpoint = torch.load(run_dir / f"{name}.pt", map_location="cpu", weights_only=True)
        if checkpoint["model"] != name or checkpoint["input_dim"] != split.x.shape[1]:
            raise ValueError(f"{name}.pt does not match the saved run.")
        model = MODELS[name](checkpoint["input_dim"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        models[name] = model

    observed = int((eligible & ~torch.from_numpy(split.missing)).sum())
    if observed == 0:
        raise ValueError("No eligible observed measurements in the test split.")
    rows = []
    for seed in manifest["test_mask_seeds"]:
        for rate in manifest["mask_rates"]:
            mask = scenario_mask(split, eligible, rate, seed)
            mask_digest = sha256(mask.numpy().tobytes()).hexdigest()
            for name, model in models.items():
                logits = predict(model, split, mask, device, manifest["config"]["batch_size"])
                scores = logits.sigmoid().numpy()
                predicted = scores >= manifest["threshold"]
                rows.append({
                    "model": name, "mask_rate": rate, "mask_seed": seed, "mask_sha256": mask_digest,
                    "realized_mask_fraction": int(mask.sum()) / observed,
                    "average_precision": average_precision_score(split.y, scores),
                    "roc_auc": roc_auc_score(split.y, scores),
                    "recall": recall_score(split.y, predicted, zero_division=0),
                    "f1": f1_score(split.y, predicted, zero_division=0),
                })
    return pd.DataFrame(rows)


def fit_experiment(
    data: PreparedData, run_dir: Path, config: TrainingConfig, model_names: tuple[str, ...] = tuple(MODELS)
) -> None:
    """Train, save portable checkpoints, and produce held-out report artifacts."""
    if config.smoke and config.device not in ("auto", "cpu"):
        raise ValueError("Smoke runs use CPU.")
    device = choose_device("cpu" if config.smoke else config.device)
    run_dir.mkdir(parents=True, exist_ok=False)
    shapes = check_shapes(data)
    joblib.dump(data.preprocessor, run_dir / "preprocessor.joblib", compress=3)
    np.savez_compressed(run_dir / "split_indices.npz", **data.indices)
    manifest = {
        "config": asdict(config), "data": data.audit, "shapes": shapes,
        "device": str(device), "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()
        ),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__},
        "validation_mask_seed": VALIDATION_SEED, "test_mask_seeds": TEST_SEEDS,
        "mask_rates": RATES, "threshold": THRESHOLD, "models": {},
    }
    history = []
    for name in model_names:
        checkpoint, model_history = fit(name, data, config, device)
        torch.save(checkpoint, run_dir / f"{name}.pt")
        manifest["models"][name] = {
            key: checkpoint[key] for key in ("best_epochs", "parameters", "training_seconds",
                                            "classification_trainable_parameters")
        }
        history.extend(model_history)

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    evaluate(run_dir, data.splits["test"], manifest, device).to_csv(
        run_dir / "test_metrics.csv", index=False
    )
    (run_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_evidence(run_dir)
    print(f"Saved {'smoke' if config.smoke else 'full'} run to {run_dir}")


def verify_reload(run_dir: Path, csv_path: Path, requested_device: str = "auto") -> None:
    """Re-encode held-out rows with the saved preprocessor and verify saved scores."""
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if fingerprint(csv_path) != manifest["data"]["sha256"]:
        raise ValueError("CSV checksum does not match the training dataset.")
    with np.load(run_dir / "split_indices.npz", allow_pickle=False) as indices:
        frame = pd.read_csv(csv_path, low_memory=False).iloc[indices["test"]]
    preprocessor = joblib.load(run_dir / "preprocessor.joblib")
    if preprocessor.get_feature_names_out().tolist() != manifest["data"]["encoded_features"]:
        raise ValueError("Saved preprocessing columns do not match the training run.")
    split = encode(frame, preprocessor)
    device = choose_device(manifest["device"] if requested_device == "auto" else requested_device)
    actual = evaluate(run_dir, split, manifest, device)
    saved = pd.read_csv(run_dir / "test_metrics.csv")
    pd.testing.assert_frame_equal(actual, saved, rtol=1e-5, atol=1e-7)
    print(f"Verified all checkpoints and {len(actual)} scenario rows on {device}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or reproduce the diabetes robustness experiment.")
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--run-dir", type=Path, help="Unique output directory or run to reopen.")
    parser.add_argument(
        "--feature-set", choices=FEATURE_SETS, default=REPORTED_FEATURE_SET,
        help="Feature policy for training (default: reported, the paper's experiment).",
    )
    parser.add_argument("--smoke", action="store_true", help="Use 1,000 stratified rows and one CPU epoch per phase.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evidence-only", action="store_true", help="Regenerate reports from saved metrics.")
    mode.add_argument("--verify-reload", action="store_true", help="Reevaluate saved checkpoints on the recorded data.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--train-mask-rate", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    args = parser.parse_args()

    run_dir = args.run_dir or Path("outputs") / ("smoke" if args.smoke else "final")
    if args.evidence_only:
        write_evidence(run_dir)
        return
    if args.verify_reload:
        verify_reload(run_dir, download_dataset(), args.device)
        return
    if run_dir.exists():
        parser.error(f"{run_dir} already exists. Choose a new --run-dir for a new run.")
    config = TrainingConfig(
        seed=args.seed, epochs=1 if args.smoke else args.epochs,
        pretrain_epochs=1 if args.smoke else args.pretrain_epochs,
        patience=args.patience, batch_size=args.batch_size, train_mask_rate=args.train_mask_rate,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        smoke=args.smoke, device=args.device,
    )
    data = prepare_data(
        download_dataset(), config.seed, max_rows=1000 if args.smoke else None,
        feature_set=args.feature_set,
    )
    print(json.dumps({"splits": data.audit["splits"], "shapes": check_shapes(data)}, indent=2))
    fit_experiment(data, run_dir, config, tuple(MODELS) if args.model == "all" else (args.model,))


if __name__ == "__main__":
    main()
