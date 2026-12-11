import argparse
import json
import random
import time
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from common import (
    CLASS_NAMES,
    NUM_CLASSES,
    RESULTS_DIR,
    FlowerDataset,
    build_transforms,
    load_samples,
)

SEED = 42
BATCH_SIZE = 16
MAX_EPOCHS = 18
PATIENCE = 5
N_SPLITS = 5


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_model():
    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    return model


def make_optimizer(model):
    return torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": 1e-4},
            {"params": model.classifier.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_items = 0
    predictions = []
    targets = []
    for images, labels in loader:
        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_items += labels.size(0)
        predictions.extend(logits.argmax(dim=1).tolist())
        targets.extend(labels.tolist())
    return (
        total_loss / total_items,
        accuracy_score(targets, predictions),
        f1_score(targets, predictions, average="macro", zero_division=0),
    )


def train_fold(samples, train_indices, val_indices, epochs):
    train_dataset = FlowerDataset(samples, build_transforms(train=True))
    val_dataset = FlowerDataset(samples, build_transforms(train=False))
    train_loader = DataLoader(
        Subset(train_dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=32)

    model = make_model()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best = {"val_acc": -1.0, "epoch": 0}
    stale = 0
    for epoch in range(1, epochs + 1):
        started = time.time()
        train_loss, train_acc, _ = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion)
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        print(
            f"  epoch {epoch:02d}/{epochs}: train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.3f} val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.3f} val_f1={val_f1:.3f} ({time.time() - started:.1f}s)",
            flush=True,
        )
        if val_acc > best["val_acc"]:
            best = {"val_acc": val_acc, "val_f1": val_f1, "epoch": epoch}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"  early stop at epoch {epoch}", flush=True)
                break
    return history, best


def train_final(samples, epochs):
    dataset = FlowerDataset(samples, build_transforms(train=True))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    model = make_model()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for epoch in range(1, epochs + 1):
        train_loss, train_acc, _ = run_epoch(model, loader, criterion, optimizer)
        scheduler.step()
        print(f"  final epoch {epoch:02d}/{epochs}: loss={train_loss:.4f} acc={train_acc:.3f}", flush=True)
    return model


def plot_curves(fold_histories, path):
    epochs = max(len(history["train_loss"]) for history in fold_histories)
    grid = np.arange(1, epochs + 1)
    mean = lambda key: np.array(
        [
            np.mean([history[key][i] for history in fold_histories if i < len(history[key])])
            for i in range(epochs)
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for history in fold_histories:
        x = np.arange(1, len(history["train_loss"]) + 1)
        axes[0].plot(x, history["train_loss"], color="tab:blue", alpha=0.25, linewidth=1)
        axes[0].plot(x, history["val_loss"], color="tab:orange", alpha=0.25, linewidth=1)
        axes[1].plot(x, history["train_acc"], color="tab:blue", alpha=0.25, linewidth=1)
        axes[1].plot(x, history["val_acc"], color="tab:orange", alpha=0.25, linewidth=1)
    axes[0].plot(grid, mean("train_loss"), color="tab:blue", linewidth=2, label="train")
    axes[0].plot(grid, mean("val_loss"), color="tab:orange", linewidth=2, label="validation")
    axes[1].plot(grid, mean("train_acc"), color="tab:blue", linewidth=2, label="train")
    axes[1].plot(grid, mean("val_acc"), color="tab:orange", linewidth=2, label="validation")
    axes[0].set_title("Потери по эпохам (5 фолдов)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("CrossEntropy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Точность по эпохам (5 фолдов)")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--folds", type=int, default=N_SPLITS)
    args = parser.parse_args()

    set_seed()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_samples("train") + load_samples("val")
    labels = [label for _, label in samples]
    print(f"samples: {len(samples)}, classes: {CLASS_NAMES}", flush=True)

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    histories = []
    fold_results = []
    for fold, (train_indices, val_indices) in enumerate(
        splitter.split(samples, labels), start=1
    ):
        print(f"fold {fold}/{args.folds}", flush=True)
        history, best = train_fold(samples, train_indices, val_indices, args.epochs)
        histories.append(history)
        fold_results.append(best)
        print(f"  best: epoch={best['epoch']} val_acc={best['val_acc']:.4f}", flush=True)

    val_accs = [result["val_acc"] for result in fold_results]
    val_f1s = [result["val_f1"] for result in fold_results]
    epochs_final = int(round(median([result["epoch"] for result in fold_results])))
    epochs_final = min(max(epochs_final, 8), args.epochs)
    summary = {
        "seed": SEED,
        "folds": args.folds,
        "samples": len(samples),
        "class_names": CLASS_NAMES,
        "fold_results": fold_results,
        "val_accuracy_mean": float(np.mean(val_accs)),
        "val_accuracy_std": float(np.std(val_accs)),
        "val_f1_mean": float(np.mean(val_f1s)),
        "val_f1_std": float(np.std(val_f1s)),
        "final_epochs": epochs_final,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    plot_curves(histories, RESULTS_DIR / "cv_curves.png")
    (RESULTS_DIR / "cv_history.json").write_text(
        json.dumps({"summary": summary, "histories": histories}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"training final model on {len(samples)} images for {epochs_final} epochs", flush=True)
    model = train_final(samples, epochs_final)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": CLASS_NAMES,
            "architecture": "mobilenet_v3_large",
            "epochs": epochs_final,
            "seed": SEED,
            "val_accuracy_mean": summary["val_accuracy_mean"],
        },
        RESULTS_DIR / "model.pt",
    )
    (RESULTS_DIR / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("saved", RESULTS_DIR / "model.pt", flush=True)


if __name__ == "__main__":
    main()
