import argparse
import csv
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_large

from common import (
    CLASS_NAMES,
    DATA_ROOT,
    DISPLAY_NAMES,
    NUM_CLASSES,
    RESULTS_DIR,
    FlowerDataset,
    build_transforms,
    load_checkpoint,
    load_samples,
)

SLUG_TO_INDEX = {
    "rose": 0,
    "lotus": 1,
    "hibiscus": 2,
    "passion-flower": 3,
    "foxglove": 4,
    "common-dandelion": 5,
    "azalea": 6,
    "petunia": 7,
}


def load_model(path):
    checkpoint = load_checkpoint(path)
    model = mobilenet_v3_large(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def load_collected_samples(root):
    samples = []
    for slug, index in SLUG_TO_INDEX.items():
        folder = root / slug
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.jpg")):
            samples.append((path, index))
    return samples


def evaluate(model, samples, batch_size=32):
    dataset = FlowerDataset(samples, build_transforms(train=False))
    loader = DataLoader(dataset, batch_size=batch_size)
    predictions = []
    probabilities = []
    targets = []
    started = time.time()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            probabilities.extend(torch.softmax(logits, dim=1).tolist())
            predictions.extend(logits.argmax(dim=1).tolist())
            targets.extend(labels.tolist())
    elapsed = time.time() - started
    return {
        "predictions": predictions,
        "probabilities": probabilities,
        "targets": targets,
        "seconds": elapsed,
        "ms_per_image": 1000.0 * elapsed / max(len(samples), 1),
    }


def summarize(targets, predictions):
    report = classification_report(
        targets,
        predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in CLASS_NAMES
        },
    }


def plot_confusion(targets, predictions, path, title):
    matrix = confusion_matrix(targets, predictions, labels=list(range(NUM_CLASSES)))
    normalized = matrix.astype(float) / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for row in range(NUM_CLASSES):
        for column in range(NUM_CLASSES):
            ax.text(
                column,
                row,
                f"{matrix[row, column]}\n{normalized[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if normalized[row, column] > 0.55 else "black",
            )
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(DISPLAY_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(DISPLAY_NAMES)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Доля по истинному классу")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predictions(samples, targets, predictions, probabilities, path, per_class=3):
    by_class = {index: [] for index in range(NUM_CLASSES)}
    for position, (_, label) in enumerate(samples):
        if len(by_class[label]) < per_class:
            by_class[label].append(position)
    positions = [position for index in range(NUM_CLASSES) for position in by_class[index]]
    rows = NUM_CLASSES
    columns = per_class
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.9 * rows))
    for position, ax in zip(positions, axes.ravel()):
        image = Image.open(samples[position][0]).convert("RGB")
        ax.imshow(image)
        true_index = targets[position]
        predicted_index = predictions[position]
        confidence = probabilities[position][predicted_index]
        color = "green" if true_index == predicted_index else "red"
        ax.set_title(
            f"истина: {DISPLAY_NAMES[true_index]}\n"
            f"прогноз: {DISPLAY_NAMES[predicted_index]} ({confidence:.2f})",
            fontsize=8,
            color=color,
        )
        ax.axis("off")
    for ax in axes.ravel()[len(positions):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(RESULTS_DIR / "model.pt"))
    parser.add_argument("--collected", default=str(DATA_ROOT / "collected_test"))
    args = parser.parse_args()

    model, checkpoint = load_model(args.model)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {"model": args.model, "epochs": checkpoint.get("epochs")}

    in_domain = load_samples("test")
    in_domain_result = evaluate(model, in_domain)
    in_domain_summary = summarize(in_domain_result["targets"], in_domain_result["predictions"])
    metrics["in_domain_test"] = {
        "samples": len(in_domain),
        **in_domain_summary,
        "ms_per_image": in_domain_result["ms_per_image"],
    }
    print("in-domain test:", json.dumps(in_domain_summary, ensure_ascii=False), flush=True)
    plot_confusion(
        in_domain_result["targets"],
        in_domain_result["predictions"],
        RESULTS_DIR / "confusion_matrix_in_domain.png",
        f"Матрица ошибок: официальный test ({len(in_domain)} изображений, 8 классов)",
    )

    collected_samples = load_collected_samples(DATA_ROOT / "collected_test")
    if collected_samples:
        collected_result = evaluate(model, collected_samples)
        collected_summary = summarize(
            collected_result["targets"], collected_result["predictions"]
        )
        metrics["collected_test"] = {
            "samples": len(collected_samples),
            **collected_summary,
            "ms_per_image": collected_result["ms_per_image"],
        }
        print("collected test:", json.dumps(collected_summary, ensure_ascii=False), flush=True)
        plot_confusion(
            collected_result["targets"],
            collected_result["predictions"],
            RESULTS_DIR / "confusion_matrix_collected.png",
            "Матрица ошибок: собранный тест с Wikimedia Commons",
        )
        plot_predictions(
            collected_samples,
            collected_result["targets"],
            collected_result["predictions"],
            collected_result["probabilities"],
            RESULTS_DIR / "predictions_collected.png",
        )
        with open(RESULTS_DIR / "predictions_collected.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file", "true", "predicted", "confidence"])
            for position, (path, label) in enumerate(collected_samples):
                predicted = collected_result["predictions"][position]
                writer.writerow(
                    [
                        path.relative_to(DATA_ROOT / "collected_test"),
                        CLASS_NAMES[label],
                        CLASS_NAMES[predicted],
                        f"{collected_result['probabilities'][position][predicted]:.4f}",
                    ]
                )
    else:
        print("collected test not found, skipped", flush=True)

    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("saved", RESULTS_DIR / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
