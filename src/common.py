from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import Flowers102

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
RESULTS_DIR = ROOT / "results"

CLASSES = [
    (74, "rose"),
    (78, "lotus"),
    (83, "hibiscus"),
    (77, "passion flower"),
    (94, "foxglove"),
    (50, "common dandelion"),
    (72, "azalea"),
    (51, "petunia"),
]
CLASS_NAMES = [name for _, name in CLASSES]
DISPLAY_NAMES = [
    "роза",
    "лотос",
    "гибискус",
    "страстоцвет",
    "наперстянка",
    "одуванчик",
    "азалия",
    "петуния",
]
LABEL_TO_INDEX = {label: index for index, (label, _) in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(train: bool):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_samples(split: str):
    dataset = Flowers102(root=str(DATA_ROOT), split=split, download=False)
    samples = []
    for path, label in zip(dataset._image_files, dataset._labels):
        label = int(label) + 1
        if label in LABEL_TO_INDEX:
            samples.append((Path(path), LABEL_TO_INDEX[label]))
    return samples


class FlowerDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint
