"""Обучение и инференс моделей классификации изображений (torchvision)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

ARCHITECTURES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
}

IMAGE_SIZE = 224

TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(architecture: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Неизвестная архитектура: {architecture}")
    ctor, weights = ARCHITECTURES[architecture]
    model = ctor(weights=weights if pretrained else None)

    if architecture.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture.startswith("mobilenet"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif architecture.startswith("efficientnet"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


@dataclass
class TrainConfig:
    dataset_dir: str
    architecture: str = "resnet18"
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-3
    val_split: float = 0.2
    pretrained: bool = True


@dataclass
class EpochResult:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


@dataclass
class TrainResult:
    class_names: list[str] = field(default_factory=list)
    history: list[EpochResult] = field(default_factory=list)
    final_val_acc: float = 0.0
    model: Optional[nn.Module] = None
    architecture: str = "resnet18"


def load_datasets(dataset_dir: str, val_split: float):
    full = datasets.ImageFolder(dataset_dir, transform=TRAIN_TRANSFORM)
    class_names = full.classes
    val_len = max(1, int(len(full) * val_split)) if len(full) > 1 else 0
    train_len = len(full) - val_len
    if val_len == 0:
        train_ds = full
        val_ds = None
    else:
        train_ds, val_ds = random_split(full, [train_len, val_len])
        val_ds.dataset.transform = EVAL_TRANSFORM
    return train_ds, val_ds, class_names


def train_model(
    config: TrainConfig,
    on_epoch_end: Optional[Callable[[EpochResult], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> TrainResult:
    device = get_device()
    train_ds, val_ds, class_names = load_datasets(config.dataset_dir, config.val_split)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = (
        DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0)
        if val_ds is not None
        else None
    )

    model = build_model(config.architecture, len(class_names), pretrained=config.pretrained)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    history: list[EpochResult] = []

    for epoch in range(1, config.epochs + 1):
        if should_stop and should_stop():
            break

        model.train()
        running_loss, running_correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)

        train_loss = running_loss / max(1, total)
        train_acc = running_correct / max(1, total)

        val_loss, val_acc = 0.0, 0.0
        if val_loader is not None:
            model.eval()
            v_loss, v_correct, v_total = 0.0, 0, 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    v_loss += loss.item() * images.size(0)
                    v_correct += (outputs.argmax(1) == labels).sum().item()
                    v_total += images.size(0)
            val_loss = v_loss / max(1, v_total)
            val_acc = v_correct / max(1, v_total)

        result = EpochResult(epoch, train_loss, train_acc, val_loss, val_acc)
        history.append(result)
        if on_epoch_end:
            on_epoch_end(result)

    final_val_acc = history[-1].val_acc if history else 0.0
    return TrainResult(
        class_names=class_names,
        history=history,
        final_val_acc=final_val_acc,
        model=model,
        architecture=config.architecture,
    )


def save_checkpoint(path: str, model: nn.Module, class_names: list[str], architecture: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": class_names,
            "architecture": architecture,
        },
        path,
    )


def load_checkpoint(path: str) -> tuple[nn.Module, list[str], str]:
    checkpoint = torch.load(path, map_location="cpu")
    architecture = checkpoint["architecture"]
    class_names = checkpoint["class_names"]
    model = build_model(architecture, len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, class_names, architecture


def predict_image(model: nn.Module, image_path: str, class_names: list[str], device: Optional[torch.device] = None):
    from PIL import Image

    device = device or get_device()
    model = model.to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    tensor = EVAL_TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top_prob, top_idx = probs.max(0)

    ranked = sorted(
        ((class_names[i], float(p)) for i, p in enumerate(probs)),
        key=lambda x: x[1],
        reverse=True,
    )
    return class_names[top_idx.item()], float(top_prob.item()), ranked
