"""Pipeline de datos CIFAR-10 y transformaciones configurables con torchvision.transforms.v2."""

from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)
VALID_AUG_MODES: tuple[str, ...] = ("none", "standard", "strong")


def get_transforms(aug_mode: str = "standard", train: bool = True) -> v2.Compose:
    """Construye el pipeline de preprocesamiento y aumento de datos para CIFAR-10."""
    mode = aug_mode.strip().lower()
    if mode not in VALID_AUG_MODES:
        raise ValueError(
            f"aug_mode inválido: '{aug_mode}'. Opciones válidas: {VALID_AUG_MODES}"
        )

    if not train or mode == "none":
        return v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
            ]
        )

    if mode == "standard":
        return v2.Compose(
            [
                v2.ToImage(),
                v2.RandomCrop(32, padding=4),
                v2.RandomHorizontalFlip(p=0.5),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
            ]
        )

    # mode == "strong"
    return v2.Compose(
        [
            v2.ToImage(),
            v2.RandomCrop(32, padding=4),
            v2.RandomHorizontalFlip(p=0.5),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
            v2.RandomErasing(p=0.25),
        ]
    )


def get_dataloaders(
    data_dir: str | Path = "./data",
    batch_size: int = 128,
    aug_mode: str = "standard",
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """Crea los DataLoaders de entrenamiento y validación para CIFAR-10 con pin_memory activo."""
    root = str(data_dir)
    train_transform = get_transforms(aug_mode=aug_mode, train=True)
    val_transform = get_transforms(aug_mode=aug_mode, train=False)

    train_dataset = datasets.CIFAR10(
        root=root,
        train=True,
        download=True,
        transform=train_transform,
    )
    val_dataset = datasets.CIFAR10(
        root=root,
        train=False,
        download=True,
        transform=val_transform,
    )

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    return train_loader, val_loader
