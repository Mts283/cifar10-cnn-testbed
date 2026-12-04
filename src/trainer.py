"""Fábrica de optimizadores, schedulers y bucles de entrenamiento y evaluación por época."""

import time
from typing import Callable
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

OPTIMIZER_FACTORY: dict[str, Callable[..., optim.Optimizer]] = {
    "adam": lambda params, lr, wd: optim.Adam(params, lr=lr, weight_decay=wd),
    "adamw": lambda params, lr, wd: optim.AdamW(params, lr=lr, weight_decay=wd),
    "sgd": lambda params, lr, wd: optim.SGD(
        params, lr=lr, momentum=0.9, weight_decay=wd
    ),
    "rmsprop": lambda params, lr, wd: optim.RMSprop(
        params, lr=lr, momentum=0.9, weight_decay=wd
    ),
}

SCHEDULER_FACTORY: dict[
    str, Callable[[optim.Optimizer, int], optim.lr_scheduler.LRScheduler | None]
] = {
    "none": lambda opt, epochs: None,
    "cosine": lambda opt, epochs: optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(epochs, 1), eta_min=1e-6
    ),
    "step": lambda opt, epochs: optim.lr_scheduler.StepLR(
        opt, step_size=max(epochs // 3, 1), gamma=0.1
    ),
    "plateau": lambda opt, epochs: optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2
    ),
}


def create_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float = 0.0,
) -> optim.Optimizer:
    """Instancia el optimizador solicitado desde OPTIMIZER_FACTORY con los parámetros del modelo."""
    key = optimizer_name.strip().lower()
    if key not in OPTIMIZER_FACTORY:
        valid = tuple(OPTIMIZER_FACTORY.keys())
        raise ValueError(
            f"Unknown optimizer '{optimizer_name}'. Supported optimizers: {valid}"
        )
    return OPTIMIZER_FACTORY[key](model.parameters(), lr, weight_decay)


def create_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = "none",
    epochs: int = 15,
) -> optim.lr_scheduler.LRScheduler | None:
    """Instancia el planificador de tasa de aprendizaje (LR Scheduler) desde SCHEDULER_FACTORY."""
    key = scheduler_name.strip().lower()
    if key not in SCHEDULER_FACTORY:
        valid = tuple(SCHEDULER_FACTORY.keys())
        raise ValueError(
            f"Unknown scheduler '{scheduler_name}'. Supported schedulers: {valid}"
        )
    return SCHEDULER_FACTORY[key](optimizer, epochs)


def step_scheduler(
    scheduler: optim.lr_scheduler.LRScheduler | None,
    val_loss: float,
) -> None:
    """Avanza un paso el LR Scheduler al finalizar una época."""
    if scheduler is None:
        return
    if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_loss)
    else:
        scheduler.step()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> tuple[float, float, float]:
    """Entrena el modelo durante una época completa y devuelve (loss, accuracy_pct, elapsed_sec)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    start_time = time.perf_counter()

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        _, predicted = outputs.max(1)
        total += batch_size
        correct += predicted.eq(targets).sum().item()

    elapsed_sec = time.perf_counter() - start_time
    avg_loss = running_loss / max(total, 1)
    accuracy_pct = 100.0 * correct / max(total, 1)

    return avg_loss, accuracy_pct, elapsed_sec


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evalúa el modelo en el conjunto de validación/test sin calcular gradientes."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        _, predicted = outputs.max(1)
        total += batch_size
        correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / max(total, 1)
    accuracy_pct = 100.0 * correct / max(total, 1)

    return avg_loss, accuracy_pct
