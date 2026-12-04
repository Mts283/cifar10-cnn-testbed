"""Utilidades de reproducibilidad, gestión de VRAM y persistencia de resultados."""

from datetime import datetime
import gc
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def get_device() -> torch.device:
    """Devuelve el dispositivo óptimo disponible ('cuda' si hay GPU compatible, si no 'cpu')."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = 42) -> None:
    """Fija las semillas aleatorias de Python, NumPy y PyTorch (CPU y GPU) para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def cleanup_vram() -> None:
    """Ejecuta el recolector de basura de Python y libera la caché de memoria de CUDA."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_run_dir(base_dir: str | Path = "runs") -> Path:
    """Crea un directorio único con marca de fecha y hora e incluye la subcarpeta 'checkpoints'."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(base_dir) / timestamp
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_results_csv(
    summary_rows: list[dict[str, Any]],
    epoch_rows: list[dict[str, Any]],
    run_dir: str | Path,
) -> tuple[Path, Path]:
    """Guarda los resultados resumidos y el historial por época en archivos CSV usando Pandas."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    summary_path = run_path / "summary_results.csv"
    epoch_path = run_path / "epoch_history.csv"

    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(epoch_rows).to_csv(epoch_path, index=False)

    return summary_path, epoch_path


def count_parameters(model: nn.Module) -> int:
    """Cuenta el número total de parámetros entrenables del modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
