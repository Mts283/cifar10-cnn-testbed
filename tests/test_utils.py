from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from src.utils import (
    seed_everything,
    cleanup_vram,
    create_run_dir,
    save_results_csv,
    count_parameters,
    get_device,
)


def test_seed_everything_reproducibility():
    seed_everything(123)
    a = torch.randn(4, 4)
    seed_everything(123)
    b = torch.randn(4, 4)
    assert torch.equal(a, b)


def test_cleanup_vram_runs_without_error():
    cleanup_vram()


def test_count_parameters():
    model = nn.Linear(10, 2, bias=True)
    assert count_parameters(model) == 22


def test_create_run_dir_and_save_results_csv_incremental(tmp_path: Path):
    run_dir = create_run_dir(base_dir=tmp_path)
    assert run_dir.exists()
    assert (run_dir / "checkpoints").exists()

    summary = [{"exp_name": "exp1", "best_val_acc": 75.5}]
    epochs = [{"exp_name": "exp1", "epoch": 1, "val_acc": 75.5}]
    summary_path, epoch_path = save_results_csv(summary, epochs, run_dir)

    summary.append({"exp_name": "exp2", "best_val_acc": 80.0})
    epochs.append({"exp_name": "exp2", "epoch": 1, "val_acc": 80.0})
    save_results_csv(summary, epochs, run_dir)

    df_sum = pd.read_csv(summary_path)
    df_ep = pd.read_csv(epoch_path)
    assert len(df_sum) == 2
    assert list(df_sum["exp_name"]) == ["exp1", "exp2"]
    assert len(df_ep) == 2


def test_get_device_returns_torch_device():
    dev = get_device()
    assert isinstance(dev, torch.device)
