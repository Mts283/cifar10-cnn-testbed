from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from main import run_experiment_queue


def dummy_dataloader_fn(data_dir, batch_size, aug_mode, num_workers):
    x = torch.randn(12, 3, 32, 32)
    y = torch.randint(0, 10, (12,))
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=6), DataLoader(ds, batch_size=6)


def test_run_experiment_queue_end_to_end(tmp_path: Path):
    global_cfg = {
        "data_dir": str(tmp_path / "data"),
        "output_dir": str(tmp_path / "runs"),
        "seed": 42,
        "num_workers": 0,
        "save_checkpoints": True,
        "channels": (8, 16, 32),
    }
    experiments = [
        {
            "name": "relu_adam",
            "activation": "relu",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "use_batchnorm": True,
            "dropout_rate": 0.0,
            "aug_mode": "none",
            "batch_size": 6,
            "epochs": 2,
        },
        {
            "name": "mish_adamw",
            "activation": "mish",
            "optimizer": "adamw",
            "scheduler": "cosine",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "use_batchnorm": True,
            "dropout_rate": 0.1,
            "aug_mode": "standard",
            "batch_size": 6,
            "epochs": 2,
        },
    ]

    df_summary, run_dir = run_experiment_queue(
        experiments=experiments,
        global_config=global_cfg,
        dataloader_fn=dummy_dataloader_fn,
    )

    assert len(df_summary) == 2
    assert (run_dir / "summary_results.csv").exists()
    assert (run_dir / "epoch_history.csv").exists()
    assert (run_dir / "checkpoints" / "best_relu_adam.pt").exists()
    assert (run_dir / "checkpoints" / "best_mish_adamw.pt").exists()
    expected_cols = {
        "name",
        "activation",
        "optimizer",
        "scheduler",
        "use_batchnorm",
        "dropout_rate",
        "aug_mode",
        "best_val_acc",
        "final_val_acc",
        "best_val_loss",
        "total_time_sec",
        "avg_epoch_time_sec",
        "num_params",
    }
    assert expected_cols.issubset(set(df_summary.columns))
