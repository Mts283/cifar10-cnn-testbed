"""Configuración centralizada del banco de pruebas CNN para CIFAR-10.

Modificá `GLOBAL_CONFIG` o agregá/editá diccionarios en `EXPERIMENTS` y ejecutá `main.py`.

Opciones disponibles:
- activation: "relu", "gelu", "mish", "silu", "leaky_relu", "elu"
- optimizer:  "adam", "adamw", "sgd", "rmsprop"
- scheduler:  "none", "cosine", "step", "plateau"
- aug_mode:   "none", "standard", "strong"
"""

from typing import Any

GLOBAL_CONFIG: dict[str, Any] = {
    "data_dir": "./data",
    "output_dir": "./runs",
    "seed": 42,
    "num_workers": 2,
    "save_checkpoints": True,
    "channels": (32, 64, 128),
}

EXPERIMENTS: list[dict[str, Any]] = [
    {
        "name": "01_relu_adam_base",
        "activation": "relu",
        "optimizer": "adam",
        "scheduler": "none",
        "lr": 1e-3,
        "weight_decay": 0.0,
        "use_batchnorm": True,
        "dropout_rate": 0.0,
        "aug_mode": "standard",
        "batch_size": 128,
        "epochs": 15,
    },
    {
        "name": "02_gelu_adam_cosine",
        "activation": "gelu",
        "optimizer": "adam",
        "scheduler": "cosine",
        "lr": 1e-3,
        "weight_decay": 0.0,
        "use_batchnorm": True,
        "dropout_rate": 0.0,
        "aug_mode": "standard",
        "batch_size": 128,
        "epochs": 15,
    },
    {
        "name": "03_mish_adamw_cosine_reg",
        "activation": "mish",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "use_batchnorm": True,
        "dropout_rate": 0.2,
        "aug_mode": "standard",
        "batch_size": 128,
        "epochs": 15,
    },
    {
        "name": "04_silu_sgd_cosine_strong",
        "activation": "silu",
        "optimizer": "sgd",
        "scheduler": "cosine",
        "lr": 1e-2,
        "weight_decay": 5e-4,
        "use_batchnorm": True,
        "dropout_rate": 0.2,
        "aug_mode": "strong",
        "batch_size": 128,
        "epochs": 15,
    },
]
