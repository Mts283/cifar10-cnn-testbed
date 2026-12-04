"""Punto de entrada principal para ejecutar la cola de experimentos CNN en CIFAR-10."""

from pathlib import Path
from typing import Any, Callable
import pandas as pd
import torch
import torch.nn as nn

from config import EXPERIMENTS, GLOBAL_CONFIG
from src.dataset import get_dataloaders
from src.models import ModularVGG
from src.trainer import (
    create_optimizer,
    create_scheduler,
    evaluate,
    step_scheduler,
    train_one_epoch,
)
from src.utils import (
    cleanup_vram,
    count_parameters,
    create_run_dir,
    get_device,
    save_results_csv,
    seed_everything,
)


def run_experiment_queue(
    experiments: list[dict[str, Any]],
    global_config: dict[str, Any],
    dataloader_fn: Callable[..., tuple[Any, Any]] = get_dataloaders,
) -> tuple[pd.DataFrame, Path]:
    """Ejecuta secuencialmente una lista de configuraciones de experimentos y guarda los CSV."""
    device = get_device()
    run_dir = create_run_dir(base_dir=global_config.get("output_dir", "./runs"))
    seed = int(global_config.get("seed", 42))
    data_dir = global_config.get("data_dir", "./data")
    num_workers = int(global_config.get("num_workers", 2))
    save_checkpoints = bool(global_config.get("save_checkpoints", True))
    default_channels = tuple(global_config.get("channels", (32, 64, 128)))

    print(f"============================================================")
    print(f"Dispositivo detectado: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Directorio de resultados: {run_dir}")
    print(f"Total de experimentos en cola: {len(experiments)}")
    print(f"============================================================")

    summary_rows: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []

    for idx, exp in enumerate(experiments, start=1):
        exp_name = str(exp["name"])
        activation = str(exp.get("activation", "relu"))
        optimizer_name = str(exp.get("optimizer", "adam"))
        scheduler_name = str(exp.get("scheduler", "none"))
        lr = float(exp.get("lr", 1e-3))
        weight_decay = float(exp.get("weight_decay", 0.0))
        use_batchnorm = bool(exp.get("use_batchnorm", True))
        dropout_rate = float(exp.get("dropout_rate", 0.0))
        aug_mode = str(exp.get("aug_mode", "standard"))
        batch_size = int(exp.get("batch_size", 128))
        epochs = int(exp.get("epochs", 10))
        channels = tuple(exp.get("channels", default_channels))

        print(
            f"\n[{idx}/{len(experiments)}] Iniciando '{exp_name}' | "
            f"act={activation} | opt={optimizer_name} (lr={lr}, wd={weight_decay}, sched={scheduler_name}) | "
            f"bn={use_batchnorm} | drop={dropout_rate} | aug={aug_mode}"
        )

        # 1. Reiniciar semillas para garantizar comparación justa
        seed_everything(seed)

        # 2. Preparar DataLoaders
        train_loader, val_loader = dataloader_fn(
            data_dir=data_dir,
            batch_size=batch_size,
            aug_mode=aug_mode,
            num_workers=num_workers,
        )

        # 3. Instanciar modelo, criterio, optimizador y scheduler
        model = ModularVGG(
            in_channels=3,
            num_classes=10,
            channels=channels,
            activation=activation,
            use_batchnorm=use_batchnorm,
            dropout_rate=dropout_rate,
        ).to(device)
        num_params = count_parameters(model)
        criterion = nn.CrossEntropyLoss()
        optimizer = create_optimizer(
            model=model,
            optimizer_name=optimizer_name,
            lr=lr,
            weight_decay=weight_decay,
        )
        scheduler = create_scheduler(
            optimizer=optimizer,
            scheduler_name=scheduler_name,
            epochs=epochs,
        )

        best_val_acc = -1.0
        best_val_loss = float("inf")
        final_val_acc = 0.0
        total_time_sec = 0.0

        # 4. Bucle de épocas
        for epoch in range(1, epochs + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc, elapsed_sec = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
            )
            val_loss, val_acc = evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
            )
            step_scheduler(scheduler, val_loss)

            total_time_sec += elapsed_sec
            final_val_acc = val_acc

            if val_loss < best_val_loss:
                best_val_loss = val_loss

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                if save_checkpoints:
                    ckpt_path = run_dir / "checkpoints" / f"best_{exp_name}.pt"
                    torch.save(model.state_dict(), ckpt_path)

            epoch_rows.append(
                {
                    "name": exp_name,
                    "epoch": epoch,
                    "lr": round(current_lr, 6),
                    "train_loss": round(train_loss, 4),
                    "train_acc": round(train_acc, 2),
                    "val_loss": round(val_loss, 4),
                    "val_acc": round(val_acc, 2),
                    "epoch_time_sec": round(elapsed_sec, 3),
                }
            )

            print(
                f"  Época {epoch:02d}/{epochs:02d} | LR: {current_lr:.6f} | "
                f"Train Loss: {train_loss:.4f} ({train_acc:.2f}%) | "
                f"Val Loss: {val_loss:.4f} ({val_acc:.2f}%) | "
                f"Tiempo: {elapsed_sec:.2f}s"
            )

        avg_epoch_time = total_time_sec / max(epochs, 1)

        summary_rows.append(
            {
                "name": exp_name,
                "activation": activation,
                "optimizer": optimizer_name,
                "scheduler": scheduler_name,
                "lr": lr,
                "weight_decay": weight_decay,
                "use_batchnorm": use_batchnorm,
                "dropout_rate": dropout_rate,
                "aug_mode": aug_mode,
                "batch_size": batch_size,
                "epochs": epochs,
                "best_val_acc": round(best_val_acc, 2),
                "final_val_acc": round(final_val_acc, 2),
                "best_val_loss": round(best_val_loss, 4),
                "total_time_sec": round(total_time_sec, 2),
                "avg_epoch_time_sec": round(avg_epoch_time, 3),
                "num_params": num_params,
            }
        )

        # 5. Guardado incremental en CSV al terminar cada experimento
        save_results_csv(summary_rows, epoch_rows, run_dir)

        # 6. Liberar referencias y limpiar caché de VRAM antes del siguiente experimento
        del model, optimizer, scheduler, criterion, train_loader, val_loader
        cleanup_vram()

    df_summary = pd.DataFrame(summary_rows)
    return df_summary, run_dir


if __name__ == "__main__":
    df_results, output_path = run_experiment_queue(EXPERIMENTS, GLOBAL_CONFIG)
    print("\n============================================================")
    print("RANKING FINAL DE EXPERIMENTOS (Ordenado por Mejor Val Acc):")
    print("============================================================")
    df_sorted = df_results.sort_values(by="best_val_acc", ascending=False)
    cols_to_show = [
        "name",
        "activation",
        "optimizer",
        "scheduler",
        "use_batchnorm",
        "dropout_rate",
        "aug_mode",
        "best_val_acc",
        "total_time_sec",
    ]
    print(df_sorted[cols_to_show].to_string(index=False))
    print(f"\nCSVs guardados en: {output_path}")
