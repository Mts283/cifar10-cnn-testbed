import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.models import ModularVGG
from src.trainer import (
    create_optimizer,
    create_scheduler,
    train_one_epoch,
    evaluate,
)


@pytest.mark.parametrize("opt_name", ["adam", "adamw", "sgd", "rmsprop"])
def test_create_optimizer_all_supported(opt_name: str):
    model = nn.Linear(4, 2)
    opt = create_optimizer(model, optimizer_name=opt_name, lr=1e-3, weight_decay=1e-4)
    assert isinstance(opt, torch.optim.Optimizer)


def test_invalid_optimizer_raises_value_error():
    model = nn.Linear(4, 2)
    with pytest.raises(ValueError, match="optimizer"):
        create_optimizer(model, optimizer_name="invalid_opt", lr=1e-3)


@pytest.mark.parametrize("sched_name", ["none", "cosine", "step", "plateau"])
def test_create_scheduler_all_supported(sched_name: str):
    model = nn.Linear(4, 2)
    opt = create_optimizer(model, optimizer_name="adam", lr=1e-3)
    sched = create_scheduler(opt, scheduler_name=sched_name, epochs=10)
    if sched_name == "none":
        assert sched is None
    else:
        assert isinstance(sched, torch.optim.lr_scheduler.LRScheduler)


def test_invalid_scheduler_raises_value_error():
    model = nn.Linear(4, 2)
    opt = create_optimizer(model, optimizer_name="adam", lr=1e-3)
    with pytest.raises(ValueError, match="scheduler"):
        create_scheduler(opt, scheduler_name="invalid_sched", epochs=10)


def test_train_and_evaluate_one_epoch_synthetic():
    device = torch.device("cpu")
    model = ModularVGG(
        channels=(8, 16, 32),
        activation="relu",
        use_batchnorm=True,
        dropout_rate=0.1,
    ).to(device)
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 10, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, "adam", lr=1e-3)

    train_loss, train_acc, elapsed = train_one_epoch(
        model, loader, criterion, optimizer, device
    )
    val_loss, val_acc = evaluate(model, loader, criterion, device)

    assert train_loss > 0.0
    assert 0.0 <= train_acc <= 100.0
    assert elapsed > 0.0
    assert val_loss > 0.0
    assert 0.0 <= val_acc <= 100.0
