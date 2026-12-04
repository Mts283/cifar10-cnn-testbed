"""Arquitectura CNN modular estilo VGG y fábrica dinámica de funciones de activación."""

from typing import Callable, Sequence
import torch
import torch.nn as nn

ACTIVATION_FACTORY: dict[str, Callable[[], nn.Module]] = {
    "relu": lambda: nn.ReLU(),
    "gelu": lambda: nn.GELU(),
    "mish": lambda: nn.Mish(),
    "silu": lambda: nn.SiLU(),
    "leaky_relu": lambda: nn.LeakyReLU(negative_slope=0.1),
    "elu": lambda: nn.ELU(),
}


def get_activation(name: str) -> nn.Module:
    """Instancia una capa de activación a partir de su nombre en ACTIVATION_FACTORY."""
    key = name.strip().lower()
    if key not in ACTIVATION_FACTORY:
        valid = tuple(ACTIVATION_FACTORY.keys())
        raise ValueError(
            f"Unknown activation '{name}'. Supported activations: {valid}"
        )
    return ACTIVATION_FACTORY[key]()


class ConvBlock(nn.Module):
    """Bloque convolucional reutilizable estilo VGG con activación, BatchNorm y Dropout dinámicos."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = "relu",
        use_batchnorm: bool = True,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        use_bias = not use_batchnorm
        layers: list[nn.Module] = []

        # Primera convolución 3x3 del bloque
        layers.append(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=use_bias,
            )
        )
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(get_activation(activation))

        # Segunda convolución 3x3 del bloque
        layers.append(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=use_bias,
            )
        )
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(get_activation(activation))

        # Reducción espacial a la mitad (ej. 32x32 -> 16x16)
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        # Regularización espacial opcional por canal
        if dropout_rate > 0.0:
            layers.append(nn.Dropout2d(p=dropout_rate))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ModularVGG(nn.Module):
    """Red convolucional modular de múltiples bloques con AdaptiveAvgPool2d antes de la capa Linear."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        channels: Sequence[int] = (32, 64, 128),
        activation: str = "relu",
        use_batchnorm: bool = True,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        current_in = in_channels

        for out_ch in channels:
            blocks.append(
                ConvBlock(
                    in_channels=current_in,
                    out_channels=out_ch,
                    activation=activation,
                    use_batchnorm=use_batchnorm,
                    dropout_rate=dropout_rate,
                )
            )
            current_in = out_ch

        self.features = nn.Sequential(*blocks)

        classifier_layers: list[nn.Module] = [
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        ]
        if dropout_rate > 0.0:
            classifier_layers.append(nn.Dropout(p=dropout_rate))
        classifier_layers.append(nn.Linear(current_in, num_classes))

        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
