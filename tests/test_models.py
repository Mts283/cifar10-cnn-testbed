import pytest
import torch
import torch.nn as nn
from src.models import ACTIVATION_FACTORY, get_activation, ConvBlock, ModularVGG


@pytest.mark.parametrize("act_name", ["relu", "gelu", "mish", "silu", "leaky_relu", "elu"])
def test_all_registered_activations_forward(act_name: str):
    model = ModularVGG(
        activation=act_name,
        use_batchnorm=True,
        dropout_rate=0.2,
    )
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10)


def test_conv_block_without_batchnorm_and_dropout():
    block = ConvBlock(3, 32, activation="gelu", use_batchnorm=False, dropout_rate=0.0)
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in block.modules())
    has_drop = any(isinstance(m, (nn.Dropout, nn.Dropout2d)) for m in block.modules())
    assert not has_bn
    assert not has_drop
    x = torch.randn(2, 3, 32, 32)
    assert block(x).shape == (2, 32, 16, 16)


def test_modular_vgg_variable_input_resolution():
    model = ModularVGG(activation="mish")
    x_64 = torch.randn(2, 3, 64, 64)
    out = model(x_64)
    assert out.shape == (2, 10)


def test_invalid_activation_raises_value_error():
    with pytest.raises(ValueError, match="activation"):
        get_activation("unknown_act")
