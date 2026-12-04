import pytest
import torch
from src.dataset import get_transforms, CIFAR10_MEAN, CIFAR10_STD


def test_transforms_output_shape_and_dtype():
    dummy_img = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)
    for mode in ("none", "standard", "strong"):
        tf_train = get_transforms(aug_mode=mode, train=True)
        out = tf_train(dummy_img)
        assert out.shape == (3, 32, 32)
        assert out.dtype == torch.float32


def test_validation_transforms_ignore_aug_mode():
    dummy_img = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)
    tf_val_none = get_transforms(aug_mode="none", train=False)
    tf_val_strong = get_transforms(aug_mode="strong", train=False)
    out1 = tf_val_none(dummy_img)
    out2 = tf_val_strong(dummy_img)
    assert torch.allclose(out1, out2)


def test_invalid_aug_mode_raises_value_error():
    with pytest.raises(ValueError, match="aug_mode"):
        get_transforms(aug_mode="invalid_mode", train=True)


def test_normalization_constants():
    assert CIFAR10_MEAN == (0.4914, 0.4822, 0.4465)
    assert CIFAR10_STD == (0.2470, 0.2435, 0.2616)
