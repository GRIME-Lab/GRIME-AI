"""ml_core/lora_segmentation_losses.py: Dice, Tversky, focal and Lovasz losses on small tensors with known answers.

Skipped when torch is not installed. Tests marked xfail(strict=True) document known bugs.
"""
import math

import pytest

torch = pytest.importorskip("torch")

from GRIME_AI.ml_core.lora_segmentation_losses import (  # noqa: E402
    BinaryDiceLoss, FocalLoss, LovaszSoftmaxLoss, MultiClassDiceLoss, TverskyLoss,
)

BIG = 30.0  # logit large enough that softmax is 0 or 1 to float precision


def confident_logits(labels, num_classes=2):
    """Logits that predict `labels` with near-certainty: [B, C, H, W]."""
    return torch.nn.functional.one_hot(labels, num_classes).permute(0, 3, 1, 2).float() * BIG


@pytest.fixture
def half_mask():
    labels = torch.zeros(1, 4, 4, dtype=torch.long)
    labels[:, :2] = 1
    return labels


# ----------------------------------------------------------------------------------------------------------------------
# Dice
# ----------------------------------------------------------------------------------------------------------------------
def test_binary_dice_perfect_and_disjoint(half_mask):
    target = half_mask.unsqueeze(1).float()
    assert BinaryDiceLoss()(target, target).item() == pytest.approx(0.0, abs=1e-6)
    assert BinaryDiceLoss()(1 - target, target).item() == pytest.approx(1.0, abs=1e-6)


def test_binary_dice_known_overlap():
    probs = torch.tensor([[[[1.0, 1.0, 0.0, 0.0]]]])
    target = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])
    assert BinaryDiceLoss()(probs, target).item() == pytest.approx(1 - 2 * 1 / 3, abs=1e-5)


def test_multiclass_dice(half_mask):
    perfect = confident_logits(half_mask).softmax(dim=1)
    assert MultiClassDiceLoss()(perfect, half_mask).item() == pytest.approx(0.0, abs=1e-6)
    swapped = perfect.flip(dims=[1])
    assert MultiClassDiceLoss()(swapped, half_mask).item() == pytest.approx(1.0, abs=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
# Tversky
# ----------------------------------------------------------------------------------------------------------------------
def test_tversky_perfect_prediction(half_mask):
    assert TverskyLoss()(confident_logits(half_mask), half_mask).item() == pytest.approx(0.0, abs=1e-6)


def test_tversky_alpha_beta_weight_errors(half_mask):
    all_fg = torch.ones_like(half_mask)            # predict foreground everywhere: 8 TP, 8 FP, 0 FN
    logits = confident_logits(all_fg)
    for alpha, beta in ((0.7, 0.3), (0.3, 0.7)):
        expected = 1 - (8 + 1) / (8 + alpha * 8 + beta * 0 + 1)
        assert TverskyLoss(alpha, beta)(logits, half_mask).item() == pytest.approx(expected, abs=1e-5)


def test_tversky_skips_background_for_multiclass():
    labels = torch.tensor([[[0, 1, 2, 2]]])
    logits = confident_logits(labels, 3)
    logits[0, :, 0, 0] = torch.tensor([0.0, BIG, 0.0])  # background pixel called class 1
    # class 1: TP 1, FP 1 -> 1 - 2/2.5 ; class 2: perfect -> 0 ; mean of the two
    assert TverskyLoss()(logits, labels).item() == pytest.approx((1 - 2 / 2.5) / 2, abs=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
# Focal
# ----------------------------------------------------------------------------------------------------------------------
def test_focal_gamma_zero_is_cross_entropy(half_mask):
    logits = torch.randn(1, 2, 4, 4, generator=torch.Generator().manual_seed(0))
    ce = torch.nn.functional.cross_entropy(logits, half_mask)
    assert FocalLoss(gamma=0)(logits, half_mask).item() == pytest.approx(ce.item(), abs=1e-6)


def test_focal_down_weights_easy_pixels():
    logits = torch.tensor([[[[2.0]], [[0.0]]]])     # p(class 0) = 0.881
    target = torch.tensor([[[0]]])
    ce = -math.log(math.exp(2) / (math.exp(2) + 1))
    p = math.exp(-ce)
    assert FocalLoss(gamma=2)(logits, target).item() == pytest.approx((1 - p) ** 2 * ce, abs=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
# Lovasz
# ----------------------------------------------------------------------------------------------------------------------
def test_lovasz_perfect_prediction(half_mask):
    assert LovaszSoftmaxLoss()(confident_logits(half_mask), half_mask).item() == pytest.approx(0.0, abs=1e-6)


def test_lovasz_grad_of_empty_input():
    empty = torch.zeros(0)
    assert LovaszSoftmaxLoss().lovasz_grad(empty).numel() == 0


@pytest.mark.xfail(strict=True, reason="Bug: lovasz_grad returns the Jaccard values instead of their successive "
                                       "differences, so a completely wrong prediction scores (N + 1) / 2 "
                                       "(8.5 for 16 pixels) instead of the Jaccard loss of 1.")
def test_lovasz_completely_wrong_prediction_is_one():
    labels = torch.ones(1, 4, 4, dtype=torch.long)
    logits = confident_logits(torch.zeros_like(labels))
    assert LovaszSoftmaxLoss()(logits, labels).item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.xfail(strict=True, raises=RuntimeError,
                   reason="Bug: a batch with no foreground pixels leaves no class losses, and stacking the empty "
                          "list raises instead of returning 0.")
def test_lovasz_batch_without_foreground():
    labels = torch.zeros(1, 4, 4, dtype=torch.long)
    assert LovaszSoftmaxLoss()(confident_logits(labels), labels).item() == 0.0
