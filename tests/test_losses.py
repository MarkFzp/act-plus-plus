import pytest
import torch

from losses import masked_mean


def test_masked_mean_counts_only_valid_action_elements():
    values = torch.tensor(
        [
            [[1.0, 3.0], [100.0, 100.0]],
            [[2.0, 4.0], [6.0, 8.0]],
        ]
    )
    padding = torch.tensor([[False, True], [False, False]])

    assert masked_mean(values, padding).item() == pytest.approx(4.0)


def test_masked_mean_does_not_change_with_extra_padding():
    values = torch.tensor([[[1.0], [3.0], [99.0], [99.0]]])
    padding = torch.tensor([[False, False, True, True]])

    assert masked_mean(values, padding).item() == pytest.approx(2.0)


def test_masked_mean_all_padding_is_finite_zero():
    values = torch.tensor([[[5.0, -2.0], [7.0, 4.0]]], requires_grad=True)
    padding = torch.ones((1, 2), dtype=torch.bool)

    loss = masked_mean(values, padding)
    assert loss.item() == 0.0
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.equal(values.grad, torch.zeros_like(values))


def test_masked_mean_rejects_misaligned_masks():
    with pytest.raises(ValueError, match="leading dimensions"):
        masked_mean(torch.zeros(2, 3, 4), torch.zeros(2, 2, dtype=torch.bool))
