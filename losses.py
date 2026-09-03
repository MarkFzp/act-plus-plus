"""Loss helpers shared by the imitation-learning policies."""

import torch


def masked_mean(values: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    """Average ``values`` over non-padded timesteps and action dimensions.

    ``padding_mask`` describes the leading dimensions of ``values`` (usually
    ``[batch, horizon]``), while any remaining dimensions contain action
    features.  Expanding the mask before reducing makes the objective
    invariant to how much episode-boundary padding a batch happens to contain.
    The clamped denominator also gives a finite, zero loss for an all-padding
    sample instead of producing NaNs.
    """

    if padding_mask.ndim > values.ndim or tuple(padding_mask.shape) != tuple(
        values.shape[: padding_mask.ndim]
    ):
        raise ValueError(
            "padding_mask must match the leading dimensions of values: "
            f"got values={tuple(values.shape)}, mask={tuple(padding_mask.shape)}"
        )

    valid = (~padding_mask.to(dtype=torch.bool)).reshape(
        *padding_mask.shape, *([1] * (values.ndim - padding_mask.ndim))
    )
    valid = valid.to(dtype=values.dtype).expand_as(values)
    denominator = valid.sum().clamp_min(1.0)
    return (values * valid).sum() / denominator
