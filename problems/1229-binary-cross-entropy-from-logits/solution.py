import torch


def bce_with_logits(logits: torch.Tensor, targets: torch.Tensor):
    """Mean BCE-with-logits loss, numerically stable, rounded to 4 decimals.

    Args:
        logits (torch.Tensor): 1-D raw logits.
        targets (torch.Tensor): 1-D binary targets in {0, 1}, same shape.

    Returns:
        float: mean loss rounded to 4 decimal places.
    """
    losses = (
        torch.clamp(logits, min=0)
        - logits * targets
        + torch.log(1 + torch.exp(-torch.abs(logits)))
    )
    return round(losses.mean().item(), 4)