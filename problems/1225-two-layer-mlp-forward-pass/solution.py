import torch
import torch.nn as nn


def two_layer_mlp_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
):
    """Build a 2-layer MLP, set fixed weights, return scalar output.

    Args:
        x (torch.Tensor): Input of shape (1, 2).
        w1 (torch.Tensor): First Linear weight, shape (2, 2).
        b1 (torch.Tensor): First Linear bias, shape (2,).
        w2 (torch.Tensor): Second Linear weight, shape (1, 2).
        b2 (torch.Tensor): Second Linear bias, shape (1,).

    Returns:
        float: Scalar network output.
    """
    linear1 = nn.Linear(2, 2)
    linear2 = nn.Linear(2, 1)
    with torch.no_grad():
        linear1.weight.copy_(w1)
        linear1.bias.copy_(b1)
        linear2.weight.copy_(w2)
        linear2.bias.copy_(b2)

    h = torch.relu(linear1(x))
    out = linear2(h)
    return out.item()