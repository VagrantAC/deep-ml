import torch

def train_step(model, x, y, optimizer, loss_fn):
    """Run one training step and return the pre-update loss as a float.

    Args:
        model: torch.nn.Module to train.
        x: Input batch tensor.
        y: Target batch tensor.
        optimizer: torch.optim optimizer bound to model parameters.
        loss_fn: Callable (pred, y) -> scalar loss tensor.

    Returns:
        float: Loss value computed before optimizer.step().
    """
    optimizer.zero_grad()             # 1. 清空上一轮梯度
    pred = model(x)                   # 2. 前向
    loss = loss_fn(pred, y)           # 3. 算损失
    loss.backward()                   # 4. 反向传播
    optimizer.step()                  # 5. 更新参数
    return float(loss.item())         # 6. 返回更新前的损失（Python float）