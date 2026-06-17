import torch

from evidence_survival.models import ROISelectorPolicy
from evidence_survival.training.selector_grpo import _trajectory_log_prob


def test_selector_masks_stop_and_selected_actions() -> None:
    policy = ROISelectorPolicy(hidden_dim=8, dropout=0.0)
    nodes = torch.randn(4, 8)
    selected = torch.zeros(4, dtype=torch.bool)

    first_logits = policy.action_logits(nodes, selected, 0, 2, 3)
    assert first_logits.shape == (5,)
    assert first_logits[-1] < -1e8

    selected[1] = True
    next_logits = policy.action_logits(nodes, selected, 1, 2, 3)
    assert next_logits[1] < -1e8
    assert next_logits[-1] < -1e8


def test_selector_trajectory_has_real_gradients() -> None:
    policy = ROISelectorPolicy(hidden_dim=8, dropout=0.0)
    nodes = torch.randn(4, 8)
    log_prob, entropy = _trajectory_log_prob(
        policy,
        nodes,
        actions=[0, 1, 4],
        min_rois=2,
        max_rois=3,
    )
    loss = -log_prob - 0.01 * entropy
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in policy.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
