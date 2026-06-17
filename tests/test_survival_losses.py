import torch

from evidence_survival.losses import (
    cox_partial_likelihood_loss,
    discrete_time_nll,
    individual_discrete_log_likelihood,
)


def test_survival_losses_are_finite_and_backpropagate() -> None:
    risk = torch.tensor([0.2, -0.1, 0.7], requires_grad=True)
    hazard_logits = torch.zeros(3, 3, requires_grad=True)
    time = torch.tensor([8.0, 20.0, 30.0])
    event = torch.tensor([1.0, 0.0, 1.0])
    bins = torch.tensor([0.0, 12.0, 24.0, 36.0])

    loss = cox_partial_likelihood_loss(risk, time, event)
    loss = loss + discrete_time_nll(hazard_logits, time, event, bins)
    loss.backward()

    assert torch.isfinite(loss)
    assert risk.grad is not None
    assert hazard_logits.grad is not None
    assert torch.isfinite(risk.grad).all()
    assert torch.isfinite(hazard_logits.grad).all()


def test_censoring_contributes_survival_through_observed_interval() -> None:
    logits = torch.zeros(1, 3)
    time = torch.tensor([20.0])
    event = torch.tensor([0.0])
    bins = torch.tensor([0.0, 12.0, 24.0, 36.0])

    value = individual_discrete_log_likelihood(
        logits, time, event, bins
    )

    assert torch.allclose(value, torch.tensor([-1.3862944]), atol=1e-6)
