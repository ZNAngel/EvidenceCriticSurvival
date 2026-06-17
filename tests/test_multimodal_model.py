import pytest
import torch

from evidence_survival.models import EvidenceFusionSurvivalModel


def _model() -> EvidenceFusionSurvivalModel:
    return EvidenceFusionSurvivalModel(
        visual_dim=4,
        text_dim=5,
        structured_dim=3,
        spatial_dim=2,
        critic_dim=2,
        hidden_dim=8,
        num_time_intervals=3,
        dropout=0.0,
    )


def _batch() -> dict[str, torch.Tensor]:
    return {
        "visual": torch.randn(2, 3, 4),
        "text": torch.randn(2, 3, 5),
        "structured": torch.randn(2, 3, 3),
        "spatial": torch.randn(2, 3, 2),
        "critic": torch.randn(2, 3, 2),
        "quality_target": torch.tensor(
            [[0.9, 0.5, 0.0], [0.7, 0.0, 0.0]]
        ),
        "mask": torch.tensor(
            [[True, True, False], [True, False, False]]
        ),
    }


def test_forward_respects_mask_and_returns_trainable_outputs() -> None:
    outputs = _model()(_batch())

    assert outputs["risk"].shape == (2,)
    assert outputs["hazard_logits"].shape == (2, 3)
    assert outputs["attention"].shape == (2, 3)
    assert torch.allclose(
        outputs["attention"].sum(dim=1),
        torch.ones(2),
        atol=1e-6,
    )
    assert outputs["attention"][0, 2] < 1e-6
    assert outputs["attention"][1, 1:].max() < 1e-6


def test_empty_selected_bag_is_rejected() -> None:
    batch = _batch()
    selection = torch.zeros_like(batch["mask"])

    with pytest.raises(ValueError, match="at least one ROI"):
        _model()(batch, selection_mask=selection)
