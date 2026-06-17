import torch

from evidence_survival.critic import (
    PrognosisCritic,
    PrognosisCriticRewardStore,
    build_evidence_packet,
)
from evidence_survival.critic.prognosis_critic import _build_http_session
from evidence_survival.models import EvidenceFusionSurvivalModel


def _model() -> EvidenceFusionSurvivalModel:
    model = EvidenceFusionSurvivalModel(
        visual_dim=4,
        text_dim=5,
        structured_dim=3,
        spatial_dim=2,
        critic_dim=2,
        hidden_dim=8,
        num_time_intervals=3,
        dropout=0.0,
    )
    model.eval()
    return model


def _item() -> dict:
    return {
        "patient_id": "case-1",
        "roi_ids": ["roi-1", "roi-2", "roi-3"],
        "image_paths": ["a.png", "b.png", "c.png"],
        "descriptions": ["glands", "stroma", "inflammation"],
        "grid_ids": ["A1", "B1", "C1"],
        "selection_reasons": ["tumor", "front", "counter"],
        "diagnostic_questions": ["type", "invasion", "immune"],
        "recommended_actions": ["save", "save", "recheck"],
        "roi_groups": ["tumor", "front", "counter"],
        "structured_scores": [
            {"tumor_score": 0.9},
            {"tumor_score": 0.8},
            {"tumor_score": 0.2},
        ],
        "visual": torch.randn(3, 4),
        "text": torch.randn(3, 5),
        "structured": torch.randn(3, 3),
        "spatial": torch.randn(3, 2),
        "critic": torch.randn(3, 2),
        "quality_target": torch.tensor([0.9, 0.8, 0.6]),
        "diagnostic_value": torch.tensor([0.9, 0.8, 0.5]),
        "raw_spatial": torch.tensor(
            [[0.1, 0.1], [0.8, 0.7], [0.4, 0.5]]
        ),
        "time": 20.0,
        "event": 1,
        "split": "train",
    }


def test_evidence_packet_is_outcome_blind_and_contains_loo() -> None:
    packet = build_evidence_packet(
        _model(),
        _item(),
        torch.tensor([0.0, 12.0, 24.0, 36.0]),
        torch.device("cpu"),
        selected_indices=[0, 1],
        selection_mode="test_subset",
    )

    assert "time" not in packet
    assert "event" not in packet
    assert packet["outcome_blinding"]["observed_time_included"] is False
    assert packet["selected_roi_ids"] == ["roi-1", "roi-2"]
    assert len(packet["evidence_nodes"]) == 2
    for node in packet["evidence_nodes"]:
        assert node["leave_one_out"]["available"] is True
        assert 0.0 <= node["visual_fusion_weight"] <= 1.0
        assert -1.0 <= node["visual_text_cosine"] <= 1.0


def test_mock_prognosis_critic_returns_bounded_reward() -> None:
    packet = build_evidence_packet(
        _model(),
        _item(),
        torch.tensor([0.0, 12.0, 24.0, 36.0]),
        torch.device("cpu"),
        selected_indices=[0, 1],
    )
    result = PrognosisCritic(
        {"mode": "mock"},
        cache_dir="outputs/test_critic_cache",
    ).evaluate(packet)

    assert result["decision"] in {
        "accept",
        "confidence_down",
        "reselect_roi",
        "request_more_roi",
        "abstain",
        "not_assessable",
    }
    assert -1.0 <= result["reward_score"] <= 1.0
    assert 0.0 <= result["attention_faithfulness"] <= 1.0


def test_reward_store_distinguishes_roi_sets() -> None:
    store = PrognosisCriticRewardStore(
        [
            {
                "patient_id": "case-1",
                "selected_roi_ids": ["roi-1", "roi-2"],
                "reward_score": 0.8,
            },
            {
                "patient_id": "case-1",
                "selected_roi_ids": ["roi-2", "roi-3"],
                "reward_score": 0.2,
            },
        ],
        min_jaccard=0.3,
        nearest_neighbors=1,
    )

    assert store.score("case-1", ["roi-2", "roi-1"]) == 0.8
    nearest = store.match("case-1", ["roi-1", "roi-3"])
    assert nearest is not None
    assert nearest["match_type"] == "nearest_jaccard"
    assert 0.0 <= nearest["reward_score"] <= 1.0


def test_critic_http_session_can_ignore_environment_proxy() -> None:
    session = _build_http_session(
        {
            "network": {
                "use_system_proxy": False,
                "proxy_url": "",
                "verify_tls": True,
            }
        }
    )

    assert session.trust_env is False
    assert session.proxies == {}
    assert session.verify is True
