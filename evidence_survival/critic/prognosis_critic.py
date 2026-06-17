from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import requests

from evidence_survival.utils import load_yaml


PROGNOSIS_CRITIC_SCHEMA_VERSION = "prognosis_critic_v1"
ALLOWED_DECISIONS = {
    "accept",
    "confidence_down",
    "reselect_roi",
    "request_more_roi",
    "abstain",
    "not_assessable",
}

PROGNOSIS_CRITIC_PROMPT = """
You are a pathology-survival evidence critic. Evaluate whether a model's
survival prediction is faithfully supported by its selected WSI ROI evidence
and intermediate model states.

You are NOT given the observed survival outcome. Never infer or request the
hidden outcome. Do not judge whether the prediction is clinically correct.
Judge only evidence-prediction faithfulness, sufficiency, internal consistency,
attention behavior, visual-text agreement, counter-evidence handling, and
overconfidence risk.

Interpret leave-one-out values carefully:
- risk_effect_when_present > 0 means the ROI raises modeled risk.
- risk_effect_when_present < 0 means the ROI lowers modeled risk.
- a high-attention ROI with almost no leave-one-out effect may indicate
  unfaithful attention.
- risk_contribution is a local ROI-head output, not a causal effect. It can
  differ from leave-one-out behavior because attention is renormalized and a
  patient-level risk head is also used. Systematic disagreement is an
  interpretation risk, not automatically an arithmetic error.

Return one JSON object with exactly these fields:
{
  "decision": "accept|confidence_down|reselect_roi|request_more_roi|abstain|not_assessable",
  "prediction_evidence_consistency": 0.0,
  "evidence_sufficiency": 0.0,
  "counter_evidence_handling": 0.0,
  "attention_faithfulness": 0.0,
  "visual_text_alignment": 0.0,
  "selection_completeness": 0.0,
  "overconfidence_risk": 0.0,
  "single_roi_dominance_risk": 0.0,
  "unsupported_claim_penalty": 0.0,
  "unfaithful_attention_rois": [],
  "missing_evidence_targets": [],
  "recommended_action": "none|lower_confidence|replace_roi|inspect_more_roi|abstain",
  "critic_comment": ""
}

All scores are in [0, 1]. Higher is better for the first six scores. Higher is
worse for the three risk/penalty scores. Be conservative when evidence is
sparse. Do not introduce pathology facts absent from the packet.
""".strip()


class PrognosisCritic:
    def __init__(
        self,
        config: dict[str, Any],
        cache_dir: str | Path,
        progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.mode = str(config.get("mode", "mock"))
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.progress = progress or (lambda _event, _details: None)

    def evaluate(self, packet: dict[str, Any]) -> dict[str, Any]:
        if packet.get("outcome_blinding", {}).get(
            "observed_time_included", True
        ) or packet.get("outcome_blinding", {}).get(
            "event_status_included", True
        ):
            raise ValueError(
                "Prognosis Critic packets must not include observed outcomes."
            )
        if self.mode == "mock":
            result = self._mock(packet)
            self.progress("mock", {"patient_id": packet.get("patient_id")})
            return result
        cache_path = self._cache_path(packet)
        if cache_path.exists():
            self.progress("cache_hit", {"cache_file": cache_path.name})
            return json.loads(cache_path.read_text(encoding="utf-8"))
        result = self._call(packet)
        cache_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result

    def _call(self, packet: dict[str, Any]) -> dict[str, Any]:
        settings = self.config.get("llm", {})
        base_url = str(
            settings.get("base_url")
            or os.getenv("PROGNOSIS_CRITIC_BASE_URL", "")
        ).rstrip("/")
        api_key = str(
            settings.get("api_key")
            or os.getenv("PROGNOSIS_CRITIC_API_KEY", "")
        )
        model = str(
            settings.get("model")
            or os.getenv("PROGNOSIS_CRITIC_MODEL", "")
        )
        if not base_url or not model:
            if self.config.get("strict_api", False):
                raise RuntimeError(
                    "Prognosis Critic endpoint/model is not configured."
                )
            result = self._mock(packet)
            result["critic_comment"] = (
                "Deterministic fallback: endpoint/model is not configured."
            )
            result["fallback_used"] = True
            return result
        request = {
            "model": model,
            "temperature": float(settings.get("temperature", 0.1)),
            "max_tokens": int(settings.get("max_tokens", 2048)),
            "messages": [
                {"role": "system", "content": PROGNOSIS_CRITIC_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(packet, ensure_ascii=False),
                },
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        session = _build_http_session(self.config)
        retries = int(self.config.get("max_retries", 3))
        last_error = ""
        for attempt in range(1, retries + 1):
            self.progress(
                "attempt",
                {"attempt": attempt, "max_attempts": retries},
            )
            try:
                response = session.post(
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json=request,
                    timeout=float(
                        self.config.get("timeout_seconds", 120)
                    ),
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                result = _normalize_result(_parse_json_object(content))
                result["fallback_used"] = False
                return result
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                self.progress(
                    "retry",
                    {"attempt": attempt, "error": last_error[:200]},
                )
        if self.config.get("strict_api", False):
            raise RuntimeError(
                f"Prognosis Critic failed after {retries} attempts: "
                f"{last_error}"
            )
        result = self._mock(packet)
        result["critic_comment"] = (
            f"Deterministic fallback after API failure: {last_error[:300]}"
        )
        result["fallback_used"] = True
        return result

    def _mock(self, packet: dict[str, Any]) -> dict[str, Any]:
        summary = packet.get("aggregation_summary", {})
        nodes = packet.get("evidence_nodes", [])
        count = max(len(nodes), 1)
        reliability = sum(
            _clamp(node.get("roi_vlm_critic_reliability", 0.0))
            for node in nodes
        ) / count
        alignment = _clamp(
            (float(summary.get("mean_visual_text_cosine", 0.0)) + 1.0)
            / 2.0
        )
        top1 = _clamp(summary.get("top1_attention_mass", 1.0))
        rank_correlation = float(
            summary.get("attention_loo_rank_correlation", 0.0)
        )
        faithfulness = _clamp((rank_correlation + 1.0) / 2.0)
        sufficiency = _clamp(min(1.0, count / 4.0) * reliability)
        risk_directions = {
            str(node.get("risk_direction", "")) for node in nodes
        }
        counter = 0.75 if len(risk_directions) > 1 else 0.55
        concentration = _clamp(max(0.0, (top1 - 0.5) / 0.5))
        conflicts = int(summary.get("visual_text_conflict_count", 0))
        conflict_penalty = _clamp(conflicts / count)
        stability = summary.get("prediction_stability", {})
        max_risk_delta = abs(
            float(stability.get("max_abs_risk_delta", 0.0))
        )
        unfaithful = [
            str(node.get("roi_id", ""))
            for node in nodes
            if float(node.get("attention", 0.0)) >= 0.3
            and abs(
                float(
                    node.get("leave_one_out", {}).get(
                        "risk_effect_when_present", 0.0
                    )
                )
            )
            < 0.02
        ]
        consistency = _clamp(
            0.35 * reliability
            + 0.25 * alignment
            + 0.25 * faithfulness
            + 0.15 * min(1.0, max_risk_delta / 0.1)
        )
        overconfidence = _clamp(
            0.45 * (1.0 - sufficiency)
            + 0.35 * concentration
            + 0.20 * conflict_penalty
        )
        decision = "accept"
        action = "none"
        if sufficiency < 0.35:
            decision = "request_more_roi"
            action = "inspect_more_roi"
        elif unfaithful or conflict_penalty > 0.4:
            decision = "reselect_roi"
            action = "replace_roi"
        elif overconfidence > 0.55:
            decision = "confidence_down"
            action = "lower_confidence"
        result = {
            "decision": decision,
            "prediction_evidence_consistency": consistency,
            "evidence_sufficiency": sufficiency,
            "counter_evidence_handling": counter,
            "attention_faithfulness": faithfulness,
            "visual_text_alignment": alignment,
            "selection_completeness": _clamp(min(1.0, count / 3.0)),
            "overconfidence_risk": overconfidence,
            "single_roi_dominance_risk": concentration,
            "unsupported_claim_penalty": 0.0,
            "unfaithful_attention_rois": unfaithful,
            "missing_evidence_targets": (
                ["additional_spatially_distinct_roi"]
                if sufficiency < 0.6
                else []
            ),
            "recommended_action": action,
            "critic_comment": (
                "Deterministic mock/fallback derived from attention, "
                "leave-one-out effects, visual-text alignment, and ROI "
                "reliability."
            ),
        }
        normalized = _normalize_result(result)
        normalized["fallback_used"] = self.mode != "mock"
        return normalized

    def _cache_path(self, packet: dict[str, Any]) -> Path:
        settings = self.config.get("llm", {})
        cache_input = {
            "prompt_version": PROGNOSIS_CRITIC_SCHEMA_VERSION,
            "prompt": PROGNOSIS_CRITIC_PROMPT,
            "model": settings.get("model"),
            "provider": settings.get("provider"),
            "base_url": settings.get("base_url"),
            "temperature": settings.get("temperature", 0.1),
            "packet": packet,
        }
        digest = hashlib.sha256(
            json.dumps(
                cache_input,
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"prognosis_{digest}.json"


def load_prognosis_critic_config(
    config_path: str | Path,
    project_root: str | Path,
) -> dict[str, Any]:
    path = Path(config_path)
    root = Path(project_root)
    config = load_yaml(path)
    source_value = str(config.get("credentials_source", "")).strip()
    if not source_value:
        return config
    source_path = Path(source_value).expanduser()
    if not source_path.is_absolute():
        source_path = (root / source_path).resolve()
    source = load_yaml(source_path)
    connection = _connection_settings(source)
    merged = deepcopy(config)
    target = merged.setdefault("llm", {})
    for key in ("provider", "base_url", "api_key", "model"):
        if not target.get(key) and connection.get(key):
            target[key] = connection[key]
    merged["_credentials_source_resolved"] = str(source_path)
    return merged


def public_config_summary(config: dict[str, Any]) -> dict[str, Any]:
    settings = config.get("llm", {})
    network = config.get("network", {})
    return {
        "mode": config.get("mode", "mock"),
        "strict_api": bool(config.get("strict_api", False)),
        "credentials_source": config.get(
            "_credentials_source_resolved", ""
        ),
        "llm": {
            "provider": settings.get("provider", ""),
            "base_url": settings.get("base_url", ""),
            "model": settings.get("model", ""),
            "api_key_configured": bool(settings.get("api_key")),
        },
        "network": {
            "use_system_proxy": bool(
                network.get("use_system_proxy", False)
            ),
            "proxy_configured": bool(network.get("proxy_url")),
            "verify_tls": bool(network.get("verify_tls", True)),
        },
    }


def _normalize_result(result: dict[str, Any]) -> dict[str, Any]:
    decision = str(result.get("decision", "not_assessable"))
    if decision not in ALLOWED_DECISIONS:
        decision = "not_assessable"
    normalized = {
        "schema_version": PROGNOSIS_CRITIC_SCHEMA_VERSION,
        "decision": decision,
        "prediction_evidence_consistency": _clamp(
            result.get("prediction_evidence_consistency", 0.0)
        ),
        "evidence_sufficiency": _clamp(
            result.get("evidence_sufficiency", 0.0)
        ),
        "counter_evidence_handling": _clamp(
            result.get("counter_evidence_handling", 0.0)
        ),
        "attention_faithfulness": _clamp(
            result.get("attention_faithfulness", 0.0)
        ),
        "visual_text_alignment": _clamp(
            result.get("visual_text_alignment", 0.0)
        ),
        "selection_completeness": _clamp(
            result.get("selection_completeness", 0.0)
        ),
        "overconfidence_risk": _clamp(
            result.get("overconfidence_risk", 0.0)
        ),
        "single_roi_dominance_risk": _clamp(
            result.get("single_roi_dominance_risk", 0.0)
        ),
        "unsupported_claim_penalty": _clamp(
            result.get("unsupported_claim_penalty", 0.0)
        ),
        "unfaithful_attention_rois": _string_list(
            result.get("unfaithful_attention_rois", [])
        ),
        "missing_evidence_targets": _string_list(
            result.get("missing_evidence_targets", [])
        ),
        "recommended_action": str(
            result.get("recommended_action", "none")
        ),
        "critic_comment": str(result.get("critic_comment", "")),
    }
    normalized["reward_score"] = critic_reward_score(normalized)
    return normalized


def critic_reward_score(result: dict[str, Any]) -> float:
    positive = (
        _clamp(result.get("prediction_evidence_consistency", 0.0))
        + _clamp(result.get("evidence_sufficiency", 0.0))
        + _clamp(result.get("counter_evidence_handling", 0.0))
        + _clamp(result.get("attention_faithfulness", 0.0))
        + _clamp(result.get("visual_text_alignment", 0.0))
        + _clamp(result.get("selection_completeness", 0.0))
    ) / 6.0
    penalty = (
        _clamp(result.get("overconfidence_risk", 0.0))
        + _clamp(result.get("single_roi_dominance_risk", 0.0))
        + _clamp(result.get("unsupported_claim_penalty", 0.0))
    ) / 3.0
    return max(-1.0, min(1.0, float(positive - 0.5 * penalty)))


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].lstrip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise TypeError("Prognosis Critic response must be a JSON object.")
    return value


def _build_http_session(config: dict[str, Any]) -> requests.Session:
    network = config.get("network", {})
    session = requests.Session()
    session.trust_env = bool(network.get("use_system_proxy", False))
    proxy_url = str(network.get("proxy_url", "")).strip()
    if proxy_url:
        session.proxies.update(
            {"http": proxy_url, "https": proxy_url}
        )
    session.verify = bool(network.get("verify_tls", True))
    return session


def _connection_settings(source: dict[str, Any]) -> dict[str, Any]:
    for name in ("llm", "vlm"):
        nested = source.get(name)
        if isinstance(nested, dict) and any(
            nested.get(key)
            for key in ("provider", "base_url", "api_key", "model")
        ):
            return nested
    return source


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _clamp(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
