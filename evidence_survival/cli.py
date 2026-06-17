from __future__ import annotations

import argparse
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from evidence_survival.critic import (
    PrognosisCritic,
    PrognosisCriticRewardStore,
    build_evidence_packet,
    load_prognosis_critic_config,
    public_config_summary,
)
from evidence_survival.data import build_evidence_dataset
from evidence_survival.demo import make_demo_dataset
from evidence_survival.encoders import (
    extract_qwen_embeddings,
    extract_uni_embeddings,
)
from evidence_survival.evaluation import evaluate_predictions
from evidence_survival.inference import (
    greedy_select_indices,
    infer_patient,
    load_selector,
    load_survival_artifacts,
)
from evidence_survival.training import (
    train_multimodal_survival,
    train_selector_grpo,
)
from evidence_survival.utils import (
    load_jsonl,
    load_yaml,
    save_json,
    save_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ecs",
        description=(
            "EvidenceCriticSurvival: critic-guided, budget-aware WSI "
            "survival learning."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_build_parser(subparsers)
    _add_demo_parser(subparsers)
    _add_embed_parser(subparsers)
    _add_train_parser(subparsers)
    _add_packets_parser(subparsers)
    _add_critic_parser(subparsers)
    _add_selector_parser(subparsers)
    _add_evaluate_parser(subparsers)
    _add_report_parser(subparsers)
    args = parser.parse_args()
    args.handler(args)


def _add_build_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "build",
        help="Build aligned evidence-node and patient survival tables.",
    )
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--roi-table", default="")
    parser.add_argument("--evidence-table", default="")
    parser.add_argument("--survival-table", default="")
    parser.add_argument("--critic-scores", default="")
    parser.add_argument("--workspace-root", default="")
    parser.add_argument("--output-dir", default="")
    parser.set_defaults(handler=_command_build)


def _add_demo_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "demo",
        help="Generate a synthetic dataset for smoke testing.",
    )
    parser.add_argument("--output", default="data")
    parser.add_argument("--patients", type=int, default=8)
    parser.add_argument("--rois-per-patient", type=int, default=3)
    parser.set_defaults(handler=_command_demo)


def _add_embed_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "embed",
        help="Cache frozen visual and/or text embeddings.",
    )
    parser.add_argument(
        "--encoder",
        choices=["all", "uni", "qwen"],
        default="all",
    )
    parser.add_argument("--nodes", default="data/processed/evidence_nodes.csv")
    parser.add_argument("--config", default="configs/encoders.yaml")
    parser.add_argument(
        "--backend",
        choices=["real", "hash"],
        default="real",
        help="Hash embeddings are for smoke tests only.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.set_defaults(handler=_command_embed)


def _add_train_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "train",
        help="Train the multimodal survival model.",
    )
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--output", default="")
    parser.add_argument("--allow-smoke-embeddings", action="store_true")
    parser.set_defaults(handler=_command_train)


def _add_packets_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "packets",
        help="Build outcome-blind prognosis Evidence Packets.",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/multimodal_survival/best.pt",
    )
    parser.add_argument("--selector", default="")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument(
        "--selector-config",
        default="configs/selector_grpo.yaml",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="train",
    )
    parser.add_argument(
        "--out",
        default="outputs/prognosis_critic/evidence_packets.jsonl",
    )
    parser.add_argument("--samples-per-patient", type=int, default=6)
    parser.add_argument("--min-rois", type=int, default=2)
    parser.add_argument("--max-rois", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--allow-smoke-embeddings", action="store_true")
    parser.set_defaults(handler=_command_packets)


def _add_critic_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "critic",
        help="Run the outcome-blind patient-level Prognosis Critic.",
    )
    parser.add_argument(
        "--packets",
        default="outputs/prognosis_critic/evidence_packets.jsonl",
    )
    parser.add_argument(
        "--config",
        default="configs/prognosis_critic.yaml",
    )
    parser.add_argument("--out", default="outputs/prognosis_critic")
    parser.add_argument("--mode", choices=["mock", "openai"], default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=_command_critic)


def _add_selector_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "selector",
        help="Train the group-relative, budget-aware ROI selector.",
    )
    parser.add_argument("--config", default="configs/selector_grpo.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--survival-checkpoint", default="")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--output", default="")
    parser.add_argument("--prognosis-critic-scores", default="")
    parser.add_argument("--prognosis-critic-weight", type=float, default=None)
    parser.add_argument("--allow-smoke-embeddings", action="store_true")
    parser.set_defaults(handler=_command_selector)


def _add_evaluate_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate full-evidence and selector-based predictions.",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/multimodal_survival/best.pt",
    )
    parser.add_argument("--selector", default="")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="outputs/evaluation")
    parser.add_argument("--allow-smoke-embeddings", action="store_true")
    parser.set_defaults(handler=_command_evaluate)


def _add_report_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "report",
        help="Export one or all patient evidence-chain reports.",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--patient-id")
    target.add_argument("--all-patients", action="store_true")
    parser.add_argument(
        "--split",
        choices=["all", "train", "val", "test"],
        default="all",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/multimodal_survival/best.pt",
    )
    parser.add_argument("--selector", default="")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--prognosis-critic-scores", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="outputs/evidence_chains")
    parser.add_argument("--allow-smoke-embeddings", action="store_true")
    parser.set_defaults(handler=_command_report)


def _command_build(args: argparse.Namespace) -> None:
    config = load_yaml(_path(args.config))
    summary = build_evidence_dataset(
        roi_table_path=_path(args.roi_table or config["roi_table"]),
        evidence_table_path=_path(
            args.evidence_table or config["evidence_table"]
        ),
        survival_table_path=_path(
            args.survival_table or config["survival_table"]
        ),
        critic_scores_path=_path(
            args.critic_scores or config.get("critic_scores", "")
        ),
        workspace_root=_path(
            args.workspace_root or config.get("workspace_root", ".")
        ),
        output_dir=_path(
            args.output_dir or config.get("output_dir", "data/processed")
        ),
        quality_flags=list(config.get("quality_flags", ["usable"])),
        max_rois_per_patient=int(config.get("max_rois_per_patient", 20)),
    )
    print(summary)


def _command_demo(args: argparse.Namespace) -> None:
    summary = make_demo_dataset(
        _path(args.output),
        patient_count=args.patients,
        rois_per_patient=args.rois_per_patient,
    )
    print(summary)


def _command_embed(args: argparse.Namespace) -> None:
    settings = load_yaml(_path(args.config))
    rows = pd.read_csv(_path(args.nodes)).to_dict("records")
    if args.limit > 0:
        rows = rows[: args.limit]
    if args.encoder in {"all", "uni"}:
        uni = settings["uni"]
        paths = extract_uni_embeddings(
            rows,
            model_dir=_path(uni["model_dir"]),
            output_path=_path("data/embeddings/uni_embeddings.npy"),
            index_path=_path("data/embeddings/uni_index.json"),
            device=str(uni.get("device", "auto")),
            image_size=int(uni.get("image_size", 224)),
            batch_size=int(uni.get("batch_size", 1)),
            backend="hash" if args.backend == "hash" else "uni",
            progress=_embedding_progress("UNI"),
        )
        print({"uni_embeddings": str(paths[0]), "uni_index": str(paths[1])})
    if args.encoder in {"all", "qwen"}:
        qwen = settings["qwen"]
        paths = extract_qwen_embeddings(
            rows,
            model_dir=_path(qwen["model_dir"]),
            output_path=_path("data/embeddings/qwen_embeddings.npy"),
            index_path=_path("data/embeddings/qwen_index.json"),
            instruction=str(qwen.get("instruction", "")),
            device=str(qwen.get("device", "auto")),
            max_length=int(qwen.get("max_length", 512)),
            batch_size=int(qwen.get("batch_size", 2)),
            backend="hash" if args.backend == "hash" else "qwen",
            progress=_embedding_progress("Qwen"),
        )
        print(
            {"qwen_embeddings": str(paths[0]), "qwen_index": str(paths[1])}
        )


def _command_train(args: argparse.Namespace) -> None:
    model_config = load_yaml(_path(args.model_config))
    train_config = load_yaml(_path(args.train_config))
    if args.epochs > 0:
        train_config["epochs"] = args.epochs
    if args.allow_smoke_embeddings:
        train_config["allow_non_scientific_embeddings"] = True
    data = train_config["data"]
    output = args.output or train_config.get(
        "output_dir", "outputs/multimodal_survival"
    )
    result = train_multimodal_survival(
        nodes_path=_path(data["nodes"]),
        patients_path=_path(data["patients"]),
        visual_embeddings_path=_path(data["uni_embeddings"]),
        visual_index_path=_path(data["uni_index"]),
        text_embeddings_path=_path(data["qwen_embeddings"]),
        text_index_path=_path(data["qwen_index"]),
        model_config=model_config,
        train_config=train_config,
        output_dir=_path(output),
    )
    print(result)


def _command_packets(args: argparse.Namespace) -> None:
    train_config = load_yaml(_path(args.train_config))
    data = train_config["data"]
    model, dataset, time_bins, device, checkpoint = load_survival_artifacts(
        checkpoint_path=_path(args.checkpoint),
        nodes_path=_path(data["nodes"]),
        patients_path=_path(data["patients"]),
        visual_embeddings_path=_path(data["uni_embeddings"]),
        visual_index_path=_path(data["uni_index"]),
        text_embeddings_path=_path(data["qwen_embeddings"]),
        text_index_path=_path(data["qwen_index"]),
        device=args.device,
        split=args.split,
    )
    _check_scientific_validity(checkpoint, args.allow_smoke_embeddings)
    selector = None
    selector_config = load_yaml(_path(args.selector_config))
    if args.selector:
        selector, selector_checkpoint = load_selector(
            _path(args.selector), device
        )
        selector_config = selector_checkpoint.get("config", selector_config)
    packets = []
    patient_count = min(
        len(dataset),
        args.limit if args.limit > 0 else len(dataset),
    )
    for dataset_index in range(patient_count):
        item = dataset[dataset_index]
        subsets = _candidate_subsets(
            len(item["roi_ids"]),
            patient_id=item["patient_id"],
            samples=args.samples_per_patient,
            min_rois=args.min_rois,
            max_rois=args.max_rois,
            seed=args.seed,
        )
        if selector is not None:
            selected = greedy_select_indices(
                selector,
                model,
                item,
                device,
                int(selector_config.get("min_rois", args.min_rois)),
                int(selector_config.get("max_rois", args.max_rois)),
            )
            subsets[tuple(sorted(selected))] = "grpo_selector"
        for indices, mode in subsets.items():
            packets.append(
                build_evidence_packet(
                    model,
                    item,
                    time_bins,
                    device,
                    selected_indices=list(indices),
                    selection_mode=mode,
                )
            )
            print(
                f"[{dataset_index + 1}/{patient_count}] "
                f"{item['patient_id']} {mode} rois={len(indices)}",
                flush=True,
            )
    output = _path(args.out)
    save_jsonl(output, packets)
    summary = {
        "patients": patient_count,
        "split": args.split,
        "packets": len(packets),
        "outcome_labels_exposed": False,
        "output": str(output),
    }
    save_json(output.with_name("packet_summary.json"), summary)
    print(summary)


def _command_critic(args: argparse.Namespace) -> None:
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite cannot be combined.")
    config = load_prognosis_critic_config(_path(args.config), Path.cwd())
    if args.mode:
        config["mode"] = args.mode
    print({"critic_config": public_config_summary(config)}, flush=True)
    packets = load_jsonl(_path(args.packets))
    if args.limit > 0:
        packets = packets[: args.limit]
    if not packets:
        raise ValueError("No Evidence Packets were found.")
    output = _path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    score_path = output / "critic_scores.jsonl"
    failure_path = output / "critic_failures.jsonl"
    existing = load_jsonl(score_path) if args.resume else []
    if score_path.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"Critic output exists: {score_path}. "
            "Use --resume or --overwrite."
        )
    completed = {
        (str(row.get("patient_id")), str(row.get("selection_key")))
        for row in existing
    }
    scores = list(existing)
    failures = load_jsonl(failure_path) if args.resume else []
    critic = PrognosisCritic(
        config,
        cache_dir=_path(config.get("cache_dir", "data/cache/prognosis_critic")),
        progress=lambda event, details: print(
            f"  critic {event}: {details}", flush=True
        ),
    )
    for index, packet in enumerate(packets, start=1):
        key = (
            str(packet.get("patient_id")),
            str(packet.get("selection_key")),
        )
        if key in completed:
            continue
        print(
            f"[{index}/{len(packets)}] {key[0]} "
            f"rois={len(packet.get('selected_roi_ids', []))}",
            flush=True,
        )
        try:
            result = critic.evaluate(packet)
            scores.append(
                {
                    "patient_id": key[0],
                    "split": packet.get("split", ""),
                    "selection_mode": packet.get("selection_mode", ""),
                    "selection_key": key[1],
                    "selected_roi_ids": packet.get("selected_roi_ids", []),
                    **result,
                }
            )
            completed.add(key)
        except Exception as exc:
            failures.append(
                {
                    "patient_id": key[0],
                    "selection_key": key[1],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        save_jsonl(score_path, scores)
        save_jsonl(failure_path, failures)
    summary = {
        "state": "completed",
        "updated_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "packets": len(packets),
        "scores": len(scores),
        "failures": len(failures),
        "mode": config.get("mode", "mock"),
        "mean_reward_score": sum(
            float(row.get("reward_score", 0.0)) for row in scores
        )
        / max(len(scores), 1),
    }
    save_json(output / "run_summary.json", summary)
    print(summary)


def _command_selector(args: argparse.Namespace) -> None:
    config = load_yaml(_path(args.config))
    train_config = load_yaml(_path(args.train_config))
    if args.epochs > 0:
        config["epochs"] = args.epochs
    if args.survival_checkpoint:
        config["survival_checkpoint"] = args.survival_checkpoint
    if args.prognosis_critic_scores:
        config["prognosis_critic_scores"] = args.prognosis_critic_scores
    if args.prognosis_critic_weight is not None:
        config.setdefault("reward", {})["prognosis_critic"] = (
            args.prognosis_critic_weight
        )
    if args.allow_smoke_embeddings:
        config["allow_non_scientific_embeddings"] = True
    if config.get("prognosis_critic_scores"):
        config["prognosis_critic_scores"] = str(
            _path(config["prognosis_critic_scores"])
        )
    data = train_config["data"]
    output = args.output or config.get("output_dir", "outputs/selector_grpo")
    result = train_selector_grpo(
        nodes_path=_path(data["nodes"]),
        patients_path=_path(data["patients"]),
        visual_embeddings_path=_path(data["uni_embeddings"]),
        visual_index_path=_path(data["uni_index"]),
        text_embeddings_path=_path(data["qwen_embeddings"]),
        text_index_path=_path(data["qwen_index"]),
        survival_checkpoint_path=_path(config["survival_checkpoint"]),
        config=config,
        output_dir=_path(output),
    )
    print(result)


def _command_evaluate(args: argparse.Namespace) -> None:
    train_config = load_yaml(_path(args.train_config))
    data = train_config["data"]
    model, dataset, time_bins, device, checkpoint = load_survival_artifacts(
        checkpoint_path=_path(args.checkpoint),
        nodes_path=_path(data["nodes"]),
        patients_path=_path(data["patients"]),
        visual_embeddings_path=_path(data["uni_embeddings"]),
        visual_index_path=_path(data["uni_index"]),
        text_embeddings_path=_path(data["qwen_embeddings"]),
        text_index_path=_path(data["qwen_index"]),
        device=args.device,
    )
    _check_scientific_validity(checkpoint, args.allow_smoke_embeddings)
    full_rows = [
        infer_patient(model, dataset[index], time_bins, device)
        for index in range(len(dataset))
    ]
    result = {
        "scientific_validity": checkpoint.get("scientific_validity", {}),
        "full_evidence": _metrics_by_split(full_rows),
    }
    output = _path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    save_jsonl(output / "full_evidence_predictions.jsonl", full_rows)
    if args.selector:
        selector, selector_checkpoint = load_selector(
            _path(args.selector), device
        )
        selector_config = selector_checkpoint["config"]
        selected_rows = []
        for index in range(len(dataset)):
            item = dataset[index]
            selected = greedy_select_indices(
                selector,
                model,
                item,
                device,
                int(selector_config.get("min_rois", 2)),
                int(selector_config.get("max_rois", 6)),
            )
            selected_rows.append(
                infer_patient(
                    model,
                    item,
                    time_bins,
                    device,
                    selected_indices=selected,
                )
            )
        result["selector"] = _metrics_by_split(selected_rows)
        result["cost_comparison"] = {
            "full_mean_rois": float(
                pd.DataFrame(full_rows)["num_selected"].mean()
            ),
            "selected_mean_rois": float(
                pd.DataFrame(selected_rows)["num_selected"].mean()
            ),
        }
        save_jsonl(output / "selected_predictions.jsonl", selected_rows)
    save_json(output / "metrics.json", result)
    print(result)


def _command_report(args: argparse.Namespace) -> None:
    train_config = load_yaml(_path(args.train_config))
    data = train_config["data"]
    model, dataset, time_bins, device, checkpoint = load_survival_artifacts(
        checkpoint_path=_path(args.checkpoint),
        nodes_path=_path(data["nodes"]),
        patients_path=_path(data["patients"]),
        visual_embeddings_path=_path(data["uni_embeddings"]),
        visual_index_path=_path(data["uni_index"]),
        text_embeddings_path=_path(data["qwen_embeddings"]),
        text_index_path=_path(data["qwen_index"]),
        device=args.device,
    )
    _check_scientific_validity(checkpoint, args.allow_smoke_embeddings)
    selector = None
    selector_config = {}
    if args.selector:
        selector, selector_checkpoint = load_selector(
            _path(args.selector), device
        )
        selector_config = selector_checkpoint["config"]
    critic_store = None
    if args.prognosis_critic_scores:
        critic_store = PrognosisCriticRewardStore.from_jsonl(
            _path(args.prognosis_critic_scores)
        )
    items = [dataset[index] for index in range(len(dataset))]
    if args.patient_id:
        items = [
            item for item in items if item["patient_id"] == args.patient_id
        ]
    elif args.split != "all":
        items = [item for item in items if item["split"] == args.split]
    if not items:
        raise ValueError("No matching patients were found.")
    output = _path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    failures = []
    for position, item in enumerate(items, start=1):
        patient_id = item["patient_id"]
        print(f"[{position}/{len(items)}] {patient_id}", flush=True)
        try:
            prediction = _report_prediction(
                model=model,
                item=item,
                time_bins=time_bins,
                device=device,
                selector=selector,
                selector_config=selector_config,
                critic_store=critic_store,
                scientific_validity=checkpoint.get(
                    "scientific_validity", {}
                ),
            )
            save_json(output / f"{patient_id}.json", prediction)
            (output / f"{patient_id}.md").write_text(
                _report_markdown(prediction),
                encoding="utf-8",
            )
        except Exception as exc:
            failures.append(
                {
                    "patient_id": patient_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    summary = {
        "requested": len(items),
        "exported": len(items) - len(failures),
        "failed": len(failures),
        "failures": failures,
    }
    save_json(output / "export_summary.json", summary)
    print(summary)


def _report_prediction(
    *,
    model,
    item: dict[str, Any],
    time_bins,
    device,
    selector,
    selector_config: dict[str, Any],
    critic_store,
    scientific_validity: dict[str, Any],
) -> dict[str, Any]:
    selected = None
    selection_mode = "all_evidence"
    if selector is not None:
        selected = greedy_select_indices(
            selector,
            model,
            item,
            device,
            int(selector_config.get("min_rois", 2)),
            int(selector_config.get("max_rois", 6)),
        )
        selection_mode = "budgeted_selector"
    prediction = infer_patient(
        model,
        item,
        time_bins,
        device,
        selected_indices=selected,
    )
    prediction["selection_mode"] = selection_mode
    prediction["scientific_validity"] = scientific_validity
    if critic_store is not None:
        prediction["prognosis_critic"] = critic_store.match(
            prediction["patient_id"],
            prediction["selected_roi_ids"],
        )
    nodes = prediction["evidence_nodes"]
    prediction["supporting_evidence"] = sorted(
        [node for node in nodes if node["risk_contribution"] >= 0],
        key=lambda row: row["evidence_score"],
        reverse=True,
    )[:3]
    prediction["counter_evidence"] = sorted(
        [node for node in nodes if node["risk_contribution"] < 0],
        key=lambda row: row["evidence_score"],
        reverse=True,
    )[:3]
    prediction["uncertain_evidence"] = sorted(
        nodes,
        key=lambda row: row["critic_reliability"],
    )[:2]
    return prediction


def _report_markdown(value: dict[str, Any]) -> str:
    median = value.get("median_survival_months")
    median_text = (
        f"{median:.0f} months"
        if median is not None
        else "not reached within configured time bins"
    )
    return f"""# Evidence Survival Report: {value['patient_id']}

## Prediction

- Selection mode: {value['selection_mode']}
- Risk score: {value['risk']:.4f}
- 12-month survival: {value['survival_12m']:.1%}
- 36-month survival: {value['survival_36m']:.1%}
- 60-month survival: {value['survival_60m']:.1%}
- Discrete median survival: {median_text}
- Selected ROIs: {value['num_selected']}
- Split: {value['split']}

## Supporting Evidence

{_node_lines(value['supporting_evidence'])}

## Counter-Evidence

{_node_lines(value['counter_evidence'])}

## Uncertain Evidence

{_node_lines(value['uncertain_evidence'])}

## Prognosis Critic

{_critic_lines(value.get('prognosis_critic'))}

## Research Use Only

This output is not clinically validated. It must not be used for diagnosis,
treatment selection, or patient counseling.
"""


def _node_lines(nodes: list[dict[str, Any]]) -> str:
    if not nodes:
        return "- None identified."
    return "\n".join(
        (
            f"- **{node['roi_id']}** ({node['grid_id']}): "
            f"attention={node['attention']:.3f}, "
            f"risk contribution={node['risk_contribution']:.3f}, "
            f"critic reliability={node['critic_reliability']:.3f}. "
            f"{node['description']}"
        )
        for node in nodes
    )


def _critic_lines(value: dict[str, Any] | None) -> str:
    if not value:
        return "- No matching Prognosis Critic result."
    return "\n".join(
        [
            f"- Match: {value.get('match_type', 'stored')}",
            f"- Reward score: {float(value.get('reward_score', 0.0)):.3f}",
            f"- Decision: {value.get('decision', 'not_available')}",
            f"- Comment: {value.get('critic_comment', '')}",
        ]
    )


def _candidate_subsets(
    count: int,
    *,
    patient_id: str,
    samples: int,
    min_rois: int,
    max_rois: int,
    seed: int,
) -> dict[tuple[int, ...], str]:
    if count < 1:
        raise ValueError("Patient bag has no ROI.")
    subsets: dict[tuple[int, ...], str] = {
        tuple(range(count)): "full_evidence"
    }
    lower = min(max(1, min_rois), count)
    upper = min(max(max_rois, lower), count)
    rng = random.Random(f"{seed}:{patient_id}")
    attempts = 0
    while len(subsets) < samples + 1 and attempts < samples * 30:
        size = rng.randint(lower, upper)
        indices = tuple(sorted(rng.sample(range(count), size)))
        subsets.setdefault(indices, "sampled_subset")
        attempts += 1
    return subsets


def _metrics_by_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        split: evaluate_predictions(
            [row for row in rows if row["split"] == split]
        )
        for split in ("train", "val", "test")
    } | {"all": evaluate_predictions(rows)}


def _check_scientific_validity(
    checkpoint: dict[str, Any],
    allow_smoke: bool,
) -> None:
    validity = checkpoint.get(
        "scientific_validity",
        {"valid_for_scientific_use": False},
    )
    if not validity.get("valid_for_scientific_use", False) and not allow_smoke:
        raise ValueError(
            "Checkpoint uses smoke embeddings. Add "
            "--allow-smoke-embeddings only for pipeline debugging."
        )


def _embedding_progress(name: str):
    return lambda index, total, roi_id: print(
        f"[{index}/{total}] {name} {roi_id}",
        flush=True,
    )


def _path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


if __name__ == "__main__":
    main()
