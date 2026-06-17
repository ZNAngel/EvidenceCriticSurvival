from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from evidence_survival.encoders.common import (
    deterministic_hash_embedding,
    save_embedding_cache,
)
from evidence_survival.utils import resolve_device


def extract_qwen_embeddings(
    rows: list[dict],
    *,
    model_dir: str | Path,
    output_path: str | Path,
    index_path: str | Path,
    instruction: str,
    device: str = "auto",
    max_length: int = 512,
    batch_size: int = 2,
    backend: str = "qwen",
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[Path, Path]:
    emit = progress or (lambda _index, _total, _roi_id: None)
    ids = [str(row["roi_id"]) for row in rows]
    texts = [_evidence_text(row, instruction) for row in rows]
    if backend == "hash":
        embeddings = np.stack(
            [deterministic_hash_embedding(text, 1024) for text in texts]
        )
        return save_embedding_cache(
            embeddings,
            ids,
            output_path,
            index_path,
            {
                "encoder": "deterministic_hash_smoke_only",
                "dimension": 1024,
                "valid_for_scientific_use": False,
            },
        )
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Qwen extraction requires transformers>=4.51.3."
        ) from exc
    torch_device = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        padding_side="left",
    )
    model = AutoModel.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.float32 if torch_device.type == "cpu" else "auto",
    ).to(torch_device)
    model.eval()
    model.requires_grad_(False)
    batches = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(torch_device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded)
            pooled = _last_token_pool(
                output.last_hidden_state,
                encoded["attention_mask"],
            )
            pooled = F.normalize(pooled, p=2, dim=1)
        batches.append(pooled.float().cpu().numpy())
        for offset, row in enumerate(
            rows[start : start + batch_size],
            start=start + 1,
        ):
            emit(offset, len(rows), str(row["roi_id"]))
    embeddings = np.concatenate(batches, axis=0)
    return save_embedding_cache(
        embeddings,
        ids,
        output_path,
        index_path,
        {
            "encoder": "Qwen3-Embedding-0.6B",
            "model_dir": str(Path(model_dir).resolve()),
            "dimension": int(embeddings.shape[1]),
            "device": str(torch_device),
            "max_length": max_length,
            "valid_for_scientific_use": True,
        },
    )


def _last_token_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    if bool(attention_mask[:, -1].sum() == attention_mask.shape[0]):
        return hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    return hidden_states[
        torch.arange(hidden_states.shape[0], device=hidden_states.device),
        sequence_lengths,
    ]


def _evidence_text(row: dict, instruction: str) -> str:
    morphology = ", ".join(
        f"{name}={float(row.get(name, 0.0)):.2f}"
        for name in (
            "tumor_score",
            "diagnostic_value",
            "necrosis_score",
            "poor_differentiation_score",
            "lymphocyte_infiltration_score",
            "intestinal_type_score",
            "diffuse_type_score",
            "signet_ring_cell_score",
            "artifact_score",
            "uncertainty",
        )
    )
    return (
        f"Instruct: {instruction}\n"
        f"ROI description: {row.get('description', '')}\n"
        f"Selection reason: {row.get('selection_reason', '')}\n"
        f"Structured morphology: {morphology}"
    )
