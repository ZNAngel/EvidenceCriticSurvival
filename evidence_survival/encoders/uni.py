from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

from evidence_survival.encoders.common import (
    deterministic_hash_embedding,
    save_embedding_cache,
)
from evidence_survival.utils import resolve_device


def extract_uni_embeddings(
    rows: list[dict],
    *,
    model_dir: str | Path,
    output_path: str | Path,
    index_path: str | Path,
    device: str = "auto",
    image_size: int = 224,
    batch_size: int = 1,
    backend: str = "uni",
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[Path, Path]:
    emit = progress or (lambda _index, _total, _roi_id: None)
    ids = [str(row["roi_id"]) for row in rows]
    if backend == "hash":
        embeddings = np.stack(
            [deterministic_hash_embedding(roi_id, 1536) for roi_id in ids]
        )
        return save_embedding_cache(
            embeddings,
            ids,
            output_path,
            index_path,
            {
                "encoder": "deterministic_hash_smoke_only",
                "dimension": 1536,
                "valid_for_scientific_use": False,
            },
        )
    torch_device = resolve_device(device)
    model = _load_uni_model(Path(model_dir), torch_device, image_size)
    batches = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        images = torch.stack(
            [_load_image(row["image_path"], image_size) for row in batch_rows]
        ).to(torch_device)
        with torch.inference_mode():
            features = model(images)
        batches.append(features.detach().float().cpu().numpy())
        for offset, row in enumerate(batch_rows, start=start + 1):
            emit(offset, len(rows), str(row["roi_id"]))
    embeddings = np.concatenate(batches, axis=0)
    return save_embedding_cache(
        embeddings,
        ids,
        output_path,
        index_path,
        {
            "encoder": "UNI2-h",
            "model_dir": str(Path(model_dir).resolve()),
            "dimension": int(embeddings.shape[1]),
            "device": str(torch_device),
            "valid_for_scientific_use": True,
        },
    )


def _load_uni_model(
    model_dir: Path,
    device: torch.device,
    image_size: int,
) -> torch.nn.Module:
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "UNI extraction requires timm. Install the project encoder extras "
            "or run: pip install timm torchvision."
        ) from exc
    kwargs = {
        "model_name": "vit_giant_patch14_224",
        "img_size": image_size,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": timm.layers.SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }
    model = timm.create_model(pretrained=False, **kwargs)
    checkpoint = torch.load(
        model_dir / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    model.requires_grad_(False)
    return model.to(device)


def _load_image(path: str | Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / std
