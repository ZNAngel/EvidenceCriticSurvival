from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np

from evidence_survival.utils import save_json


def save_embedding_cache(
    embeddings: np.ndarray,
    ids: Iterable[str],
    output_path: str | Path,
    index_path: str | Path,
    metadata: dict,
) -> tuple[Path, Path]:
    output = Path(output_path)
    index = Path(index_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, np.asarray(embeddings, dtype=np.float32))
    id_list = [str(value) for value in ids]
    save_json(
        index,
        {
            "ids": id_list,
            "id_to_row": {value: row for row, value in enumerate(id_list)},
            "shape": list(embeddings.shape),
            "metadata": metadata,
        },
    )
    return output, index


def deterministic_hash_embedding(value: str, dimension: int) -> np.ndarray:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    vector = np.random.default_rng(seed).standard_normal(dimension)
    vector /= max(np.linalg.norm(vector), 1e-8)
    return vector.astype(np.float32)
