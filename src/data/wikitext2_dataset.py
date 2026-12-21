"""Deterministic WikiText-2 token blocks using the project SentencePiece model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.tokenizer import Tokenizer


DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(data_dir: str | Path, max_lines: int | None = None) -> None:
    """Download, tokenize and checksum the three official WikiText-2 splits.

    Empty markup lines are skipped. Each remaining line is framed with BOS/EOS
    so that the same pre-tokenized block loader used for TinyStories applies.
    ``max_lines`` is an optional deterministic budget for smoke tests only.
    """
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths = {name: root / f"{name}.bin" for name in ("train", "val", "test")}
    manifest_path = root / "manifest.json"
    tokenizer = Tokenizer()
    if tokenizer.n_words > 65536:
        raise ValueError("uint16 encoding cannot represent this vocabulary")

    if manifest_path.exists() and all(path.exists() for path in paths.values()):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("dataset") == DATASET_NAME and
                manifest.get("config") == DATASET_CONFIG and
                manifest.get("max_lines") == max_lines and
                all(_sha256(paths[name]) == manifest["splits"][name]["sha256"]
                    for name in paths)):
            return
        raise ValueError("Existing WikiText manifest differs; choose a new data directory")

    from datasets import load_dataset

    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    split_map = {"train": "train", "val": "validation", "test": "test"}
    entries: dict[str, dict] = {}
    for name, source in split_map.items():
        path = paths[name]
        rows = 0
        with path.open("wb") as fh:
            for row in dataset[source]:
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                if max_lines is not None and rows >= max_lines:
                    break
                tokens = np.asarray(tokenizer.encode(text, bos=True, eos=True), dtype="<u2")
                fh.write(tokens.tobytes())
                rows += 1
        entries[name] = {
            "nonempty_lines": rows,
            "tokens": path.stat().st_size // 2,
            "sha256": _sha256(path),
        }
    manifest = {
        "dataset": DATASET_NAME,
        "config": DATASET_CONFIG,
        "revision": "dataset-builder-current-at-run",
        "tokenizer_vocab": tokenizer.n_words,
        "max_lines": max_lines,
        "splits": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class PretokDataset(Dataset):
    """Non-overlapping next-token blocks backed by a memory mapped file."""

    def __init__(self, split: str, max_seq_len: int, data_dir: str | Path):
        self.path = Path(data_dir) / f"{split}.bin"
        self.max_seq_len = max_seq_len
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.data = np.memmap(self.path, dtype="<u2", mode="r")
        self.length = (len(self.data) - 1) // max_seq_len
        if self.length < 1:
            raise ValueError(f"Not enough tokens in {self.path}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        start = index * self.max_seq_len
        chunk = torch.from_numpy(self.data[start:start + self.max_seq_len + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]
