"""Finite, reproducible TinyStories token blocks for Lightning and scripts."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.tokenizer import Tokenizer


DATASET_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"


def prepare(data_dir, train_stories=50000, val_stories=2000, test_stories=2000):
    """Stream pinned dataset into distinct train, validation and test token files."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / f"{name}.bin" for name in ("train", "val", "test")]
    manifest = root / "manifest.json"
    import hashlib
    import json

    if manifest.exists() and all(path.exists() for path in paths):
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        wanted = dict(train=train_stories, val=val_stories, test=test_stories)
        if (previous.get("revision") == DATASET_REVISION and
                all(previous["splits"][name]["stories"] == count for name, count in wanted.items())):
            for name, path in zip(("train", "val", "test"), paths):
                digest = hashlib.sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != previous["splits"][name]["sha256"]:
                    raise ValueError(f"Dataset checksum mismatch: {path}")
            return
        raise ValueError("Existing data manifest differs from requested dataset; use a new data directory")
    from datasets import load_dataset

    tokenizer = Tokenizer()
    if tokenizer.n_words > 65536:
        raise ValueError("uint16 encoding cannot represent this vocabulary")
    entries = {}
    sources = [("train", "train", train_stories, 0),
               ("val", "validation", val_stories, 0),
               ("test", "validation", test_stories, val_stories)]
    for name, source, count, skip in sources:
        stream = load_dataset("roneneldan/TinyStories", revision=DATASET_REVISION,
                              split=source, streaming=True).skip(skip).take(count)
        path = root / f"{name}.bin"
        digest = hashlib.sha256()
        stories = 0
        with path.open("wb") as f:
            for row in stream:
                tokens = np.asarray(tokenizer.encode(row["text"].strip(), bos=True, eos=True), dtype="<u2")
                data = tokens.tobytes()
                f.write(data)
                digest.update(data)
                stories += 1
        if stories != count:
            raise RuntimeError(f"Expected {count} stories in {name}, received {stories}")
        entries[name] = {"stories": stories, "tokens": path.stat().st_size // 2, "sha256": digest.hexdigest()}
    manifest.write_text(json.dumps({"dataset": "roneneldan/TinyStories", "revision": DATASET_REVISION,
                                    "tokenizer_vocab": tokenizer.n_words, "splits": entries}, indent=2), encoding="utf-8")


class PretokDataset(Dataset):
    """Non-overlapping blocks, disjoint across splits and naturally sharded by DataLoader."""
    def __init__(self, split, max_seq_len, data_dir="data"):
        self.path = Path(data_dir) / f"{split}.bin"
        self.max_seq_len = max_seq_len
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.data = np.memmap(self.path, dtype="<u2", mode="r")
        self.length = (len(self.data) - 1) // max_seq_len
        if self.length < 1:
            raise ValueError(f"Not enough tokens in {self.path}")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        start = index * self.max_seq_len
        chunk = torch.from_numpy(self.data[start:start + self.max_seq_len + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]
