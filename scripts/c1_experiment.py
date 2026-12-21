"""Reproducible TinyStories GPU experiment with per-run artifacts."""
import argparse
import hashlib
import json
import math
import platform
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.tinystories_dataset import PretokDataset, prepare
from src.data.tokenizer import Tokenizer
from src.models.components.transformer_net import TransformerModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/c1")
    parser.add_argument("--output", default="results/c1")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--train-stories", type=int, default=50000)
    parser.add_argument("--val-stories", type=int, default=2000)
    parser.add_argument("--test-stories", type=int, default=2000)
    parser.add_argument("--generation-prompts", type=int, default=50)
    parser.add_argument("--generation-tokens", type=int, default=64)
    parser.add_argument("--allow-cpu", action="store_true", help="smoke testing only")
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA GPU required; --allow-cpu is only for smoke tests")
    if args.width % 4 or min(args.steps, args.eval_every, args.eval_batches, args.generation_prompts) <= 0:
        raise ValueError("Invalid architecture or experiment limits")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()
    prepare(args.data, args.train_stories, args.val_stories, args.test_stories)
    tokenizer = Tokenizer()
    root = Path(args.output) / f"w{args.width}_l{args.layers}_s{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "config.json").exists():
        raise FileExistsError(f"Run directory already contains a run: {root}; choose another output directory")
    config = vars(args).copy()
    config.update(device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                  torch=torch.__version__, python=platform.python_version(),
                  tokenizer_sha256=hashlib.sha256(Path("src/data/tokenizer.model").read_bytes()).hexdigest())
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    shutil.copyfile(Path(args.data) / "manifest.json", root / "dataset_manifest.json")
    train = PretokDataset("train", args.seq_len, args.data)
    val = PretokDataset("val", args.seq_len, args.data)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator, drop_last=True)
    if not len(loader):
        raise ValueError("Train data is smaller than one batch")
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False)
    model = TransformerModel(tokenizer.n_words, args.width, 4, args.width * 4, args.layers, 0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    iterator = iter(loader)
    started = time.time()
    history = []
    for step in range(1, args.steps + 1):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)
        x, y = x.t().to(device), y.t().to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, tokenizer.n_words), y.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            total_loss, tokens = 0.0, 0
            with torch.no_grad():
                for i, (vx, vy) in enumerate(val_loader):
                    if i >= args.eval_batches:
                        break
                    vx, vy = vx.t().to(device), vy.t().to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        scores = model(vx)
                        vl = F.cross_entropy(scores.reshape(-1, tokenizer.n_words), vy.reshape(-1), reduction="sum")
                    total_loss += vl.item()
                    tokens += vy.numel()
            val_loss = total_loss / tokens
            row = dict(step=step, train_loss=loss.item(), val_loss=val_loss,
                       perplexity=math.exp(val_loss), elapsed_seconds=time.time() - started)
            history.append(row)
            with (root / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                            config=config, step=step), root / "checkpoint.pt")
    model.eval()
    records = []
    # Prefixes come from the held-out test token stream, identical for all configurations.
    test = PretokDataset("test", args.seq_len, args.data)
    for i in range(min(args.generation_prompts, len(test))):
        prompt = test[i][0][:16].tolist()
        ids = prompt[:]
        with torch.no_grad():
            for _ in range(args.generation_tokens):
                x = torch.tensor(ids[-args.seq_len:], device=device).view(-1, 1)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    next_id = model(x)[-1, 0].argmax().item()
                ids.append(next_id)
                if next_id == tokenizer.eos_id:
                    break
        continuation = ids[len(prompt):]
        bigrams = list(zip(continuation, continuation[1:]))
        records.append(dict(prompt_id=i, prompt=tokenizer.decode(prompt),
                            continuation=tokenizer.decode(continuation),
                            token_count=len(continuation),
                            distinct_1=len(set(continuation)) / max(1, len(continuation)),
                            distinct_2=len(set(bigrams)) / len(bigrams) if bigrams else None,
                            repetition_2=1 - len(set(bigrams)) / len(bigrams) if bigrams else None))
    (root / "generations.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = dict(**history[-1], seed=args.seed, width=args.width, layers=args.layers,
                   parameters=sum(p.numel() for p in model.parameters()),
                   distinct_1=float(np.mean([r["distinct_1"] for r in records])),
                   distinct_2=(float(np.mean([r["distinct_2"] for r in records if r["distinct_2"] is not None]))
                               if any(r["distinct_2"] is not None for r in records) else None),
                   repetition_2=(float(np.mean([r["repetition_2"] for r in records if r["repetition_2"] is not None]))
                                 if any(r["repetition_2"] is not None for r in records) else None),
                   peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                   total_seconds=time.time()-started, prompt_count=len(records))
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
