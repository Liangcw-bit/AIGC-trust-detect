"""Optional local TwinCharLM scores for integration before P3/P4 handoff."""

import argparse
import csv
import hashlib
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import load_split


def encode(text, vocab):
    # P1 excludes spaces. Keep their position as UNK in context, never as targets.
    ids = np.fromiter((vocab.get(c, 1) for c in text), dtype=np.int32)
    centers = np.flatnonzero(ids > 1)
    if not len(centers):
        raise ValueError("No predictable character in development text")
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(ids, 5), 11)
    # Last column is the prediction target, never part of the context.
    return windows[centers][:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 5]].copy()


def corpus(root, samples, vocab):
    texts = {}
    with (root / "data/texts.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads, f):
            key = row["text_id"]
            if key not in samples:
                continue
            s = samples[key]
            if (key in texts or hashlib.sha256(row["text"].encode()).hexdigest() != key
                    or (row["split"], row["group_id"], row["language"], row["y_true"])
                    != (s.split, s.group, s.language, s.label)):
                raise ValueError(f"Misaligned text {key}")
            texts[key] = encode(row["text"], vocab)
    windows = [texts[key] for key in samples]
    lengths = np.array(list(map(len, windows)))
    return torch.from_numpy(np.concatenate(windows)), lengths


def positions(samples, lengths, rng):
    """Match both sides by language. Sample G texts uniformly, then centers."""
    groups = {}
    human, generated = [], []
    for i, s in enumerate(samples.values()):
        if s.split == "train":
            groups.setdefault(s.language, [[], []])[s.label].append(i)
    starts = lengths.cumsum() - lengths
    for h, g in groups.values():
        picked = [starts[i] + rng.choice(lengths[i], min(128, lengths[i]), replace=False)
                  for i in h]
        human.extend(picked)
        docs = rng.choice(g, sum(map(len, picked)))
        generated.append(starts[docs] + rng.integers(lengths[docs]))
    return [rng.permutation(np.concatenate(side)) for side in (human, generated)]


class CharLM(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 128, padding_idx=0)
        self.output = nn.Linear(128, size)

    def forward(self, rows):
        context = rows[:, :-1]
        count = context.ne(0).sum(1, keepdim=True).clamp_min(1)
        hidden = self.embedding(context).sum(1) / count
        return F.cross_entropy(self.output(hidden), rows[:, -1].long(), reduction="none")


@torch.no_grad()
def losses(model, windows):
    return torch.cat([model(batch) for batch in windows.split(2048)]).cpu().numpy()


class ReferenceScorer:
    """Load a local reference checkpoint once. Accept only one passage per call."""

    def __init__(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.version = state["version"]
        self.vocab = state["vocab"]
        self.models = []
        for weights in state["models"]:
            model = CharLM(len(self.vocab))
            model.load_state_dict(weights)
            self.models.append(model.eval())

    def one(self, text):
        whitespace = "\t\n\v\f\r \u00a0\u1680\u2028\u2029\u202f\u205f\u3000\ufeff"
        whitespace += "".join(map(chr, range(0x2000, 0x200b)))
        text = unicodedata.normalize("NFC", text).strip(whitespace)
        if not any(self.vocab.get(c, 1) > 1 for c in text):
            return None  # No B0 scores, skip student and use the constant fallback.
        windows = torch.from_numpy(encode(text, self.vocab))
        return tuple(float(losses(m, windows).mean(dtype=np.float64)) for m in self.models)


def fit(seed, samples, windows, lengths, vocab, out, epochs):
    device = windows.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    models = [CharLM(len(vocab)).to(device) for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    optimizers = [torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.0001) for m in models]
    starts = lengths.cumsum() - lengths
    # Fixed, evenly spaced validation centers, only for selecting the joint epoch.
    val = [[], []]
    for i, s in enumerate(samples.values()):
        if s.split == "val":
            val[s.label].append(starts[i] + np.linspace(0, lengths[i]-1, min(lengths[i], 128), dtype=int))
    val = [windows[torch.as_tensor(np.concatenate(v), device=device)] for v in val]
    history = []
    best = float("inf")
    checkpoint = out / f"twin-{seed}.pt"
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        indices = positions(samples, lengths, rng)
        ce = []
        for model, opt, idx, valid in zip(models, optimizers, indices, val):
            rows = windows[torch.as_tensor(idx, device=device)]
            for batch in rows.split(512):
                opt.zero_grad(set_to_none=True)
                model(batch).mean().backward()
                opt.step()
            ce.append(float(losses(model, valid).mean()))
        if sum(ce) < best:
            best = sum(ce)
            version = f"p5-ref-v1-seed{seed}-epoch{epoch}"
            torch.save(dict(version=version, vocab=vocab, models=[m.state_dict() for m in models]), checkpoint)
        log = dict(epoch=epoch, val_ce=ce, targets_per_side=len(indices[0]),
                   seconds=round(time.monotonic() - start, 3),
                   peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
        history.append(log)
        print(seed, log, flush=True)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    scores = []
    for model, weights in zip(models, state["models"]):
        model.load_state_dict(weights)
        scores.append(np.add.reduceat(losses(model, windows), starts, dtype=np.float64) / lengths)
    (out / f"history-{seed}.json").write_text(json.dumps(history, indent=2))
    with (out / f"scores-{seed}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text_id", "language", "split", "L_H", "L_G", "s", "model_version"])
        for s, h, g in zip(samples.values(), *scores):
            writer.writerow([s.id, s.language, s.split, h, g, h - g, state["version"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/p1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.device.startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(args.device)
        if free < 2 * 1024**3:
            raise RuntimeError("Not enough free GPU memory for reference scoring")
    reports = args.root / "p1/reports"
    samples = load_split(reports / "split.json")
    vocab = json.loads((reports / "reference_vocab.json").read_bytes())
    windows, lengths = corpus(args.root, samples, vocab)
    windows = windows.to(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in args.seeds:
        fit(seed, samples, windows, lengths, vocab, args.out, args.epochs)


if __name__ == "__main__":
    main()
