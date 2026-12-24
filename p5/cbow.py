"""Retrain P3/P4 Character CBOW on the frozen P1 development partition."""

import argparse
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from cbow.data.dataset import DATA, DocumentDataset, make_loader
from cbow.models.character import LocalCBOW, document_losses

from .run import digest, dump


def fit(seed, device, out):
    torch.set_num_threads(2)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        if torch.cuda.mem_get_info()[0] < 3 * 1024**3:
            raise RuntimeError(f"Insufficient memory on {device}")
    start = time.monotonic()
    val = DocumentDataset("val")
    alignment = json.loads((DATA / "alignment.json").read_bytes())
    if alignment["vocab_sha256"] != digest(DATA / "vocab.json"):
        raise ValueError("Vocabulary changed after alignment")
    cfg = dict(seed=seed, dim=64, radius=5, chunk=2048, batch=4, epochs=10,
               lr=.001, weight_decay=.0001)
    models, loaders, valid, optimizers = {}, {}, {}, {}
    for label, side in enumerate(("H", "G")):
        torch.manual_seed(seed)
        model = LocalCBOW(len(val.vocab), val.pad, cfg["dim"]).to(device)
        models[side] = model
        optimizers[side] = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                              weight_decay=cfg["weight_decay"])
        loaders[side] = make_loader("train", side, batch_size=cfg["batch"], seed=seed)
        indices = [i for i, row in enumerate(val.rows) if row["label"] == label]
        valid[side] = DataLoader(Subset(val, indices), batch_size=4, collate_fn=val.collate)
    best = math.inf
    history = []
    checkpoint = out / f"cbow-{seed}.pt"
    for epoch in range(1, cfg["epochs"] + 1):
        ce = {}
        for side, model in models.items():
            train = loaders[side]
            train.dataset.set_epoch(epoch - 1)
            opt = optimizers[side]
            model.train()
            for batch in train:
                opt.zero_grad(set_to_none=True)
                document_losses(model, batch, cfg["radius"], cfg["chunk"], backward=True)
                opt.step()
            model.eval()
            ce[side] = torch.cat([document_losses(model, b) for b in valid[side]]).mean().item()
        mean = sum(ce.values()) / 2
        if not math.isfinite(mean):
            raise ValueError("Nonfinite validation CE")
        if mean < best:
            best = mean
            torch.save(dict(epoch=epoch, val_ce=ce, mean_ce=mean, config=cfg, vocab=val.vocab,
                            split_sha256=alignment["split_sha256"],
                            weights={s: m.state_dict() for s, m in models.items()}), checkpoint)
        history.append(dict(epoch=epoch, ce=ce, seconds=round(time.monotonic()-start, 2)))
        print(seed, history[-1], flush=True)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    for side, model in models.items():
        model.load_state_dict(state["weights"][side])
    sha = digest(checkpoint)
    version = f"cbow-p1-seed{seed}-e{state['epoch']}-{sha[:12]}"
    with (out / f"scores-{seed}.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text_id", "language", "split", "L_H", "L_G", "s", "model_version"])
        for split in ("train", "val"):
            data = DocumentDataset(split)
            batches = DataLoader(data, batch_size=16, collate_fn=data.collate)
            offset = 0
            for batch in batches:
                h, g = [document_losses(models[k], batch).tolist() for k in ("H", "G")]
                for lh, lg in zip(h, g):
                    row = data.rows[offset]
                    writer.writerow([row["text_id"], row["language"], split, lh, lg, lh-lg, version])
                    offset += 1
            if offset != len(data):
                raise ValueError(f"Missing {split} scores")
    dump(out / f"train-{seed}.json", dict(model_version=version, checkpoint_sha256=sha,
         config=cfg, history=history, best_epoch=state["epoch"], torch=str(torch.__version__),
         seconds=round(time.monotonic()-start, 2)))
    print(version, "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cpu"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if len(args.devices) == 1:
        for seed in (42, 43, 44):
            fit(seed, args.devices[0], args.out)
    elif len(args.devices) == 3 and len(set(args.devices)) == 3:
        with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
            list(pool.map(fit, (42, 43, 44), args.devices, [args.out] * 3))
    else:
        parser.error("Specify one device or three distinct devices")
