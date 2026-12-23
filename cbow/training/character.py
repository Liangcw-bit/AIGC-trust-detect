"""默认双模型训练。仅加载 train 和 val，输出到一个新目录。"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from cbow.data.dataset import make_loader
from cbow.models.character import LocalCBOW, document_losses


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    config = dict(seed=42, dim=64, radius=5, chunk=2048, batch=4, epochs=10,
                  lr=0.001, weight_decay=0.0001, torch=torch.__version__, cuda=torch.version.cuda)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    val = make_loader("val").dataset
    models, optimizers, loaders, valid = {}, {}, {}, {}
    for label, source in enumerate(("H", "G")):
        # 重置种子让两个模型从完全相同的参数开始，各自独立更新。
        torch.manual_seed(config["seed"])
        model = LocalCBOW(len(val.vocab), val.pad, config["dim"]).cuda()
        models[source] = model
        optimizers[source] = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                               weight_decay=config["weight_decay"])
        loaders[source] = make_loader("train", source, batch_size=config["batch"], seed=config["seed"])
        # 每轮只在本类验证文档上计算语言模型损失，两个类别等权选轮次。
        indices = [i for i, row in enumerate(val.rows) if row["label"] == label]
        valid[source] = DataLoader(Subset(val, indices), batch_size=4, collate_fn=val.collate)

    def log(message):
        line = f"{time.monotonic()-start:.1f}s {message}"
        print(line, flush=True)
        with (out / "train.log").open("a") as file:
            print(line, file=file)

    best = math.inf
    for epoch in range(1, config["epochs"] + 1):
        metrics = {}
        for source, model in models.items():
            loader = loaders[source]
            loader.dataset.set_epoch(epoch - 1)
            opt = optimizers[source]
            model.train()
            total = 0.
            torch.cuda.reset_peak_memory_stats()
            for step, batch in enumerate(loader, 1):
                opt.zero_grad(set_to_none=True)
                loss = document_losses(model, batch, config["radius"], config["chunk"], backward=True)
                total += loss.sum().item()
                if not math.isfinite(total):
                    raise ValueError("训练损失异常")
                opt.step()
                if step % 100 == 0:
                    log(f"epoch={epoch} {source} step={step}/{len(loader)} loss={total/(step*4):.5f}")
            model.eval()
            values = torch.cat([document_losses(model, b) for b in valid[source]])
            ce = values.mean().item()
            if not math.isfinite(ce):
                raise ValueError("验证损失异常")
            metrics[source] = ce
            peak = torch.cuda.max_memory_allocated() / 2**20
            log(f"epoch={epoch} {source} val_ce={ce:.6f} peak_MiB={peak:.1f}")
        mean = sum(metrics.values()) / 2
        # 两套权重保存在同一个文件，防止不同轮次混用。先写临时文件再替换。
        state = dict(epoch=epoch, val_ce=metrics, mean_ce=mean, config=config, vocab=val.vocab,
                     weights={s: m.state_dict() for s, m in models.items()})
        for name in (["last", "best"] if mean < best else ["last"]):
            tmp = out / (name + ".tmp")
            torch.save(state, tmp)
            tmp.replace(out / (name + ".pt"))
        best = min(mean, best)
        log(f"epoch={epoch} mean_ce={mean:.6f} best_ce={best:.6f}")
    log("DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/default42"))
    run(parser.parse_args().out)
