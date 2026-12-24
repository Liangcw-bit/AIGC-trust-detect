"""字符级文档加载与全位置窗口。直接运行只检查数据，不训练模型。"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

DATA = Path(__file__).resolve().parents[2] / "data/processed"


class DocumentDataset(Dataset):
    """每项对应一篇完整文档。验证和留出集始终保留所有类别与版本。"""

    def __init__(self, split="train", source="all", seed=42):
        if split not in ("train", "val", "test") or source not in ("all", "H", "G", "G-all"):
            raise ValueError("请检查 split 和 source")
        if split != "train" and source != "all":
            raise ValueError("验证和留出集请使用 all")
        self.vocab = json.loads((DATA / "vocab.json").read_text(encoding="utf8"))
        self.pad = self.vocab["<PAD>"]
        self.unk = self.vocab["<UNK>"]
        self.source = source
        self.rows = []
        groups = defaultdict(list)
        with (DATA / f"{split}.jsonl").open(encoding="utf8") as file:
            for line in file:
                row = json.loads(line)
                if source == "H" and row["label"] != 0:
                    continue
                if source.startswith("G") and row["label"] != 1:
                    continue
                groups[row["group_id"]].append(len(self.rows))
                self.rows.append(row)
        self.groups = list(groups.values())
        rng = random.Random(seed)
        for indices in self.groups:
            rng.shuffle(indices)
        self.set_epoch(0)

    def set_epoch(self, epoch):
        # 每组固定洗牌一次，逐轮取下一篇。每轮创建迭代器之前调用。
        if self.source == "G":
            self.indices = [group[epoch % len(group)] for group in self.groups]
        else:
            self.indices = range(len(self.rows))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.rows[self.indices[index]]
        text = row["text"]
        ids = torch.tensor([self.vocab.get(ch, self.unk) for ch in text], dtype=torch.long)
        # 空格与未知字仍可提供上下文，只有真实、已知的非空白字符参与预测。
        valid = ids.ne(self.unk) & ids.ne(self.vocab[" "]) & ids.ne(self.pad)
        if len(text) < 2:
            valid.zero_()
        return ids, valid, row

    def collate(self, samples):
        ids, valid, rows = zip(*samples)
        return {
            "ids": pad_sequence(ids, batch_first=True, padding_value=self.pad),
            "valid": pad_sequence(valid, batch_first=True, padding_value=False),
            "lengths": torch.tensor([len(x) for x in ids]),
            "labels": torch.tensor([r["label"] for r in rows]),
            "languages": [r["language"] for r in rows],
            "groups": [r["group_id"] for r in rows],
        }


def make_loader(split="train", source="all", epoch=0, batch_size=4, seed=42):
    # batch_size 是文档数。位置分块由下方函数独立控制。
    data = DocumentDataset(split, source, seed)
    data.set_epoch(epoch)
    return DataLoader(data, batch_size=batch_size, shuffle=split == "train",
                      generator=torch.Generator().manual_seed(seed + epoch),
                      collate_fn=data.collate, num_workers=0)


def position_chunks(batch, pad, radius=5, chunk_size=2048):
    """按文档索引和中心下标取左右窗口；只分割目标位置，窗口可跨块。"""
    if radius < 1 or chunk_size < 1:
        raise ValueError("窗口半径和分块大小必须为正")
    ids = batch["ids"]
    padded = torch.nn.functional.pad(ids, (radius, radius), value=pad)
    windows = padded.unfold(1, 2 * radius + 1, 1)
    positions = batch["valid"].nonzero()
    for start in range(0, len(positions), chunk_size):
        doc, pos = positions[start:start + chunk_size].unbind(1)
        window = windows[doc, pos]
        # 两侧均按原文顺序排列。平均池化时按 != pad 的数量归一化。
        yield {"doc": doc, "pos": pos, "left": window[:, :radius],
               "right": window[:, radius + 1:], "target": ids[doc, pos]}


def check():
    # 人工短例覆盖首尾、跨分块上下文、内部空白和不同文档之间的边界。
    sample = {"ids": torch.tensor([[3, 4, 2, 5], [6, 7, 0, 0]]),
              "valid": torch.tensor([[True, True, False, True], [True, True, False, False]])}
    chunks = list(position_chunks(sample, 0, 2, 2))
    assert torch.cat([c["left"] for c in chunks]).tolist() == [[0,0],[0,3],[4,2],[0,0],[0,6]]
    assert torch.cat([c["right"] for c in chunks]).tolist() == [[4,2],[2,5],[0,0],[7,0],[0,0]]
    assert torch.cat([c["target"] for c in chunks]).tolist() == [3,4,5,6,7]
    human = DocumentDataset(source="H")
    generated = DocumentDataset(source="G")
    assert len(human) == len(generated) == 2800
    assert {r["group_id"] for r in human.rows} == {r["group_id"] for r in generated.rows}
    visited = set()
    for epoch in range(5):
        generated.set_epoch(epoch)
        visited.update(generated.indices)
    assert len(visited) == len(generated.rows) == 14000
    for split, expected in [("train", 16800), ("val", 3600), ("test", 3600)]:
        data = DocumentDataset(split)
        assert len(data) == expected
        print(split, len(data), "documents")
    loader = make_loader("val", batch_size=2)
    batch = next(iter(loader))
    for i, row in enumerate(loader.dataset.rows[:2]):
        text = row["text"]
        assert batch["labels"][i].item() == row["label"]
        assert batch["lengths"][i].item() == len(text)
        expected = [ch in loader.dataset.vocab and not ch.isspace() for ch in text]
        assert batch["valid"][i, :len(text)].tolist() == expected
        assert not batch["valid"][i, len(text):].any()
    print("PASS: boundaries, target exclusion, 5-epoch rotation, split sizes, DataLoader")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", choices=["all", "H", "G", "G-all"], default="all")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--epoch", type=int, default=0)
    args = parser.parse_args()
    if args.check:
        check()
    else:
        loader = make_loader(args.split, args.source, args.epoch)
        print("documents:", len(loader.dataset), "vocabulary:", len(loader.dataset.vocab))
        print("first document length:", len(loader.dataset[0][0]))
