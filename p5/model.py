"""Lightweight student on frozen B0 scores. Only training requires PyTorch."""

import math
from dataclasses import asdict, dataclass
from itertools import groupby

from .data import Sample, Target


def _features(L_H, L_G):
    if not all(math.isfinite(x) and x >= 0 for x in (L_H, L_G)):
        raise ValueError("expected nonnegative finite B0 losses")
    return [L_H, L_G, L_H - L_G]


@dataclass
class Student:
    languages: list[str]
    mean: list[float]
    scale: list[float]
    hidden: list[list[float]]
    hidden_bias: list[float]
    out: list[float]
    out_bias: float

    def __post_init__(self):
        if (not self.languages or len(self.languages) != len(set(self.languages))
                or len(self.mean) != 3 or len(self.scale) != 3 or min(self.scale) <= 0
                or not self.out or len(self.hidden) != len(self.hidden_bias)
                or len(self.out) != len(self.hidden)
                or any(len(w) != 3 + len(self.languages) for w in self.hidden)):
            raise ValueError("invalid student dimensions or scales")
        vectors = [self.mean, self.scale, *self.hidden, self.hidden_bias, self.out, [self.out_bias]]
        if any(not math.isfinite(v) for row in vectors for v in row):
            raise ValueError("nonfinite student weight")

    def to_dict(self) -> dict:
        return {"schema": "p5-kdl-v1", **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "Student":
        data = dict(d)
        if data.pop("schema", None) != "p5-kdl-v1":
            raise ValueError("unknown student schema")
        return cls(**data)

    def predict(self, language: str, L_H: float, L_G: float) -> float:
        """Return p(generated) for one passage. Caller must route disabled languages to B0."""
        if language not in self.languages:
            raise ValueError(f"student disabled for {language}, use B0")
        x = [(v - m) / s for v, m, s in zip(_features(L_H, L_G), self.mean, self.scale)]
        x.extend(float(lang == language) for lang in self.languages)
        z = self.out_bias
        for row, bias, weight in zip(self.hidden, self.hidden_bias, self.out):
            # Fixed order even on Python 3.12+, where sum() uses compensated sums.
            dot = 0.0
            for w, v in zip(row, x):
                dot += w * v
            z += weight * max(0.0, bias + dot)
        t = math.exp(-abs(z))
        return (1 if z >= 0 else t) / (1 + t)


def _weight(agreement, confidence):
    if confidence == "downweight" and agreement <= 0.6:
        return 0.5
    if confidence == "high" and agreement < 0.8:
        return 0.0
    return 1.0


def train(samples: dict[str, Sample], scores: dict[str, tuple[float, float]],
          targets: dict[str, Target], languages: set[str], *, seed: int,
          kd_weight: float, confidence: str, rank_weight: float = 0.,
          epochs: int = 60, lr: float = 0.01) -> Student:
    """Train on unique gated train IDs. Confidence weighting affects only the KD term."""
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    if (confidence not in {"all", "downweight", "high"} or epochs < 1 or lr <= 0
            or not all(math.isfinite(v) and v >= 0 for v in (lr, kd_weight, rank_weight))):
        raise ValueError("invalid student training configuration")
    langs = sorted(languages)
    rows = sorted((s for s in samples.values() if s.split == "train" and s.language in languages),
                  key=lambda s: (s.group, s.label, s.id))
    if not langs or {s.language for s in rows} != languages:
        raise ValueError("missing enabled training language")
    if rank_weight:
        for _, group in groupby(rows, key=lambda s: s.group):
            members = list(group)
            if ([s.label for s in members] != [0, 1, 1, 1, 1, 1]
                    or len({s.language for s in members}) != 1):
                raise ValueError("ranking requires one human and five generated texts per group")

    numeric = torch.tensor([_features(*scores[s.id]) for s in rows], dtype=torch.float64)
    mean = numeric.mean(0)
    scale = numeric.std(0, unbiased=False).clamp_min(1e-8)
    onehot = torch.tensor([[s.language == lang for lang in langs] for s in rows])
    x = torch.cat(((numeric - mean) / scale, onehot), dim=1)
    y = torch.tensor([s.label for s in rows], dtype=x.dtype)
    if kd_weight:
        if targets.keys() != {s.id for s in rows}:
            raise ValueError("teacher targets must cover exactly the enabled train IDs")
        soft = torch.tensor([targets[s.id].prob for s in rows], dtype=x.dtype)
        weights = torch.tensor([_weight(targets[s.id].agreement, confidence) for s in rows],
                               dtype=x.dtype)
        if weights.sum() == 0:
            raise ValueError("no eligible soft targets")
        weights /= weights.sum()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        hidden = torch.nn.Linear(x.shape[1], 16, dtype=x.dtype)
        out = torch.nn.Linear(16, 1, dtype=x.dtype)
    opt = torch.optim.Adam([*hidden.parameters(), *out.parameters()], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        z = out(hidden(x).relu()).flatten()
        loss = bce(z, y)
        if kd_weight:
            loss = loss + kd_weight * weights.dot(bce(z, soft, reduction="none"))
        if rank_weight:
            # Sorted by group then label. Each HWT contributes once to each BCE above.
            groups = z.view(-1, 6)
            hinge = (1.0 + groups[:, :1] - groups[:, 1:]).relu().mean()
            loss = loss + rank_weight * hinge
        loss.backward()
        opt.step()

    return Student(langs, mean.tolist(), scale.tolist(), hidden.weight.tolist(),
                   hidden.bias.tolist(), out.weight[0].tolist(), out.bias.item())
