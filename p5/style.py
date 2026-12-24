"""Document-local features. No vocabulary, language, generator or record identifiers."""

import math
import re
import unicodedata
from collections import Counter
from itertools import groupby


def _stats(out, name, lengths):
    n = max(1, len(lengths))
    mean = sum(lengths) / n
    sd = math.sqrt(sum((v-mean)**2 for v in lengths) / n)
    out[name + "_mean"] = mean
    out[name + "_cv"] = sd / max(1, mean)
    out[name + "_max_ratio"] = max(lengths, default=0) / max(1, mean)


def features(text):
    """NFC before measurement. Preserve whitespace and punctuation in the layout view."""
    text = unicodedata.normalize("NFC", text).strip()
    if not text:
        raise ValueError("Expected one non-empty passage")
    out = {}
    cats = [unicodedata.category(c) for c in text]
    n = len(text)
    punc = [i for i, cat in enumerate(cats) if cat[0] == "P"]
    symbols = Counter(text[i] for i in punc)
    out["punct_ratio"] = len(punc) / n
    out["punct_kinds"] = len(symbols)
    out["punct_dominance"] = max(symbols.values(), default=0) / max(1, len(punc))
    out["punct_pairs"] = sum(j == i + 1 for i, j in zip(punc, punc[1:])) / max(1, len(punc))
    _stats(out, "clause", [j-i for i, j in zip([-1]+punc, punc+[n])])
    out["uppercase_start"] = int(text[0].isupper())
    out["lowercase_start"] = int(text[0].islower())
    out["punct_start"] = int(cats[0][0] == "P")
    out["punct_end"] = int(cats[-1][0] == "P")
    out["ends_stop"] = int(text[-1] in ".。！？!?؟")
    out["ends_pause"] = int(text[-1] in ",，、;；:：،؛")
    for name, prefix in (("upper","Lu"), ("digit","N"), ("mark","M"), ("symbol","S")):
        out[name + "_rate"] = sum(c.startswith(prefix) for c in cats) / n
    out["whitespace"] = sum(c.isspace() for c in text) / n
    out["repeated_space"] = len(re.findall(r"\s{2,}", text)) / n
    out["newlines"] = text.count("\n") / n
    out["blank_lines"] = len(re.findall(r"\n[^\S\n]*\n", text)) / n
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    _stats(out, "line", list(map(len, lines)))
    for name, index in [("begin", 0), ("end", -1)]:
        out["line_" + name + "_diversity"] = len({s[index] for s in lines}) / len(lines)
    _stats(out, "word", list(map(len, text.split())))
    # A relative repetition profile can be computed even with a completely new script.
    seq = "".join(c for c, cat in zip(text, cats) if cat[0] in "LMN").lower()
    size = max(len(seq), 1)
    out["adjacent_repeat"] = sum(a == b for a,b in zip(seq, seq[1:])) / size
    out["longest_run"] = max((len(list(g)) for _, g in groupby(seq)), default=0)
    for k in (1, 2, 3, 5, 8):
        counts = Counter(seq[i:i+k] for i in range(len(seq)-k+1))
        total = max(1, len(seq)-k+1)
        out[f"repeat_{k}"] = 1 - len(counts) / total
        out[f"top_{k}"] = max(counts.values(), default=0) / total
        out[f"collision_{k}"] = sum(v*(v-1) for v in counts.values()) / max(1, total*(total-1))
    return out


def tree_score(model, vector):
    score = model["intercept"]
    for nodes in model["trees"]:
        node = nodes[0]
        while len(node) > 1:
            feature, threshold, left, right = node
            node = nodes[left if vector[feature] <= threshold else right]
        score += node[0]
    return score


class StyleDetector:
    """Portable classifier. Inference depends only on the current passage."""
    def __init__(self, path):
        import json
        self.state = json.loads(path.read_bytes())
        if self.state["schema"] != "p5-style-v1":
            raise ValueError("Unknown style model")

    def one(self, text):
        x = features(text)
        z = tree_score(self.state, [x[key] for key in self.state["features"]])
        p = 1 / (1 + math.exp(-z))
        return dict(p_s=p, label=int(z > self.state["threshold"]), score=z,
                    exp_id=self.state["exp_id"], config_version=self.state["schema"])
