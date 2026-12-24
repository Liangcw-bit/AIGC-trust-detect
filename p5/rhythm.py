"""Relative repetition and local variation, independent of character identities."""
from collections import Counter, defaultdict
import math
import unicodedata


def _ratio(a, b):
    return a / b if b else 0.


def rhythm(text):
    text = unicodedata.normalize("NFC", text).strip().lower()
    # Strip combining marks consistently, even for precomposed letters.
    letters = "".join(c for c in unicodedata.normalize("NFD", text) if c.isalpha())
    out = {}
    for k in (1, 2, 4):
        positions = defaultdict(list)
        for i in range(len(letters) - k + 1):
            positions[letters[i:i+k]].append(i)
        n = max(1, len(letters) - k + 1)
        # Fraction of repeats concentrated in one region vs spread across the passage.
        repeat = near = far = halves = expected = total_pairs = 0
        gaps = []
        for ids in positions.values():
            count = len(ids)
            if count < 2:
                continue
            repeat += count - 1
            total_pairs += count * (count-1)
            halves += int(ids[0] < n/2 <= ids[-1])
            expected += 1 - 2**(1-count)
            for a,b in zip(ids, ids[1:]):
                near += b-a <= n/16
                far += b-a > n/3
                gaps.append((b-a)*(count+1)/n)
        out[f"near{k}"] = _ratio(near, repeat)
        out[f"far{k}"] = _ratio(far, repeat)
        out[f"spread{k}"] = _ratio(halves, expected)
        out[f"gap{k}"] = _ratio(sum(gaps), repeat)
        out[f"gap_short{k}"] = _ratio(sum(g < .25 for g in gaps), repeat)
        out[f"gap_long{k}"] = _ratio(sum(g > 2 for g in gaps), repeat)
        out[f"pairs{k}"] = _ratio(total_pairs, repeat)
        # Diversity at a fixed number of equal-sized blocks within the passage.
        blocks = [letters[j*n//8:(j+1)*n//8] for j in range(8)]
        types = [len({s[i:i+k] for i in range(len(s)-k+1)}) for s in blocks]
        mean = sum(types)/8
        out[f"diversity_cv{k}"] = math.sqrt(sum((x-mean)**2 for x in types)/8) / max(1, mean)
        out[f"diversity_range{k}"] = _ratio(max(types)-min(types), max(types))
    # Compare exact long phrase repetition with shorter matches on the same text.
    last = None
    for k in (1,2,3,4,5,6,8,10,12):
        counts = Counter(letters[i:i+k] for i in range(len(letters)-k+1))
        repeated = max(0,len(letters)-k+1-len(counts))
        if last is not None:
            out[f"continuation{k}"] = _ratio(repeated, last)
        last = repeated
    return out
