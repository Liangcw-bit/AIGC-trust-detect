"""Offline format rehearsal with validation predictions for P7."""

import json
from collections.abc import Iterable
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def pack(predictions: Iterable[dict], expected_ids: Iterable[str], path: Path) -> None:
    rows, ids = list(predictions), list(expected_ids)
    if not ids or len(rows) != len(ids):
        raise ValueError("Expected one prediction per validation ID")
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique, nonempty string IDs")
    for index, (row, key) in enumerate(zip(rows, ids)):
        if (not isinstance(row, dict) or row.keys() != {"id", "label"} or row["id"] != key
                or type(row["label"]) is not int or row["label"] not in (0, 1)):
            raise ValueError(f"Invalid or out-of-order prediction at index {index}")
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
    with ZipFile(path, "x") as archive:
        archive.writestr(ZipInfo("prediction.json"), payload, compress_type=ZIP_DEFLATED)
