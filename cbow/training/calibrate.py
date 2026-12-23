"""从配对权重重算验证集结果，或仅从逐篇 CSV 复核分类指标。"""
import argparse
import csv
import json
import math
from pathlib import Path


from cbow.metrics import compare

def score(out):
    import torch
    from cbow.data.dataset import make_loader
    from cbow.models.character import LocalCBOW, document_losses
    checkpoint = torch.load(out / "best.pt", map_location="cpu")
    loader = make_loader("val")
    data = loader.dataset
    if data.vocab != checkpoint["vocab"]:
        raise ValueError("字符表与权重不一致")
    models = {}
    for name in ("H", "G"):
        model = LocalCBOW(len(data.vocab), data.pad, checkpoint["config"]["dim"])
        model.load_state_dict(checkpoint["weights"][name])
        models[name] = model.cuda().eval()
    rows = []
    for batch in loader:
        h, g = [document_losses(models[k], batch).tolist() for k in ("H", "G")]
        for i, (lh, lg) in enumerate(zip(h, g)):
            if not math.isfinite(lh-lg):
                raise ValueError("验证分数异常")
            rows.append(dict(epoch=checkpoint["epoch"], row=len(rows), group=batch["groups"][i],
                             language=batch["languages"][i], label=batch["labels"][i].item(),
                             L_H=lh, L_G=lg, score=lh-lg))
    # 与训练日志中同类验证交叉熵交叉核对，确认正确恢复了两套权重。
    for label, name in enumerate(("H", "G")):
        values = [r["L_"+name] for r in rows if r["label"] == label]
        if abs(sum(values)/len(values)-checkpoint["val_ce"][name]) > 1e-4:
            raise ValueError("验证损失与保存记录不一致")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/default42"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.out / "val_scores.csv"
    result = args.out / "metrics.json"
    if args.check:
        with path.open() as file:
            rows = list(csv.DictReader(file))
    else:
        rows = score(args.out)
    report = compare(rows)
    report.update(epoch=int(rows[0]["epoch"]), documents=len(rows))
    if args.check:
        if report != json.loads(result.read_text()):
            raise ValueError("CSV 重算结果不一致")
        print("PASS: validation metrics")
    else:
        for row in rows:
            row["direct"] = int(row["score"] > 0)
            row["calibrated"] = int(row["score"] > report["threshold"])
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result.write_text(json.dumps(report, indent=2))
    print("epoch", report["epoch"], "documents", len(rows), "tau", report["threshold"])
    for name, values in report.items():
        if isinstance(values, dict):
            print(name, *(round(values[key]["macro_f1"], 6) for key in ("direct", "calibrated")))
    print(report["overall"])
