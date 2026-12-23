"""复算普通验证指标，冻结阈值后评估留出语言，汇总四折 Character 基线。"""
import json
import math
from pathlib import Path

import torch
from cbow.data import dataset
from cbow.training import calibrate as validate
from cbow.metrics import metrics
from cbow.models.character import LocalCBOW, document_losses

ROOT = Path("runs/lolo_char")


def evaluate(fold):
    out = ROOT / fold
    dataset.DATA = Path("data/lolo") / fold
    info = json.loads((dataset.DATA / "stats.json").read_text())
    report = json.loads((out / "metrics.json").read_text())
    rows = validate.score(out)
    check = validate.compare(rows)
    assert len(rows) == report["documents"] == 2700
    assert check["overall"] == report["overall"]
    assert math.isclose(check["threshold"], report["threshold"], abs_tol=1e-5)
    tau = report["threshold"]
    state = torch.load(out / "best.pt", map_location="cpu")
    assert state["epoch"] == report["epoch"]
    # 仅复用编码与拼批逻辑；不调用训练采样器。
    data = dataset.DocumentDataset("val")
    data.rows = [json.loads(s) for s in (dataset.DATA / "cross.jsonl").read_text().splitlines()]
    data.set_epoch(0)
    assert len(data) == 900 and all(r["language"] == info["held_out"] for r in data.rows)
    models = []
    for name in ("H","G"):
        model = LocalCBOW(len(data.vocab), data.pad, state["config"]["dim"])
        model.load_state_dict(state["weights"][name])
        models.append(model.cuda().eval())
    cross = []
    empty = 0
    for batch in torch.utils.data.DataLoader(data, batch_size=4, collate_fn=data.collate):
        h,g = [document_losses(m,batch).tolist() for m in models]
        for a,b,n,y in zip(h,g,batch["valid"].sum(1).tolist(),batch["labels"].tolist()):
            # 与第一折相同，无目标时记零分，保留在评估分母内。
            score = a-b if n else 0.
            empty += int(not n)
            assert math.isfinite(score)
            cross.append(dict(label=y,score=score))
    stats = info["splits"]["cross"]
    assert empty == stats["no_char_target"] and len(cross)==900
    ordinary = report["overall"]["calibrated"]["macro_f1"]
    held = metrics(cross,tau)
    return dict(fold=fold,language=info["held_out"],vocab=len(data.vocab),
                coverage=stats["valid"]/stats["nonspace"],empty=empty,epoch=state["epoch"],
                threshold=tau,ordinary=ordinary,cross=held["macro_f1"],
                drop_pp=100*(ordinary-held["macro_f1"]),matrix=held["matrix"])


if __name__=="__main__":
    results=[]
    for fold in ("F1","F2","F3","F4"):
        results.append(evaluate(fold))
        print(results[-1],flush=True)
    print({k:sum(r[k] for r in results)/4 for k in ("ordinary","cross","drop_pp")})
    (ROOT/"summary.json").write_text(json.dumps(results,indent=2))
