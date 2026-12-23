"""按验证集重算三级门控的两个归一化尺度。"""
import csv,json
from pathlib import Path
import numpy as np
import torch
from cbow.models import structure as s


def main():
    root=Path("runs/default42")
    with (root/"val_scores.csv").open() as f:
        char=list(csv.DictReader(f))
    cm=json.loads((root/"metrics.json").read_text())
    ck=torch.load("runs/structure_v1/full/best.pt",map_location="cpu")
    nets=[]
    for state in ck["weights"]:
        m=s.StructureCBOW()
        m.load_state_dict(state)
        nets.append(m.cuda().eval())
    ds=s.Data("val")
    rows,_=s.evaluate(nets,ds)
    assert len(rows)==len(char)==3600
    assert all(c["group"]==r["group_id"] and int(c["label"])==r["label"]
               and int(c["row"])==i and int(c["epoch"])==cm["epoch"]
               for i,(c,r) in enumerate(zip(char,ds.rows)))
    y=np.array([r["label"] for r in rows])
    a=np.array([float(c["score"]) for c in char])-cm["threshold"]
    b=np.array([r["score"] for r in rows])-ck["tau"]
    # 以验证集绝对边距中位数统一尺度，固定后每篇可独立打分。
    sa,sb=np.median(abs(a)),np.median(abs(b))
    print("scales",sa,sb)
    assert sa>0 and sb>0
    Path("runs/gate_scales.json").write_text(json.dumps(dict(character=sa,structure=sb),indent=2))


if __name__=="__main__":
    main()
