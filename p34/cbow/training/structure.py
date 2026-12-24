"""训练或复评 Structure CBOW，支持 full 和四折 LOLO。"""
import argparse
import json
import math
import time
from statistics import mean
from pathlib import Path
import torch
from cbow.data import dataset
from cbow.metrics import compare, measure
from cbow.models.structure import CONFIG, Data, StructureCBOW, loader, losses, evaluate

def experiment(fold,root,mode):
    dataset.DATA=Path("data/processed") if fold=="full" else Path("data/lolo")/fold
    out=Path("runs/structure") if fold=="full" else root/fold
    ds=Data("val")
    nets=[]
    for _ in range(2):
        torch.manual_seed(42)
        nets.append(StructureCBOW().cuda())
    if not out.exists() and mode!="eval":
        out.mkdir(parents=True)
        def log(*args):
            print(*args,flush=True)
            with (out/"train.log").open("a") as f:
                print(*args,file=f)
        opts=[torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001) for m in nets]
        loaders=[loader(Data("train",k),True) for k in "HG"]
        best=math.inf
        torch.cuda.reset_peak_memory_stats()
        log(fold,"parameters",sum(p.numel() for p in nets[0].parameters()))
        for epoch in range(1,11):
            start=time.monotonic()
            estimate=0.
            for k,m,opt,ld in zip("HG",nets,opts,loaders):
                ld.dataset.set_epoch(epoch-1)
                m.train()
                tick=time.monotonic()
                for step,batch in enumerate(ld,1):
                    opt.zero_grad(set_to_none=True)
                    z=losses(m,batch,True)
                    if not torch.isfinite(z).all():
                        raise ValueError("非有限训练损失")
                    opt.step()
                    if step%100==0:
                        log(epoch,k,step,len(ld),z.mean().item())
                torch.cuda.synchronize()
                estimate+=(time.monotonic()-tick)*len(ld)/step
            tick=time.monotonic()
            rows,coverage=evaluate(nets,ds)
            estimate+=(time.monotonic()-tick)*len(ds.rows)/len(rows)
            ce=mean(mean(r["ce"] for r in rows if r["label"]==y) for y in (0,1))
            log(epoch,"val_ce",ce,"rank fractions",coverage,"seconds",round(time.monotonic()-start,2),
                "peak MiB",round(torch.cuda.max_memory_allocated()/2**20,1),"10 epoch min",round(estimate/6,2))
            if ce<best:
                best=ce
                tmp=out/"best.tmp"
                torch.save(dict(config=CONFIG,fold=fold,epoch=epoch,weights=[m.state_dict() for m in nets],
                                tau=compare(rows)["threshold"],ce=ce),tmp)
                tmp.replace(out/"best.pt")
        log("DONE")
    if not (out/"train.log").read_text().strip().endswith("DONE"):
        raise RuntimeError(f"存在中断记录，未覆盖 {out}")
    ck=torch.load(out/"best.pt",map_location="cpu")
    assert ck["fold"]==fold and ck["config"]==CONFIG
    for m,w in zip(nets,ck["weights"]):
        m.load_state_dict(w)
    rows,cov=evaluate(nets,ds)
    assert abs(compare(rows)["threshold"]-ck["tau"])<1e-4
    report=dict(epoch=ck["epoch"],tau=ck["tau"],val=measure(rows,ck["tau"]),coverage=cov)
    if fold!="full":
        # 冻结源语言阈值以后再读内部留出集；禁止用其校准。
        ds.rows=[json.loads(l) for l in (dataset.DATA/"cross.jsonl").read_text().splitlines()]
        ds.set_epoch(0)
        rows,cov=evaluate(nets,ds)
        report.update(cross=measure(rows,ck["tau"]),cross_coverage=cov)
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    print("PASS",fold,report,flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["run","eval"])
    p.add_argument("scope",choices=["full","lolo","all","F1","F2","F3","F4"],default="full",nargs="?")
    a=p.parse_args()
    folds=["F1","F2","F3","F4"]
    jobs={"all":["full"]+folds,"lolo":folds}.get(a.scope,[a.scope])
    root=Path("runs/lolo_structure")
    reports={f:experiment(f,root,a.mode) for f in jobs}
    if len(jobs)>=4:
        print("LOLO Macro-F1",mean(reports[f]["cross"]["calibrated"]["macro_f1"] for f in folds))
        (root/"summary.json").write_text(json.dumps({f:reports[f] for f in folds},indent=2))
