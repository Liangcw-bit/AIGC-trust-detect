"""四语验证集，按字符类型做嵌套掩码；按种子隔离选参和复核。"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from cbow.data.dataset import DocumentDataset
from cbow.models.character import LocalCBOW, document_losses
from cbow.models import structure as s

GRID=[5,10,15,20,25,30,40,50]
LEVELS=[10,30,60]
DEV=list(range(101,107))
CHECK=list(range(201,207))
ROOT=Path("runs/oov_multi_v1")


def f1(y,p):
    return float(np.mean([2*((p==i)&(y==i)).sum()/((p==i).sum()+(y==i).sum()) for i in (0,1)]))


@torch.no_grad()
def main():
    ROOT.mkdir(exist_ok=True)
    ds=s.Data("val")
    d=DocumentDataset("val")
    assert len(d)==3600 and all(x["text"]==z["text"] and x["label"]==z["label"] for x,z in zip(ds.rows,d.rows))
    y=np.array([r["label"] for r in ds.rows])
    ck=torch.load("runs/structure_v1/full/best.pt",map_location="cpu")
    nets=[]
    for state in ck["weights"]:
        m=s.StructureCBOW()
        m.load_state_dict(state)
        nets.append(m.cuda().eval())
    rows,_=s.evaluate(nets,ds)
    b=np.array([r["score"] for r in rows])-ck["tau"]
    b/=np.median(abs(b))
    state=torch.load("runs/default42/best.pt",map_location="cpu")
    assert state["vocab"]==d.vocab
    tau=json.load(open("runs/default42/metrics.json"))["threshold"]
    nets=[]
    for k in "HG":
        m=LocalCBOW(len(d.vocab),d.pad)
        m.load_state_dict(state["weights"][k])
        nets.append(m.cuda().eval())
    batches=list(DataLoader(d,batch_size=4,collate_fn=d.collate))
    def infer(u,p):
        values,ratios=[],[]
        for batch in batches:
            ids=batch["ids"]
            hidden=u[ids]<p/100
            valid=batch["valid"] & ~hidden
            masked=ids.masked_fill(hidden,d.unk)
            ratios.extend((masked.eq(d.unk).sum(1).double()/(ids.ne(d.pad)&ids.ne(d.vocab[" "])).sum(1)).tolist())
            h,g=[document_losses(m,dict(ids=masked,valid=valid)).tolist() for m in nets]
            values.extend((a-z if n else 0.)-tau for a,z,n in zip(h,g,valid.sum(1).tolist()))
        assert np.isfinite(values).all()
        return np.array(values),np.array(ratios)
    raw,r=infer(torch.ones(len(d.vocab)),0)
    scale=np.median(abs(raw))
    def measure(a,r):
        a=a/scale
        pred={"char":a>0,"structure":b>0}
        for k in GRID:
            pred[str(k)]=np.where(r>=k/100,b>0,a>0)
        for name,w in [("three",np.where(r<.05,0,np.where(r<.5,.5,1))),
                       ("linear",np.clip((r-.05)/.45,0,1))]:
            pred[name]=((1-w)*a+w*b)>0
        return dict(oov=float(r.mean()),scores={k:f1(y,v) for k,v in pred.items()},
                    acc={k:float((y==v).mean()) for k,v in pred.items()})
    clean=measure(raw,r)
    print("clean",clean["scores"],flush=True)
    assert abs(clean["scores"]["char"]-.902101)<1e-5 and abs(clean["scores"]["structure"]-.759444)<1e-5
    def run(seeds):
        result=[]
        for seed in seeds:
            u=torch.rand(len(d.vocab),generator=torch.Generator().manual_seed(seed))
            u[d.vocab[" "]]=u[d.pad]=2
            for p in LEVELS:
                path=ROOT/f"{seed}_{p}.json"
                if not path.exists():
                    obj=measure(*infer(u,p))
                    obj.update(seed=seed,level=p)
                    tmp=path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(obj))
                    tmp.replace(path)
                result.append(json.loads(path.read_text()))
            print(seed,[round(x["oov"],3) for x in result[-3:]],flush=True)
        return result
    dev=run(DEV)
    # 各扰动档等权，按种子计算均值和种子间标准差；在复核前锁定阈值。
    def avg(data,key,metric="scores"):
        return np.array([x[metric][key] for x in data]).reshape(-1,len(LEVELS)).mean(1)
    def stat(x):
        return [round(float(np.mean(x)),6),round(float(np.std(x,ddof=1)),6)]
    grid={str(k):stat(avg(dev,str(k))) for k in GRID}
    chosen=max(grid,key=lambda k:grid[k][0])
    print("dev",grid,"chosen",chosen,flush=True)
    check=run(CHECK)
    keys=["char","structure",chosen,"three","linear"]
    output=dict(clean=clean,dev=grid,chosen=chosen,check={},by_level={})
    for k in keys:
        output["check"][k]=[stat(avg(check,k)),stat(avg(check,k,"acc"))]
    for p in LEVELS:
        sub=[x for x in check if x["level"]==p]
        output["by_level"][p]=dict(oov=stat([x["oov"] for x in sub]),
            **{k:stat([x["scores"][k] for x in sub]) for k in keys})
    print(output["check"],output["by_level"])
    for k in ["three","linear"]:
        diff=avg(check,chosen)-avg(check,k)
        print(k,"hard minus",stat(diff),"wins",int((diff>0).sum()))
    scores=np.stack([avg(dev,k) for k in grid])
    print("leave-one-seed-out", [list(grid)[i] for i in (scores.sum(1,keepdims=True)-scores).argmax(0)])
    (ROOT/"summary.json").write_text(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
