"""完整四语模型的验证集门控及一致性。--stress 仅模拟字符词表缺失。"""
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from cbow.data.dataset import DocumentDataset
from cbow.models.character import LocalCBOW, document_losses
from cbow.models import structure as s


def agreement(a,b,y):
    c,t=a>0,b>0
    same=c==t
    p=c.mean()*t.mean()+(1-c.mean())*(1-t.mean())
    return dict(n=len(y),agree=int(same.sum()),rate=float(same.mean()),
                kappa=float((same.mean()-p)/(1-p)) if p<1 else None,
                both_right=int((same&(c==y)).sum()),both_wrong=int((same&(c!=y)).sum()),
                char_only=int((~same&(c==y)).sum()),structure_only=int((~same&(t==y)).sum()),
                matrix=np.bincount(2*c.astype(int)+t,minlength=4).reshape(2,2).tolist())


def gates(a,b,y,r):
    # 5% 到 50% 之间分别采用等权投票或线性插值。
    result={}
    for key,w in dict(char=0,structure=1,three=np.where(r<.05,0,np.where(r<.50,.5,1)),
                      linear=np.clip((r-.05)/.45,0,1)).items():
        pred=((1-w)*a+w*b)>0
        f=np.mean([2*((pred==k)&(y==k)).sum()/((pred==k).sum()+(y==k).sum()) for k in (0,1)])
        result[key]=[float(f),float((pred==y).mean()),int((pred!=(a>0)).sum())]
    return result


@torch.no_grad()
def main(stress):
    ck=torch.load("runs/structure_v1/full/best.pt",map_location="cpu")
    nets=[]
    for state in ck["weights"]:
        m=s.StructureCBOW()
        m.load_state_dict(state)
        nets.append(m.cuda().eval())
    ds=s.Data("val")
    rows,_=s.evaluate(nets,ds)
    y=np.array([r["label"] for r in rows])
    langs=np.array([r["language"] for r in rows])
    b=np.array([r["score"] for r in rows])-ck["tau"]
    b/=np.median(abs(b))
    d=DocumentDataset("val")
    assert len(d)==3600 and all(a["text"]==z["text"] and a["label"]==z["label"]
                               for a,z in zip(ds.rows,d.rows))
    state=torch.load("runs/default42/best.pt",map_location="cpu")
    assert state["vocab"]==d.vocab
    cm=json.load(open("runs/default42/metrics.json"))
    nets=[]
    for k in "HG":
        m=LocalCBOW(len(d.vocab),d.pad)
        m.load_state_dict(state["weights"][k])
        nets.append(m.cuda().eval())
    # 同一字符在全验证集中一致隐藏，原文不变，Structure 无须查字符词表。
    u=torch.rand(len(d.vocab),generator=torch.Generator().manual_seed(42))
    u[d.vocab[" "]]=u[d.pad]=2
    output={}
    for p in ([0,.1,.3,.6] if stress else [0]):
        scores,ratios=[],[]
        for batch in DataLoader(d,batch_size=4,collate_fn=d.collate):
            ids=batch["ids"]
            ids[u[ids]<p]=d.unk
            batch["valid"] &= ids.ne(d.unk)
            ratios.extend((ids.eq(d.unk).sum(1).double()/(ids.ne(d.pad)&ids.ne(d.vocab[" "])).sum(1)).tolist())
            h,g=[document_losses(m,batch).tolist() for m in nets]
            for lh,lg,n in zip(h,g,batch["valid"].sum(1).tolist()):
                scores.append((lh-lg if n else 0.)-cm["threshold"])
        a=np.array(scores)
        if not p:
            scale=np.median(abs(a))
        a/=scale
        r=np.array(ratios)
        assert np.isfinite(a).all()
        res=dict(agreement=agreement(a,b,y),metrics=gates(a,b,y,r),
                 bands=np.bincount(np.digitize(r,[.05,.5]),minlength=3).tolist(),
                 oov_mean=float(r.mean()),oov_max=float(r.max()))
        if not p:
            for l in sorted(set(langs)):
                i=langs==l
                res[l]=agreement(a[i],b[i],y[i])
            for k in [0,1]:
                i=y==k
                res[str(k)]=agreement(a[i],b[i],y[i])
        print(p,json.dumps(res),flush=True)
        output[str(p)]=res
    with open("runs/gate_stress.json" if stress else "runs/gate_val.json","w") as f:
        json.dump(output,f,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stress",action="store_true")
    main(parser.parse_args().stress)
