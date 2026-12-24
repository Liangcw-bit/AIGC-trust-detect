"""仅生成本地 JSON，不打包、不上传。"""
import json
from pathlib import Path
from cbow.gate import load_gate


def main():
    classify=load_gate()
    rows=json.loads(Path("data/test/2_test.json").read_text())
    out=Path("runs/three_gate_test")
    out.mkdir(exist_ok=True)
    pred=[]
    for i,row in enumerate(rows,1):
        pred.append(dict(id=row["id"],label=classify(row["text"])[2]))
        if i%1000==0:
            print(i,flush=True)
    path=out/"prediction.json"
    with path.open("x") as f:
        json.dump(pred,f,ensure_ascii=False)
    saved=json.loads(path.read_text())
    assert len(saved)==len(rows)==len({r["id"] for r in rows})
    assert all(set(p)=={"id","label"} and p["id"]==r["id"] and
               type(p["label"]) is int and p["label"] in (0,1) for p,r in zip(saved,rows))
    n=len(saved)
    g=sum(p["label"] for p in saved)
    print("PASS",n,g,n-g,g/n)


if __name__=="__main__":
    main()
