"""只评估本地留出集，分类时仅传入正文。融合时两模型各计一次调用。"""
import json
from pathlib import Path
from collections import Counter
from cbow.gate import load_gate
from cbow.metrics import metrics


def main():
    predict=load_gate()
    rows=[]
    for line in Path("data/processed/test.jsonl").open():
        doc=json.loads(line)
        r,route,pred=predict(doc["text"])
        rows.append(dict(language=doc["language"],label=doc["label"],score=pred,oov=r,route=route))
    assert len(rows)==3600
    results={}
    for lang in ["overall"]+sorted({d["language"] for d in rows}):
        group=[d for d in rows if lang=="overall" or d["language"]==lang]
        n=len(group)
        c=Counter(d["route"] for d in group)
        m=metrics(group,.5)
        m.update(n=n,accuracy=sum(d["score"]==d["label"] for d in group)/n,
                 char_only=c["char"],both=c["both"],structure_only=c["structure"],
                 char_rate=(c["char"]+c["both"])/n,structure_rate=(c["structure"]+c["both"])/n,
                 max_oov=max(d["oov"] for d in group))
        results[lang]=m
        print(lang,m)
    Path("runs/local_gate_metrics.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
