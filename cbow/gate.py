"""统一的单篇推理入口。语言和记录 ID 均不参与决策。"""
from cbow.models import structure as s
import json
import math
from pathlib import Path

import torch
from cbow.models.character import LocalCBOW, document_losses
from cbow.data.prepare import normalize

RUN = Path("runs/default42")



class Detector:
    def __init__(self, metrics):
        state = torch.load(RUN / "best.pt", map_location="cpu")
        if state["epoch"] != metrics["epoch"]:
            raise ValueError("权重与阈值的轮次不同")
        self.tau = metrics["threshold"]
        self.v = state["vocab"]
        self.cfg = state["config"]
        self.models = []
        for key in ("H", "G"):
            m = LocalCBOW(len(self.v), self.v["<PAD>"], self.cfg["dim"])
            m.load_state_dict(state["weights"][key])
            self.models.append(m.cuda().eval())

    @torch.inference_mode()
    def predict(self, text):
        # 只接收一篇正文。复用训练期规范化及目标过滤规则，不读取语种或 ID。
        text = normalize(text)
        v = self.v
        ids = torch.tensor([[v.get(c, v["<UNK>"]) for c in text]], dtype=torch.long)
        valid = ids.ne(v["<UNK>"]) & ids.ne(v[" "]) & ids.ne(v["<PAD>"])
        n = int(valid.sum()) if len(text) >= 2 else 0
        self.valid_count = n
        self.length = len(text)
        # 无有效位置时没有可计算的平均损失。约定零证据分数，单独记录。
        self.score = None
        if n:
            batch = dict(ids=ids, valid=valid)
            # 分块只发生在本篇内部，两个模型评估完全相同的目标位置。
            h, g = [document_losses(m, batch, self.cfg["radius"],
                                    self.cfg["chunk"]).item() for m in self.models]
            self.score = h - g
            if not math.isfinite(self.score):
                raise ValueError("损失非有限值")
        return int((self.score if n else 0.) > self.tau)



def load_gate():
    scales=json.loads(Path("runs/gate_scales.json").read_text())
    C_SCALE,S_SCALE=scales["character"],scales["structure"]
    assert C_SCALE>0 and S_SCALE>0
    char=Detector(json.loads((RUN/"metrics.json").read_text()))
    ck=torch.load("runs/structure_v1/full/best.pt",map_location="cpu")
    assert ck["config"]==s.CONFIG
    nets=[]
    for w in ck["weights"]:
        m=s.StructureCBOW()
        m.load_state_dict(w)
        nets.append(m.cuda().eval())

    @torch.no_grad()
    def predict(text):
        text=normalize(text)
        if len(text)<2:
            raise ValueError("文本过短")
        chars=text.replace(" ","")
        r=sum(c not in char.v for c in chars)/len(chars)
        # 低 OOV 直接使用字符模型，中间区间融合，高 OOV 只用结构模型。
        if r<.05:
            return r,"char",char.predict(text)
        batch=s.Data.collate([dict(features=s.encode(text))])
        h,g=[s.losses(net,batch).item() for net in nets]
        b=(h-g-ck["tau"])/S_SCALE
        assert math.isfinite(b)
        if r>=.50:
            return r,"structure",int(b>0)
        char.predict(text)
        return r,"both",int((char.score-char.tau)/C_SCALE+b>0)

    return predict
