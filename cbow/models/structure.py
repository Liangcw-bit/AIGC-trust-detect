"""结构特征、结构模型和文档级评分。"""
import math
import unicodedata
from collections import Counter, defaultdict

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from cbow.data import dataset
# 固定 Unicode 标准类别，不从留出数据拟合。0 保留给填充。
TYPES = ("Lu Ll Lt Lm Lo Mn Mc Me Nd Nl No Pc Pd Ps Pe Pi Pf Po "
         "Sm Sc Sk So Zs Zl Zp Cc Cf Cs Co Cn").split()
TYPE = {name: i for i, name in enumerate(TYPES, 1)}


# 1..64 表示独立排名，65 表示低频尾部，66 表示参考半篇未出现；0 为 PAD。
R, K = 5, 66
CONFIG = dict(radius=R, ranks=K, dims=[16,16,32], seed=42, epochs=10,
              batch=4, chunk=2048, lr=.001, weight_decay=.0001,
              categories=TYPE, unicode=unicodedata.unidata_version, version=1)


def entropy(seq):
    if len(seq)<2:
        return 0.
    p = [v/len(seq) for v in Counter(seq).values()]
    return -sum(x*math.log(x) for x in p)/math.log(len(seq))


def encode_half(text, ref):
    # 只统计另一半。频数相同时依首次出现顺序，绝不依赖字符码点排序。
    pos = defaultdict(list)
    for i,c in enumerate(ref):
        pos[c].append(i)
    n = max(1,len(ref))
    table = {}
    for rank,c in enumerate(sorted(pos,key=lambda c:-len(pos[c])),1):
        indices = pos[c]
        count = len(indices)
        gaps = [(b-a)/n for a,b in zip(indices,indices[1:])]
        avg = sum(gaps)/max(1,len(gaps))
        var = sum((g-avg)**2 for g in gaps)/max(1,len(gaps))
        table[c] = [min(rank,K-1),count/n,indices[0]/n,
                    entropy([ref[i-1] for i in indices if i]),
                    entropy([ref[i+1] for i in indices if i+1<len(ref)]),avg,var]
    unseen = [K]+[0.]*6
    return torch.tensor([[TYPE[unicodedata.category(c)],*table.get(c,unseen)]
                         for c in text],dtype=torch.float32)


def encode(text):
    mid=len(text)//2
    a,b=text[:mid],text[mid:]
    if not a or not text.strip():
        raise ValueError("需要至少两个字符且存在非空白目标")
    return encode_half(a,b),encode_half(b,a)


class Data(dataset.DocumentDataset):
    # 继承原始 H/G 轮换逻辑。内存缓存只在当前划分存活，未查字符词表。
    def __getitem__(self,i):
        r=self.rows[self.indices[i]]
        if "features" not in r:
            r["features"]=encode(r["text"])
        return r

    @staticmethod
    def collate(rows):
        x=pad_sequence([half for r in rows for half in r["features"]],batch_first=True)
        valid=(x[:,:,0]!=0)&(x[:,:,0]!=TYPE["Zs"])
        return x,valid,rows


class StructureCBOW(nn.Module):
    def __init__(self):
        super().__init__()
        self.type_emb=nn.Embedding(31,16,padding_idx=0)
        self.rank_emb=nn.Embedding(K+1,16,padding_idx=0)
        self.stats=nn.Sequential(nn.Linear(6,32),nn.GELU(),nn.Linear(32,32))
        # 联合预测类别与排名，用一个交叉熵监督，不回归动态嵌入。
        self.out=nn.Sequential(nn.Linear(128,64),nn.Linear(64,30*K))

    def pool(self,x):
        mask=x[:,:,0].ne(0).unsqueeze(-1)
        e=torch.cat([self.type_emb(x[:,:,0].long()),self.rank_emb(x[:,:,1].long()),
                     self.stats(x[:,:,2:])],dim=-1)
        return (e*mask).sum(1)/mask.sum(1).clamp_min(1)

    def forward(self,left,right):
        return self.out(torch.cat([self.pool(left),self.pool(right)],dim=1))


def losses(m,batch,train=False,chunk=2048):
    x,valid,rows=batch
    cnt=valid.sum(1).reshape(-1,2).sum(1)
    if not cnt.all():
        raise ValueError("没有有效位置")
    x,cnt=x.cuda(),cnt.cuda()
    windows=F.pad(x,(0,0,R,R)).unfold(1,2*R+1,1).transpose(-1,-2)
    total=torch.zeros(len(rows),device=x.device)
    with torch.set_grad_enabled(train):
        for part in valid.nonzero().cuda().split(chunk):
            h,i=part.unbind(1)
            d=torch.div(h,2,rounding_mode="floor")  # 两个半篇仍然作为同一篇归一化
            w=windows[h,i]
            logits=m(w[:,:R],w[:,R+1:])
            target=(x[h,i,0].long()-1)*K+x[h,i,1].long()-1
            ce=F.cross_entropy(logits,target,reduction="none")/cnt[d]
            total.index_add_(0,d,ce.detach())
            if train:
                (ce.sum()/len(rows)).backward()
    return total


def loader(data,shuffle=False):
    return DataLoader(data,batch_size=4,collate_fn=data.collate,shuffle=shuffle,
                      generator=torch.Generator().manual_seed(42))


def evaluate(nets,ds):
    rows=[]
    count=[0,0,0]
    for batch in loader(ds):
        a,b=[losses(m.eval(),batch).tolist() for m in nets]
        rank=batch[0][:,:,1][batch[1]]
        count[0]+=int((rank<=64).sum())
        count[1]+=int((rank==65).sum())
        count[2]+=int((rank==66).sum())
        for r,h,g in zip(batch[2],a,b):
            if not math.isfinite(h-g):
                raise ValueError("非有限分数")
            rows.append(dict(label=r["label"],language=r["language"],score=h-g,
                             ce=g if r["label"] else h))
    return rows,[round(c/sum(count),5) for c in count]
