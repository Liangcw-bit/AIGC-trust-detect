"""单个类别的字符模型。H、G 分别实例化，权重仅在模型内部共享。"""
import torch
from torch import nn
from torch.nn import functional as F
from cbow.data.dataset import position_chunks


class LocalCBOW(nn.Module):
    def __init__(self, vocab_size, pad, dim=64):
        super().__init__()
        self.pad = pad
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=pad)
        self.project = nn.Linear(2 * dim, dim)
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.embedding.weight, std=dim ** -0.5)
        with torch.no_grad():
            self.embedding.weight[pad].zero_()

    def pool(self, ids):
        # 输出层也使用嵌入表，显式屏蔽 PAD，保证缺失的一侧返回零向量。
        mask = ids.ne(self.pad).unsqueeze(-1)
        vectors = self.embedding(ids) * mask
        return vectors.sum(1) / mask.sum(1).clamp_min(1)

    def forward(self, left, right):
        # [位置数, 2d] -> [位置数, d] -> [位置数, V]。交叉熵内部完成 softmax。
        context = torch.cat((self.pool(left), self.pool(right)), dim=1)
        hidden = self.project(context)
        return F.linear(hidden, self.embedding.weight, self.bias)


def document_losses(model, batch, radius=5, chunk_size=2048, backward=False):
    """返回分离计算图的逐篇平均损失。无有效位置的文档标为 NaN。

    backward=True 时逐块累积整批的篇均梯度。清梯度和更新参数由调用方负责。
    """
    device = model.bias.device
    counts = batch["valid"].sum(1).to(device)
    num_docs = counts.gt(0).sum().clamp_min(1)
    sums = torch.zeros_like(counts, dtype=model.bias.dtype)
    with torch.set_grad_enabled(backward):
        for chunk in position_chunks(batch, model.pad, radius, chunk_size):
            doc = chunk["doc"].to(device)
            logits = model(chunk["left"].to(device), chunk["right"].to(device))
            losses = F.cross_entropy(logits, chunk["target"].to(device), reduction="none")
            sums.index_add_(0, doc, losses.detach())
            if backward:
                # 先除以该篇的全部有效位置数，避免尾块过小或长文权重过大。
                (losses / counts[doc] / num_docs).sum().backward()
            del logits, losses
    means = sums / counts.clamp_min(1)
    return means.masked_fill(counts == 0, float("nan"))
