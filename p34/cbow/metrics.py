"""统一计算二分类指标、阈值和 ROC-AUC。"""
import numpy as np

def metrics(rows, threshold):
    # 行为真实标签，列为预测标签，顺序均为 H、G。
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        matrix[int(row["label"])][int(float(row["score"]) > threshold)] += 1
    (tn, fp), (fn, tp) = matrix
    h = 2 * tn / max(1, 2 * tn + fp + fn)
    g = 2 * tp / max(1, 2 * tp + fp + fn)
    return dict(macro_f1=(h+g)/2, H_f1=h, G_f1=g, matrix=matrix)


def compare(rows):
    # 相同分数必须同时改变类别。遍历相邻分数中点和两端，平分时优先靠近 0。
    scores = sorted({float(r["score"]) for r in rows})
    candidates = [0., scores[0]-1, scores[-1]]
    candidates.extend((a+b)/2 for a, b in zip(scores, scores[1:]))
    pairs = [(float(r["score"]), int(r["label"])) for r in rows]
    # 按分数从小到大移动阈值，每篇文档只更新一次计数。
    pairs.sort()
    tp = sum(y for _, y in pairs)
    fp = len(rows)-tp
    tn = fn = index = 0
    best = (-1., 0.)
    for tau in sorted(candidates):
        while index < len(pairs) and pairs[index][0] <= tau:
            y = pairs[index][1]
            tn += 1-y
            fp -= 1-y
            tp -= y
            fn += y
            index += 1
        f1 = tn/max(1, 2*tn+fp+fn) + tp/max(1, 2*tp+fp+fn)
        if (f1, -abs(tau)) > (best[0], -abs(best[1])):
            best = f1, tau
    tau = best[1]
    report = {"threshold": tau}
    groups = {"overall": rows}
    for row in rows:
        groups.setdefault(row["language"], []).append(row)
    for name, subset in groups.items():
        report[name] = {"direct": metrics(subset, 0), "calibrated": metrics(subset, tau)}
    return report


def measure(rows,tau):
    h,g=[np.array([r["score"] for r in rows if r["label"]==y]) for y in (0,1)]
    diff=g[:,None]-h
    return dict(n=len(rows),direct=metrics(rows,0),calibrated=metrics(rows,tau),
                auc=float((diff>0).mean()+0.5*(diff==0).mean()))
