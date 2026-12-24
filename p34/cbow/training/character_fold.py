"""单进程运行一折，复用原训练器。每折独立进程，避免共享数据路径。"""
import argparse
import json
from pathlib import Path
from cbow.data import dataset
from cbow.training import character as train, calibrate as validate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", choices=["F1", "F2", "F3", "F4"])
    fold = parser.parse_args().fold
    dataset.DATA = Path("data/lolo") / fold
    out = Path("runs/lolo_char") / fold
    # 原训练器只加载 train 和 val；跨语言集合不参与选轮次和阈值。
    train.run(out)
    rows = validate.score(out)
    report = validate.compare(rows)
    report.update(epoch=rows[0]["epoch"], documents=len(rows))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print("calibrated on source languages only", report["threshold"])
