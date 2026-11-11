"""价格序列读取与合成。"""

import csv
import math
import random


def load_prices(path: str, column: str = "close") -> list[float]:
    """从 CSV 读收盘价序列。列名默认为 close，可指定。"""
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"CSV 缺少列 {column}，现有列: {reader.fieldnames}")
        for r in reader:
            v = r[column]
            if v not in ("", None):
                out.append(float(v))
    return out


def synth_prices(n: int = 30000, seed: int = 7, vol_bp: float = 8.0,
                 drift_bp: float = 0.0) -> list[float]:
    """纯随机游走。drift_bp=0 表示完全没有可预测性——这是零假设的样本。"""
    rng = random.Random(seed)
    p = 100000.0
    out = [p]
    for _ in range(n - 1):
        p *= math.exp((drift_bp + rng.gauss(0.0, vol_bp)) * 1e-4)
        out.append(p)
    return out
