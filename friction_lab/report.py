"""输出层：把人看的表和数据文件都生成出来。"""

import csv
import os


def _fmt(x, w=8, nd=2):
    return f"{x:>{w}.{nd}f}"


def table(rows, columns) -> str:
    """rows: Summary 列表；columns: [(字段名, 标题, 宽度, 小数位)]"""
    def norm(c):
        return c if len(c) == 4 else (c[0], c[1], c[2], 2)

    cols = [norm(c) for c in columns]
    head = "".join(f"{c[1]:>{c[2]}}" for c in cols)
    lines = [head, "-" * len(head)]
    for r in rows:
        cells = []
        for name, _, w, nd in cols:
            v = getattr(r, name)
            if isinstance(v, float):
                cells.append(_fmt(v, w, nd))
            else:
                cells.append(f"{str(v):>{w}}")
        lines.append("".join(cells))
    return "\n".join(lines)


def decay_table(rows) -> str:
    """逐层加噪的衰减表，带相对首行的变化量。"""
    base = rows[0]
    cols = [("label", "场景", 26), ("filled", "笔数", 6), ("win_pct", "胜率%", 8),
            ("ev_per_trade", "每笔EV", 9), ("total_pnl", "总盈亏", 9),
            ("flip_rate", "翻转率", 8), ("max_drawdown", "最大回撤", 10)]
    body = table(rows, cols).splitlines()
    out = [body[0], body[1]]
    for line, r in zip(body[2:], rows):
        delta = r.total_pnl - base.total_pnl
        out.append(line + f"   Δ盈亏 {delta:+8.2f}")
    return "\n".join(out)


def write_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        keys = list(rows[0].as_dict().keys()) if rows else []
        w.writerow(keys)
        for r in rows:
            d = r.as_dict()
            w.writerow([d[k] for k in keys])
    return path


def section(title: str) -> str:
    return f"\n{title}\n" + "=" * 60
