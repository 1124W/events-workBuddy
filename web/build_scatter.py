"""生成「两张散点图」对比页：web/scatter.html

数据不重算，直接从两份已生成的报告里抽：
  - web/backtest.html  的 ab.points   （上一版：A 段前 900 名）
  - web/dual.html      的 cloud.points（这一版：3,172 条均匀抽 1,400）
这样页面上画出来的点，和原报告里的一模一样。
"""
import argparse
import json
import pathlib
import sys

BASE = pathlib.Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT))


def grab(path: pathlib.Path, marker: str = "const D = ") -> dict:
    h = path.read_text(encoding="utf-8")
    i = h.index(marker) + len(marker)
    depth = 0
    for k in range(i, len(h)):
        if h[k] == "{":
            depth += 1
        elif h[k] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(h[i:k + 1])
    raise ValueError(f"{path} 里找不到完整的数据对象")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payout", type=float, default=0.85)
    args = ap.parse_args()

    old = grab(BASE / "backtest.html")
    new = grab(BASE / "dual.html")
    payout = args.payout
    be = 1.0 / (1.0 + payout)

    symbols = [s for s in old["symbols"] if s in new["symbols"]]
    data = {}
    for s in symbols:
        o = old["data"][s]["ab"]
        c = new["data"][s]["cloud"]
        data[s] = dict(
            old=dict(
                points=o["points"],
                n_rules=o["n_rules"],
                n_shown=len(o["points"]),
                split=o["split"],
                a_range=o["a_range"],
                b_range=o["b_range"],
                band_n=o["band_n"],
                band_survive=o["band_survive"],
                band_median=o["band_median"],
                null=o["null"],
                best_a=o["best_a"],
            ),
            new=dict(
                points=c["points"],
                n_rules=c["n_rules"],
                n_shown=c["n_shown"],
                hi_n=c["hi_n"],
                hi_survive=c["hi_survive"],
                hi_median_a=c["hi_median_a"],
                hi_median_b=c["hi_median_b"],
                band_n=c["band_n"],
                band_survive=c["band_survive"],
                best_a=c["best_a"],
            ),
        )

    payload = dict(
        meta=dict(payout=payout, breakeven=be,
                  old_split=old["meta"].get("generated", "")),
        symbols=symbols,
        data=data,
    )

    tpl = (BASE / "scatter_template.html").read_text(encoding="utf-8")
    charts = (BASE / "vendor" / "chart.umd.js").read_text(encoding="utf-8")
    html = (tpl
            .replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            .replace("/*__CHARTJS__*/", charts))
    out = BASE / "scatter.html"
    out.write_text(html, encoding="utf-8")

    for s in symbols:
        d = data[s]["old"]
        print(f"{s}: old {d['n_shown']}/{d['n_rules']} 点, new "
              f"{data[s]['new']['n_shown']}/{data[s]['new']['n_rules']} 点")
    print(f"写出 {out}  ({out.stat().st_size/1024:.0f}KB)")


if __name__ == "__main__":
    main()
