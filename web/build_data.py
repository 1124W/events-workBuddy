"""生成 K线数据体检页 web/data.html（自包含数据，模板从 data_template.html 渲染）。"""
from __future__ import annotations

import json
from pathlib import Path

WEB = Path(__file__).parent

stats = json.loads((WEB.parent / "out" / "kline_stats.json").read_text(encoding="utf-8"))
tpl = (WEB / "data_template.html").read_text(encoding="utf-8")

# 只保留页面用到的字段，控制体积
slim = {}
for k, d in stats.items():
    slim[k] = {
        "rows": d["rows"],
        "t0": d["t0"], "t1": d["t1"],
        "n60": d["n60"], "nbad": d["nbad"],
        "jump_med": d["jump_med"], "jump_p99": d["jump_p99"], "jump_max": d["jump_max"],
        "cmin": d["cmin"], "cmax": d["cmax"],
        "months": d["months"],
        "years": {y: {"chg": round(v["chg"], 2), "up": round(v["up"], 2)}
                  for y, v in d["years"].items()},
    }

out = tpl.replace("{{DATA}}", json.dumps(slim, ensure_ascii=False, separators=(",", ":")))
(WEB / "data.html").write_text(out, encoding="utf-8")
print(f"web/data.html  {len(out) / 1024:.0f} KB  币种 {list(slim)}")
