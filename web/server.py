"""30 分钟事件合约信号台 —— 多币种站点服务。

启动：
    python web/server.py [端口]        默认 8765
    SYMBOL 环境变量不再需要，BTC / ETH 同时跑

页面：
    /            实时信号（双币）
    /data        K线数据体检
    /report      回测报告
    /dual        多空双向验证
    /scatter     散点图对比
    /research    研究过程

接口：
    /api/state   全量状态（含记录与统计），前端 20 秒拉一次
    /api/price   只取最新价，前端 5 秒拉一次

推送：
    启动时发一条测试消息；三条件齐备时推开单信号；每天 00:05 推前一日战报。

注意：全程只读行情，不下单。平台无公开下单接口，也不允许程序化下注。
"""
from __future__ import annotations

import json
import os
import base64
import sys
import threading
import time
from datetime import date, datetime, timedelta, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from datahub.features import FEATURES, build_features  # noqa: E402
from live import notify                                  # noqa: E402
from live.feed import fetch_bars, fetch_prices           # noqa: E402
from live.train import load                              # noqa: E402

HORIZON = 30             # 分钟
PAYOUT = 0.85            # 30 分钟档实际报价
BREAKEVEN = 1 / (1 + PAYOUT)
THRESHOLD = 0.12         # |p-0.5| 低于此值不产生信号
CST = timezone(timedelta(hours=8))

# 门槛取各币 |ret_60| 历史中位数；胜率与 EV 用三年样本外实测值，不是模型概率
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
PARAMS = {
    "BTCUSDT": dict(min_abs_ret=20.0, win_rate=0.5631, ev=0.0417),
    "ETHUSDT": dict(min_abs_ret=28.0, win_rate=0.5591, ev=0.0343),
}

_loaded = {s: load(s, HORIZON, "gbm") for s in SYMBOLS}
_models = {s: _loaded[s][0] for s in SYMBOLS}
_metas = {s: _loaded[s][1] for s in SYMBOLS}
_states: dict[str, dict] = {}
_stamp: dict[str, float] = {}
_lock = threading.Lock()


# ---------------------------------------------------------------- 记录
def records_path(symbol: str) -> Path:
    return WEB / f"records_{symbol}.json"


def load_records(symbol: str) -> list[dict]:
    p = records_path(symbol)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8")).get("records", [])
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_records(symbol: str, records: list[dict]) -> None:
    records_path(symbol).write_text(
        json.dumps({"records": records}, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def migrate_legacy() -> None:
    """老版本把所有币记在 records.json，首次启动迁移给 BTC。"""
    old = WEB / "records.json"
    new = records_path("BTCUSDT")
    if old.exists() and not new.exists():
        old.replace(new)


# ---------------------------------------------------------------- 计算
def window_start(ts: datetime) -> datetime:
    """所属 30 分钟窗口的起点（UTC 整点/半点）。"""
    return ts.replace(minute=0 if ts.minute < 30 else 30, second=0, microsecond=0)


def score(symbol: str, bars: pd.DataFrame) -> tuple[float, float, float]:
    """对最后一根已收盘的 1 分钟 K 线打分。返回 (p, 收盘价, ret_60)。"""
    closed = bars.iloc[:-1]
    feat = build_features(closed, horizon=HORIZON)
    row = feat.iloc[[-1]]
    if row[FEATURES].isna().any(axis=1).iloc[0]:
        raise ValueError("特征缺失，历史数据不足")
    p = float(_models[symbol].predict_proba(row[FEATURES].to_numpy())[0, 1])
    ret60 = float(row["ret_60"].iloc[0])
    return p, float(closed["close"].iloc[-1]), ret60


def resample_30m(bars: pd.DataFrame, n: int = 32) -> list[dict]:
    k = (bars.set_index("ts")
         .resample("30min")
         .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
         .dropna()
         .tail(n))
    return [{"t": str(i), "o": float(r.open), "h": float(r.high),
             "l": float(r.low), "c": float(r.close)} for i, r in k.iterrows()]


def summarize(rows: list[dict]) -> dict:
    """一笔一算：赢 +PAYOUT，输 -1，平局 0。只统计真正开了单的。"""
    rows = [r for r in rows if r.get("win") is not None]
    n = len(rows)
    if not n:
        return {"n": 0, "w": 0, "l": 0, "flat": 0, "win": None,
                "pnl": 0.0, "ev": None, "ci_lo": None, "ci_hi": None}
    w = sum(int(r["win"]) for r in rows)
    wr = w / n
    z = 1.96
    d = 1 + z * z / n
    centre = (wr + z * z / (2 * n)) / d
    half = z * np.sqrt(wr * (1 - wr) / n + z * z / (4 * n * n)) / d
    return {
        "n": n, "w": w, "l": n - w, "flat": 0, "win": wr,
        "pnl": w * PAYOUT - (n - w), "ev": wr * (1 + PAYOUT) - 1,
        "ci_lo": max(0.0, centre - half), "ci_hi": min(1.0, centre + half),
    }


def settle_day(r: dict) -> date:
    """按结算时刻的北京时间归日。"""
    return datetime.fromisoformat(r["settle_at"]).astimezone(CST).date()


def summarize_day(symbol: str, day: date) -> dict:
    rows = [r for r in load_records(symbol)
            if r.get("actionable") and r.get("win") is not None and settle_day(r) == day]
    return {"symbol": symbol, **summarize(rows)}


def summarize_all(day: date | None = None) -> dict:
    rows = []
    for s in SYMBOLS:
        rows += [r for r in load_records(s) if r.get("actionable")]
    if day:
        rows = [r for r in rows if r.get("win") is not None and settle_day(r) == day]
    return summarize(rows)


def day_series(symbol: str, days: int = 14) -> list[dict]:
    """最近若干天的每日战绩，用于页面上的小柱图。"""
    rs = [r for r in load_records(symbol) if r.get("actionable") and r.get("win") is not None]
    if not rs:
        return []
    last = max(settle_day(r) for r in rs)
    out = []
    for i in range(days - 1, -1, -1):
        d = last - timedelta(days=i)
        sub = [r for r in rs if settle_day(r) == d]
        s = summarize(sub)
        out.append({"d": d.isoformat(), **s})
    return out


def build_state(symbol: str) -> dict:
    prm = PARAMS[symbol]
    min_abs_ret = prm["min_abs_ret"]

    bars = fetch_bars(symbol, limit=1000)
    p, price, ret60 = score(symbol, bars)
    now_utc = datetime.now(timezone.utc)
    w0 = window_start(now_utc)
    w1 = w0 + timedelta(minutes=HORIZON)

    kl = resample_30m(bars, 32)
    win_open = kl[-1]["o"] if kl else price
    conf = abs(p - 0.5)
    side = "up" if p >= 0.5 else "down"
    ev = (p if side == "up" else 1 - p) * (1 + PAYOUT) - 1

    sig_up = p >= 0.5
    trend_up = ret60 > 0
    is_contra = sig_up != trend_up

    if conf < THRESHOLD:
        actionable, skip_reason = False, f"置信不足 {conf:.3f} < {THRESHOLD}"
    elif abs(ret60) < min_abs_ret:
        actionable, skip_reason = False, f"60 分钟仅动 {abs(ret60):.0f}bp，低于 {min_abs_ret:.0f}bp"
    elif not is_contra:
        actionable, skip_reason = False, "顺势（信号与 60 分钟趋势同向），历史胜率仅 52%"
    else:
        actionable, skip_reason = True, ""

    today = datetime.now(CST).date()
    rs = load_records(symbol)
    for r in rs:
        if r.get("settle_at"):
            r["bj"] = datetime.fromisoformat(r["settle_at"]).astimezone(CST).strftime("%m-%d %H:%M")

    return {
        "symbol": symbol,
        "coin": symbol.replace("USDT", ""),
        "price": price,
        "change_pct": (price / win_open - 1) * 100 if win_open else 0.0,
        "p": p,
        "side": side,
        "conf": conf,
        "ret60": ret60,
        "min_abs_ret": min_abs_ret,
        "is_contra": is_contra,
        "threshold": THRESHOLD,
        "actionable": actionable,
        "skip_reason": skip_reason,
        "payout": PAYOUT,
        "breakeven": BREAKEVEN,
        "ev": ev,
        "hist_win": prm["win_rate"],
        "hist_ev": prm["ev"],
        "window_start": w0.isoformat(),
        "window_end": w1.isoformat(),
        "seconds_left": max(0, int((w1 - now_utc).total_seconds())),
        "klines": kl,
        "records": rs[-80:][::-1],
        "today": summarize_day(symbol, today),
        "cum": summarize([r for r in rs if r.get("actionable")]),
        "days": day_series(symbol),
        "model": {"n_train": _metas[symbol]["n_train"],
                  "trained_until": _metas[symbol]["trained_until"]},
    }


def get_state(force: bool = False) -> dict:
    now = time.time()
    out = {}
    for s in SYMBOLS:
        if not force and _states.get(s) and now - _stamp.get(s, 0) < 15:
            out[s] = _states[s]
            continue
        data = build_state(s)
        with _lock:
            _states[s] = data
            _stamp[s] = now
        out[s] = data

    today = datetime.now(CST).date()
    return {
        "server_ts": datetime.now(timezone.utc).isoformat(),
        "symbols": [out[s] for s in SYMBOLS],
        "today": summarize_all(today),
        "cum": summarize_all(),
        "breakeven": BREAKEVEN,
        "payout": PAYOUT,
        "push": notify.enabled(),
    }


# ---------------------------------------------------------------- 后台记账
def record_and_push(symbol: str, now: datetime) -> None:
    prm = PARAMS[symbol]
    rs = load_records(symbol)
    changed = False

    # 1) 结算到期
    for r in rs:
        if r.get("win") is None and not r.get("flat") and now >= datetime.fromisoformat(r["settle_at"]):
            px = fetch_prices([symbol])[symbol]
            r["settle"] = px
            if px == r["strike"]:
                r["win"] = None
                r["flat"] = True
            else:
                r["win"] = int(px > r["strike"]) if r["side"] == "up" else int(px < r["strike"])
            r["settled_at"] = now.isoformat()
            changed = True

    # 2) 新窗口记录（只在窗口开始后 5 分钟内记，避免中途补录失真）
    w0 = window_start(now)
    key = w0.isoformat()
    if not any(r["window"] == key for r in rs) and now < w0 + timedelta(minutes=5):
        st = build_state(symbol)
        rs.append({
            "window": key,
            "side": st["side"],
            "p": round(st["p"], 4),
            "conf": round(st["conf"], 4),
            "actionable": st["actionable"],
            "strike": st["price"],
            "settle_at": st["window_end"],
            "settle": None,
            "win": None,
            "flat": False,
        })
        changed = True
        if st["actionable"]:
            notify.push_signal(
                symbol,
                "long" if st["side"] == "up" else "short",
                st["p"], st["ret60"], st["price"],
                datetime.fromisoformat(st["window_start"]),
                win_rate=prm["win_rate"], ev=prm["ev"],
            )

    if changed:
        save_records(symbol, rs)


def recorder() -> None:
    """每分钟检查一次：新窗口则记录预测，到期则结算。"""
    while True:
        for s in SYMBOLS:
            try:
                record_and_push(s, datetime.now(timezone.utc))
            except Exception as e:                  # 单个币出错不影响另一个
                print(f"[recorder:{s}] {e}", flush=True)
        time.sleep(60)


def backfill() -> None:
    """用最近约 16 小时真实 1 分钟 K 线回填窗口记录，这些都在训练截止日之后。"""
    for symbol in SYMBOLS:
        try:
            bars = fetch_bars(symbol, limit=1000)
            px = bars.set_index("ts")["close"]
            feat = build_features(bars, horizon=HORIZON).dropna(subset=FEATURES)
            rs = load_records(symbol)
            have = {r["window"] for r in rs}
            added = 0

            for _, row in feat[feat["ts"].dt.minute % HORIZON == 0].iterrows():
                ts0 = row["ts"]
                key = ts0.isoformat()
                if key in have:
                    continue
                ts1 = ts0 + pd.Timedelta(minutes=HORIZON)
                if ts1 not in px.index:
                    continue
                strike, settle = float(row["close"]), float(px.loc[ts1])
                p = float(_models[symbol].predict_proba(
                    row[FEATURES].to_numpy().reshape(1, -1))[0, 1])
                side = "up" if p >= 0.5 else "down"
                r60 = float(row["ret_60"])
                act = (abs(p - 0.5) >= THRESHOLD and abs(r60) >= PARAMS[symbol]["min_abs_ret"]
                       and (p >= 0.5) != (r60 > 0))
                rs.append({
                    "window": key, "side": side, "p": round(p, 4),
                    "conf": round(abs(p - 0.5), 4), "actionable": act,
                    "strike": strike, "settle_at": ts1.isoformat(),
                    "settle": settle,
                    "win": None if settle == strike else
                           int(settle > strike) if side == "up" else int(settle < strike),
                    "flat": settle == strike, "source": "backfill",
                })
                added += 1
            if added:
                rs.sort(key=lambda r: r["window"])
                save_records(symbol, rs)
            print(f"[backfill] {symbol} 回填 {added} 条", flush=True)
        except Exception as e:
            print(f"[backfill:{symbol}] {e}", flush=True)


def daily_worker() -> None:
    """跨日时推送前一日战报。"""
    last = datetime.now(CST).date()
    while True:
        time.sleep(60)
        today = datetime.now(CST).date()
        if today <= last:
            continue
        day, last = last, today
        try:
            rows = [summarize_day(s, day) for s in SYMBOLS]
            cum = summarize_all()
            notify.push_daily(day, rows, cum, PAYOUT)
            print(f"[daily] 已推送 {day} 战报", flush=True)
        except Exception as e:
            print(f"[daily] {e}", flush=True)


def announce(port: int) -> None:
    """启动时发一条测试消息，确认 webhook 通。"""
    if not notify.enabled():
        print("推送：未配置（设 WECOM_WEBHOOK 开启）", flush=True)
        return
    lines = ["**信号台已启动**", f"> 端口 {port} · 连续运行中"]
    for s in SYMBOLS:
        prm = PARAMS[s]
        lines.append(f"> {s.replace('USDT', '')} 门槛 {prm['min_abs_ret']:.0f}bp · "
                     f"回测 {prm['win_rate'] * 100:.2f}%")
    lines += ["", "只在三条件齐备时推开单信号，每天跨日推前一日战报。"]
    ok = notify.send_markdown("\n".join(lines))
    print("推送：启动消息已发送" if ok else "推送：启动消息发送失败", flush=True)


# ---------------------------------------------------------------- HTTP
ROUTES = {"/report": "backtest.html", "/dual": "dual.html", "/scatter": "scatter.html"}
SHELLS = set(ROUTES)

# 可选访问保护：设置 AUTH_USER / AUTH_PASS 后全站需要 HTTP Basic 认证
AUTH_USER = os.environ.get("AUTH_USER", "")
AUTH_PASS = os.environ.get("AUTH_PASS", "")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def _authed(self) -> bool:
        if not AUTH_USER:
            return True
        h = self.headers.get("Authorization", "")
        if not h.startswith("Basic "):
            return False
        try:
            u, p = base64.b64decode(h[6:]).decode().split(":", 1)
        except Exception:
            return False
        return u == AUTH_USER and p == AUTH_PASS

    def _json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve(self, name: str) -> None:
        self.path = "/" + name
        super().do_GET()

    def do_GET(self):
        if not self._authed():
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="ecq"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        path = self.path.split("?")[0]
        try:
            if path.startswith("/api/state"):
                self._json(get_state())
            elif path.startswith("/api/price"):
                self._json(fetch_prices(SYMBOLS))
            elif path in ("/", "/index.html"):
                self._serve("app.html")
            elif path == "/research":
                self._serve("research.html")
            elif path == "/data":
                self._serve("data.html")
            elif path in ROUTES:
                self._serve("shell.html")
            else:
                super().do_GET()
        except Exception as e:
            self._json({"error": str(e)}, 503)

    def end_headers(self):
        if self.path.endswith((".html", "/")) or self.path in SHELLS:
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("PORT", 8765))
    migrate_legacy()

    print(f"币种 {', '.join(SYMBOLS)}  h={HORIZON}  赔付 {PAYOUT}  保本 {BREAKEVEN * 100:.2f}%", flush=True)
    for s in SYMBOLS:
        m = _metas[s]
        print(f"  {s}  训练 {m['n_train']:,} 条  截止 {m['trained_until']}", flush=True)
    print(f"逆势规则：|p-0.5|≥{THRESHOLD}  且  |ret_60|≥ 门槛  且  方向与趋势相反", flush=True)
    print("访问保护：已开启" if AUTH_USER else "访问保护：未开启（公网可读）", flush=True)

    if os.environ.get("QUIET_START"):
        print("推送：跳过启动消息（QUIET_START=1）", flush=True)
    else:
        announce(port)
    backfill()

    threading.Thread(target=recorder, daemon=True).start()
    threading.Thread(target=daily_worker, daemon=True).start()
    print(f"\n→ http://0.0.0.0:{port}\n", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
