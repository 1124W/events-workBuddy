"""企业微信群机器人推送。

配置（二选一，放在环境变量里，不要写进代码）
--------------------------------------------
    set WECOM_WEBHOOK=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxx
    set WECOM_KEY=xxxx

拿 key 的方式：企业微信群 → 右上角 ··· → 群机器人 → 添加机器人 → 复制 Webhook 地址。
注意是**群机器人**，不是企业应用消息——群机器人不需要企业管理员权限，个人也能建群。

推送策略
--------
只在三条件齐备（actionable）时推送，观望一律不推。原因是一天 48 个窗口，
如果条条都推，两小时后你就会把群消息免打扰，等于没有推送。

每个窗口最多推一次，靠 out/push_state.json 去重，脚本重启也不会重复轰炸。

用法
----
    python -m live.notify --test              # 发一条测试消息
    python -m live.notify --text "自定义内容"  # 发一段纯文本
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "out" / "push_state.json"
MAX_STATE = 500          # 去重记录最多保留多少条
CST = timezone(timedelta(hours=8))


def _endpoint() -> str:
    url = os.environ.get("WECOM_WEBHOOK", "").strip()
    if url:
        return url
    key = os.environ.get("WECOM_KEY", "").strip()
    if key:
        return f"https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key={key}"
    return ""


def enabled() -> bool:
    """没配环境变量时返回 False，调用方据此跳过推送，不报错。"""
    return bool(_endpoint())


def send_markdown(content: str, timeout: int = 8, retries: int = 2) -> bool:
    """发 markdown 消息。失败只打印，不抛异常——推送不该拖垮策略。"""
    url = _endpoint()
    if not url:
        print("[notify] 未配置 WECOM_WEBHOOK / WECOM_KEY，跳过推送", flush=True)
        return False

    # 企业微信 markdown 上限 4096 字节，留余量
    body = json.dumps(
        {"msgtype": "markdown", "markdown": {"content": content[:3800]}},
        ensure_ascii=False,
    ).encode("utf-8")

    for i in range(retries + 1):
        try:
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                res = json.loads(r.read().decode("utf-8"))
            if res.get("errcode") == 0:
                return True
            print(f"[notify] 企业微信拒绝：{res.get('errcode')} {res.get('errmsg')}", flush=True)
            return False
        except Exception as e:                       # 网络抖动重试，最后一次放弃
            if i == retries:
                print(f"[notify] 推送失败：{e}", flush=True)
                return False
            time.sleep(1.5)
    return False


# ---------------------------------------------------------------- 去重
def _load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(d: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    if len(d) > MAX_STATE:
        keep = sorted(d.items(), key=lambda kv: kv[1])[-MAX_STATE:]
        d = dict(keep)
    STATE.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def window_key(symbol: str, ts: datetime) -> str:
    """定位到所属 30 分钟窗口，作为去重键。"""
    t = ts.astimezone(timezone.utc)
    t = t.replace(minute=0 if t.minute < 30 else 30, second=0, microsecond=0)
    return f"{symbol}|{t.isoformat()}"


def already_pushed(key: str) -> bool:
    return key in _load_state()


def mark_pushed(key: str) -> None:
    d = _load_state()
    d[key] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _save_state(d)


# ---------------------------------------------------------------- 消息
def signal_text(symbol: str, side: str, p: float, ret60: float, price: float,
                window_start: datetime, win_rate: float = 0.5631,
                ev: float = 0.0417, payout: float = 0.85) -> str:
    """把一次开单信号渲染成企业微信 markdown。

    side: long（做涨）/ short（做跌）。颜色按国内习惯：涨用橙红，跌用绿。
    """
    is_long = side == "long"
    color = "warning" if is_long else "info"
    action = "做涨" if is_long else "做跌"
    coin = symbol.replace("USDT", "")
    w0 = window_start.astimezone(CST)
    w1 = w0 + timedelta(minutes=30)
    be = 1 / (1 + payout)

    return (
        f'<font color="{color}">**{coin} {action}信号**</font>\n'
        f"> 窗口 {w0:%H:%M} → {w1:%H:%M}（北京）\n"
        f"> 触发价 {price:,.2f}\n"
        f"> p(涨) {p:.4f} · 置信 {abs(p - 0.5):.3f}\n"
        f"> 60 分钟 {ret60:+.1f}bp · 逆势\n\n"
        f"历史胜率 {win_rate * 100:.2f}% · EV {ev * 100:+.2f}%/笔\n"
        f"保本 {be * 100:.2f}% · 单注建议 ≤0.5% 本金"
    )


def push_signal(symbol: str, side: str, p: float, ret60: float, price: float,
                window_start: datetime, **kw) -> bool:
    """带去重的信号推送。同一窗口只发一次。"""
    if not enabled():
        return False
    key = window_key(symbol, window_start)
    if already_pushed(key):
        return False
    ok = send_markdown(signal_text(symbol, side, p, ret60, price, window_start, **kw))
    if ok:
        mark_pushed(key)
    return ok


def daily_text(day, rows: list[dict], cum: dict, payout: float = 0.85) -> str:
    """每日战报。rows 每个币一行，cum 是累计口径。"""
    lines = [f"**每日战报 {day:%Y-%m-%d}**", ""]
    total_n = total_w = total_l = 0
    total_pnl = 0.0
    for r in rows:
        coin = r["symbol"].replace("USDT", "")
        if not r["n"]:
            lines.append(f"> {coin} 无开单")
            continue
        lines.append(
            f"> {coin} {r['n']} 笔 · {r['w']} 胜 {r['l']} 负 · "
            f"胜率 {r['win'] * 100:.1f}% · 盈亏 {r['pnl']:+.2f}"
        )
        total_n += r["n"]; total_w += r["w"]; total_l += r["l"]; total_pnl += r["pnl"]

    be = 1 / (1 + payout)
    if total_n:
        wr = total_w / total_n
        flag = "高于" if wr > be else "低于"
        lines += [
            "",
            f"**合计 {total_n} 笔 · {total_w} 胜 {total_l} 负 · "
            f"{wr * 100:.1f}% · {total_pnl:+.2f} 单位**",
            f"胜率{flag}保本线 {be * 100:.2f}%",
        ]
    else:
        lines += ["", "**今天没有触发任何信号**", "三个条件同时满足才开单，空仓也是常态。"]

    if cum.get("n"):
        lines.append(
            f"累计 {cum['n']} 笔 · {cum['win'] * 100:.1f}% · {cum['pnl']:+.2f} 单位"
        )
    return "\n".join(lines)


def push_daily(day, rows: list[dict], cum: dict, payout: float = 0.85) -> bool:
    if not enabled():
        return False
    return send_markdown(daily_text(day, rows, cum, payout))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="发一条测试消息")
    ap.add_argument("--text", default="", help="直接发一段 markdown 文本")
    a = ap.parse_args()

    if not enabled():
        raise SystemExit(
            "未配置推送地址。先设置环境变量：\n"
            "  set WECOM_WEBHOOK=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=你的key\n"
            "（key 在企业微信群 → 设置 → 群机器人 → 添加机器人 里复制）"
        )

    if a.text:
        ok = send_markdown(a.text)
    else:
        ok = send_markdown(
            "**推送通道已连通**\n"
            "> 事件合约信号台 · 测试消息\n\n"
            "后续只在这三条件同时满足时推送：\n"
            "置信 ≥0.12 · 60 分钟波动 ≥ 门槛 · 方向逆势"
        )
    print("发送成功" if ok else "发送失败", flush=True)


if __name__ == "__main__":
    main()
