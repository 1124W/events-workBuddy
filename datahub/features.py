"""1 分钟 K 线 → 事件合约样本集。

约定：
  - 每根 bar 的收盘价 close[t] 视为该时刻可观测的"当前价"
  - 在该时刻下注，预测 t → t+k 分钟的涨跌（k = horizon）
  - 所有特征只用 <= t 的信息；标签用 t+k，二者严格分离，不存在未来函数

事件合约的收益结构：
  - 赢：+payout_b 倍本金；输：-1 倍本金
  - 保本胜率 = 1 / (1 + payout_b)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BP = 1e4  # 基点


def build_features(bars: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """构造特征与标签。返回的 DataFrame 已删除含 NaN 的行。"""
    df = bars.copy()
    c = df["close"]
    logp = np.log(c)

    # ---- 动量类：多周期对数收益（bp）----
    for w in (1, 2, 3, 5, 10, 15, 30, 60):
        df[f"ret_{w}"] = logp.diff(w) * BP

    # ---- 成交不平衡：taker 主动买占比 ----
    imbalance = (2 * df["taker_buy_base"] - df["volume"]) / df["volume"].replace(0, np.nan)
    df["imb"] = imbalance
    for w in (5, 15, 60):
        df[f"imb_ma{w}"] = imbalance.rolling(w).mean()
        df[f"imb_std{w}"] = imbalance.rolling(w).std()

    # ---- 成交活跃度（相对自身历史）----
    for w in (15, 60):
        vol_ma = df["volume"].rolling(w).mean()
        vol_sd = df["volume"].rolling(w).std()
        df[f"vol_z{w}"] = (df["volume"] - vol_ma) / vol_sd.replace(0, np.nan)
        cnt_ma = df["trades"].rolling(w).mean()
        cnt_sd = df["trades"].rolling(w).std()
        df[f"cnt_z{w}"] = (df["trades"] - cnt_ma) / cnt_sd.replace(0, np.nan)

    # ---- 平均单笔金额（大单/机构参与代理）----
    avg_ticket = df["quote_volume"] / df["trades"].replace(0, np.nan)
    df["ticket_z60"] = (avg_ticket - avg_ticket.rolling(60).mean()) / avg_ticket.rolling(60).std().replace(0, np.nan)

    # ---- 波动率状态 ----
    r1 = df["ret_1"]
    for w in (15, 60):
        df[f"rv_{w}"] = r1.rolling(w).std()
    df["rv_ratio"] = df["rv_15"] / df["rv_60"].replace(0, np.nan)

    # ---- 收盘价在当根 K 线区间中的位置 ----
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["clv"] = (df["close"] - df["low"]) / rng - 0.5

    # ---- 冲击成本代理：单位成交额推动的价格变动 ----
    df["amihud"] = (r1.abs() / (df["quote_volume"] / 1e6)).replace([np.inf, -np.inf], np.nan)
    df["amihud_z60"] = (df["amihud"] - df["amihud"].rolling(60).mean()) / df["amihud"].rolling(60).std().replace(0, np.nan)

    # ---- 日内周期（加密 24h 交易，用 sin/cos 编码小时）----
    hour = df["ts"].dt.hour + df["ts"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # ---- 平滑过的动量（去噪）----
    df["ret_5_smooth"] = df["ret_1"].rolling(5).mean()
    df["ret_15_smooth"] = df["ret_1"].rolling(15).mean()

    # ---- 标签：未来 horizon 分钟的方向，严格"涨才算赢"（平局按输处理）----
    fwd = (logp.shift(-horizon) - logp) * BP
    df["fwd_bp"] = fwd
    df["y"] = (fwd > 0).astype("float")
    df.loc[fwd.isna(), "y"] = np.nan

    return df


FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_15", "ret_30", "ret_60",
    "imb", "imb_ma5", "imb_ma15", "imb_ma60", "imb_std15", "imb_std60",
    "vol_z15", "vol_z60", "cnt_z15", "cnt_z60", "ticket_z60",
    "rv_15", "rv_60", "rv_ratio", "clv", "amihud_z60",
    "hour_sin", "hour_cos", "ret_5_smooth", "ret_15_smooth",
]


def make_dataset(bars: pd.DataFrame, horizon: int = 1,
                 drop_flat: bool = True) -> pd.DataFrame:
    """组装样本。

    drop_flat=True 时剔除"到期末价格完全没动"的样本。

    为什么必须剔除：
      分钟级行情里有 3% 左右的 bar 收盘价与前一根完全相同。若把这类样本
      标成 y=0（等于"没涨"），模型会学到"低波动 → 该判跌"，于是在低波动
      时段集中预测下跌。而这段时期恰好价格真的不动，评估时若把"不动"算成
      做跌胜利，就会凭空多出几个百分点的胜率。

      实际下注时无法预知会不会平局，所以正确做法是：训练和评估都只针对
      "价格确实发生了变动"的情形，平局按平台规则单独结算（通常退款）。
    """
    df = build_features(bars, horizon)
    df = df.dropna(subset=FEATURES + ["y", "fwd_bp"]).reset_index(drop=True)

    flat_share = float((df["fwd_bp"] == 0).mean())
    df.attrs["flat_share"] = flat_share

    if drop_flat:
        df = df[df["fwd_bp"] != 0].reset_index(drop=True)
        df.attrs["flat_share"] = flat_share
    return df


def breakeven_winrate(payout_b: float) -> float:
    """赢 +b、输 -1 时的保本胜率。"""
    return 1.0 / (1.0 + payout_b)
