"""Günlük simülasyon kayıtlarından özet metrikler."""
import numpy as np
import pandas as pd


def summarize(daily: pd.DataFrame, warmup_days: int = 30) -> dict:
    """Isınma sonrası dönem (gün >= warmup_days) için özet."""
    d = daily[daily["day"] >= warmup_days]
    out = {
        "onlenen_kayip": d["reward"].sum(),
        "oracle_kayip": d["oracle_reward"].sum(),
        "toplam_fraud_tutari": d["fraud_amt_day"].sum(),
        "pismanlik": d["regret"].sum(),
        "oracle_orani": d["reward"].sum() / max(d["oracle_reward"].sum(), 1e-9),
        "precision_at_B": d["precision"].mean(),
        "oracle_precision_at_B": d["oracle_precision"].mean(),
    }
    for s in (1, 2, 3):
        out[f"s{s}_yakalanan_tutar"] = d[f"caught_amt_s{s}"].sum()
        out[f"s{s}_tutar_yakalama"] = d[f"caught_amt_s{s}"].sum() / max(d[f"total_amt_s{s}"].sum(), 1e-9)
        out[f"s{s}_adet_yakalama"] = d[f"caught_cnt_s{s}"].sum() / max(d[f"total_cnt_s{s}"].sum(), 1)
    return out


def cumulative(daily: pd.DataFrame) -> pd.DataFrame:
    c = daily[["day"]].copy()
    c["kum_onlenen"] = daily["reward"].cumsum()
    c["kum_oracle"] = daily["oracle_reward"].cumsum()
    c["kum_pismanlik"] = daily["regret"].cumsum()
    c["precision"] = daily["precision"]
    c["precision_ma7"] = daily["precision"].rolling(7, min_periods=1).mean()
    return c
