"""Günlük kısmi geri bildirimli (bandit feedback) simülasyon döngüsü.

Her gün t için:
  1. O günün işlemleri ve bağlamları hazırlanır (F öznitelikleri yalnızca < t günlerinin incelemeleri)
  2. Gerçek etiketler politikadan gizlenir (yalnızca Oracle görür)
  3. Politika B işlem seçer
  4. Yalnızca seçilenlerin etiketi açılır, r = c·y hesaplanır
  5. Model ve F-durumu yalnızca bu B işlemle güncellenir
Günlük döngü içinde işlem bazlı Python döngüsü yoktur.
"""
import time

import numpy as np
import pandas as pd

import features as F
from data_loader import TxData
from policies import make_policy

SCEN = (1, 2, 3)


def run(data: TxData, sf: F.StaticFeatures, spec: dict, feature_set: str, B: int,
        seed: int = 42, lam: float = 1.0, return_policy: bool = False, record_selection: bool = False):
    rng = np.random.default_rng(seed)
    names = F.feature_names(feature_set, sf)
    d = len(names)
    policy = make_policy(spec, d, lam, n_term=data.n_term)
    use_fb = "feedback" in F.FEATURE_SETS[feature_set]
    fb_state = F.FeedbackState(data.n_term, data.n_cust, data.n_days)

    rows, selections = [], []
    t0 = time.perf_counter()
    for t in range(data.n_days):
        sl = data.day_slice(t)
        c, y, scen = data.amount[sl], data.y[sl], data.scenario[sl]
        term, cust = data.term[sl], data.cust[sl]
        fb = fb_state.features(t, term, cust, sf.ratio_pos[sl]) if use_fb else None
        X = F.assemble(feature_set, sf, sl, fb)

        policy.begin_day(t, term)
        sel = policy.select(X, c, B, rng, y=y if policy.needs_labels else None)
        if record_selection:
            selections.append(np.sort(sel) + sl.start)

        # --- yalnızca seçilenlerin etiketi açılır
        ys, cs = y[sel], c[sel]
        policy.update(X[sel], ys, cs)
        policy.end_day()
        fb_state.record(t, term[sel], cust[sel], ys)

        # --- metrikler (simülatör tarafında; politika bunları görmez)
        reward = float((cs * ys).sum())
        cy = c * y
        k = min(B, len(cy))
        oracle_top = np.partition(cy, len(cy) - k)[len(cy) - k:]
        row = {
            "day": t, "B": B, "reward": reward,
            "oracle_reward": float(oracle_top.sum()),
            "n_fraud_sel": int(ys.sum()),
            "oracle_n_fraud": int((oracle_top > 0).sum()),
            "n_fraud_day": int(y.sum()),
            "fraud_amt_day": float(cy.sum()),
        }
        ss = scen[sel]
        for s in SCEN:
            m_all = scen == s
            m_sel = ss == s
            row[f"caught_amt_s{s}"] = float(cs[m_sel].sum())
            row[f"caught_cnt_s{s}"] = int(m_sel.sum())
            row[f"total_amt_s{s}"] = float(c[m_all].sum())
            row[f"total_cnt_s{s}"] = int(m_all.sum())
        rows.append(row)

    df = pd.DataFrame(rows)
    df["precision"] = df["n_fraud_sel"] / B
    df["oracle_precision"] = df["oracle_n_fraud"] / B
    df["regret"] = df["oracle_reward"] - df["reward"]
    df.attrs["runtime_s"] = time.perf_counter() - t0
    df.attrs["policy"] = policy.name
    if record_selection:
        df.attrs["selections"] = selections
    if return_policy:
        return df, policy, names
    return df
