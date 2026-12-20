"""ULB (Le Borgne & Bontempi, Fraud Detection Handbook) işlem simülatörünün tohum parametreli kopyası.

Orijinal kodla aynı üretim kuralları (müşteri/terminal profilleri, Poisson işlem sayısı, normal tutar,
Senaryo 1/2/3) kullanılır. Tek fark: tüm rastgelelik tohumlarına `seed` ofseti eklenir.
seed=0 verilirse orijinal veri kümesi (handbook'un hazır .pkl çıktısı) yeniden üretilir.
Senaryo ekleme adımı, 1,75 milyon satırda isin() taramasını önlemek için NumPy ile vektörize edilmiştir.
"""
import random

import numpy as np
import pandas as pd

START = "2018-04-01"


def customer_profiles(n, seed):
    rs = 1000 * seed
    np.random.seed(rs)
    rows = []
    for cid in range(n):
        x, y = np.random.uniform(0, 100, 2).astype(np.float32)
        mean_amount = np.random.uniform(5, 100)
        std_amount = mean_amount / 2
        mean_nb = np.random.uniform(0, 4)
        rows.append([cid, x, y, mean_amount, std_amount, mean_nb])
    return pd.DataFrame(rows, columns=["CUSTOMER_ID", "x_customer_id", "y_customer_id", "mean_amount", "std_amount", "mean_nb_tx_per_day"])


def terminal_profiles(n, seed):
    np.random.seed(1000 * seed + 1)
    rows = [[tid, *np.random.uniform(0, 100, 2).astype(np.float32)] for tid in range(n)]
    return pd.DataFrame(rows, columns=["TERMINAL_ID", "x_terminal_id", "y_terminal_id"])


def tx_for_customer(cp, avail, seed, nb_days):
    cid = int(cp.CUSTOMER_ID)
    random.seed(cid + 100000 * seed)
    np.random.seed(cid + 100000 * seed)
    out = []
    for day in range(nb_days):
        nb_tx = np.random.poisson(cp.mean_nb_tx_per_day)
        for _ in range(nb_tx):
            time_tx = int(np.random.normal(86400 / 2, 20000))
            if 0 < time_tx < 86400:
                amount = np.random.normal(cp.mean_amount, cp.std_amount)
                if amount < 0:
                    amount = np.random.uniform(0, cp.mean_amount * 2)
                amount = np.round(amount, decimals=2)
                if len(avail) > 0:
                    out.append((time_tx + day * 86400, day, cid, random.choice(avail), amount))
    return out


def generate_chunk(cust, term, ids, seed, nb_days=183, r=5):
    xy = term[["x_terminal_id", "y_terminal_id"]].values.astype(float)
    rows = []
    for i in ids:
        cp = cust.iloc[i]
        d = np.sqrt(((xy - np.array([cp.x_customer_id, cp.y_customer_id], dtype=float)) ** 2).sum(axis=1))
        avail = list(np.where(d < r)[0])
        rows += tx_for_customer(cp, avail, seed, nb_days)
    return pd.DataFrame(rows, columns=["TX_TIME_SECONDS", "TX_TIME_DAYS", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT"])


def finalize(tx, term_ids, cust_ids, seed):
    """Zaman sırala, TRANSACTION_ID ata, Senaryo 1/2/3 ekle (orijinal mantık)."""
    tx = tx.copy()
    tx["TX_DATETIME"] = pd.to_datetime(tx["TX_TIME_SECONDS"], unit="s", origin=START)
    tx = tx.sort_values("TX_DATETIME", kind="mergesort").reset_index(drop=True)
    tx.insert(0, "TRANSACTION_ID", np.arange(len(tx)))
    day = tx["TX_TIME_DAYS"].to_numpy()
    amt = tx["TX_AMOUNT"].to_numpy().copy()
    cust = tx["CUSTOMER_ID"].to_numpy(); term = tx["TERMINAL_ID"].to_numpy()
    fraud = np.zeros(len(tx), dtype=np.int8); scen = np.zeros(len(tx), dtype=np.int8)
    m1 = amt > 220
    fraud[m1] = 1; scen[m1] = 1
    ptr = np.searchsorted(day, np.arange(day.max() + 2))
    tser = pd.Series(term_ids); cser = pd.Series(cust_ids)
    for d in range(int(day.max())):
        comp = tser.sample(n=2, random_state=d + 1000 * seed).values
        lo, hi = ptr[d], ptr[min(d + 28, len(ptr) - 1)]
        idx = lo + np.flatnonzero(np.isin(term[lo:hi], comp))
        fraud[idx] = 1; scen[idx] = 2
    for d in range(int(day.max())):
        comp = cser.sample(n=3, random_state=d + 1000 * seed).values
        lo, hi = ptr[d], ptr[min(d + 14, len(ptr) - 1)]
        idx = lo + np.flatnonzero(np.isin(cust[lo:hi], comp))
        random.seed(d + 1000 * seed)
        pick = random.sample(list(idx), k=int(len(idx) / 3))
        pick = np.array(pick, dtype=np.int64)
        amt[pick] = amt[pick] * 5
        fraud[pick] = 1; scen[pick] = 3
    tx["TX_AMOUNT"] = amt; tx["TX_FRAUD"] = fraud; tx["TX_FRAUD_SCENARIO"] = scen
    return tx
