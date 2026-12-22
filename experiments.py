"""Deney matrisi (E1–E3), varsayılan olarak nedensel ısınma modunda (causal_warmup=True).

E1 Ana karşılaştırma : F2, hedef=y, tüm politikalar (Lojistik Reg. dahil), B ∈ BUDGETS
E2 α duyarlılığı     : LinUCB α ızgarası × B × hedef (y / cy), F2
E3 Öznitelik ablasyonu: F0 / F1 / F2 × seçili politikalar, B=100
"""
import itertools
import multiprocessing as mp
import time

import pandas as pd

import config as C
import features as F
import metrics as M
import simulator as S
from data_loader import load

_INIT_KEY = None
_DATA = None
_SF = None


def _init(data_dir, causal_warmup):
    global _INIT_KEY, _DATA, _SF
    key = (str(data_dir), bool(causal_warmup))
    if _INIT_KEY != key:
        _DATA = load(data_dir)
        _SF = F.build_static_features(_DATA, C.WINDOWS, C.DELAY_DAYS, C.WARMUP_DAYS, causal_warmup=causal_warmup)
        _INIT_KEY = key


def spec_key(spec):
    return "|".join(f"{k}={v}" for k, v in sorted(spec.items()))


def runs_main():
    pol = [{"kind": "oracle"}, {"kind": "random"}, {"kind": "greedy"}, {"kind": "logreg", "lam": 1.0}]
    pol += [{"kind": "egreedy", "epsilon": e} for e in C.EPSILONS]
    pol += [{"kind": "linucb", "alpha": a} for a in (0.1, 0.3, 1.0)]
    for a in (0.3, 1.0):
        pol += [{"kind": "dlinucb", "alpha": a, "gamma": g} for g in C.GAMMAS]
        pol += [{"kind": "swlinucb", "alpha": a, "window": w} for w in C.SW_WINDOWS]
    return [("E1", p, "F2", B) for p in pol for B in C.BUDGETS]


def runs_alpha():
    out = []
    for tgt, a, B in itertools.product(("y", "cy"), C.ALPHAS, C.BUDGETS):
        p = {"kind": "greedy", "target": tgt} if a == 0 else {"kind": "linucb", "alpha": a, "target": tgt}
        out.append(("E2", p, "F2", B))
    return out


def runs_features():
    pol = [{"kind": "greedy"}, {"kind": "logreg", "lam": 1.0}, {"kind": "egreedy", "epsilon": 0.1},
           {"kind": "linucb", "alpha": 0.3}, {"kind": "dlinucb", "alpha": 0.3, "gamma": 0.95},
           {"kind": "swlinucb", "alpha": 0.3, "window": 28}, {"kind": "oracle"}]
    return [("E3", p, fs, 100) for p in pol for fs in ("F0", "F1", "F2")]


def _job(args):
    exp, spec, fs, B, seed = args
    df = S.run(_DATA, _SF, spec, fs, B, seed=seed, lam=C.LAMBDA)
    df["exp"], df["policy"], df["feature_set"], df["seed"] = exp, df.attrs["policy"], fs, seed
    df["target"] = spec.get("target", "y")
    df["spec"] = spec_key(spec)
    df["kind"] = spec["kind"]
    return df


def expand_seeds(runs, n_seeds, base_seed):
    jobs = []
    for exp, spec, fs, B in runs:
        seeds = [base_seed] if spec["kind"] == "oracle" else [base_seed + k for k in range(n_seeds)]
        jobs += [(exp, spec, fs, B, s) for s in seeds]
    return jobs


def run_all(data_dir=C.DATA_DIR, n_jobs=C.N_JOBS, n_seeds=C.N_SEEDS,
            which=("E1", "E2", "E3"), causal_warmup=C.CAUSAL_WARMUP):
    runs = []
    if "E1" in which:
        runs += runs_main()
    if "E2" in which:
        runs += runs_alpha()
    if "E3" in which:
        runs += runs_features()
    jobs = expand_seeds(runs, n_seeds, C.RANDOM_SEED)
    print(f"{len(jobs)} koşu, {n_jobs} işlemci (causal_warmup={causal_warmup})")
    t0 = time.perf_counter()
    _init(data_dir, causal_warmup)
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    if n_jobs > 1:
        with ctx.Pool(n_jobs, initializer=_init, initargs=(data_dir, causal_warmup)) as pool:
            dfs = pool.map(_job, jobs, chunksize=2)
    else:
        dfs = [_job(j) for j in jobs]
    daily = pd.concat(dfs, ignore_index=True)
    print(f"tamamlandı: {time.perf_counter() - t0:.0f} sn")
    return daily


def summary_table(daily, warmup_days=C.WARMUP_DAYS):
    keys = ["exp", "policy", "kind", "target", "feature_set", "B", "spec"]
    rows = []
    for k, g in daily.groupby(keys, sort=False):
        per_seed = pd.DataFrame([M.summarize(gs, warmup_days) for _, gs in g.groupby("seed")])
        row = dict(zip(keys, k))
        row["n_seed"] = len(per_seed)
        for col in per_seed.columns:
            row[col] = per_seed[col].mean()
            row[col + "_std"] = per_seed[col].std(ddof=1) if len(per_seed) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
