"""Ek tanılar:
  1) E1 eşleştirilmiş blok bootstrap (Tablo 5.3: LinUCB ve Lojistik Reg. vs Greedy)
  2) Sentetik gerçek kavram kayması kontrolü (Bölüm 5.9: t=90'da P(y|x) kural değişimi)
  3) c·y hedefinde soğuk başlangıç (t=0) eşitlik bozma kontrolü (Bölüm 5.8)
  4) δ ∈ {3, 7, 14}, F0, B=100 çoklu veri kümesi kontrolü (Bölüm 5.14)
"""
import copy
import json
import numpy as np
import pandas as pd
from scipy import stats

import config as C
import data_loader as DL
import features as F
import final_experiments as FE
import policies as P
import simulator as S


def block_bootstrap(daily_path):
    d = pd.read_csv(daily_path)
    e1 = d[(d.exp == "E1") & (d.day >= 30)]
    rng = np.random.default_rng(42)
    out = {}
    for name, sp in (("linucb_0.3", "alpha=0.3|kind=linucb"), ("logreg_1.0", "kind=logreg|lam=1.0")):
        out[name] = {}
        for B in C.BUDGETS:
            g0 = e1[(e1.B == B) & (e1.spec == "kind=greedy")].groupby("day")[["reward", "oracle_reward"]].mean()
            g1 = e1[(e1.B == B) & (e1.spec == sp)].groupby("day")[["reward", "oracle_reward"]].mean()
            if g1.empty:
                continue
            diff = (g1.reward - g0.reward).to_numpy()
            oracle_sum = float(g0.oracle_reward.sum())
            blocks = [diff[i:i + 7] for i in range(0, len(diff), 7)]
            n_blk = len(blocks)
            boots = np.array([
                np.concatenate([blocks[k] for k in rng.integers(0, n_blk, size=n_blk)])[:len(diff)].sum()
                for _ in range(4000)
            ])
            out[name][B] = dict(
                total_diff=float(diff.sum()),
                ci95=[float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                ratio_diff_pts=float(100 * diff.sum() / oracle_sum),
                win_day_rate=float((diff > 0).mean()),
            )
    return out


def real_concept_drift_check(d0):
    """t >= 90 gününde gerçek kavram kayması:
      - Eski kural (Senaryo 1: tutar > 220) t >= 90'da kapatılır (temiz olur).
      - Yeni kural: t >= 90'da gece (hour < 6) ve 140 <= tutar <= 220 işlemleri sahte olur.
    """
    d_drift = copy.copy(d0)
    y = d0.y.copy()
    sc = d0.scenario.copy()
    post = d0.day >= 90
    s1_post = post & (sc == 1)
    y[s1_post] = 0
    sc[s1_post] = 0
    new_rule = post & (d0.hour < 6) & (d0.amount >= 140.0) & (d0.amount <= 220.0) & (y == 0)
    y[new_rule] = 1
    sc[new_rule] = 1
    d_drift.y = y
    d_drift.scenario = sc

    sf = F.build_static_features(d_drift, C.WINDOWS, C.DELAY_DAYS, C.WARMUP_DAYS, causal_warmup=C.CAUSAL_WARMUP)
    specs = [
        ("Greedy", {"kind": "greedy"}),
        ("Lojistik Reg. (λ=1)", {"kind": "logreg", "lam": 1.0}),
        ("LinUCB (α=0,3)", {"kind": "linucb", "alpha": 0.3}),
        ("D-LinUCB (α=0,3; γ=0,90)", {"kind": "dlinucb", "alpha": 0.3, "gamma": 0.90}),
        ("D-LinUCB (α=0,3; γ=0,95)", {"kind": "dlinucb", "alpha": 0.3, "gamma": 0.95}),
        ("SW-LinUCB (α=0,3; W=14)", {"kind": "swlinucb", "alpha": 0.3, "window": 14}),
        ("SW-LinUCB (α=0,3; W=28)", {"kind": "swlinucb", "alpha": 0.3, "window": 28}),
    ]
    res = {"n_removed_s1": int(s1_post.sum()), "n_injected_new_rule": int(new_rule.sum()), "results": {}}
    for B in (50, 100):
        res["results"][B] = []
        for lab, sp in specs:
            seeds = [42, 43, 44] if sp["kind"] in ("greedy", "logreg") else [42]
            pre_r, post_r, post_s1 = [], [], []
            for sd in seeds:
                df = S.run(d_drift, sf, sp, "F2", B, seed=sd, lam=C.LAMBDA)
                w_pre = df[(df.day >= 30) & (df.day < 90)]
                w_post = df[df.day >= 90]
                pre_r.append(w_pre.reward.sum() / max(w_pre.oracle_reward.sum(), 1e-9))
                post_r.append(w_post.reward.sum() / max(w_post.oracle_reward.sum(), 1e-9))
                post_s1.append(w_post.caught_cnt_s1.sum() / max(w_post.total_cnt_s1.sum(), 1))
            res["results"][B].append(dict(
                policy=lab,
                pre_ratio=float(np.mean(pre_r)),
                post_ratio=float(np.mean(post_r)),
                post_new_rule_catch=float(np.mean(post_s1)),
            ))
    return res


def cy_cold_start_check(d0):
    """Bölüm 5.8: c·y hedefinde t=0 rastgele eşitlik bozma testi."""
    sf = F.build_static_features(d0, C.WINDOWS, C.DELAY_DAYS, C.WARMUP_DAYS, causal_warmup=C.CAUSAL_WARMUP)
    orig_sel, orig_bd = P.LinUCB.select, P.LinUCB.begin_day
    out = {}
    for B in C.BUDGETS:
        # 1) Greedy (target=cy)
        g_vals = []
        for sd in (42, 43, 44):
            df = S.run(d0, sf, {"kind": "greedy", "target": "cy"}, "F2", B, seed=sd)
            w = df[df.day >= 30]
            g_vals.append(w.reward.sum() / w.oracle_reward.sum())
        # 2) Standart LinUCB (target=cy, alpha=0.3)
        df = S.run(d0, sf, {"kind": "linucb", "alpha": 0.3, "target": "cy"}, "F2", B, seed=42)
        w = df[df.day >= 30]
        std_val = float(w.reward.sum() / w.oracle_reward.sum())

        # 3) İlk gün (t=0, theta=0 iken) rastgele seçen LinUCB (target=cy, alpha=0.3)
        def bd_wrap(self, t, term):
            self._t_diag = t
            orig_bd(self, t, term)

        def sel_wrap(self, X, c, B_, rng, y=None):
            if getattr(self, "_t_diag", 1) == 0:
                return rng.choice(X.shape[0], size=min(B_, X.shape[0]), replace=False)
            return orig_sel(self, X, c, B_, rng, y=y)

        P.LinUCB.begin_day, P.LinUCB.select = bd_wrap, sel_wrap
        r_vals = []
        try:
            for sd in (42, 43, 44):
                df = S.run(d0, sf, {"kind": "linucb", "alpha": 0.3, "target": "cy"}, "F2", B, seed=sd)
                w = df[df.day >= 30]
                r_vals.append(w.reward.sum() / w.oracle_reward.sum())
        finally:
            P.LinUCB.begin_day, P.LinUCB.select = orig_bd, orig_sel

        out[B] = dict(
            greedy_cy=float(np.mean(g_vals)),
            linucb_cy_std=std_val,
            linucb_cy_rand_day0=float(np.mean(r_vals)),
            linucb_cy_rand_day0_std=float(np.std(r_vals, ddof=1)),
        )
    return out


def delay14_f0_multiseed_check():
    """Bölüm 5.14: δ ∈ {3, 7, 14}, F0, B=100 üzerinde 6 veri kümesinde Greedy vs LinUCB(0.01) vs LinUCB(0.3)."""
    out = {}
    for delay in (3, 7, 14):
        gr_ds, l01_ds, l30_ds = [], [], []
        for ds in range(6):
            d = DL.load_pickle(FE.SIMDIR / f"seed{ds}.pkl")
            sf = F.build_static_features(d, C.WINDOWS, delay, C.WARMUP_DAYS, causal_warmup=C.CAUSAL_WARMUP)
            gv = []
            for sd in (42, 43, 44):
                df = S.run(d, sf, {"kind": "greedy"}, "F0", 100, seed=sd)
                w = df[df.day >= 30]
                gv.append(w.reward.sum() / w.oracle_reward.sum())
            gr_ds.append(np.mean(gv))
            for arr, a in ((l01_ds, 0.01), (l30_ds, 0.3)):
                df = S.run(d, sf, {"kind": "linucb", "alpha": a}, "F0", 100, seed=42)
                w = df[df.day >= 30]
                arr.append(w.reward.sum() / w.oracle_reward.sum())
        gr_ds, l01_ds, l30_ds = map(np.array, (gr_ds, l01_ds, l30_ds))
        d01 = (l01_ds - gr_ds) * 100
        d30 = (l30_ds - gr_ds) * 100
        out[delay] = dict(
            greedy_mean=float(gr_ds.mean() * 100),
            lin001_mean=float(l01_ds.mean() * 100),
            lin001_diff=float(d01.mean()),
            lin001_p=float(stats.ttest_1samp(d01, 0).pvalue),
            lin001_wins=int((d01 > 0).sum()),
            lin030_mean=float(l30_ds.mean() * 100),
            lin030_diff=float(d30.mean()),
            lin030_p=float(stats.ttest_1samp(d30, 0).pvalue),
            lin030_wins=int((d30 > 0).sum()),
        )
    return out


def main():
    d0 = DL.load_pickle(FE.SIMDIR / "seed0.pkl")
    out = {}
    print("1/4 Blok bootstrap (E1)...")
    out["block_bootstrap"] = block_bootstrap(FE.RESULTS_E123 / "gunluk_sonuclar.csv.gz")
    print("2/4 Sentetik gerçek kavram kayması...")
    out["real_drift"] = real_concept_drift_check(d0)
    print("3/4 c·y soğuk başlangıç kontrolü...")
    out["cy_cold_start"] = cy_cold_start_check(d0)
    print("4/4 δ ∈ {3,7,14} F0 çoklu veri kümesi kontrolü...")
    out["delay_f0_6ds"] = delay14_f0_multiseed_check()

    with open(FE.OUT / "ek_tanilar.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
