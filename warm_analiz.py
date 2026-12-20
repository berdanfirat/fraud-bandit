"""Isınma dönemi ölçekleme istatistiklerinin duyarlılığı: standart ve nedensel mod karşılaştırması."""
import json, numpy as np, pandas as pd
from scipy import stats
import final_experiments as FE
rows = []
for r in FE.load_runs("warm"):
    m = r["meta"]; d = r["daily"]; w = d[d.day >= 30]
    rows.append(dict(ds=m["ds"], B=m["B"], kind=m["spec"]["kind"], causal=bool(m.get("causal", False)), seed=m["seed"], ratio=w.reward.sum() / w.oracle_reward.sum()))
R = pd.DataFrame(rows)
def ci(x):
    n = len(x); se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1); return [float(x.mean() - t * se), float(x.mean() + t * se)]
res = {}
for B in FE.BUDGETS:
    out = {mode: (R[(R.B == B) & (R.causal == mode) & (R.kind == "greedy")].groupby("ds").ratio.mean(),
                  R[(R.B == B) & (R.causal == mode) & (R.kind == "linucb")].groupby("ds").ratio.mean()) for mode in (False, True)}
    rec = {}
    for k, idx in (("greedy", 0), ("linucb", 1)):
        std, cau = out[False][idx], out[True][idx]; dl = (cau - std) * 100
        rec[k] = dict(std=float(std.mean() * 100), cau=float(cau.mean() * 100), delta=float(dl.mean()), delta_ci=ci(dl), p=float(stats.ttest_1samp(dl, 0).pvalue), max_abs=float(dl.abs().max()))
    for mode, nm in ((False, "std"), (True, "cau")):
        diff = (out[mode][1] - out[mode][0]) * 100
        rec["diff_" + nm] = dict(mean=float(diff.mean()), ci=ci(diff), wins=int((diff > 0).sum()), p=float(stats.ttest_1samp(diff, 0).pvalue))
    res[B] = rec
json.dump(res, open(FE.OUT / "warm_analiz.json", "w"), indent=1)
for B, v in res.items():
    print(B, {k: {kk: (np.round(vv, 3).tolist() if isinstance(vv, list) else round(vv, 3)) for kk, vv in x.items()} for k, x in v.items()})
