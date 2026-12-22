"""Isınma dönemi ölçekleme istatistiklerinin duyarlılığı: standart vs nedensel mod (tüm aileler)."""
import json
import numpy as np
import pandas as pd
from scipy import stats

import final_experiments as FE
from analysis_final import label

rows = []
for r in FE.load_runs("warm"):
    m = r["meta"]
    d = r["daily"]
    w = d[d.day >= 30]
    rows.append(dict(
        ds=m["ds"], B=m["B"], kind=m["spec"]["kind"], spec=FE.skey(m["spec"]),
        label=label(m["spec"]), causal=bool(m.get("causal", False)), seed=m["seed"],
        ratio=w.reward.sum() / max(w.oracle_reward.sum(), 1e-9),
    ))
R = pd.DataFrame(rows)


def ci(x):
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    return [float(x.mean() - t * se), float(x.mean() + t * se)]


res = {}
for B in FE.BUDGETS:
    sub = R[R.B == B]
    gr = {m: sub[(sub.causal == m) & (sub.kind == "greedy")].groupby("ds").ratio.mean() for m in (False, True)}
    rec = {}
    specs = sub[sub.kind != "oracle"][["spec", "label"]].drop_duplicates().values.tolist()
    for sp, lab in specs:
        s_std = sub[(sub.causal == False) & (sub.spec == sp)].groupby("ds").ratio.mean()  # noqa: E712
        s_cau = sub[(sub.causal == True) & (sub.spec == sp)].groupby("ds").ratio.mean()   # noqa: E712
        dl = (s_cau - s_std) * 100
        entry = dict(
            label=lab,
            std=float(s_std.mean() * 100),
            cau=float(s_cau.mean() * 100),
            delta=float(dl.mean()),
            delta_ci=ci(dl),
            p=float(stats.ttest_1samp(dl, 0).pvalue),
            max_abs=float(dl.abs().max()),
        )
        if sp != "kind=greedy":
            for mode, nm, ser in ((False, "std", s_std), (True, "cau", s_cau)):
                diff = (ser - gr[mode]) * 100
                entry["diff_" + nm] = dict(
                    mean=float(diff.mean()), ci=ci(diff),
                    wins=int((diff > 0).sum()), n_ds=len(diff),
                    p=float(stats.ttest_1samp(diff, 0).pvalue),
                )
        rec[sp] = entry
    res[B] = rec

with open(FE.OUT / "warm_analiz.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)

for B, rec in res.items():
    print(f"=== B = {B} ===")
    for sp, v in rec.items():
        d_cau = v.get("diff_cau")
        tail = f" | Greedy farkı(nedensel)={d_cau['mean']:+.2f} (p={d_cau['p']:.3f}, {d_cau['wins']}/{d_cau['n_ds']})" if d_cau else ""
        print(f"  {v['label']:<28} std={v['std']:.2f}% cau={v['cau']:.2f}% Δ={v['delta']:+.2f} (p={v['p']:.3f}){tail}")
