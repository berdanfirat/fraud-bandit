"""Son aşama deneylerinin analizi: tablolar (JSON) ve şekiller."""
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

import final_experiments as FE
import metrics as M

OUT = FE.OUT
runs = FE.load_runs()
sel = json.load(open(OUT / "selected.json"))
FAM = {"greedy": "Greedy", "egreedy": "ε-Greedy", "linucb": "LinUCB", "dlinucb": "D-LinUCB", "swlinucb": "SW-LinUCB",
       "ts": "Thompson", "hybrid": "Hibrit LinUCB", "oracle": "Oracle", "random": "Rastgele"}


def label(sp):
    k = sp["kind"]
    if k == "egreedy": return f"ε-Greedy (ε={sp['epsilon']:g})"
    if k == "linucb": return f"LinUCB (α={sp['alpha']:g})"
    if k == "dlinucb": return f"D-LinUCB (α={sp['alpha']:g}; γ={sp['gamma']:g})"
    if k == "swlinucb": return f"SW-LinUCB (α={sp['alpha']:g}; W={sp['window']})"
    if k == "ts": return f"Thompson (v={sp['v']:g})"
    if k == "hybrid": return f"Hibrit LinUCB (α_u={sp['alpha_u']:g})"
    return FAM[k]


def rows_df():
    rs = []
    for r in runs:
        m = r["meta"]; d = r["daily"]
        base = dict(stage=m["stage"], ds=m["ds"], fs=m["fs"], B=m["B"], seed=m["seed"], delay=m["delay"], rate=m["rate"],
                    kind=m["spec"]["kind"], spec=FE.skey(m["spec"]), label=label(m["spec"]))
        for name, (lo, hi) in {"all": (30, 182), "tune": FE.TUNE, "test": FE.TEST}.items():
            w = d[(d.day >= lo) & (d.day <= hi)]
            base[f"ratio_{name}"] = w.reward.sum() / max(w.oracle_reward.sum(), 1e-9)
            base[f"loss_{name}"] = w.reward.sum(); base[f"regret_{name}"] = w.regret.sum()
            base[f"s2_{name}"] = w.caught_cnt_s2.sum() / max(w.total_cnt_s2.sum(), 1)
            base[f"s3_{name}"] = w.caught_cnt_s3.sum() / max(w.total_cnt_s3.sum(), 1)
            base[f"prec_{name}"] = w.precision.mean()
        rs.append(base)
    return pd.DataFrame(rs)


R = rows_df()
R.to_csv(OUT / "ozet_final_kosular.csv", index=False)
res = {}

# ---------- 1) ayar / test (özgün veri, F2)
tab = []
for B in FE.BUDGETS:
    for fam in ("egreedy", "linucb", "dlinucb", "swlinucb", "ts", "hybrid"):
        s = sel[f"{fam}|F2|{B}"]; sp = s["spec"]
        g = R[(R.stage == "tune") & (R.ds == 0) & (R.fs == "F2") & (R.B == B) & (R.spec == FE.skey(sp))]
        tab.append(dict(B=B, fam=fam, label=label(sp), tune=g.ratio_tune.mean(), test=g.ratio_test.mean(), test_std=g.ratio_test.std(ddof=1) if len(g) > 1 else 0.0))
    for kind in ("greedy", "random", "oracle"):
        g = R[(R.stage == "tune") & (R.ds == 0) & (R.fs == "F2") & (R.B == B) & (R.kind == kind)]
        tab.append(dict(B=B, fam=kind, label=FAM[kind], tune=g.ratio_tune.mean(), test=g.ratio_test.mean(), test_std=g.ratio_test.std(ddof=1) if len(g) > 1 else 0.0))
res["tune_test"] = tab

# ---------- 2) 5 bağımsız veri kümesi (tüm değerlendirme dönemi 30–182), F2
def per_ds(fs, B, spec_key=None, kind=None, col="ratio_all"):
    g = R[(R.stage == "gen") & (R.fs == fs) & (R.B == B)]
    g = g[g.spec == spec_key] if spec_key else g[g.kind == kind]
    return g.groupby("ds")[col].mean()          # politika tohumları üzerinde ortalama -> veri kümesi başına tek değer

gen = []
paired = []
for B in FE.BUDGETS:
    greedy = per_ds("F2", B, kind="greedy")
    for fam in ("greedy", "egreedy", "linucb", "dlinucb", "swlinucb", "ts", "hybrid", "random", "oracle"):
        if fam in ("greedy", "random", "oracle"):
            v = per_ds("F2", B, kind=fam); lab = FAM[fam]
        else:
            sp = sel[f"{fam}|F2|{B}"]["spec"]; v = per_ds("F2", B, spec_key=FE.skey(sp)); lab = label(sp)
        row = dict(B=B, fam=fam, label=lab, mean=v.mean(), std=v.std(ddof=1), per_ds=v.round(4).tolist())
        if fam not in ("greedy", "random", "oracle"):
            diff = (v - greedy).values * 100
            n = len(diff); se = diff.std(ddof=1) / np.sqrt(n); tcrit = stats.t.ppf(0.975, n - 1)
            row.update(diff=diff.mean(), ci=[diff.mean() - tcrit * se, diff.mean() + tcrit * se], wins=int((diff > 0).sum()),
                       p=float(stats.ttest_1samp(diff, 0).pvalue))
            paired.append(dict(B=B, fam=fam, label=lab, **{k: row[k] for k in ("diff", "ci", "wins", "p")}))
        gen.append(row)
res["gen"] = gen; res["paired"] = paired

# ---------- 3) strict mod (F1) hibrit — 5 veri kümesi, B=100 ve diğerleri
f1 = []
for B in FE.BUDGETS:
    for name, kw in (("Greedy", dict(kind="greedy")), ("LinUCB (α=0,3)", dict(spec_key="alpha=0.3|kind=linucb")),
                     (label(sel[f"hybrid|F1|{B}"]["spec"]), dict(spec_key=FE.skey(sel[f"hybrid|F1|{B}"]["spec"]))), ("Oracle", dict(kind="oracle"))):
        v = per_ds("F1", B, **kw); s2 = per_ds("F1", B, col="s2_all", **kw)
        f1.append(dict(B=B, label=name, mean=v.mean(), std=v.std(ddof=1), s2=s2.mean(), s2_std=s2.std(ddof=1)))
res["f1"] = f1
json.dump(res, open(OUT / "analiz1.json", "w"), indent=1, ensure_ascii=False)
for t in tab: print(t["B"], t["label"], round(100 * t["tune"], 2), round(100 * t["test"], 2))
print("--- gen")
for g in gen: print(g["B"], g["label"], round(100 * g["mean"], 2), "±", round(100 * g["std"], 2), g.get("diff") and round(g["diff"], 2), g.get("ci") and [round(x, 2) for x in g["ci"]], g.get("wins"), g.get("p") and round(g["p"], 4))
print("--- F1")
for g in f1: print(g["B"], g["label"], round(100 * g["mean"], 2), round(100 * g["s2"], 1))
