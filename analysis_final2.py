"""Terminal saldırı bölümleri (episode) analizi, δ / bildirim oranı duyarlılığı ve ölçek oranı ψ."""
import json
import numpy as np
import pandas as pd

import config as C
import data_loader as DL
import features as Fm
import final_experiments as FE
import policies as P
import simulator as S
from analysis_final import OUT, R, runs

res = {}
_data = {}


def data(ds):
    if ds not in _data:
        _data[ds] = DL.load_pickle(FE.SIMDIR / f"seed{ds}.pkl")
    return _data[ds]


def episodes(d, gap=28, min_start=30):
    m = d.scenario == 2
    df = pd.DataFrame(dict(i=np.flatnonzero(m), term=d.term[m], day=d.day[m])).sort_values(["term", "day"])
    df["new"] = (df.term != df.term.shift()) | ((df.day - df.day.shift()) > gap)
    df["ep"] = df.new.cumsum()
    ep = df.groupby("ep").agg(term=("term", "first"), start=("day", "min"), end=("day", "max"))
    ep = ep[ep.start >= min_start]
    return df, ep


def detect(run, d):
    df, ep = episodes(d)
    sel_mask = np.zeros(len(d.y), dtype=bool)
    for s in run["selections"]:
        sel_mask[s] = True
    caught = df[sel_mask[df.i.values]]
    first = caught.groupby("ep").day.min()
    ep = ep.join(first.rename("first"))
    det = ep["first"].notna()
    delay = (ep["first"] - ep["start"])[det]
    return dict(
        n=len(ep), rate=float(det.mean()),
        med_delay=float(delay.median()) if len(delay) else None,
        q1=float(delay.quantile(0.25)) if len(delay) else None,
        q3=float(delay.quantile(0.75)) if len(delay) else None,
        H=float((ep["end"] - ep["start"] + 1).median()),
    )


# ---- 1) F1 modunda hibrit: bağımsız veri kümeleri, B=100
out = {}
for r in runs:
    m = r["meta"]
    if m["stage"] == "gen" and m["fs"] == "F1" and m["B"] == 100 and r["selections"] is not None and m["spec"]["kind"] in ("greedy", "linucb", "hybrid"):
        out.setdefault(m["spec"]["kind"], {}).setdefault(m["ds"], []).append(detect(r, data(m["ds"])))
res["episode_f1"] = {
    k: {
        "n_ds": len(dsd),
        "n": float(np.mean([np.mean([x["n"] for x in v]) for v in dsd.values()])),
        "rate": float(np.mean([np.mean([x["rate"] for x in v]) for v in dsd.values()])),
        "med_delay": float(np.nanmean([np.mean([x["med_delay"] for x in v if x["med_delay"] is not None] or [np.nan]) for v in dsd.values()])),
    }
    for k, dsd in out.items()
}
print("F1 episode:", res["episode_f1"])

# ---- 2) δ ve bildirim oranı duyarlılığı (özgün veri tohum 0, B=100)
sens = []
d0 = data(0)
for delay in (3, 7, 14):
    for rate in (1.0, 0.8, 0.5):
        for fs in ("F0", "F2"):
            g = R[(R.stage == "sens") & (R.delay == delay) & (R.rate == rate) & (R.fs == fs)]
            gr = g[g.kind == "greedy"]
            li = g[g.kind == "linucb"]
            row = dict(
                delay=delay, rate=rate, fs=fs,
                greedy=float(gr.ratio_all.mean()), linucb=float(li.ratio_all.mean()),
                s2_greedy=float(gr.s2_all.mean()), s3_greedy=float(gr.s3_all.mean()),
                s2_linucb=float(li.s2_all.mean()), s3_linucb=float(li.s3_all.mean()),
            )
            rr = [
                r for r in runs
                if r["meta"]["stage"] == "sens" and r["meta"]["delay"] == delay and r["meta"]["rate"] == rate
                and r["meta"]["fs"] == fs and r["meta"]["spec"]["kind"] == "greedy" and r["selections"] is not None
            ]
            e = detect(rr[0], d0)
            row.update(ep_rate=e["rate"], ep_delay=e["med_delay"], H=e["H"], n_ep=e["n"])
            row["ceiling"] = (e["H"] - e["med_delay"]) / e["H"] if e["med_delay"] is not None else None
            sens.append(row)
res["sens"] = sens
for s in sens:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})

# ---- 3) ölçek oranı ψ (nedensel modda)
sf = Fm.build_static_features(d0, C.WINDOWS, 7, 30, causal_warmup=C.CAUSAL_WARMUP)
rec = {"y": [], "cy": []}
orig = P.LinUCB.select


def sel_(self, X, c, B, rng, y=None):
    mean, width = self.predict(X)
    if self.target == "y":
        psi = np.median(c * self.alpha * width) / max(np.std(c * mean), 1e-12)
    else:
        psi = np.median(self.alpha * width) / max(np.std(mean), 1e-12)
    rec[self.target].append(psi)
    return orig(self, X, c, B, rng, y)


P.LinUCB.select = sel_
try:
    for tgt in ("y", "cy"):
        S.run(d0, sf, {"kind": "linucb", "alpha": 1.0, "target": tgt}, "F2", 100, seed=42)
finally:
    P.LinUCB.select = orig

res["psi"] = {k: float(np.median(v[30:])) for k, v in rec.items()}
print("psi", res["psi"])
with open(OUT / "analiz2.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
