import json, pickle, numpy as np, pandas as pd
import final_experiments as FE, simulator as S, features as Fm, config as C, data_loader as DL
OUT = FE.OUT
def tr(x, dec=0):
    t = f"{x:,.{dec}f}"; return t.replace(",", "§").replace(".", ",").replace("§", ".")
pc = lambda x, d=1: "%" + tr(100 * x, d)
a1 = json.load(open(OUT / "analiz1.json")); a2 = json.load(open(OUT / "analiz2.json"))
T = {}
# --- ayar/test
rows = []
for B in FE.BUDGETS:
    for t in [t for t in a1["tune_test"] if t["B"] == B and t["fam"] not in ("random", "oracle")]:
        rows.append([str(B), t["label"].replace(".", ","), pc(t["tune"], 2), pc(t["test"], 2) + (f" ± {tr(100*t['test_std'],1)}" if t["test_std"] > 0 else ""), tr(100 * (t["test"] - t["tune"]), 2)])
T["tune_test"] = rows
# --- genelleme
rows = []
for B in FE.BUDGETS:
    for g in [g for g in a1["gen"] if g["B"] == B]:
        base = [str(B), g["label"].replace(".", ","), f"{pc(g['mean'], 2)} ± {tr(100*g['std'], 2)}"]
        if "diff" in g:
            base += [tr(g["diff"], 2), f"[{tr(g['ci'][0], 2)}; {tr(g['ci'][1], 2)}]", f"{g['wins']}/5", tr(g["p"], 3)]
        else:
            base += ["–", "–", "–", "–"]
        rows.append(base)
T["gen"] = rows
# --- F1
T["f1"] = [[str(g["B"]), g["label"].replace(".", ","), f"{pc(g['mean'], 2)} ± {tr(100*g['std'],2)}", f"{pc(g['s2'])} ± {tr(100*g['s2_std'],1)}"] for g in a1["f1"]]
# --- duyarlılık
rows = []
for s in a2["sens"]:
    if s["fs"] != "F0": continue
    rows.append([str(s["delay"]), pc(s["rate"], 0), pc(s["greedy"]), pc(s["s2_greedy"]), f"{tr(s['ep_delay'],1)}", pc(s["ceiling"], 1), pc(s["ep_rate"])])
T["sens_f0"] = rows
rows = []
for s in a2["sens"]:
    if s["fs"] != "F2": continue
    rows.append([str(s["delay"]), pc(s["rate"], 0), pc(s["greedy"]), pc(s["linucb"]), pc(s["s2_greedy"]), pc(s["s3_greedy"])])
T["sens_f2"] = rows
# --- pişmanlık ayrışımı (özgün veri E1)
d = pd.read_csv(FE.RESULTS_E123 / "gunluk_sonuclar.csv.gz")
e1 = d[d.exp == "E1"]; rows = []
for lab, sp in (("Greedy", "kind=greedy"), ("ε-Greedy (ε=0,1)", "epsilon=0.1|kind=egreedy"), ("LinUCB (α=0,3)", "alpha=0.3|kind=linucb")):
    for B in (50, 100, 200):
        g = e1[(e1.spec == sp) & (e1.B == B)]
        w = g[g.day < 30].groupby("seed").regret.sum().mean() / 1000; a = g[g.day >= 30].groupby("seed").regret.sum()
        rows.append([lab, str(B), tr(w, 1), f"{tr(a.mean()/1000,1)}" + (f" ± {tr(a.std(ddof=1)/1000,1)}" if a.std(ddof=1) > 0.001 else ""), tr(w + a.mean() / 1000, 1)])
T["regret"] = rows
# --- senaryo adet/tutar
s = pd.read_csv(FE.RESULTS_E123 / "ozet_tum_kosular.csv"); s = s[s.exp == "E1"]
rows = []
for lab, sp in (("Greedy", "kind=greedy"), ("LinUCB (α=0,3)", "alpha=0.3|kind=linucb"), ("Oracle", "kind=oracle")):
    for B in (50, 100, 200):
        r = s[(s.spec == sp) & (s.B == B)].iloc[0]
        rows.append([lab, str(B)] + [f"{pc(r[f's{k}_adet_yakalama'])} / {pc(r[f's{k}_tutar_yakalama'])}" for k in (1, 2, 3)])
T["scen_amt"] = rows
# --- tespit gecikmesi tablosu (özgün veri, Greedy B=100, δ=7)
d0 = DL.load_pickle(FE.SIMDIR / "seed0.pkl")
m = d0.scenario == 2
df = pd.DataFrame(dict(i=np.flatnonzero(m), term=d0.term[m], day=d0.day[m])).sort_values(["term", "day"])
df["new"] = (df.term != df.term.shift()) | ((df.day - df.day.shift()) > 28); df["ep"] = df.new.cumsum()
ep = df.groupby("ep").agg(start=("day", "min"), end=("day", "max")); ep = ep[ep.start >= 30]
def stats(sels):
    sel = np.zeros(len(d0.y), dtype=bool)
    for x in sels: sel[x] = True
    first = df[sel[df.i.values]].groupby("ep").day.min(); e = ep.join(first.rename("first")); det = e["first"].notna()
    dl = (e["first"] - e["start"])[det]
    return det.mean(), dl.median(), dl.quantile(.25), dl.quantile(.75)
runs = {r["meta"]["fs"]: r for r in FE.load_runs("sens") if r["meta"]["delay"] == 7 and r["meta"]["rate"] == 1.0 and r["meta"]["spec"]["kind"] == "greedy" and r["selections"] is not None}
sf = Fm.build_static_features(d0, C.WINDOWS, 7, 30)
f1 = S.run(d0, sf, {"kind": "greedy"}, "F1", 100, seed=42, record_selection=True)
runs["F1"] = dict(selections=f1.attrs["selections"], daily=f1)
rows = []
for fs, lab in (("F0", "F0: statik + gecikmeli"), ("F1", "F1: katı mod"), ("F2", "F2: hepsi")):
    r = runs[fs]; p, med, q1, q3 = stats(r["selections"])
    dd = r["daily"]; dd = dd[dd.day >= 30]; s2 = dd.caught_cnt_s2.sum() / dd.total_cnt_s2.sum()
    rows.append([lab, pc(p), tr(med, 0), f"{tr(q1,0)}–{tr(q3,0)}", pc(s2)])
T["episode"] = rows; T["n_ep"] = int(len(ep)); T["H"] = float((ep.end - ep.start + 1).median())
T["psi"] = a2["psi"]; T["episode_f1"] = a2["episode_f1"]
json.dump(T, open(OUT / "tablolar_final.json", "w"), ensure_ascii=False, indent=1)
for k in ("episode", "regret", "tune_test"): print(k, T[k][:4])
print(T["n_ep"], T["H"], T["psi"], T["episode_f1"])
