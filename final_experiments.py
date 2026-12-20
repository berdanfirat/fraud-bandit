"""Son aşama deneyleri (üçüncü gelişme raporu / final teslimi).

Aşamalar (her biri yeniden başlatılabilir; biten koşular atlanır):
  tune  : özgün veri (tohum 0) üzerinde hiperparametre ızgarası; ayar dönemi gün 30–90, test dönemi gün 91–182
  select: ayar döneminde en iyi hiperparametrelerin seçilmesi  -> selected.json
  gen   : seçilen yapılandırmaların simülatörün 5 yeni tohumunda (1–5) koşulması
  sens  : doğrulama gecikmesi δ ∈ {3,7,14} ve bildirim oranı ∈ {1,0,8,0,5} duyarlılığı
  warm  : ısınma dönemi ölçekleme istatistiklerinin nedensel (yalnızca geçmiş) hesaplanmasına duyarlılık
Kullanım: python final_experiments.py tune [--budget 270]
"""
import argparse, hashlib, json, os, pickle, sys, time
from pathlib import Path

import pandas as pd

import config as C
import data_loader as DL
import features as F
import metrics as M
import simulator as S

ROOT = Path(__file__).resolve().parent
# Yollar ortam değişkenleriyle değiştirilebilir; varsayılanlar bu dosyanın bulunduğu klasöre göredir.
SIMDIR = Path(os.environ.get("FRAUD_SIMDIR", ROOT / "simdata"))          # simgen/make_seed.py çıktıları (seed0..seed5.pkl)
OUT = Path(os.environ.get("FRAUD_OUT", ROOT / "results_final"))          # son aşama çıktıları
RESULTS_E123 = Path(os.environ.get("FRAUD_RESULTS", ROOT / "results"))   # run_all.py çıktıları (E1–E3)
(OUT / "runs").mkdir(parents=True, exist_ok=True)
TUNE = (30, 90)      # ayar dönemi (gün indeksi, dahil)
TEST = (91, 182)     # test dönemi
BUDGETS = (50, 100, 200)
_cache = {}


def get(ds, delay=7, rate=1.0, causal=False):
    k = (ds, delay, rate, causal)
    if k not in _cache:
        _cache.clear()
        data = DL.load_pickle(SIMDIR / f"seed{ds}.pkl")
        _cache[k] = (data, F.build_static_features(data, C.WINDOWS, delay, C.WARMUP_DAYS, report_rate=rate, causal_warmup=causal))
    return _cache[k]


def skey(spec):
    return "|".join(f"{k}={v}" for k, v in sorted(spec.items()))


def job_path(j):
    h = hashlib.md5(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16]
    return OUT / "runs" / f"{h}.pkl"


def run_job(j):
    p = job_path(j)
    if p.exists():
        return
    data, sf = get(j["ds"], j.get("delay", 7), j.get("rate", 1.0), j.get("causal", False))
    df = S.run(data, sf, j["spec"], j["fs"], j["B"], seed=j["seed"], lam=C.LAMBDA, record_selection=j.get("rec", False))
    meta = dict(j); meta["policy"] = df.attrs["policy"]
    sels = df.attrs.get("selections") if j.get("rec") else None
    pickle.dump(dict(meta=meta, daily=df, selections=sels), open(p, "wb"))


def J(stage, ds, spec, fs, B, seed, delay=7, rate=1.0, rec=False, causal=False):
    j = dict(stage=stage, ds=ds, spec=spec, fs=fs, B=B, seed=seed, delay=delay, rate=rate, rec=rec)
    if causal:
        j["causal"] = True      # yalnızca True ise eklenir (önceki koşuların özetleri değişmesin)
    return j


def seeds_for(spec):
    return [42] if spec["kind"] in ("oracle", "linucb", "dlinucb", "swlinucb", "hybrid") else [42, 43, 44]


# -------- ızgaralar
def grid():
    g = {"greedy": [{"kind": "greedy"}],
         "egreedy": [{"kind": "egreedy", "epsilon": e} for e in (0.01, 0.02, 0.05, 0.1, 0.2)],
         "linucb": [{"kind": "linucb", "alpha": a} for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)],
         "dlinucb": [{"kind": "dlinucb", "alpha": a, "gamma": gm} for a in (0.1, 0.3, 1.0) for gm in (0.9, 0.95, 0.99)],
         "swlinucb": [{"kind": "swlinucb", "alpha": a, "window": w} for a in (0.1, 0.3, 1.0) for w in (7, 14, 28, 56)],
         "ts": [{"kind": "ts", "v": v} for v in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)],
         "hybrid": [{"kind": "hybrid", "alpha": 0.3, "alpha_u": a} for a in (0.0, 0.003, 0.01, 0.03, 0.1, 0.3)]}
    return g


def jobs_tune():
    out = []
    for B in BUDGETS:
        for fam, specs in grid().items():
            for sp in specs:
                for sd in seeds_for(sp):
                    out.append(J("tune", 0, sp, "F2", B, sd))
                    if fam == "hybrid":
                        out.append(J("tune", 0, sp, "F1", B, sd))
        for sp in ({"kind": "oracle"}, {"kind": "random"}):
            for sd in ([42] if sp["kind"] == "oracle" else [42, 43, 44]):
                out.append(J("tune", 0, sp, "F2", B, sd))
        for fs in ("F1",):   # strict mod karşılaştırma tabanı
            for sp in ({"kind": "oracle"}, {"kind": "greedy"}, {"kind": "linucb", "alpha": 0.3}):
                for sd in seeds_for(sp):
                    out.append(J("tune", 0, sp, fs, B, sd))
    return out


def load_runs(stage=None):
    rows = []
    for p in (OUT / "runs").glob("*.pkl"):
        r = pickle.load(open(p, "rb"))
        if stage is None or r["meta"]["stage"] == stage:
            rows.append(r)
    return rows


def window_ratio(df, lo, hi):
    d = df[(df.day >= lo) & (df.day <= hi)]
    return d.reward.sum() / max(d.oracle_reward.sum(), 1e-9)


def do_select():
    runs = load_runs("tune")
    rec = {}
    for r in runs:
        m = r["meta"]
        key = (m["fs"], m["B"], skey(m["spec"]))
        rec.setdefault(key, []).append(window_ratio(r["daily"], *TUNE))
    sel = {}
    fams = {"egreedy": "egreedy", "linucb": "linucb", "dlinucb": "dlinucb", "swlinucb": "swlinucb", "ts": "ts", "hybrid": "hybrid"}
    for B in BUDGETS:
        for fam in fams:
            for fs in (("F2",) if fam != "hybrid" else ("F2", "F1")):
                cand = [(sum(v) / len(v), k[2]) for k, v in rec.items() if k[0] == fs and k[1] == B and f"kind={fam}" in k[2].split("|")]
                best = max(cand)
                sel[f"{fam}|{fs}|{B}"] = dict(spec=dict(item.split("=") for item in best[1].split("|")), tune_ratio=best[0])
    # sayısal tür dönüşümü
    for v in sel.values():
        sp = v["spec"]
        for k in list(sp):
            if k not in ("kind",):
                sp[k] = float(sp[k]) if k not in ("window",) else int(float(sp[k]))
    json.dump(sel, open(OUT / "selected.json", "w"), indent=1, ensure_ascii=False)
    for k, v in sel.items():
        print(k, v["spec"], round(100 * v["tune_ratio"], 2))


def jobs_gen():
    sel = json.load(open(OUT / "selected.json"))
    out = []
    for ds in (1, 2, 3, 4, 5):
        for B in BUDGETS:
            specs = [("F2", {"kind": "oracle"}), ("F2", {"kind": "random"}), ("F2", {"kind": "greedy"})]
            for fam in ("egreedy", "linucb", "dlinucb", "swlinucb", "ts", "hybrid"):
                specs.append(("F2", sel[f"{fam}|F2|{B}"]["spec"]))
            specs += [("F1", {"kind": "oracle"}), ("F1", {"kind": "greedy"}), ("F1", {"kind": "linucb", "alpha": 0.3}),
                      ("F1", sel[f"hybrid|F1|{B}"]["spec"])]
            for fs, sp in specs:
                for sd in (seeds_for(sp) if sp["kind"] != "random" else [42]):
                    out.append(J("gen", ds, sp, fs, B, sd, rec=(B == 100 and fs == "F1")))
    return out


def jobs_sens():
    sel = json.load(open(OUT / "selected.json"))
    lin = sel["linucb|F2|100"]["spec"]
    out = []
    for delay in (3, 7, 14):
        for rate in (1.0, 0.8, 0.5):
            for fs in ("F0", "F2"):
                for sp in ({"kind": "oracle"}, {"kind": "greedy"}, lin):
                    for sd in seeds_for(sp):
                        out.append(J("sens", 0, sp, fs, 100, sd, delay=delay, rate=rate, rec=(sp["kind"] == "greedy" and sd == 42)))
    return out


def jobs_warm():
    """Isınma dönemi standartlaştırma/hinge istatistiklerinin duyarlılığı: standart ve nedensel mod, 6 veri kümesi."""
    out = []
    for ds in range(6):
        for causal in (False, True):
            for B in BUDGETS:
                for sp in ({"kind": "oracle"}, {"kind": "greedy"}, {"kind": "linucb", "alpha": 0.3}):
                    for sd in seeds_for(sp):
                        out.append(J("warm", ds, sp, "F2", B, sd, causal=causal))
    return out


def execute(jobs, budget):
    jobs = sorted(jobs, key=lambda j: (j["ds"], j["delay"], j["rate"]))   # veri önbelleğini verimli kullan
    todo = [j for j in jobs if not job_path(j).exists()]
    t0 = time.time(); n = 0
    for j in todo:
        if time.time() - t0 > budget:
            break
        run_job(j); n += 1
    print(f"yapılan {n}, kalan {len(todo) - n}, toplam {len(jobs)}, {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--budget", type=float, default=270)
    a = ap.parse_args()
    if a.stage == "select":
        do_select()
    else:
        execute({"tune": jobs_tune, "gen": jobs_gen, "sens": jobs_sens, "warm": jobs_warm}[a.stage](), a.budget)
