"""Son aşama deneyleri (E4–E7) — nedensel ısınma varsayılanlı ve paralel destekli.

Aşamalar (her biri yeniden başlatılabilir; biten koşular atlanır):
  tune  : özgün veri (tohum 0) üzerinde hiperparametre ızgarası (ayar: 30–90, test: 91–182)
  select: ayar döneminde en iyi hiperparametrelerin seçilmesi -> selected.json
  gen   : seçilen yapılandırmaların simülatörün N_GEN_SEEDS (20) yeni tohumunda koşulması
  sens  : doğrulama gecikmesi δ ∈ {3,7,14} ve bildirim oranı ∈ {1, 0.8, 0.5} duyarlılığı
  warm  : standart (causal=False) vs nedensel (causal=True) ısınma duyarlılığı (tüm ayarlanan aileler, 6 veri kümesi)
"""
import argparse
import hashlib
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import config as C
import data_loader as DL
import features as F
import simulator as S

ROOT = Path(__file__).resolve().parent
SIMDIR = Path(os.environ.get("FRAUD_SIMDIR", ROOT / "simdata"))
OUT = Path(os.environ.get("FRAUD_OUT", ROOT / "results_final"))
RESULTS_E123 = Path(os.environ.get("FRAUD_RESULTS", ROOT / "results"))
(OUT / "runs").mkdir(parents=True, exist_ok=True)

TUNE = (30, 90)
TEST = (91, 182)
BUDGETS = C.BUDGETS
DEFAULT_CAUSAL = C.CAUSAL_WARMUP
N_GEN_SEEDS = C.N_GEN_SEEDS
_cache = {}


def get(ds, delay=7, rate=1.0, causal=DEFAULT_CAUSAL):
    k = (ds, delay, rate, bool(causal))
    if k not in _cache:
        _cache.clear()
        data = DL.load_pickle(SIMDIR / f"seed{ds}.pkl")
        _cache[k] = (
            data,
            F.build_static_features(data, C.WINDOWS, delay, C.WARMUP_DAYS, report_rate=rate, causal_warmup=bool(causal)),
        )
    return _cache[k]


def skey(spec):
    return "|".join(f"{k}={v}" for k, v in sorted(spec.items()))


def job_path(j):
    h = hashlib.md5(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16]
    return OUT / "runs" / f"{h}.pkl"


def run_job(j):
    p = job_path(j)
    if p.exists():
        return False
    data, sf = get(j["ds"], j.get("delay", 7), j.get("rate", 1.0), j.get("causal", DEFAULT_CAUSAL))
    df = S.run(data, sf, j["spec"], j["fs"], j["B"], seed=j["seed"], lam=C.LAMBDA, record_selection=j.get("rec", False))
    meta = dict(j)
    meta["policy"] = df.attrs["policy"]
    sels = df.attrs.get("selections") if j.get("rec") else None
    tmp = p.with_suffix(f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(dict(meta=meta, daily=df, selections=sels), f)
    os.replace(tmp, p)
    return True


def _run_chunk(args):
    chunk, deadline = args
    done = 0
    for j in chunk:
        if deadline is not None and time.time() > deadline:
            break
        if run_job(j):
            done += 1
    return done


def J(stage, ds, spec, fs, B, seed, delay=7, rate=1.0, rec=False, causal=DEFAULT_CAUSAL):
    return dict(
        stage=stage, ds=ds, spec=spec, fs=fs, B=B, seed=seed,
        delay=delay, rate=rate, rec=rec, causal=bool(causal),
    )


def seeds_for(spec):
    if spec["kind"] in ("oracle", "linucb", "dlinucb", "swlinucb", "hybrid"):
        return [42]
    return [42, 43, 44]


def grid():
    return {
        "greedy": [{"kind": "greedy"}],
        "logreg": [{"kind": "logreg", "lam": l} for l in C.LOGREG_LAMBDAS],
        "egreedy": [{"kind": "egreedy", "epsilon": e} for e in (0.01, 0.02, 0.05, 0.1, 0.2)],
        "linucb": [{"kind": "linucb", "alpha": a} for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)],
        "dlinucb": [{"kind": "dlinucb", "alpha": a, "gamma": gm} for a in (0.1, 0.3, 1.0) for gm in (0.9, 0.95, 0.99)],
        "swlinucb": [{"kind": "swlinucb", "alpha": a, "window": w} for a in (0.1, 0.3, 1.0) for w in (7, 14, 28, 56)],
        "ts": [{"kind": "ts", "v": v} for v in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)],
        "hybrid": [{"kind": "hybrid", "alpha": 0.3, "alpha_u": a} for a in (0.0, 0.003, 0.01, 0.03, 0.1, 0.3)],
    }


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
            for sd in seeds_for(sp):
                out.append(J("tune", 0, sp, "F2", B, sd))
        for sp in ({"kind": "oracle"}, {"kind": "greedy"}, {"kind": "linucb", "alpha": 0.3}):
            for sd in seeds_for(sp):
                out.append(J("tune", 0, sp, "F1", B, sd))
    return out


def load_runs(stage=None):
    rows = []
    for p in sorted((OUT / "runs").glob("*.pkl")):
        with open(p, "rb") as f:
            r = pickle.load(f)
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
    fams = ("egreedy", "linucb", "dlinucb", "swlinucb", "ts", "hybrid", "logreg")
    for B in BUDGETS:
        for fam in fams:
            for fs in (("F2",) if fam != "hybrid" else ("F2", "F1")):
                cand = [
                    (sum(v) / len(v), k[2])
                    for k, v in rec.items()
                    if k[0] == fs and k[1] == B and f"kind={fam}" in k[2].split("|")
                ]
                best = max(cand)
                sel[f"{fam}|{fs}|{B}"] = dict(spec=dict(item.split("=") for item in best[1].split("|")), tune_ratio=best[0])
    for v in sel.values():
        sp = v["spec"]
        for k in list(sp):
            if k != "kind":
                sp[k] = int(float(sp[k])) if k == "window" else float(sp[k])
    with open(OUT / "selected.json", "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=1, ensure_ascii=False)
    for k, v in sel.items():
        print(k, v["spec"], round(100 * v["tune_ratio"], 2))


def jobs_gen():
    sel = json.load(open(OUT / "selected.json", encoding="utf-8"))
    out = []
    for ds in range(1, N_GEN_SEEDS + 1):
        for B in BUDGETS:
            specs = [("F2", {"kind": "oracle"}), ("F2", {"kind": "random"}), ("F2", {"kind": "greedy"})]
            for fam in ("egreedy", "linucb", "dlinucb", "swlinucb", "ts", "hybrid", "logreg"):
                specs.append(("F2", sel[f"{fam}|F2|{B}"]["spec"]))
            specs += [
                ("F1", {"kind": "oracle"}),
                ("F1", {"kind": "greedy"}),
                ("F1", {"kind": "linucb", "alpha": 0.3}),
                ("F1", sel[f"hybrid|F1|{B}"]["spec"]),
            ]
            for fs, sp in specs:
                for sd in seeds_for(sp):
                    out.append(J("gen", ds, sp, fs, B, sd, rec=(B == 100 and fs == "F1")))
    return out


def jobs_sens():
    sel = json.load(open(OUT / "selected.json", encoding="utf-8"))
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
    """Standart (causal=False) vs nedensel (causal=True) ısınma duyarlılığı: 6 veri kümesi, tüm ayarlanan aileler."""
    sel_path = OUT / "selected.json"
    sel = json.load(open(sel_path, encoding="utf-8")) if sel_path.exists() else {}
    out = []
    for ds in range(6):
        for causal in (False, True):
            for B in BUDGETS:
                specs = [{"kind": "oracle"}, {"kind": "greedy"}, {"kind": "linucb", "alpha": 0.3}]
                seen = {skey(s) for s in specs}
                for fam in ("egreedy", "linucb", "dlinucb", "swlinucb", "ts", "hybrid", "logreg"):
                    key = f"{fam}|F2|{B}"
                    if key in sel:
                        sp = sel[key]["spec"]
                        if skey(sp) not in seen:
                            specs.append(sp)
                            seen.add(skey(sp))
                for sp in specs:
                    for sd in seeds_for(sp):
                        out.append(J("warm", ds, sp, "F2", B, sd, causal=causal))
    return out


def execute(jobs, budget, n_jobs):
    todo = [j for j in jobs if not job_path(j).exists()]
    if not todo:
        print(f"yapılan 0, kalan 0, toplam {len(jobs)}, 0 sn")
        return
    # Veri önbelleği için (ds, delay, rate, causal) anahtarına göre grupla
    groups = {}
    for j in todo:
        groups.setdefault((j["ds"], j["delay"], j["rate"], j["causal"]), []).append(j)
    t0 = time.time()
    deadline = (t0 + budget) if budget and budget > 0 else None
    n_jobs = max(1, int(n_jobs))

    if n_jobs == 1:
        done = 0
        for g in groups.values():
            done += _run_chunk((g, deadline))
    else:
        chunks = []
        for g in groups.values():
            if len(groups) < n_jobs and len(g) > 1:
                step = max(1, (len(g) + n_jobs - 1) // n_jobs)
                for i in range(0, len(g), step):
                    chunks.append((g[i:i + step], deadline))
            else:
                chunks.append((g, deadline))
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            done = sum(ex.map(_run_chunk, chunks))

    rem = sum(1 for j in jobs if not job_path(j).exists())
    print(f"yapılan {done}, kalan {rem}, toplam {len(jobs)}, {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("tune", "select", "gen", "sens", "warm"))
    ap.add_argument("--budget", type=float, default=3600)
    ap.add_argument("--jobs", type=int, default=C.N_JOBS)
    a = ap.parse_args()
    if a.stage == "select":
        do_select()
    else:
        fn = {"tune": jobs_tune, "gen": jobs_gen, "sens": jobs_sens, "warm": jobs_warm}[a.stage]
        execute(fn(), a.budget, a.jobs)
