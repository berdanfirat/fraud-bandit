"""Doğrusal skor (LinUCB) ve Lojistik Regresyon için olasılık kalibrasyon tanısı (nedensel mod)."""
import json
import numpy as np
from scipy.stats import rankdata

import config as C
import data_loader as DL
import features as F
import final_experiments as FE
import policies as P
import simulator as S


class _ProbePolicy(P.Policy):
    def __init__(self, inner, data, rec):
        self.inner = inner
        self.data = data
        self.rec = rec
        self.name = inner.name
        self.needs_labels = inner.needs_labels
        self.t_ = 0

    def begin_day(self, t, term):
        self.t_ = t
        self.inner.begin_day(t, term)

    def select(self, X, c, B, rng, y=None):
        s = self.inner.select(X, c, B, rng, y=y)
        if self.t_ >= 30:
            if isinstance(self.inner, P.OnlineLogisticRegression):
                p = self.inner.predict_proba(X)
            else:
                p, _ = self.inner.predict(X)
            yy = self.data.y[self.data.day_slice(self.t_)]
            m = np.zeros(len(yy), dtype=bool)
            m[s] = True
            self.rec["p"].append(p.copy())
            self.rec["y"].append(yy.copy())
            self.rec["sel"].append(m)
        return s

    def update(self, Xs, ys, cs):
        self.inner.update(Xs, ys, cs)

    def end_day(self):
        self.inner.end_day()


def evaluate_policy(data, sf, spec, B):
    rec = {"p": [], "y": [], "sel": []}
    orig_make = S.make_policy

    def wrapped_make(sp, d, lam=1.0, n_term=0):
        return _ProbePolicy(orig_make(sp, d, lam=lam, n_term=n_term), data, rec)

    S.make_policy = wrapped_make
    try:
        S.run(data, sf, spec, "F2", B, seed=42)
    finally:
        S.make_policy = orig_make

    p = np.concatenate(rec["p"])
    y = np.concatenate(rec["y"])
    m = np.concatenate(rec["sel"])
    r = rankdata(p)
    n1 = int(y.sum())
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    brier_sel = float(np.mean((p[m] - y[m]) ** 2))
    bins = [
        (-np.inf, 0.0, "p̂ < 0"), (0.0, 0.05, "0–0,05"), (0.05, 0.2, "0,05–0,2"),
        (0.2, 0.5, "0,2–0,5"), (0.5, 1.0, "0,5–1"), (1.0, np.inf, "p̂ > 1"),
    ]
    rel = []
    for lo, hi, lab in bins:
        for name, mask in (("tüm", np.ones(len(p), dtype=bool)), ("seçilen", m)):
            b = mask & (p < 0) if lab == "p̂ < 0" else mask & (p >= lo) & (p < hi)
            rel.append(dict(
                bin=lab, grup=name, n=int(b.sum()),
                pred=float(p[b].mean()) if b.sum() else None,
                obs=float(y[b].mean()) if b.sum() else None,
            ))
    return dict(
        auc=float(auc), brier_sel=brier_sel,
        frac_out_all=float(((p < 0) | (p > 1)).mean()),
        frac_neg_all=float((p < 0).mean()),
        frac_gt1_all=float((p > 1).mean()),
        frac_out_sel=float(((p[m] < 0) | (p[m] > 1)).mean()),
        frac_gt1_sel=float((p[m] > 1).mean()),
        mean_pred_sel=float(p[m].mean()), obs_sel=float(y[m].mean()),
        mean_pred_all=float(p.mean()), obs_all=float(y.mean()),
        rel=rel,
    )


def main():
    data = DL.load_pickle(FE.SIMDIR / "seed0.pkl")
    sf = F.build_static_features(data, C.WINDOWS, 7, 30, causal_warmup=C.CAUSAL_WARMUP)
    specs = {
        "linucb_0.1": {"kind": "linucb", "alpha": 0.1},
        "linucb_0.3": {"kind": "linucb", "alpha": 0.3},
        "logreg_1.0": {"kind": "logreg", "lam": 1.0},
    }
    out = {}
    for name, sp in specs.items():
        out[name] = {}
        for B in C.BUDGETS:
            res = evaluate_policy(data, sf, sp, B)
            out[name][B] = res
            print(name, f"B={B}", {k: round(v, 4) for k, v in res.items() if k != "rel"})
    with open(FE.OUT / "kalibrasyon.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
