"""Doğrusal skorun (x'θ̂) olasılık olarak yorumlanabilirliği için çevrim dışı tanı.

Etiketler yalnızca TANI amacıyla (politika kararlarından bağımsız, sonradan) kullanılır:
  - tahminlerin [0,1] dışına çıkma payı (tüm adaylar / seçilen B işlem)
  - tahmin aralıklarına göre gözlenen sahtecilik oranı (güvenirlik tablosu)
  - sıralama kalitesi: ROC-AUC ve ortalama tahmin / gözlenen oran
"""
import json, sys
import numpy as np
from scipy.stats import rankdata
import config as C, data_loader as DL, features as F, simulator as S, policies as P
import final_experiments as FE

data = DL.load_pickle(FE.SIMDIR / "seed0.pkl")
sf = F.build_static_features(data, C.WINDOWS, 7, 30)
rec = {"p": [], "y": [], "sel": []}
orig_sel, orig_bd = P.LinUCB.select, P.LinUCB.begin_day
def bd(self, t, term): self.t_ = t; orig_bd(self, t, term)
def sel(self, X, c, B, rng, y=None):
    s = orig_sel(self, X, c, B, rng, y)
    if self.t_ >= 30:
        mean, _ = self.predict(X)
        yy = data.y[np.flatnonzero(data.day == self.t_)]
        m = np.zeros(len(yy), bool); m[s] = True
        rec["p"].append(mean.copy()); rec["y"].append(yy.copy()); rec["sel"].append(m)
    return s
P.LinUCB.select, P.LinUCB.begin_day = sel, bd
out = {}
for B in (50, 100, 200):
    for k in rec: rec[k].clear()
    S.run(data, sf, {"kind": "linucb", "alpha": 0.1}, "F2", B, seed=42)
    p, y, m = np.concatenate(rec["p"]), np.concatenate(rec["y"]), np.concatenate(rec["sel"])
    r = rankdata(p); n1 = y.sum(); auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    bins = [(-np.inf, 0, "p̂ < 0"), (0, 0.05, "0–0,05"), (0.05, 0.2, "0,05–0,2"), (0.2, 0.5, "0,2–0,5"), (0.5, 1, "0,5–1"), (1, np.inf, "p̂ > 1")]
    rel = []
    for lo, hi, lab in bins:
        for name, mask in (("tüm", np.ones(len(p), bool)), ("seçilen", m)):
            b = mask & (p >= lo) & (p < hi) if lo != 0 else mask & (p >= 0) & (p < hi) if hi != 0 else mask & (p < 0)
            if lab == "p̂ < 0": b = mask & (p < 0)
            rel.append(dict(bin=lab, grup=name, n=int(b.sum()), pred=float(p[b].mean()) if b.sum() else None, obs=float(y[b].mean()) if b.sum() else None))
    out[B] = dict(auc=float(auc), frac_out_all=float(((p < 0) | (p > 1)).mean()), frac_neg_all=float((p < 0).mean()), frac_gt1_all=float((p > 1).mean()),
                  frac_out_sel=float(((p[m] < 0) | (p[m] > 1)).mean()), frac_gt1_sel=float((p[m] > 1).mean()),
                  mean_pred_sel=float(p[m].mean()), obs_sel=float(y[m].mean()), mean_pred_all=float(p.mean()), obs_all=float(y.mean()), rel=rel)
    print(B, {k: round(v, 4) for k, v in out[B].items() if k != "rel"})
json.dump(out, open(FE.OUT / "kalibrasyon.json", "w"), indent=1, ensure_ascii=False)
for r in out[100]["rel"]: print(r)
