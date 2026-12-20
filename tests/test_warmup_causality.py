"""Isınma dönemi nedenselliği testi.

t1 = 20. günden itibaren tüm işlemlerin etiketleri ve tutarları rastgele değiştirilir. Politikanın t1'den ÖNCEKİ
günlerdeki seçimleri birebir aynı kalmalıdır.

  causal_warmup=False (raporlanan ana sonuçlar): ısınma içi günlerin ölçekleme istatistikleri ilk 30 günün
      tamamından hesaplandığı için test BAŞARISIZ olması beklenir (bilinen, raporda sınırlandırılmış etki).
  causal_warmup=True : test GEÇMELİDİR.

Çalıştırma:  python tests/test_warmup_causality.py --data <veri klasörü>
"""
import argparse, copy, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import data_loader as DL  # noqa: E402
import features as F  # noqa: E402
import simulator as S  # noqa: E402


def perturb(data, t1, rng):
    d2 = copy.copy(data)
    m = data.day >= t1
    y = data.y.copy(); y[m] = rng.integers(0, 2, m.sum()).astype(np.int8)
    a = data.amount.copy(); a[m] = a[m] * rng.uniform(0.5, 2.0, m.sum())
    d2.y, d2.amount = y, a
    return d2


def sels(data, spec, fs, causal, t1):
    sf = F.build_static_features(data, C.WINDOWS, C.DELAY_DAYS, C.WARMUP_DAYS, causal_warmup=causal)
    df = S.run(data, sf, spec, fs, 100, seed=7, record_selection=True)
    return df.attrs["selections"][:t1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=str(C.DATA_DIR)); ap.add_argument("--pkl", default=None)
    a = ap.parse_args()
    data = DL.load_pickle(a.pkl) if a.pkl else DL.load(a.data)
    t1 = 20; rng = np.random.default_rng(0)
    pert = perturb(data, t1, rng)
    ok_causal = True
    for causal in (False, True):
        for fs in ("F0", "F2"):
            for spec in ({"kind": "greedy"}, {"kind": "linucb", "alpha": 0.3}):
                b, p = sels(data, spec, fs, causal, t1), sels(pert, spec, fs, causal, t1)
                same = all(np.array_equal(x, y) for x, y in zip(b, p))
                nd = sum(not np.array_equal(x, y) for x, y in zip(b, p))
                print(f"[ısınma-nedensellik causal={causal!s:<5}] {fs} {spec['kind']:<7} gün<{t1} seçimleri aynı: {same} (farklı gün sayısı: {nd})")
                if causal: ok_causal &= same
    print("SONUÇ (nedensel mod):", "GEÇTİ" if ok_causal else "BAŞARISIZ")
    sys.exit(0 if ok_causal else 1)


if __name__ == "__main__":
    main()
