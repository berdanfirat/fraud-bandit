"""Sızıntı testleri.

1) Gelecek testi: t0 ve sonrasındaki günlerin etiketleri rastgele değiştirilir.
   Politikanın t0'dan önceki tüm seçimleri birebir aynı kalmalı.
   (Gecikmeli D öznitelikleri de dahil: gün t yalnızca < t-δ etiketlerini kullanır.)
2) Görünmeyen etiket testi (F1, katı mod): politikanın hiç seçmediği işlemlerin
   etiketleri değiştirilir. Tüm koşu birebir aynı kalmalı.

Çalıştırma:  python tests/test_no_leakage.py --data <veri klasörü>
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import data_loader as DL  # noqa: E402
import features as F  # noqa: E402
import simulator as S  # noqa: E402


def _sel(data, spec, fs, B=100):
    sf = F.build_static_features(data, C.WINDOWS, C.DELAY_DAYS, C.WARMUP_DAYS)
    df = S.run(data, sf, spec, fs, B, seed=7, record_selection=True)
    return df.attrs["selections"]


def _relabel(data, mask, rng):
    d2 = copy.copy(data)
    y = data.y.copy()
    y[mask] = rng.integers(0, 2, mask.sum()).astype(np.int8)
    d2.y = y
    return d2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_DIR))
    a = ap.parse_args()
    data = DL.load(a.data)
    rng = np.random.default_rng(0)
    t0 = 100
    ok = True
    for fs in ("F0", "F1", "F2"):
        for spec in ({"kind": "greedy"}, {"kind": "linucb", "alpha": 1.0}, {"kind": "ts", "v": 0.3}, {"kind": "hybrid", "alpha": 0.3, "alpha_u": 0.05}):
            base = _sel(data, spec, fs)
            pert = _sel(_relabel(data, data.day >= t0, rng), spec, fs)
            same = all(np.array_equal(base[t], pert[t]) for t in range(t0))
            print(f"[gelecek] {fs} {spec['kind']:<7} gün<{t0} seçimleri aynı: {same}")
            ok &= same

    for spec in ({"kind": "linucb", "alpha": 1.0}, {"kind": "hybrid", "alpha": 0.3, "alpha_u": 0.05}):
        base = _sel(data, spec, "F1")
        seen = np.zeros(len(data.y), bool)
        seen[np.concatenate(base)] = True
        pert = _sel(_relabel(data, ~seen, rng), spec, "F1")
        same = all(np.array_equal(b, p) for b, p in zip(base, pert))
        print(f"[görünmeyen] F1 {spec['kind']:<7} tüm seçimler aynı: {same}")
        ok &= same
    print("SONUÇ:", "GEÇTİ" if ok else "BAŞARISIZ")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
