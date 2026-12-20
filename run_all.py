"""Tüm deneyleri koşar, grafikleri ve tabloları üretir.

Kullanım:
    python run_all.py                       # config.DATA_DIR'deki veriyle
    python run_all.py --data "C:/yol/simulated-data-raw/data" --jobs 4
    python run_all.py --quick               # yalnızca B=100, 1 seed (hızlı kontrol)
"""
import argparse
from pathlib import Path

import config as C
import data_loader as DL
import experiments as E
import plotting as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_DIR))
    ap.add_argument("--out", default=str(C.OUTPUT_DIR))
    ap.add_argument("--jobs", type=int, default=C.N_JOBS)
    ap.add_argument("--seeds", type=int, default=C.N_SEEDS)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--replot", action="store_true", help="koşmadan, kayıtlı günlük sonuçlardan grafik üret")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.quick:
        C.BUDGETS = (100,)
        a.seeds = 1

    ds = DL.summary(DL.load_raw(a.data))
    print(ds.to_string(index=False))

    if a.replot:
        import pandas as pd
        daily = pd.read_csv(out / "gunluk_sonuclar.csv.gz")
    else:
        daily = E.run_all(a.data, n_jobs=a.jobs, n_seeds=a.seeds)
        daily.to_csv(out / "gunluk_sonuclar.csv.gz", index=False, compression="gzip")
    summary = E.summary_table(daily, C.WARMUP_DAYS)
    P.make_all(daily, summary, out, ds, C.WARMUP_DAYS)
    print(f"Çıktılar: {out.resolve()}")


if __name__ == "__main__":
    main()
