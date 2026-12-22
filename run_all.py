"""E1–E3 deneylerini koşar, grafikleri ve tabloları üretir."""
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
    ap.add_argument("--no-causal", action="store_true", help="standart (nedensel olmayan) ısınma modu")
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
        daily = E.run_all(a.data, n_jobs=a.jobs, n_seeds=a.seeds, causal_warmup=not a.no_causal)
        daily.to_csv(out / "gunluk_sonuclar.csv.gz", index=False, compression="gzip")
    summary = E.summary_table(daily, C.WARMUP_DAYS)
    P.make_all(daily, summary, out, ds, C.WARMUP_DAYS)
    print(f"Çıktılar: {out.resolve()}")


if __name__ == "__main__":
    main()
