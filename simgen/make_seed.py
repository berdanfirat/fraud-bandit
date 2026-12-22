"""ULB simülatöründen tek veya aralık halinde tohum veri kümeleri üretir.

Kullanım:
    python simgen/make_seed.py 0 simdata/seed0.pkl
    python simgen/make_seed.py 0..20 simdata
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ulb_sim as U  # noqa: E402


def build_one(seed: int, out_path: Path):
    if out_path.exists():
        print(f"seed {seed}: mevcut, atlandı ({out_path})")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    cust = U.customer_profiles(5000, seed)
    term = U.terminal_profiles(10000, seed)
    tx = U.generate_chunk(cust, term, range(5000), seed)
    tx = U.finalize(tx, term.TERMINAL_ID.values, cust.CUSTOMER_ID.values, seed)
    tx.to_pickle(out_path)
    print(f"seed {seed}: {len(tx):,} işlem, sahtecilik {tx.TX_FRAUD.sum():,} (%{100 * tx.TX_FRAUD.mean():.2f}), {time.time() - t:.0f} sn")


def main():
    arg = sys.argv[1]
    dest = Path(sys.argv[2])
    if ".." in arg:
        lo, hi = map(int, arg.split(".."))
        for s in range(lo, hi + 1):
            build_one(s, dest / f"seed{s}.pkl")
    else:
        build_one(int(arg), dest)


if __name__ == "__main__":
    main()
