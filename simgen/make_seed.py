import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '.')
import ulb_sim as U
seed = int(sys.argv[1]); out = sys.argv[2]
t = time.time()
cust = U.customer_profiles(5000, seed); term = U.terminal_profiles(10000, seed)
tx = U.generate_chunk(cust, term, range(5000), seed)
tx = U.finalize(tx, term.TERMINAL_ID.values, cust.CUSTOMER_ID.values, seed)
tx.to_pickle(out)
print(f"seed {seed}: {len(tx):,} işlem, fraud {tx.TX_FRAUD.sum():,} (%{100*tx.TX_FRAUD.mean():.2f}), {time.time()-t:.0f} sn")
