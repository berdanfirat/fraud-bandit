"""Proje genel ayarları."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("FRAUD_DATA_DIR", "./simdata/seed0.pkl"))
OUTPUT_DIR = Path(os.environ.get("FRAUD_OUTPUT_DIR", "./results"))

RANDOM_SEED = 42
N_SEEDS = 3                 # rastgelelik içeren politikalar için tekrar sayısı

# Zaman ve nedensellik ayarları
WARMUP_DAYS = 30            # ilk 30 gün: pencereler dolsun; metrikler bu günden sonra raporlanır
DELAY_DAYS = 7              # doğrulama gecikmesi delta
WINDOWS = (1, 7, 30)        # müşteri/terminal öznitelik pencereleri (gün)
CAUSAL_WARMUP = True        # tüm ana deneylerde nedensel ısınma ölçeklemesi

# Bandit ve referans model ayarları
LAMBDA = 1.0                # ridge düzenlileştirme: A_0 = lambda * I
BUDGETS = (50, 100, 200)
ALPHAS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)
EPSILONS = (0.05, 0.1, 0.2)
GAMMAS = (0.95, 0.99)       # Discounted LinUCB unutma katsayıları (gün başına)
SW_WINDOWS = (14, 28)       # Sliding-Window LinUCB pencereleri (gün)
LOGREG_LAMBDAS = (0.1, 1.0, 10.0)

# Genelleme veri kümesi sayısı (seed 1..N_GEN_SEEDS)
N_GEN_SEEDS = 20

N_JOBS = max(1, (os.cpu_count() or 2))
