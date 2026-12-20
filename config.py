"""Proje genel ayarları.

DATA_DIR: ULB simülatörünün günlük .pkl dosyalarının (2018-04-01.pkl ... 2018-09-30.pkl)
bulunduğu klasör. Kendi bilgisayarındaki yolu buraya yaz ya da FRAUD_DATA_DIR
ortam değişkeniyle ver.
"""
import os
from pathlib import Path

# >>> KENDİ YOLUNU BURAYA YAZ <<<
DATA_DIR = Path(os.environ.get("FRAUD_DATA_DIR", "./simulated-data-raw/data"))

OUTPUT_DIR = Path(os.environ.get("FRAUD_OUTPUT_DIR", "./results"))

RANDOM_SEED = 42
N_SEEDS = 3                 # rastgelelik içeren politikalar için tekrar sayısı

# Zaman ayarları
WARMUP_DAYS = 30            # ilk 30 gün: pencereler dolsun; metrikler bu günden sonra raporlanır
DELAY_DAYS = 7              # doğrulama gecikmesi delta (müşteri itirazı ile gelen etiketler)
WINDOWS = (1, 7, 30)        # müşteri/terminal öznitelik pencereleri (gün)

# Bandit ayarları
LAMBDA = 1.0                # ridge düzenlileştirme: A_0 = lambda * I
BUDGETS = (50, 100, 200)
ALPHAS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)
EPSILONS = (0.05, 0.1, 0.2)
GAMMAS = (0.95, 0.99)       # Discounted LinUCB unutma katsayıları (gün başına)
SW_WINDOWS = (14, 28)       # Sliding-Window LinUCB pencereleri (gün)

N_JOBS = max(1, (os.cpu_count() or 2))
