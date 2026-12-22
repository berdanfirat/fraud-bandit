"""ULB sentetik kredi kartı verisini yükler ve kanonik sıralı NumPy dizilerine çevirir."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class TxData:
    day: np.ndarray        # int32, 0..T-1
    tsec: np.ndarray       # int64, simülasyon başından itibaren saniye
    term: np.ndarray       # int32, 0..n_term-1
    cust: np.ndarray       # int32, 0..n_cust-1
    amount: np.ndarray     # float64, c_{t,i}
    y: np.ndarray          # int8, gerçek etiket (yalnızca simülatör/oracle görür)
    scenario: np.ndarray   # int8, 0 = temiz, 1/2/3 = fraud senaryosu
    weekday: np.ndarray    # int8, 0 = Pazartesi
    hour: np.ndarray       # int8
    day_ptr: np.ndarray    # gün t'nin işlemleri: [day_ptr[t], day_ptr[t+1])
    n_days: int
    n_term: int
    n_cust: int

    def day_slice(self, t: int) -> slice:
        return slice(int(self.day_ptr[t]), int(self.day_ptr[t + 1]))


def load_raw(data_path) -> pd.DataFrame:
    """Hem tek .pkl dosyasını hem de günlük .pkl dosyalarının bulunduğu klasörü okur."""
    p = Path(data_path)
    if p.is_file():
        return pd.read_pickle(p)
    files = sorted(p.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"{p} içinde .pkl dosyası bulunamadı. config.DATA_DIR'i kontrol et.")
    return pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)


def to_arrays(df: pd.DataFrame) -> TxData:
    # Kanonik sıralama: aynı saniyedeki işlemler hazır veri ve seed0.pkl arasında birebir aynı sıraya gelir.
    df = df.sort_values(
        ["TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT", "TRANSACTION_ID"],
        kind="mergesort",
    ).reset_index(drop=True)
    day = df["TX_TIME_DAYS"].astype(np.int64).to_numpy()
    day = (day - day.min()).astype(np.int32)
    term_codes, _ = pd.factorize(df["TERMINAL_ID"].astype(np.int64), sort=True)
    cust_codes, _ = pd.factorize(df["CUSTOMER_ID"].astype(np.int64), sort=True)
    n_days = int(day.max()) + 1
    day_ptr = np.searchsorted(day, np.arange(n_days + 1)).astype(np.int64)
    dt = df["TX_DATETIME"]
    return TxData(
        day=day,
        tsec=df["TX_TIME_SECONDS"].astype(np.int64).to_numpy(),
        term=term_codes.astype(np.int32),
        cust=cust_codes.astype(np.int32),
        amount=df["TX_AMOUNT"].to_numpy(np.float64),
        y=df["TX_FRAUD"].to_numpy(np.int8),
        scenario=df["TX_FRAUD_SCENARIO"].to_numpy(np.int8),
        weekday=dt.dt.weekday.to_numpy(np.int8),
        hour=dt.dt.hour.to_numpy(np.int8),
        day_ptr=day_ptr,
        n_days=n_days,
        n_term=int(term_codes.max()) + 1,
        n_cust=int(cust_codes.max()) + 1,
    )


def load(data_path) -> TxData:
    return to_arrays(load_raw(data_path))


def load_pickle(path) -> TxData:
    """simgen/make_seed.py ile üretilmiş tek dosyalık veri kümesini yükler."""
    return to_arrays(pd.read_pickle(path))


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Rapor için kısa veri özeti tablosu."""
    days = df["TX_TIME_DAYS"].astype(int)
    per_day = df.groupby(days).agg(n=("TX_FRAUD", "size"), f=("TX_FRAUD", "sum"))
    rows = [
        ("Toplam işlem", f"{len(df):,}"),
        ("Gün sayısı", f"{days.nunique()}"),
        ("Tarih aralığı", f"{df.TX_DATETIME.min().date()} – {df.TX_DATETIME.max().date()}"),
        ("Müşteri / Terminal", f"{df.CUSTOMER_ID.nunique():,} / {df.TERMINAL_ID.nunique():,}"),
        ("Toplam sahtecilik (oran)", f"{int(df.TX_FRAUD.sum()):,} (%{100 * df.TX_FRAUD.mean():.2f})"),
        ("Günlük işlem (ort ± std)", f"{per_day.n.mean():.0f} ± {per_day.n.std():.0f}"),
        ("Günlük sahtecilik (ort, min–maks)", f"{per_day.f.mean():.1f} ({per_day.f.min()}–{per_day.f.max()})"),
    ]
    for s in (1, 2, 3):
        sub = df[df.TX_FRAUD_SCENARIO == s]
        rows.append((f"Senaryo {s}: adet / ort. tutar", f"{len(sub):,} / {sub.TX_AMOUNT.mean():.1f}"))
    rows.append(("Temiz işlem ort. tutar", f"{df.loc[df.TX_FRAUD == 0, 'TX_AMOUNT'].mean():.1f}"))
    return pd.DataFrame(rows, columns=["Ölçüt", "Değer"])
