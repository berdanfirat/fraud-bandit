"""Öznitelik (bağlam) üretimi — sızıntısız.

Üç blok vardır:

1. STATİK (etiket kullanmaz, tüm politikalar için ortak, bir kez hesaplanır)
   - tutar, log(tutar), hafta sonu, gece
   - müşteri RFM: son n gündeki işlem sayısı ve ortalama tutar (n = 1, 7, 30),
     mevcut işlem dahil; tutar / müşterinin 30 günlük ortalaması
   - terminal: önceki n gündeki işlem sayısı (etiket yok)

2. GECİKMELİ D_{t-δ} (tüm etiketler, ama yalnızca δ gün sonra)
   - terminal risk = fraud / işlem, pencere [t-δ-n, t-δ)  (Le Borgne & Bontempi el kitabı)
   - "Her fraud δ gün sonra müşteri itirazıyla ortaya çıkar" varsayımına dayanır.

3. ANALİST GERİ BİLDİRİMİ F (politikaya özel, çevrim içi)
   - Yalnızca politikanın KENDİ incelediği işlemlerin etiketleri. Gün t'nin
     incelemeleri gün t+1'den itibaren kullanılabilir.
   - terminal: bulunan fraud sayısı (1/7/30 gün), fraud oranı (7 gün),
     incelenen işlem sayısı (7 gün, "kanıt miktarı")
   - müşteri: bulunan fraud sayısı (7/30 gün)

Özellik setleri:
   F0 = statik + D          (el kitabı yaklaşımı, analist geri bildirimi özellik olarak yok)
   F1 = statik + F          (katı mod: yalnızca kendi incelemeleri)
   F2 = statik + D + F      (önerilen)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_loader import TxData

FEATURE_SETS = {
    "F0": ("static", "delayed"),
    "F1": ("static", "feedback"),
    "F2": ("static", "delayed", "feedback"),
}

FEATURE_SET_LABELS = {
    "F0": "F0: statik + gecikmeli etiket",
    "F1": "F1: statik + analist geri bildirimi",
    "F2": "F2: statik + gecikmeli + geri bildirim",
}


def _daily_matrix(entity, day, n_ent, n_days, weights=None):
    flat = entity.astype(np.int64) * n_days + day
    m = np.bincount(flat, weights=weights, minlength=n_ent * n_days).reshape(n_ent, n_days)
    # cum[:, k] = gün < k toplamı
    cum = np.zeros((n_ent, n_days + 1), dtype=np.float64)
    np.cumsum(m, axis=1, out=cum[:, 1:])
    return cum


def _window_sum(cum, entity, start, end):
    """[start, end) gün aralığındaki toplam; sınırlar 0..T'ye kırpılır."""
    T = cum.shape[1] - 1
    s = np.clip(start, 0, T)
    e = np.clip(end, 0, T)
    e = np.maximum(e, s)
    return cum[entity, e] - cum[entity, s]


@dataclass
class StaticFeatures:
    static: np.ndarray        # N x k_s (standardize)
    static_names: list
    delayed: np.ndarray       # N x k_d (standardize)
    delayed_names: list
    ratio_pos: np.ndarray     # max(0, log tutar oranı) — F etkileşimi için ham değer


HINGE_QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999)


def build_static_features(data: TxData, windows=(1, 7, 30), delay=7, warmup_days=30,
                          report_rate=1.0, report_seed=7, causal_warmup=False) -> StaticFeatures:
    """report_rate < 1: sahtecilik işlemlerinin yalnızca bu oranı gecikmeli etiket olarak bildirilir
    (eksik bildirim senaryosu); bildirilmeyen fraud gecikmeli bloğa temiz görünür.

    causal_warmup=False (raporlanan ana sonuçlar): hinge düğümleri ve standartlaştırma istatistikleri ilk
        `warmup_days` günün TAMAMINDAN hesaplanır; bu istatistikler ısınma dönemindeki erken günlerin kararlarına
        da uygulanır (ısınma içi hafif ileri bilgi). Değerlendirme günlerinde (t >= warmup_days) yalnızca geçmiş
        veriden gelen istatistikler kullanılır.
    causal_warmup=True: ısınma dönemindeki t. günün düğüm ve istatistikleri yalnızca 0..t günlerinden hesaplanır
        (genişleyen pencere). t. günün işlem akışı karar anında zaten görülebildiğinden (politika günün tüm
        adaylarını birlikte puanlar) bu kullanım nedenseldir; t'den sonraki günlerin bilgisi kullanılmaz."""
    d = data.day.astype(np.int64)
    N, T = len(d), data.n_days
    amt = data.amount

    cols, names = [], []
    cols += [amt, np.log1p(amt), (data.weekday >= 5).astype(float), (data.hour < 6).astype(float)]
    names += ["tutar", "log_tutar", "hafta_sonu", "gece"]

    # --- müşteri RFM (etiketsiz): önceki (n-1) tam gün + bugünkü işlemler (mevcut dahil)
    key = pd.DataFrame({"c": data.cust, "d": data.day, "a": amt})
    g = key.groupby(["c", "d"], sort=False)
    intra_cnt = (g.cumcount() + 1).to_numpy(np.float64)
    intra_sum = g["a"].cumsum().to_numpy(np.float64)
    c_cnt = _daily_matrix(data.cust, d, data.n_cust, T)
    c_sum = _daily_matrix(data.cust, d, data.n_cust, T, weights=amt)
    avg30 = None
    for n in windows:
        cnt = _window_sum(c_cnt, data.cust, d - (n - 1), d) + intra_cnt
        sm = _window_sum(c_sum, data.cust, d - (n - 1), d) + intra_sum
        avg = sm / cnt
        cols += [np.log1p(cnt), avg]
        names += [f"musteri_islem_{n}g", f"musteri_ort_tutar_{n}g"]
        if n == max(windows):
            avg30 = avg
    ratio = np.log(amt + 1.0) - np.log(avg30 + 1.0)
    cols.append(ratio)
    names.append("tutar_musteri_ort_orani")

    # --- tutar için parçalı doğrusal (hinge) temel: max(0, log_tutar - q_k)
    # Düğümler ısınma dönemi tutar dağılımının kantilleri; doğrusal modelin tutar-risk
    # ilişkisini eğrisel öğrenebilmesi için (eşik bilgisi verilmez).
    la = np.log1p(amt)
    if not causal_warmup:
        knots = np.quantile(la[d < warmup_days], HINGE_QUANTILES)
        kmat = np.broadcast_to(knots, (N, len(HINGE_QUANTILES)))
    else:
        kmat = np.empty((N, len(HINGE_QUANTILES)))
        fixed = np.quantile(la[d < warmup_days], HINGE_QUANTILES)
        kmat[:] = fixed
        for t in range(warmup_days):
            known = la[d <= t]          # 0..t günleri: t. günün toplu işlem akışı karar anında bilinir (etiket içermez)
            kmat[d == t] = np.quantile(known, HINGE_QUANTILES)
    for j, q in enumerate(HINGE_QUANTILES):
        cols.append(np.maximum(0.0, la - kmat[:, j]))
        names.append(f"tutar_hinge_q{int(round(q * 1000))}")

    # --- terminal hacmi (etiketsiz): önceki n gün
    t_cnt = _daily_matrix(data.term, d, data.n_term, T)
    for n in windows:
        cols.append(np.log1p(_window_sum(t_cnt, data.term, d - n, d)))
        names.append(f"terminal_islem_{n}g")

    static = np.column_stack(cols)

    # --- gecikmeli D_{t-δ} terminal riski (el kitabı tanımı)
    y_known = data.y.astype(np.float64)
    if report_rate < 1.0:
        y_known = y_known * (np.random.default_rng(report_seed).random(N) < report_rate)
    t_fr = _daily_matrix(data.term, d, data.n_term, T, weights=y_known)
    dcols, dnames = [], []
    for n in windows:
        nb = _window_sum(t_cnt, data.term, d - delay - n, d - delay)
        fr = _window_sum(t_fr, data.term, d - delay - n, d - delay)
        dcols.append(np.where(nb > 0, fr / np.maximum(nb, 1), 0.0))
        dnames.append(f"terminal_risk_gecikmeli_{n}g")
    delayed = np.column_stack(dcols)

    # --- standardizasyon: yalnızca ısınma dönemi istatistikleri
    w = d < warmup_days
    if causal_warmup:
        static = _standardize_causal(static, d, warmup_days)
        delayed = _standardize_causal(delayed, d, warmup_days)
    else:
        static = _standardize(static, w)
        delayed = _standardize(delayed, w)
    return StaticFeatures(static.astype(np.float32), names, delayed.astype(np.float32), dnames,
                          np.maximum(0.0, ratio).astype(np.float32))


def _standardize_causal(X, d, warmup):
    """Isınma dönemindeki t. gün için 0..t günlerinin ortalama/standart sapması; t >= warmup için ilk `warmup`
    günün istatistikleri (genişleyen pencere; gelecek günler kullanılmaz)."""
    out = np.empty_like(X, dtype=np.float64)
    m = d >= warmup
    mu = X[d < warmup].mean(axis=0); sd = X[d < warmup].std(axis=0); sd = np.where(sd < 1e-8, 1.0, sd)
    out[m] = (X[m] - mu) / sd
    for t in range(warmup):
        r = d == t
        p = X[d <= t]
        mu_t = p.mean(axis=0); sd_t = p.std(axis=0); sd_t = np.where(sd_t < 1e-8, 1.0, sd_t)
        out[r] = (X[r] - mu_t) / sd_t
    return out


def _standardize(X, mask):
    mu = X[mask].mean(axis=0)
    sd = X[mask].std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mu) / sd


FEEDBACK_NAMES = [
    "terminal_bulunan_fraud_1g", "terminal_bulunan_fraud_7g", "terminal_bulunan_fraud_30g",
    "terminal_fraud_orani_7g", "terminal_incelenen_7g",
    "musteri_bulunan_fraud_7g", "musteri_bulunan_fraud_30g",
    "musteri_fraud_x_tutar_orani",
]


class FeedbackState:
    """Politikanın kendi analist geri bildirimlerinden (F) üretilen öznitelikler.

    Gün t'de yalnızca [0, t) günlerinde incelenmiş işlemlerin etiketleri kullanılır.
    """

    def __init__(self, n_term, n_cust, n_days):
        self.rev_t = np.zeros((n_term, n_days), dtype=np.float32)
        self.fr_t = np.zeros((n_term, n_days), dtype=np.float32)
        self.fr_c = np.zeros((n_cust, n_days), dtype=np.float32)

    def features(self, t, term, cust, ratio_pos):
        def ws(m, n):
            return m[:, max(0, t - n):t].sum(axis=1)

        f1, f7, f30 = ws(self.fr_t, 1), ws(self.fr_t, 7), ws(self.fr_t, 30)
        r7 = ws(self.rev_t, 7)
        c7, c30 = ws(self.fr_c, 7), ws(self.fr_c, 30)
        cf7 = np.log1p(c7)[cust]
        cols = [
            np.log1p(f1)[term], np.log1p(f7)[term], np.log1p(f30)[term],
            (f7 / (r7 + 1.0))[term], np.log1p(r7)[term],
            cf7, np.log1p(c30)[cust],
            # "müşteride yakın zamanda fraud bulundu VE tutar müşterinin normalinin üstünde"
            cf7 * ratio_pos,
        ]
        return np.column_stack(cols).astype(np.float32)

    def record(self, t, term_sel, cust_sel, y_sel):
        np.add.at(self.rev_t[:, t], term_sel, 1.0)
        np.add.at(self.fr_t[:, t], term_sel, y_sel.astype(np.float32))
        np.add.at(self.fr_c[:, t], cust_sel, y_sel.astype(np.float32))


def feature_names(feature_set, sf: StaticFeatures):
    names = ["sabit"]
    blocks = FEATURE_SETS[feature_set]
    if "static" in blocks:
        names += sf.static_names
    if "delayed" in blocks:
        names += sf.delayed_names
    if "feedback" in blocks:
        names += FEEDBACK_NAMES
    return names


def assemble(feature_set, sf: StaticFeatures, sl: slice, fb: np.ndarray | None):
    """Gün t'nin bağlam matrisini (N_t x d) birleştirir; ilk sütun sabit terim."""
    blocks = FEATURE_SETS[feature_set]
    n = sl.stop - sl.start
    parts = [np.ones((n, 1), dtype=np.float32)]
    if "static" in blocks:
        parts.append(sf.static[sl])
    if "delayed" in blocks:
        parts.append(sf.delayed[sl])
    if "feedback" in blocks:
        parts.append(fb)
    return np.concatenate(parts, axis=1)
