# Bütçe Kısıtlı LinUCB — Kredi Kartı Sahtecilik Simülasyonu

İkinci Gelişme Raporu için deneysel altyapı. ULB sentetik verisi (183 gün, 1.754.155 işlem) üzerinde
Greedy, ε-Greedy, LinUCB, Discounted/Sliding-Window LinUCB ve Oracle politikalarını aynı günlük akışta karşılaştırır.

## Kurulum ve çalıştırma

```bash
pip install numpy scipy pandas matplotlib tabulate
```

1. `config.py` içindeki `DATA_DIR`'i kendi `.pkl` klasörünün yoluna ayarla
   (örn. `Path(r"C:\Users\...\simulated-data-raw\data")`).
2. Önce sızıntı testini çalıştır:
   ```bash
   python tests/test_no_leakage.py
   ```
3. Tüm deneyler (303 koşu; 2 çekirdekte ~3,5 dk):
   ```bash
   python run_all.py --jobs 4
   python run_all.py --quick        # hızlı kontrol: yalnızca B=100, 1 seed
   python run_all.py --replot       # koşmadan, kayıtlı sonuçtan grafikleri yeniden üret
   ```
   Windows'ta `if __name__ == "__main__"` koruması olduğu için çok işlemcili çalışma sorunsuzdur.

Çıktılar `results/` altında: `grafikler/*.png` (300 DPI), `tablolar.md`, `ozet_tum_kosular.csv`,
`tablo_politika_karsilastirma.csv`, `gunluk_sonuclar.csv.gz` (tüm koşuların günlük kayıtları).

## Dosyalar

| Dosya | Görev |
|---|---|
| `config.py` | Veri yolu, B, α, ε, γ, pencere, seed |
| `data_loader.py` | `.pkl` → NumPy dizileri, gün indeksleri, veri özeti tablosu |
| `features.py` | Statik (etiketsiz), gecikmeli D_{t-δ} ve analist geri bildirimi F öznitelikleri |
| `policies.py` | Oracle, Rastgele, Greedy, ε-Greedy, LinUCB, D-LinUCB, SW-LinUCB |
| `simulator.py` | Günlük döngü: bağlam → skor → top-B → yalnızca seçilen etiketleri aç → güncelle |
| `metrics.py` | Önlenen kayıp, pişmanlık, Precision@B, senaryo kırılımı |
| `experiments.py` | Deney matrisi (E1/E2/E3), paralel koşu, özet tablo |
| `plotting.py` | Türkçe grafikler ve Markdown tablolar |
| `tests/test_no_leakage.py` | Gelecek etiketleri ve görülmeyen etiketlerle sızıntı testi |

## Tasarım kararları

**Kısmi geri bildirim.** Gün t'de politika etiketleri görmez. B işlem seçer, yalnızca onların etiketi açılır,
model yalnızca bu B işlemle güncellenir. Oracle ve metrikler etiketleri simülatör tarafında kullanır.
Günlük döngüde işlem bazlı Python döngüsü yoktur. √(xᵀA⁻¹x), Cholesky + üçgen çözümle tüm işlemler için tek seferde hesaplanır.
Tek bir 183 günlük koşu ~1 saniye sürer.

**Öznitelikler (sızıntısız).**
- *Statik:* tutar, log tutar, tutar için hinge temeli (ısınma dönemi kantillerinde düğümler), hafta sonu, gece,
  müşteri RFM (1/7/30 gün sayı ve ortalama tutar), tutar / müşteri 30 günlük ortalaması, terminal işlem hacmi.
- *Gecikmeli D (δ = 7):* terminal fraud oranı, pencere [t−7−n, t−7). Le Borgne & Bontempi el kitabındaki tanım.
  "Her fraud 7 gün içinde müşteri itirazıyla ortaya çıkar" varsayımına dayanır.
- *Analist geri bildirimi F:* politikanın kendi incelemelerinde bulduğu fraud'lar (terminal: 1/7/30 gün,
  oran, incelenen sayısı; müşteri: 7/30 gün; müşteri fraud'u × tutar oranı etkileşimi). Gün t yalnızca < t incelemelerini görür.
- Standardizasyon istatistikleri yalnızca ilk 30 günden (ısınma) hesaplanır. Metrikler gün 30–182 için raporlanır.

Özellik setleri: **F0** = statik + D, **F1** = statik + F (katı mod), **F2** = statik + D + F (önerilen).

**Öğrenme hedefi.** Gerçekleşen ödül her zaman r = c·y. Önerilen modelde θ̂ fraud olasılığı y'yi öğrenir ve
skor = c · (xᵀθ̂ + α√(xᵀA⁻¹x)) olur. Raporun ilk hâli (θ̂ doğrudan c·y'yi öğrenir) `target="cy"` ile karşılaştırma için korunmuştur.

**D-LinUCB** her gün A ← γA + ΣxxT + (1−γ)λI, b ← γb + Σrx uygular (Russac vd. 2019 ağırlıklı ridge yaklaşımının tek-matris
basitleştirmesi). **SW-LinUCB** yalnızca son W günün gözlemlerini tutar.

## Ana bulgular (ısınma sonrası 153 gün; ayrıntı `results/tablolar.md`)

1. **Senaryo 2'nin asıl sebebi öznitelik körlüğü.** S2 fraud'larının ortalama tutarı (53,8) temiz işlemlerle (53,0) aynı.
   Terminal geçmişi olmadan ayırt edilemiyorlar. Katı modda (F1) bütün politikalar S2'nin yalnızca **%0,7**'sini yakalıyor.
   Keşif bunu çözmüyor, çünkü LinUCB'nin belirsizliği genel θ için, tek tek terminaller için değil: yeni ele geçirilmiş bir terminal
   öznitelik uzayında temiz bir terminalle aynı noktada duruyor. Kaba bir hesap da bunu doğruluyor: rastgele bir incelemenin S2 olma
   olasılığı ~%0,5, yani günde 10 keşif slotuyla ~20 günde bir ele geçirilmiş terminal bulunur (~%1).
   Gecikmeli etiketler eklendiğinde (F2) S2 yakalama oranı **%49–52**'ye çıkıyor (B=100).
2. **Ölçek/α sorunu doğrulandı.** Model c·y'yi öğrendiğinde belirsizlik terimi, tahminlerin yayılımının yalnızca **%0,1**'i kadar.
   α 0,1'den 10'a çıkarılsa bile sonuç değişmiyor (keşif fiilen kapalı). y-hedefinde bu oran %16,5 ve α gerçekten etkili oluyor.
   y-hedefi + c ile çarpma, ilk hâle göre her B'de daha iyi (B=100: %88,7'ye karşı %86,8 Oracle oranı).
3. **Keşif küçük bütçede değerli.** B=50'de LinUCB (α=0,1–0,3) Oracle'ın %89'una ulaşıyor. Greedy %86,6'da kalıyor ve seed'e göre
   çok oynak. Kümülatif pişmanlık ~%28 daha düşük. B=100–200'de fark 0,5 puanın altına iniyor. α ≥ 3 her bütçede zarar veriyor.
   ε-Greedy her durumda Greedy'den kötü.
4. **D-LinUCB ve SW-LinUCB kazanç sağlamadı.** Doğru özniteliklerle "terminal riski → fraud" kuralı zamanla değişmiyor.
   Kayan şey girdi dağılımı (hangi terminallerin ele geçirildiği), P(y|x) değil. Bu yüzden unutma mekanizması bilgi kaybettiriyor (−0,1/−0,5 puan).
5. **Para odaklı amaç S2'yi doğası gereği geri plana atıyor.** B=50'de Oracle bile S2'nin yalnızca %41'ini seçiyor, çünkü
   S1/S3 fraud'ları 4–5 kat daha yüksek tutarlı. Precision@B üst sınırı B=100'de %84,5, B=200'de %42,4.

## Sınırlamalar

- α, γ ve W aynı veri üzerinde seçildi (ayrı doğrulama dönemi yok). Raporda ızgaranın tamamı verildi.
- Gecikmeli D öznitelikleri, tüm fraud'ların 7 gün içinde bildirildiğini varsayar. Katı mod (F1) bu varsayımı kaldırır.
- Tek paylaşımlı doğrusal model kullanılıyor. Terminal bazlı belirsizlik (Li vd. 2010'daki hibrit model, terminal başına sabit terim)
  S2 keşfi için doğal bir sonraki adım.
