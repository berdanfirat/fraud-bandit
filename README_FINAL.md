# Kredi kartı sahteciliğinde bütçe kısıtlı bağlamsal haydut (LinUCB) — final kod paketi

Yıldız Teknik Üniversitesi, Matematik Mühendisliği — Çok Disiplinli Tasarım Projesi. Tez yöneticisi: Prof. Dr. Hülya SERAB.

## Kurulum
```bash
pip install -r requirements.txt        # numpy pandas scipy matplotlib tabulate  (tabulate: tablolar.md çıktıları için gerekli)
```

## Yollar
Tüm betikler varsayılan olarak bu klasöre göre çalışır (sabit mutlak yol yoktur). Gerekirse ortam değişkenleriyle değiştirilebilir:

| Değişken | Varsayılan | Anlamı |
|---|---|---|
| `FRAUD_DATA_DIR` | `config.py` içindeki `DATA_DIR` | simulated-data-raw/data (özgün günlük .pkl dosyaları) |
| `FRAUD_SIMDIR` | `./simdata` | `simgen/make_seed.py` çıktıları (`seed0.pkl … seed5.pkl`) |
| `FRAUD_OUT` | `./results_final` | son aşama çıktıları |
| `FRAUD_RESULTS` | `./results` | `run_all.py` (E1–E3) çıktıları |

## Dosyalar
| Dosya | Görev |
|---|---|
| `config.py`, `data_loader.py`, `features.py`, `policies.py`, `simulator.py`, `metrics.py` | Çekirdek: veri, öznitelikler (F0/F1/F2, `delay`, `report_rate`, `causal_warmup`), politikalar (Rastgele, Greedy, ε-Greedy, LinUCB, D-LinUCB, SW-LinUCB, Thompson, Hibrit LinUCB, Oracle), günlük kısmi geri bildirim döngüsü |
| `experiments.py`, `run_all.py`, `plotting.py` | E1–E3 (303 koşu) ve şekilleri |
| `simgen/ulb_sim.py`, `simgen/make_seed.py` | ULB simülatörünün tohum parametreli kopyası (tohum 0 = özgün veri, doğrulandı) |
| `final_experiments.py` | E4 (ayar/test), E5 (5 bağımsız veri kümesi), E6 (δ ve bildirim oranı), E7 (ısınma nedensel mod); yeniden başlatılabilir |
| `analysis_final.py`, `analysis_final2.py`, `final_tables.py`, `plot_final.py`, `warm_analiz.py`, `calibration_check.py` | Analizler, tablolar, şekiller, kalibrasyon tanısı |
| `tests/test_no_leakage.py` | Etiket sızıntısı testi (Greedy, LinUCB, Thompson, Hibrit; F0/F1/F2) |
| `tests/test_warmup_causality.py` | Isınma dönemi nedensellik testi (standart modda başarısız olması beklenir, nedensel modda geçmelidir) |

## Önemli not: ısınma dönemi ölçeklemesi
Varsayılan (`causal_warmup=False`) modda hinge düğümleri ve standartlaştırma istatistikleri ilk 30 günün tamamından hesaplanır;
bu istatistikler ısınma içindeki erken günlerin kararlarına da uygulandığından bu günlerde ileri bilgi sızıntısı vardır.
Değerlendirme günlerinde (gün ≥ 30) yalnızca geçmiş veri kullanılır. `causal_warmup=True` modunda ısınma içi istatistikler yalnızca
0..t günlerinden hesaplanır. Rapordaki ana sonuçlar standart modda üretilmiştir; etkisi Bölüm 5.15'te (`warm_analiz.py`) ölçülmüştür:
LinUCB'nin B=50'deki üstünlüğü +1,8 puandan +0,9 puana (anlamlılık sınırında) inmektedir.

## Yeniden üretim
```bash
git clone https://github.com/Fraud-Detection-Handbook/simulated-data-raw
export FRAUD_DATA_DIR=./simulated-data-raw/data
python run_all.py                                              # E1–E3 (303 koşu)
mkdir -p simdata && for s in 0 1 2 3 4 5; do python simgen/make_seed.py $s simdata/seed$s.pkl; done
python final_experiments.py tune && python final_experiments.py select
python final_experiments.py gen  && python final_experiments.py sens && python final_experiments.py warm
python analysis_final.py && python analysis_final2.py && python final_tables.py && python plot_final.py && python warm_analiz.py
python tests/test_no_leakage.py --data $FRAUD_DATA_DIR
python tests/test_warmup_causality.py --data $FRAUD_DATA_DIR
```
Her 183 günlük koşu tek çekirdekte yaklaşık 1–2 sn; E4–E7 yaklaşık 40 dk.
