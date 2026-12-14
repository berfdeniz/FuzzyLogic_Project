# MATLAB kontrol scriptleri (Aşama 5.2 ve 5.3)

**Durum:** 13 Aralık 2026'da MATLAB R2026b Update 3 ile çalıştırıldı: 85 PASS, **6 FAIL (hepsi K19)**, 30 INFO, 1 MANUAL. K19 başarısız kalıyor. Özet: `reports/project_status_tr.md`. Bu dosyada adı geçen aşama raporları o belgede birleştirildi; tam metinleri git geçmişindedir.

Scriptler çalıştırıldıkları haliyle duruyor; başlarındaki "NOT YET EXECUTED" notu bu çalıştırmadan öncesine ait.

Kontrol scriptleri yalnızca sentetik veri kullanır. Gerçek projeden okunan tek dosya fold planı; içinde kayıt numaraları var, hasta bilgisi yok.

## Çalıştırma
Gerekenler: MATLAB ve Fuzzy Logic Toolbox.

```matlab
cd matlab
R = run_all_checks;
```

Sonuçlar `matlab/results/checks.csv` dosyasına yazılır. Depodaki `checks_public.csv` bu dosyanın yerel klasör yolları çıkarılmış kopyasıdır. Her satırda kontrol numarası, sonuç, ölçülen değer ve kabul ölçütü bulunur.

| Sonuç | Anlamı |
|---|---|
| PASS / FAIL | Ölçüt sağlandı / sağlanmadı |
| INFO | Yalnızca kayıt; kabul ölçütü yok |
| MANUAL | Gözle kontrol edilecek (108 kuralın uygulamada görünmesi) |
| NOT RUN | Önceki bir grupta FAIL çıktığı için çalıştırılmadı |

**FAIL çıkan ilk gruptan sonra çalışma kendiliğinden durur** (MATLAB hatası ve K9 uyarıları da FAIL sayılır). Sonuç raporlanmadan devam edilmez.

**K19 FAIL verirse** yuvarlama kuralı değiştirilmez. Hata düzeyi raporlanır; üç model için ortak kurala gerçek veriden önce siz karar verirsiniz.

## Dosyalar

| Dosya | Kontroller |
|---|---|
| `check_environment.m` | K1 ve uyarı yakalamanın çalıştığı |
| `check_splits.m` | P1: 306 bölme MATLAB'da aynı okunuyor mu |
| `check_inputs.m` | K18: girdi doğrulaması |
| `check_mamdani.m` | M1–M6 |
| `check_anfis_setup.m` | K3–K5 |
| `check_anfis_equivalence.m` | K16, K17 |
| `check_anfis_training.m` | K2, K6–K15, K19 |

`k19_impact.m`, K19 hatasının AUC, eşik ve sınıflara etkisini ölçen ek analizdir (`reports/stage5_3_k19_impact_tr.md`). `run_all_checks` onu çalıştırmaz.

`score_inner.m` kontrol scripti değildir: Aşama 5.5'te gerçek verinin iç doğrulama skorlarını üretir ve `pipeline/run_inner.py` tarafından çağrılır (`reports/stage5_5_inner_cv_tr.md`). Dış test katlarını puanlamaz.

`score_outer.m`, Aşama 5.6'da 50 dış test katını kilitli seçimlerle puanlar ve `pipeline/run_outer.py` tarafından çağrılır (`reports/stage5_6_outer_test_tr.md`).

`score_grid.m`, `score_mamdani.m` ve `score_anfis_starts.m`, Aşama 5.7 analizlerinin skorlarını üretir. `build_mamdani216.m` ve `score_mamdani216.m`, dört göğüs ağrısı kategorili 216 kurallı varyant içindir (G analizi).

`train_final_anfis.m` son ANFIS modelini 303 kayıtla eğitir. `score_final_models.m` sabitlenmiş son modellerle dış testi puanlar ve `pipeline/run_external.py` tarafından çağrılır. Dış test bir kez yapıldı; yeniden çalıştırılmaz.

`make_final_fis.m` gerçek son Mamdani modelini `models/heart_risk_mamdani_final.fis` dosyasına yazar. `make_submission_fis.m` bu modelin yalnızca göğüs ağrısı girdisinin adı düzeltilmiş kopyasını `models/heart_risk_mamdani.fis` dosyasına yazar ve bütün sayıların aynı kaldığını denetler. **Teslim ve sunum için bu dosya kullanılır.** `app_screenshots.m` bu kopyanın Fuzzy Logic Designer görüntülerini, `result_figures.m` ise saklanan sonuçlardan yedi sonuç şeklini üretir.

Modeli denemek için (sıra: yaş, tipik anjina 0/1, HR%, oldpeak, egzersiz anjinası 0/1):

```matlab
fis = readfis('models/heart_risk_mamdani.fis');
evalfis(fis, [68 1 83 1.8 0])   % 58.16
fuzzyLogicDesigner(fis)
```

Puan tanı ya da olasılık değildir.

**Aynı anda yalnızca bir MATLAB açık olmalı.** İki MATLAB birlikte çalışırken biri açılışta bir kez çöktü.

Diğer `.m` dosyaları yardımcı fonksiyonlardır. `fixtures/` klasörünü `validation/stage5_2_matlab_fixtures_synthetic.py` üretir.

`results/mamdani_synthetic_check.fis` sentetik kurallar içerir. **Makale şekilleri için kullanılmaz.**
