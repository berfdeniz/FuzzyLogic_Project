# Aşama 5 Planı: Model Uygulaması ve Nested CV Değerlendirmesi

**Tarih:** 2026-12-13
**Durum:** Plan onaylandı. 5.1 ve 5.2 tamamlandı (`reports/stage5_1_5_2_report_tr.md`). 5.3 çalıştırıldı ve K19'daki 6 FAIL nedeniyle durduruldu (`reports/stage5_3_report_tr.md`). K19 başarısız kalıyor; etkisi ek kontrolde ölçüldü (`reports/stage5_3_k19_impact_tr.md`). 5.4 tamamlandı, ayarlar donduruldu (`reports/stage5_4_freeze_tr.md`). 5.5 tamamlandı: gerçek Cleveland verisinde iç CV yapıldı, seçimler kilitlendi (`reports/stage5_5_inner_cv_tr.md`). 5.6 tamamlandı: 50 dış test katı kilitli seçimlerle bir kez puanlandı, performans ölçütleri hesaplandı (`reports/stage5_6_outer_test_tr.md`). 5.7 için onay bekleniyor.
**Dayandığı kararlar:** `reports/stage3_final_methodology_tr.md` (metodoloji) ve Aşama 4 raporu (fold planı, kural tabloları).

## 1. Başlangıç noktası

**Hazır ve değişmeyecek:**
- 306 bölmelik fold planı (`data/splits/`)
- `FINAL_MF` (`pipeline/mf.py`)
- 612 kural tablosu, m = 0,5 ve 2 (`data/rules/`)
- Aday seçimi (eşitlikte m = 2 ve epoch = 10) ve Youden eşiği kodu (`pipeline/selection.py`)

**Eksik (plan yazıldığında):**

| Eksik parça | Not |
|---|---|
| Mamdani çıkarımı | Şu an yalnızca sentetik test scriptlerinin içinde var, `pipeline/` altında yok |
| Lojistik regresyon, ölçütler, sonuç toplama | Yok |
| ANFIS | Yok. İkili girdi yöntemi MATLAB kontrolüne bağlı |
| MATLAB | R2026b Update 3 ve Fuzzy Logic Toolbox kurulu. 85 PASS, 6 FAIL (K19), 1 elle kontrol bekliyor |

## 2. Adımlar

| Adım | İçerik | Gerçek veri | MATLAB | Bitti sayılması için |
|---|---|---|---|---|
| **5.1** ✅ Python değerlendirme altyapısı | Mamdani referans çıkarımı, LR, ölçütler, iki confusion matrix, tanılar, çarpım operatörü seçeneği. Baştan sona sentetik veriyle deneme | Yok | Yok | Bütün testler geçer; sızıntı testi ve yeniden çalıştırma aynı sonucu verir |
| **5.2** ✅ MATLAB dosyaları (çalıştırılmadı) | Sentetik girdi ve beklenen çıktı dosyaları; K ve M kontrollerinin `.m` scriptleri (çalıştırılmamış olarak işaretli) | Yok | Yazılır, çalıştırılmaz | Her kontrolün kabul ölçütü scriptte yazılı |
| **5.3** MATLAB kontrolleri | K1–K19, M1–M6 ve P1 (fold eşleşmesi) | Yok | **Gerekli** | Hiçbir kontrol FAIL değil. M4 ve K16: Python ile fark ≤ 1e-6. K8–K11: tekillik uyarısı ve NaN yok. K19: çözücü hatası ölçüldü |
| **5.4** ✅ Dondurma | ANFIS yöntemi (trapmf, F0 ya da F3) seçilir. **Üç modelin ortak yuvarlama kuralı kesinleşir.** Bütün ayarlar ve dosya hash'leri tek dosyaya yazılır | Yok | — | Onayınız |
| **5.5** ✅ İç CV | Üç modelin iç kat skorları. m, epoch ve eşik seçilir | **Var** | Gerekli | Her dış blok için seçim dosyaya yazılır ve kilitlenir |
| **5.6** ✅ Dış test | Yalnızca seçilen ayarla, her dış kat bir kez | **Var** | Gerekli | Üç modelin skor dosyaları tam |
| **5.7** Sonuçlar ve duyarlılık analizleri | Ölçütler, model farkları, tanılar, önceden tanımlı duyarlılık analizleri | **Var** | Gerekli | Sonuç raporu |

Macaristan testi bu aşamada yok. Son model dondurulduktan sonra ayrı onayla yapılır.

5.3'ten sonrası MATLAB'a bağlı.

## 3. Python ile MATLAB arasındaki iş bölümü
- **Python → MATLAB:** Fold planı, kural tabloları ve kayıt numarasıyla girdiler. MATLAB yeni bölme ya da yeni tablo üretmez.
- **MATLAB → Python:** Yalnızca skorlar: tekrar, dış kat, iç kat, model, aday, kayıt numarası, skor. MATLAB ölçüt hesaplamaz.
- **Python:** LR, aday ve eşik seçimi, bütün ölçütler.

**Neden iki geçiş (5.5 ve 5.6):** Önce yalnızca iç kat skorları üretilir ve seçim kilitlenir. Dış test skorları ancak bundan sonra üretilir. Böylece seçilmeyen adayın dış test sonucu hiç oluşmaz.

**Neden ölçütler en sonda:** Üç modelin skor dosyaları tamamlanmadan hiçbir dış test ölçütü hesaplanmaz. Bir modelin sonucu diğerinin kararını etkileyemez.

## 4. Yeni teknik bulgu: eşit skorlar
Mamdani birçok kayda aynı skoru veriyor. Bu skorlar bilgisayarda ~1e-14 farkla hesaplanabildiği için eşitlik bozuluyor ve AUC değişiyor [yalnızca sentetik veri]:

| Sentetik deney (61 kayıtlık 20 test katı) | m = 0,5 | m = 2 |
|---|---|---|
| Yuvarlanmış ve yuvarlanmamış AUC arasındaki en büyük fark | 0,022 | 0,118 |

En kötü katta 61 kaydın 41'i 50,0 skorunu aldı. Yuvarlama olmadan AUC 0,45, yuvarlamayla 0,57 çıktı. MATLAB ile Python'un yuvarlama hataları farklı olacağı için bu kural olmadan iki ortam farklı AUC verebilir.

Bu ilk deney geçici bir scriptle yapıldı. Kalıcı ve daha geniş testi `validation/stage5_1_evaluation_synthetic.py`, Bölüm H ve I.

**Onaylanan kural (5.4'te kesinleşti):** AUC ve eşikten önce skorlar 0–100 ölçeğinde 9 ondalığa yuvarlanır. Üç modele de uygulanır. Kural etiketleri yine yuvarlanmamış p* ile belirlenir.

**Önceki sonuçlara etkisi:** Aşama 3'teki sentetik m karşılaştırması yuvarlanmadan hesaplanmıştı. Yuvarlamayla AUC'ler 0,731 / 0,707 / 0,666 oluyor (kayıtlı: 0,731 / 0,705 / 0,663; m = 0,5 / 2 / 5). Sıralama ve m kararı değişmiyor.

## 5. Durdurma kuralları
- Fold, tablo ya da veri hash'i tutmazsa durulur.
- MATLAB hatası ya da başarısız (FAIL) kontrol varsa durulur. `run_all_checks.m` ilk başarısız gruptan sonra kendiliğinden duruyor.
- K19 sorunu gösterirse durulur ve raporlanır. Yuvarlama kuralı kendiliğinden değiştirilmez.
- Birbirine 1e-8'den yakın iki skor yuvarlamadan sonra hâlâ farklıysa durulur.
- NaN/Inf, hiç kural ateşlenmemesi, MATLAB tekillik uyarısı ya da yakınsamayan LR olursa durulur ve raporlanır. Kat atlanmaz.
- Sonuç görüldükten sonra hiçbir ayar değişmez. Hata bulunursa düzeltme, gerekçesi ve etkisi raporlanır.

## 6. MATLAB erişimi
- Gereken: MATLAB, Fuzzy Logic Toolbox.
- Ücretsiz MATLAB Online (basic) yeterli değil: [ürün listesinde](https://www.mathworks.com/products/matlab-online/matlab-online-versions.html) Fuzzy Logic Toolbox yok.
- Seçenekler: üniversite lisansı (tam MATLAB Online da olabilir) ya da toolbox'ı içeren bir deneme sürümü.
- Makaledeki ekran görüntüleri de gerçek MATLAB uygulamasından alınacağı için bu erişim her durumda gerekiyor.

## 7. Onay durumu

| Konu | Durum |
|---|---|
| Plan, 5.1 ve 5.2 | Onaylandı, tamamlandı |
| Skor yuvarlama (Bölüm 4) | 9 ondalık üç model için kesinleşti. Sonuçlara göre değiştirilmez |
| 108 kurallı ANFIS'in eski gerekçesi | Onaylandı, düzeltildi |
| Macaristan tanısında eşitlik | Onaylanan kural: eşit güçteki bütün kurallar incelenir, en az biri düşük destekliyse kayıt işaretlenir |
| Belge düzeltmeleri | Onaylandı, uygulandı |
| 5.3 MATLAB kontrolleri | Yalnızca sentetik veriyle çalıştırıldı. **K19 FAIL olarak kalıyor.** Ek kontrol yapıldı. ANFIS, sınırlılıkları açıkça raporlanarak karşılaştırmada kalıyor |
| 5.4 Dondurma | Onaylandı, tamamlandı |
| 5.5 İç CV | Onaylandı, tamamlandı. Seçimler kilitli |
| 5.6 Dış test | Onaylandı, tamamlandı. Ölçütler ve AUC farkları da bu adımda hesaplandı |
| **5.7 ve sonrası** | **Her adım için ayrıca onay istenecek** |
