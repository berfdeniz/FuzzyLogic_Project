# Aşama 5.5 Raporu: Gerçek Cleveland Verisinde İç CV ve Seçimlerin Kilitlenmesi

**Tarih:** 13 Aralık 2026
**Sonuç:** Tamamlandı. 51 bloğun tamamında m, epoch ve Youden eşikleri seçildi ve kilitlendi. Hata yok, atlanan kat yok.
**Yapılmayan:** Dış test tahmini ve performans ölçütü hesaplanmadı. 5.6 için onay bekleniyor.

## 1. Özet

| Konu | Sonuç |
|---|---|
| Sentetik testler | 36/36 PASS |
| Gerçek veri çalışması | 18.34–18.36, çıkış kodu 0 |
| Puanlanan bölmeler | 255 iç bölme (51 blok × 5 iç kat) |
| ANFIS eğitimi | 510/510 tamamlandı; uyarı, NaN ve Inf yok |
| Lojistik regresyon | 255/255 yakınsadı; sınıf ayrışması yok |
| MATLAB–Python en büyük skor farkı | Mamdani 1,1e-13; ANFIS 2,8e-12 (sınır 1e-6) |
| Gerçek veri denetimi | 14/14 PASS; tekrar çalıştırma bayt düzeyinde aynı |
| Dondurulmuş dosyalar | 67/67 değişmedi |
| K19 | **6 FAIL olarak duruyor**, yeniden tanımlanmadı |

**Dikkat gerektiren bulgu:** ANFIS'in gerçek verideki ham skorları −5109 ile 3423 arasında. Bu aralık sentetik verideki en uç değerlerden (−1193 ile 2117) daha geniş (Bölüm 5).

## 2. Önce sentetik veri

| Test grubu | Ne doğrulandı |
|---|---|
| Tam çalışma | 255 iç bölme, iki aday, kayıt kimlikleri fold planıyla aynı, dış test kaydı yok |
| Seçim | Aday ve eşik, ayrı yazılmış bir hesapla aynı çıktı |
| Tekrar | İkinci MATLAB çalışması bayt düzeyinde aynı dosyaları verdi |
| Sızıntı | Bir kaydın etiketi ters çevrildi. Kaydın eğitimde olmadığı 91 bölmede hiçbir skor değişmedi. Kaydın dış testte olduğu 10 blokta seçim değişmedi |
| Hatalı dosya | Kaydırılmış kayıtlar, yer değiştirmiş adaylar, tek bir değişik skor, eksik ve yinelenen satır yakalandı |
| MATLAB hatası | Eğitim hatası, uyarı, NaN, Inf, değişen ikili fonksiyon ve eksik ya da yanlış kural tablosu çalışmayı durdurdu. Skor ve seçim dosyası oluşmadı, hatalı bölmenin adı yazıldı |
| Rank eksikliği | 38 eğitimi rank eksikli sentetik küme uyarısız tamamlandı |
| 5.3 ile uyum | 24.240 ANFIS skoru 5.3'teki skorlarla birebir aynı |

**İlk denemede 1 kontrol başarısızdı (34/35).** 5.3 uyum kontrolünde skorların hepsi aynıydı (fark 0), fakat satır sayısı tutmadı. Testim, karşılaştırma dosyasındaki 6.060 dış test satırını da saymıştı. Kontrolü iç katlarla sınırladım, rank eksikliği testini ekledim ve testlerin tamamını yeniden çalıştırdım. Puanlama kodu değişmedi.

Kayıtlar: [test](../validation/stage5_5_inner_synthetic.py), [çıktısı](../validation/stage5_5_inner_synthetic_output.txt).

## 3. Seçimler

### 3.1 Dağılım (50 dış blok)

| Seçim | Sonuç |
|---|---|
| m | 2: 27 blok; 0,5: 23 blok |
| ANFIS epoch | 10: 43 blok; 50: 7 blok |
| Son model bloğu (303 kayıt) | m = 2, epoch = 10 |

| Youden eşiği | Medyan | En küçük | En büyük |
|---|---|---|---|
| Mamdani | 48,85 | 27,38 | 61,59 |
| ANFIS | 43,51 | 28,80 | 68,73 |
| Lojistik regresyon | 45,57 | 27,84 | 74,52 |

- **m seçimi kararlı değil.** Bloklar neredeyse yarı yarıya bölündü. Tek bir m değerinin açıkça üstün olduğu söylenemez.
- **Eşikler bloktan bloğa belirgin değişiyor.** Bu durum üç modelde de var.
- Youden indeksinin en büyük değerinde hiçbir blokta eşitlik yok (0/153).
- Altı blokta m, altı blokta epoch farkı 0,005 sınırına 0,001'den yakın. Sınıra en yakın fark 3,2e-6 uzakta. Bu mesafe hesaplama hatasından çok büyük olduğu için seçim sayısal olarak kesin, ancak istatistiksel olarak güçlü değil.

### 3.2 Bütün bloklar

ΔAUC, iç kat ortalama AUC farkıdır (m için 0,5 eksi 2; epoch için 50 eksi 10). Tercih edilen aday (m = 2, epoch = 10) yalnızca fark en az +0,005 ise değişir. Eşikler burada iki ondalıkla gösteriliyor; kilit dosyasında tam değerleri var. ANFIS eşiği bir risk düzeyi değildir.

| Tekrar/dış kat | m | ΔAUC (m) | Mamdani eşiği | Epoch | ΔAUC (epoch) | ANFIS eşiği | LR eşiği |
|---|---|---|---|---|---|---|---|
| Son model (0/0) | 2 | +0,0046 | 47,28 | 10 | −0,0040 | 49,80 | 34,80 |
| 1/1 | 2 | −0,0042 | 40,12 | 10 | +0,0017 | 28,80 | 48,40 |
| 1/2 | 2 | +0,0048 | 48,85 | 10 | +0,0011 | 52,97 | 45,91 |
| 1/3 | 0,5 | +0,0153 | 29,82 | 10 | +0,0008 | 35,10 | 31,15 |
| 1/4 | 0,5 | +0,0121 | 41,84 | 10 | −0,0030 | 38,73 | 44,32 |
| 1/5 | 0,5 | +0,0143 | 48,85 | 10 | −0,0022 | 35,26 | 43,32 |
| 2/1 | 2 | −0,0080 | 48,85 | 10 | −0,0058 | 39,74 | 48,14 |
| 2/2 | 0,5 | +0,0185 | 47,28 | 10 | −0,0026 | 51,29 | 41,55 |
| 2/3 | 2 | −0,0090 | 48,85 | 10 | +0,0003 | 61,76 | 74,42 |
| 2/4 | 2 | −0,0007 | 49,19 | 10 | +0,0034 | 43,11 | 37,34 |
| 2/5 | 0,5 | +0,0092 | 50,00 | 50 | +0,0050 | 37,64 | 38,60 |
| 3/1 | 2 | +0,0032 | 39,38 | 10 | −0,0040 | 56,14 | 35,50 |
| 3/2 | 2 | +0,0016 | 48,85 | 10 | −0,0013 | 31,65 | 42,37 |
| 3/3 | 0,5 | +0,0263 | 60,94 | 10 | −0,0006 | 31,27 | 55,86 |
| 3/4 | 0,5 | +0,0102 | 49,19 | 10 | +0,0036 | 34,28 | 54,47 |
| 3/5 | 2 | −0,0065 | 48,85 | 10 | +0,0020 | 31,32 | 74,52 |
| 4/1 | 2 | −0,0250 | 48,85 | 50 | +0,0111 | 32,48 | 54,71 |
| 4/2 | 0,5 | +0,0111 | 54,30 | 10 | −0,0008 | 56,20 | 65,31 |
| 4/3 | 0,5 | +0,0197 | 54,30 | 10 | −0,0001 | 53,58 | 57,23 |
| 4/4 | 0,5 | +0,0113 | 47,28 | 10 | −0,0000 | 49,94 | 38,50 |
| 4/5 | 2 | +0,0042 | 48,85 | 10 | −0,0078 | 30,73 | 43,67 |
| 5/1 | 0,5 | +0,0141 | 48,85 | 10 | −0,0037 | 42,56 | 40,71 |
| 5/2 | 0,5 | +0,0081 | 27,38 | 10 | +0,0007 | 33,06 | 39,98 |
| 5/3 | 2 | −0,0001 | 48,85 | 50 | +0,0051 | 37,29 | 59,15 |
| 5/4 | 0,5 | +0,0086 | 49,91 | 10 | +0,0021 | 47,89 | 60,93 |
| 5/5 | 2 | +0,0029 | 49,64 | 10 | +0,0017 | 50,71 | 43,94 |
| 6/1 | 2 | +0,0025 | 48,85 | 10 | −0,0003 | 65,72 | 62,35 |
| 6/2 | 2 | +0,0047 | 50,00 | 10 | +0,0010 | 32,04 | 73,29 |
| 6/3 | 2 | −0,0181 | 48,85 | 10 | +0,0006 | 40,51 | 48,59 |
| 6/4 | 2 | −0,0134 | 47,28 | 10 | +0,0035 | 45,54 | 27,84 |
| 6/5 | 2 | +0,0017 | 50,00 | 10 | +0,0033 | 49,39 | 54,28 |
| 7/1 | 0,5 | +0,0063 | 44,84 | 10 | −0,0013 | 40,13 | 55,95 |
| 7/2 | 2 | +0,0016 | 50,00 | 50 | +0,0057 | 61,87 | 58,88 |
| 7/3 | 0,5 | +0,0075 | 48,85 | 50 | +0,0053 | 34,59 | 34,91 |
| 7/4 | 2 | +0,0014 | 47,28 | 50 | +0,0085 | 42,67 | 47,00 |
| 7/5 | 0,5 | +0,0112 | 47,28 | 10 | +0,0048 | 49,32 | 40,00 |
| 8/1 | 2 | −0,0001 | 48,85 | 10 | −0,0027 | 55,88 | 49,25 |
| 8/2 | 2 | +0,0042 | 48,85 | 10 | −0,0030 | 43,90 | 37,43 |
| 8/3 | 0,5 | +0,0150 | 61,59 | 10 | −0,0056 | 45,69 | 52,24 |
| 8/4 | 0,5 | +0,0116 | 47,28 | 10 | +0,0014 | 48,77 | 38,64 |
| 8/5 | 2 | −0,0166 | 48,85 | 10 | +0,0024 | 50,17 | 42,34 |
| 9/1 | 2 | +0,0019 | 47,28 | 50 | +0,0059 | 49,07 | 54,36 |
| 9/2 | 0,5 | +0,0085 | 60,94 | 10 | −0,0031 | 53,64 | 68,13 |
| 9/3 | 0,5 | +0,0141 | 48,85 | 10 | −0,0007 | 39,94 | 32,74 |
| 9/4 | 2 | −0,0067 | 47,28 | 10 | +0,0026 | 42,76 | 57,69 |
| 9/5 | 2 | −0,0057 | 48,85 | 10 | −0,0069 | 46,06 | 33,89 |
| 10/1 | 0,5 | +0,0141 | 50,00 | 10 | −0,0018 | 33,31 | 39,19 |
| 10/2 | 0,5 | +0,0075 | 48,85 | 10 | +0,0028 | 49,67 | 40,80 |
| 10/3 | 2 | +0,0043 | 48,85 | 10 | +0,0001 | 56,75 | 72,41 |
| 10/4 | 0,5 | +0,0052 | 50,00 | 10 | −0,0014 | 40,25 | 42,28 |
| 10/5 | 2 | +0,0016 | 47,28 | 10 | −0,0004 | 68,73 | 45,24 |

**İç AUC'ler performans tahmini değildir.** Yalnızca aynı modelin iki adayı arasında seçim için kullanıldı. Kilit dosyasında kayıtlılar, ama modelleri bunlarla karşılaştırmadım ve buraya yazmadım.

## 4. Kilit ve dosya bütünlüğü

Seçimler dış test skorları oluşmadan önce yazıldı ve SHA-256 değeriyle kilitlendi. Dosya değişirse okuma reddediliyor; üzerine farklı içerik yazılamıyor. Sonuç dosyaları ayrıca salt okunur yapıldı.

| Dosya | İçerik | SHA-256 |
|---|---|---|
| [selection_locked.json](../results/stage5_5/selection_locked.json) | **Kilit dosyası:** 51 blok × 3 model | `74ea1fd209b692692800735702575da3d716133cdc1648dfd67fc3d33a9b3a66` |
| [mamdani_inner.csv](../results/stage5_5/mamdani_inner.csv) | 24.846 skor (2 aday) | `a236dae8899e70d7d5c67ab07254bdf0c16a993f607ce2b1ac1776e6dd198f56` |
| [anfis_inner.csv](../results/stage5_5/anfis_inner.csv) | 24.846 skor (2 aday) | `430a0e7e0f6c6d221a95dfa5e29ecc52d7247aa1772168a31123b3077d1a6e4a` |
| [logreg_inner.csv](../results/stage5_5/logreg_inner.csv) | 12.423 skor | `e5d1ce5b8ed7d696fb62160bd7d19db4d17d3fb5296f0d99f6084eeccbf18dbb` |
| [anfis_inner_models.csv](../results/stage5_5/anfis_inner_models.csv) | 510 eğitimin parametreleri | `89101757ac57447986ba1611091ec3f7d4bc857a6ade4b39f54d06a9a0f5c516` |
| [anfis_inner_diagnostics.csv](../results/stage5_5/anfis_inner_diagnostics.csv) | 510 eğitimin tanı kayıtları | `658a4c42a4284e036356e125d478c0ee020c9831ee35b5a0779bf6a195d67907` |
| [logreg_inner_diagnostics.csv](../results/stage5_5/logreg_inner_diagnostics.csv) | 255 modelin katsayıları ve artıkları | `3a37dd47fb46e2260d178c413c886ff37f3ac6ced7248a4eccf288278e614e1b` |
| [inputs.csv](../results/stage5_5/inputs.csv) | MATLAB'a verilen 303 kayıt | `7d81a0fc5aac692365144f679b8c2a1bf214b9f4400918015afa52ebb8d83d7c` |
| [matlab_info.csv](../results/stage5_5/matlab_info.csv) | MATLAB sürümü | `49129f81562bb1388e3d0b2f507287f050b943e39154d2c5a9be3080d5eb56a0` |

| Denetim | Sonuç |
|---|---|
| Dondurma kaydı `a917b665…d3adae2` | Çalışmadan önce ve sonra aynı |
| 67 dondurulmuş dosya | Çalışmadan önce ve sonra aynı |
| Fold planı (306 bölme) `6ad79ef6…9491189db` | Değişmedi |
| Kural tabloları (612 tablo) `b38d6bbd…3c07ba2` | Değişmedi, yeniden üretilmedi |
| MATLAB'a verilen girdiler | Ham Cleveland verisiyle aynı (303 kayıt, 139 pozitif) |
| MATLAB sürümü | Dondurulan sürümle aynı (R2026b Update 3) |

Kısaltılmamış hash'ler: [manifest.json](../results/stage5_5/manifest.json).

**Dondurma kaydına göre bir uygulama farkı:** Kayıt, gerçek veri engelinin `pipeline/evaluate.py` içinde kaldırılacağını öngörüyordu. Bu dosyayı değiştirmedim. İzin, yalnızca iç katları puanlayan yeni [run_inner.py](../pipeline/run_inner.py) dosyasında. Böylece 67 dosyanın tamamı aynı kaldı ve eski engel hâlâ çalışıyor. 5.6 için de benzer bir karar gerekecek.

## 5. Hata kayıtları ve tanı sonuçları

**Hata kaydı:** Boş. Durdurma, MATLAB uyarısı, NaN/Inf ya da atlanan kat yok. Çalışma günlüğü: [run_log.txt](../results/stage5_5/run_log.txt). Yuvarlama durdurma kuralı da hiç tetiklenmedi (1.275 skor kümesi, 0 belirsiz fark).

### 5.1 ANFIS tanıları

| Ölçü | 10 epoch | 50 epoch |
|---|---|---|
| 0–100 dışındaki skorlar | 1.852 / 12.423 (%14,9) | 1.916 / 12.423 (%15,4) |
| 0–100 dışına çıkan eğitimler | 255 / 255 | 254 / 255 |
| Skor aralığı | −4643 ile 3423 | −5109 ile 3259 |
| En büyük mutlak sabit (medyan / en büyük; ham ölçek) | 53,8 / 259,9 | 31,8 / 314,3 |
| Koşul sayısı (medyan / en büyük) | 7,1e2 / 8,2e16 | 4,1e2 / 2,2e17 |
| Rank'ı 32'nin altında olan eğitim | 1 / 255 | 1 / 255 |

Seçilen adaylarda 0–100 aralığının dışına taşma:

| Taşma miktarı | Skor sayısı (12.423 içinde) | Farklı kayıt |
|---|---|---|
| 0'dan fazla | 1.860 | 146 |
| 10'dan fazla | 930 | 91 |
| 100'den fazla | 200 | 24 |
| 1000'den fazla | 17 | 2 |

- **Yorum:** Uç değerler az sayıda kayıtta toplanıyor, ama 0–100 dışına taşma yaygın: 303 kaydın 146'sında en az bir kez görülüyor. Bu, ANFIS çıktısının kişisel risk skoru olarak kullanılmaması kararını gerçek veriyle destekliyor.
- **Kurallara göre durum:** Skorlar sonlu olduğu için geçersiz çıktı sayılmıyor ve çalışma durmadı. Aralık dışı değerler kırpılmadı.
- **Rank eksikliği:** İkisi de aynı bölmede (tekrar 8, dış kat 5, iç kat 3; rank 31). MATLAB uyarı vermedi. Kararlaştırdığımız gibi bu tek başına durdurma nedeni sayılmadı, kaydedildi.
- **K19:** 6 FAIL geçerli. Burada ANFIS için yapılan Python denetimi, MATLAB'ın kaydedilmiş parametrelerinden skoru yeniden hesaplıyor. Eğitimdeki çözücü farkını ölçmez ve K19'u geçmiş saymaz.

### 5.2 Diğer modeller
- Mamdani skorları 18,31 ile 81,69 arasında; hepsi 0–100 içinde.
- Lojistik regresyonda en büyük skor denklemi artığı 6,0e-10 (sınır 1e-6).

## 6. Yeni dosyalar

| Dosya | Görev |
|---|---|
| [score_inner.m](../matlab/score_inner.m) | MATLAB skorları; dış kat puanlayan kod içermez |
| [run_inner.py](../pipeline/run_inner.py) | Denetim, MATLAB çağrısı, LR, seçim ve kilit |
| [stage5_5_inner_real_check.py](../validation/stage5_5_inner_real_check.py) | Gerçek sonucun bağımsız denetimi ([çıktısı](../validation/stage5_5_inner_real_check_output.txt)) |

Bu dosyalar henüz commit edilmedi.

## 7. Sıradaki adım: 5.6 (onay gerekiyor)

5.6'da yapılacaklar, dondurulmuş sıraya göre:
1. Dış test puanlama kodu yazılır ve yalnızca sentetik veriyle test edilir.
2. Kilitli seçimler okunur; 50 dış blokta yalnızca seçilen aday puanlanır (50 ANFIS eğitimi).
3. Üç modelin dış skor dosyaları tamamlandıktan sonra ölçütler hesaplanır.

Son model bloğu (0/0) için performans hesaplanmaz. MATLAB deneme lisansı 12 Ocak 2027'de bitiyor. 5.5'in gerçek veri çalışması yaklaşık 2,5 dakika sürdü; süre açısından bir sorun görünmüyor.
