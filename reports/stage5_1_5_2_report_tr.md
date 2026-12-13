# Aşama 5.1 ve 5.2 Raporu

**Tarih:** 2026-12-13
**Durum:** 5.1 ve 5.2 tamamlandı. 5.3 (MATLAB kontrolleri) koşullu onaylandı, MATLAB erişimi bekleniyor. Aynı gün gelen kararlarınız Bölüm 6'da.

Bu aşamada gerçek veride eğitim, tahmin, iç CV, dış test ya da performans hesabı yapılmadı. MATLAB çalıştırılmadı. Yeni fold ya da kural tablosu üretilmedi. Buradaki bütün sayılar **sentetik veriden** geliyor ve gerçek sonuçlar hakkında bilgi vermiyor.

## 1. Özet

| Adım | Sonuç |
|---|---|
| Belge düzeltmeleri | Uygulandı |
| 5.1 Python değerlendirme altyapısı | 42/42 test geçti, iki çalıştırma bayt bayt aynı |
| 5.2 MATLAB kontrol scriptleri | 21 `.m` dosyası yazıldı, **çalıştırılmadı**. Python tarafındaki 12/12 kontrol geçti |
| Beklenmeyen bulgu | 1 tane: 9 ondalık yuvarlama ANFIS için nadiren yetmeyebilir (Bölüm 3) |

## 2. 5.1: Python değerlendirme altyapısı

| Dosya | Görevi |
|---|---|
| `pipeline/mamdani.py` | Mamdani çıkarımı (min ve çarpım), düşük destek işareti, monotonluk ölçümü |
| `pipeline/logreg.py` | Cezasız lojistik regresyon; yakınsama ve ayrışma (separation) kontrolü |
| `pipeline/metrics.py` | Yuvarlama, AUC, eşik ölçütleri, düzeltmeli t |
| `pipeline/evaluate.py` | İki geçişli değerlendirme, skor dosyası kontrolü, seçim kilidi |
| `validation/stage5_1_evaluation_synthetic.py` | Testler |

**İki geçiş nasıl işliyor:** Önce iç kat skorları üretilir, aday ve eşik seçilir, seçim dosyası hash ile kilitlenir. Dış test skorları ancak bundan sonra ve yalnızca seçilen aday için kabul edilir. Üç modelin dosyaları tamamlanmadan hiçbir dış ölçüt hesaplanmaz.

**Gerçek veri kilidi:** Kaynağı "synthetic" olmayan kayıtlar reddedilir. Bu kilit 5.4 onayına kadar kalır.

| Test bölümü | Ne sınandı | Sonuç |
|---|---|---|
| A. Mamdani | Bağımsız kesirli aritmetik uygulamasıyla fark ≤ 3,6e-14; hiç kural ateşlenmezse durma; eşit güçteki kurallarda onaylı destek kuralı | 8/8 |
| B. Lojistik regresyon | Doğrudan olabilirlik maksimizasyonuyla aynı tahminler; ayrışmış veride durma | 3/3 |
| C. Ölçütler | Elle hesaplanmış örnekler; tanımsız precision; düzeltmeli t | 5/5 |
| D. Baştan sona deneme | Kayıtlı fold planı, 306 bölme; ortalama matris 303, toplam matris 3030; ikinci çalıştırma aynı | 6/6 |
| E. Dosya kontrolü | Eksik, yinelenen, NaN ya da yanlış adaylı skorlar reddediliyor; kilitli dosya değiştirilemiyor | 6/6 |
| F. Sızıntı | Dış test kayıtları değişince seçim ve eğitim değişmiyor (5/5 kat); kasıtlı sızıntı yakalanıyor (5/5) | 3/3 |
| G. Kilit ve girdi doğrulama | Gerçek veri ve geçersiz girdi reddediliyor | 3/3 |
| H–I. Yuvarlama | Bölüm 3 | 8/8 |

**ANFIS hakkında:** Bu denemede gerçek bir ANFIS yok. Yerine, üyelik fonksiyonları sabit ve sabitleri en küçük karelerle bulunan 32 kurallı bir vekil model kullanıldı. Amacı, MATLAB'dan gelecek skor dosyalarının yolunu sınamak.

**F1 için hesap kuralı:** F1 = 2TP / (2TP + FP + FN). Hiç pozitif tahmin yoksa precision tanımsız kalır, F1 ise formülden 0 çıkar.

## 3. Yuvarlama kontrolleri (koşullu onayınızın dört maddesi)

"Gerçek" eşitlik ve farklar kesirli aritmetikle belirlendi. 3 sentetik veri kümesi × 306 bölme kullanıldı.

| Koşul | Mamdani | ANFIS vekili | Lojistik regresyon |
|---|---|---|---|
| **(a)** Yuvarlamayla AUC'si değişen skor kümesi | 1765 / 1986 | 4 / 1986 | 0 / 1068 |
| (a) En büyük AUC değişimi | 0,126 | 0,0009 | 0 |
| (a) Yuvarlanmış AUC, gerçek sıralamanın AUC'sinden farklı mı | Hayır | Hayır | Hayır |
| **(b)** Yanlışlıkla eşitlenen farklı skor | 0 | 0 | 0 |
| (b) Gerçekten farklı iki skor arasındaki en küçük fark | 4,3e-4 | 1,1e-7 | 1,5e-5 |
| **(c)** Yuvarlamayla değişen aday seçimi (153 blok) | 8 | 0 | 0 |
| (c) Aday aynı, eşik farklı | 36 | 0 | 0 |
| (c) Aday aynıyken sınıfı değişen dış tahmin (9090 içinde) | 223 | 0 | 0 |
| **(d)** Aynı kural bütün skor ve eşiklere uygulandı mı | Evet | Evet | Evet |

**Okunuşu:** Mamdani'de yuvarlama isteğe bağlı bir ayrıntı değil. Yuvarlanmadığında sonuç, hangi kaydın 50,0 yerine 49,99999999999999 aldığına bağlı kalıyor. Yuvarlama, AUC'yi, adayı ve eşiği gerçek sıralamanın verdiği değere getiriyor.

### Beklenmeyen bulgu: ANFIS tipi modelde 9 ondalık nadiren yetmeyebilir
- **Ne oldu:** Vekil modelde bazı kayıtların doğru skoru tam 0. Bu, bir grup eğitim kaydının hepsi aynı sınıftan olduğunda ortaya çıkıyor. Çözücü 0 yerine çok küçük sayılar üretiyor ve eşitlik bozuluyor.
- **Ne sıklıkta:** 20 sentetik veri kümesinde, 12.200 skor kümesinin 1'inde hata 1,6e-9'a çıktı ve 9 ondalık yetmedi. O katta AUC 0,7517 oldu, doğrusu 0,7526. 8 ondalık bu kümede doğru değeri verdi.
- **Farklı skorlar etkilenmedi:** Gerçekten farklı iki skor arasındaki en küçük fark 1,1e-7 oldu. Bu, 9 ondalığın adımının 100 katından, 8 ondalığınkinin 10 katından büyük; ikisi de farklı skorları eşitlemiyor.
- **Ne yaptım:** Onayladığınız kuralı değiştirmedim. Bir koruma ekledim: 1e-8'den yakın iki skor yuvarlamadan sonra hâlâ farklıysa hesap duruyor. Bu tek durum da yakalandı.
- **Bilinmeyen:** MATLAB'ın ANFIS çözücüsündeki hata düzeyi. Belgede çözücünün yöntemi yazmıyor.

**Karar:** 9 ondalık şimdilik kalıyor. K19 sorunu gösterirse iş duracak ve raporlanacak. 8 ondalık ya da başka bir yöntem kendiliğinden uygulanmayacak.

### K19 güçlendirildi
İlk yazdığım K19 yalnızca doğru skorun 0 olduğu kayıtları sınıyordu. Bazı çözücüler bu durumda kendiliğinden tam 0 veriyor, yani sorun gözden kaçabilirdi. Doğru skorun 100 olduğu ve karışık durumları ekledim. Doğru skordan en büyük sapma (0–100 ölçeği, Python, sentetik):

| Çözüm yöntemi | Doğru skor 0 | Doğru skor 100 | Karışık durum |
|---|---|---|---|
| SVD | 1,0e-11 | 1,0e-11 | 6,1e-11 |
| Normal denklemler | 0 | 8,3e-12 | 6,5e-10 |
| Özyinelemeli (başlangıç 1e6) | 0 | **6,6e-2** | **7,1** |

- MATLAB'ın hangi yöntemi kullandığı **bilinmiyor.** Belgede yazmıyor.
- Yöntem özyinelemeliyse ne 9 ne 8 ondalık yeterli olur. O durumda ondalık sayısını değil, kuralın kendisini konuşmamız gerekir.
- Koddaki 1e-8 koruması bu kadar büyük bir hatayı yakalamaz. Bu yüzden K19, gerçek veriden önce zorunlu.

## 4. 5.2: MATLAB kontrol scriptleri

- `matlab/` klasöründe K1–K18 ve M1–M6'nın hepsi için script var. Kabul ölçütü her kontrolün sonuç satırında yazılı.
- İki kontrol ekledim:
  - **K19:** ANFIS çözücüsünün hata düzeyi (Bölüm 3).
  - **P1:** 306 bölmenin MATLAB'da aynı okunması.
- Beklenen değerler Python'da üretildi ve `matlab/fixtures/` klasörüne yazıldı: 7 sentetik kural tablosu, 549 nokta, min ve çarpım.
- Yedek plan F0'ın dönüşüm formülü Python'da sınandı (fark 1,3e-15).
- Çalıştırma yönergesi: `matlab/README.md`.

**Doğrulanmayanlar:**
- Scriptler MathWorks R2026b belgelerine göre yazıldı, ama **MATLAB'da hiç çalıştırılmadı.** Açık kaynak bir dilbilgisi ayrıştırıcısı 21 dosyada yapısal hata bulmadı. Bu, MATLAB'ın onayı yerine geçmez; ilk çalıştırmada düzeltme gerekebilir.
- Python kontrolleri MATLAB doğrulaması değildir. K ve M listelerindeki hiçbir madde tamamlanmış sayılmıyor.

**Ekran görüntüleri:** R2026b'de eski Rule Viewer penceresi yok. [`ruleview`](https://www.mathworks.com/help/fuzzy/ruleview.html) artık Fuzzy Logic Designer'ın "Rule Inference" belgesini açıyor. Makalenin Rule Viewer şekli bu sürümde oradan alınır.

## 5. Belge değişiklikleri

| Belge | Değişiklik |
|---|---|
| `reports/stage3_methodology_tr.md` | Durum satırı, hedef tanımı, `NumSamplePoints` = 101, Nadeau & Bengio DOI'si. Değişiklik günlüğüne "Sürüm 4.4" eklendi |
| `reports/stage4_nested_cv_infrastructure_tr.md` | 5.2'nin son maddesi ve "Gerçek veri" satırı |
| `reports/stage3_final_methodology_tr.md` | Onaylar, eşitlik kuralı, yuvarlama sonuçları, 108 kurallı ANFIS'in metodolojik sınırlılık olarak anlatımı |
| `reports/stage5_plan_tr.md` | Onay durumları |

**Korunanlar:** Fold planı, `FINAL_MF`, 612 kural tablosu ve Aşama 4 doğrulama çıktıları. Dosya hash'leri bu turdan önceki değerlerle aynı.

**108 kurallı ANFIS ifadesi:** Aşama 3 raporunun 5.2 bölümündeki eski gerekçe düzeltildi (sürüm 4.5). Son metodoloji raporu ve İngilizce makale taslağı da aynı üç gerekçeye getirildi: tanımlanabilirlik, yetersiz veri desteği, rank eksikliği ve sayısal kararsızlık. [0, 1] dışı tahminler hiçbir yerde gerekçe olarak geçmiyor.

## 6. Kararlar (2026-12-13)

| Konu | Karar |
|---|---|
| Yuvarlama | 9 ondalık şimdilik kalıyor. K19 hatayı ölçecek, sorun tekrarlanırsa durulacak. Ortak kural gerçek veriden önce kesinleşecek |
| Eski ANFIS ifadesi | Düzeltildi |
| 5.3 | Koşullu onaylı: yalnızca sentetik veri; fold planı, 612 tablo ve `FINAL_MF` değişmez; hata ya da FAIL çıkarsa durulur |
| 5.4 | 5.3 tamamlanınca ayrıca onay istenecek |

**5.3'ün önündeki tek engel:** MATLAB ve Fuzzy Logic Toolbox erişimi. Bu bilgisayarda MATLAB kurulu değil.
