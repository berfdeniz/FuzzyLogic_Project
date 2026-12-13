# Aşama 4: Nested CV Altyapısı ve Fold Bazında Kural Üretimi

**Proje:** Heart Disease Risk Assessment Using Fuzzy Logic
**Tarih:** 2026-12-05 (son güncelleme 2026-12-06)
**Durum:**
- Altyapı kuruldu ve sentetik veriyle doğrulandı.
- Gerçek veride fold planı oluşturuldu ve doğrulandı.
- Üyelik fonksiyonları kesinleşti (`FINAL_MF`, Aşama 4b raporu).
- Gerçek veride fold bazında **612 kural tablosu** (306 eğitim kümesi × 2 m adayı, 66.096 hücre satırı) üretildi ve bağımsız olarak doğrulandı (Bölüm 9).
- **Yapılmadı:** m seçimi, eşik seçimi, model eğitimi (Mamdani, ANFIS, LR), tahmin, performans hesabı. MATLAB kurulmadı ve kullanılmadı. MATLAB'a bağlı bütün kontroller (⏳) henüz yapılmadı.

**Not:** Bu çalışma belgesi Türkçe. Makale İngilizce yazılacak.

İşaretler: ✅ tamamlandı ve doğrulandı · ⏳ MATLAB'a bağlı · ❗ onayınızı bekliyor

---

## 0. Özet
- **Fold planı ✅:**
  - Tasarım: 10 tekrar × katmanlı 5 katlı dış CV, her dış eğitim kümesinde katmanlı 5 katlı iç CV ve bunlara ek olarak son model bloğu.
  - Plan deterministik olarak oluşturuldu ve `data/splits/` altına kaydedildi. SHA-256 ile korunuyor.
  - Gerçek plan üzerindeki 18 kontrolün 18'i geçti.
- **Ortak fold'lar ✅ / ⏳:** Bütün modeller fold'ları tek bir yoldan alıyor. Aynı fold'ları kullandıkları parmak izleriyle doğrulandı. MATLAB tarafındaki doğrulama ⏳.
- **Kural üretimi ✅:** Fold bazında uygulanıyor ve her tablo yalnızca kendi eğitim kümesinden hesaplanıyor. Sentetik veride 49 kontrolün 49'u geçti. Bunlara sızıntı testleri ve kasıtlı sızıntılı bir negatif kontrol dahil.
- **Uygulamada bulunan sorun:**
  - SciPy `nnls` bazı problemlerde (%0,3–0,5) uyarı vermeden optimum olmayan sonuç döndürüyor.
  - KKT kontrolü bunu yakaladı ve kesin bir yedek çözücü eklendi.
  - Metodoloji değişmedi (5.1).
  - Aşama 3'teki bir sentetik tablo satırı küçük ölçüde etkilenmişti. Düzeltme onaylandı ve uygulandı (5.2).
- **Gerçek veride kural tabloları ✅ (2026-12-06):** `FINAL_MF` ile 612 tablo üretildi. Bağımsız doğrulamada 25 kontrolün 25'i geçti (Bölüm 9). Model eğitimi, tahmin ve performans hesabı yapılmadı.

## 1. Kapsam

| Onaylanan kapsam | Durum |
|---|---|
| Nested CV altyapısının kurulması | ✅ `pipeline/` paketi |
| Deterministik dış ve iç fold'ların oluşturulup kaydedilmesi | ✅ Gerçek veride, yalnızca bölme |
| Bütün modellerin aynı fold'ları kullandığının doğrulanması | ✅ Python tarafında · ⏳ MATLAB tarafında |
| İzotonik kural üretiminin fold bazında uygulanması | ✅ Uygulandı, sentetik veride doğrulandı · ✅ Gerçek veride 612 tablo üretildi ve doğrulandı (Bölüm 9) |
| Sızıntıyı önleyen veri akışı ve sentetik testler | ✅ |

**Aynen korunan kararlar:**
- m ∈ {0,5, 2}; eşitlikte m = 2.
- p0, hücre destekleri, izotonik regresyon ve etiketler yalnızca ilgili eğitim kümesinden hesaplanıyor.
- Her dış katın kural tablosu yalnızca o katın eğitim verisinden üretiliyor.
- cp grupları arasında kısıt yok.
- Üç model aynı fold'ları kullanıyor.

**Yapılmayanlar:**
- Mamdani, ANFIS ya da LR eğitimi.
- Tahmin, AUC veya başka bir ölçüt.
- m ve eşik seçimi.
- MATLAB.

**Orijinal veri:** Değiştirilmedi. `data/raw/` klasöründeki 23 dosyanın SHA-256 değerleri işlemden önce ve sonra aynı.

## 2. Eklenen ve değiştirilen dosyalar

| Dosya | Tür | İçerik |
|---|---|---|
| `pipeline/data.py` | yeni | Cleveland verisini okuma (SHA-256 kontrolüyle, salt okunur), 5 girdinin türetilmesi, girdi doğrulaması |
| `pipeline/folds.py` | yeni | Fold planı üretimi, kaydetme (var olan dosyanın üzerine yazmaz), yükleme (hash ve parmak izi kontrolüyle), yapı kontrolleri |
| `pipeline/mf.py` | yeni | trapmf/trimf (MATLAB formülleri), MF tanım nesnesi, yer tutucu MF'ler ("nihai değil" olarak işaretli) |
| `pipeline/rules.py` | yeni | Kural tabanı algoritması (Aşama 3 raporu, Bölüm 4), KKT sertifikası, kesin yedek çözücü |
| `pipeline/nested.py` | yeni | Fold dağıtım arayüzü (`run_consumer`), fold bazında kural üretimi işi, kural tablolarının CSV'ye yazılması |
| `pipeline/make_folds.py` | yeni | Gerçek veride fold planını oluşturan betik |
| `data/splits/cleveland_nested_cv_folds.csv` | yeni | Fold planı: 51 blok × 303 kayıt = 15.453 satır |
| `data/splits/cleveland_nested_cv_fingerprints.csv` | yeni | 306 bölmenin parmak izleri |
| `data/splits/cleveland_nested_cv_manifest.json` | yeni | Tohumlar, kütüphane sürümleri, hash'ler, sütun tanımları |
| `data/splits/make_folds_output.txt` | yeni | Fold oluşturma çıktısı |
| `validation/stage4_nested_cv_synthetic.py` ve çıktısı | yeni | Sentetik doğrulama, 49 kontrol |
| `validation/stage4_folds_real_check.py` ve çıktısı | yeni | Gerçek fold planının doğrulanması, 18 kontrol |
| `reports/stage4_nested_cv_infrastructure_tr.md` | yeni | Bu rapor |
| `README.md` | değişti | Durum bilgisi ve klasör listesi |
| `pipeline/selection.py` | yeni (2026-12-06) | Ortalama iç AUC ile aday seçimi, Youden eşiği (en düşük eşik, `J_TIE_TOL = 1e-12`) |
| `validation/stage4_selection_rules_synthetic.py` ve çıktısı | yeni (2026-12-06) | Seçim kurallarının sentetik testi, 12 kontrol |
| `reports/stage4b_mf_parameter_justification_tr.md` | yeni (2026-12-06) | MF parametre gerekçelendirmesi, karar belgesi |
| `validation/stage4b_mf_candidate_synthetic.py` ve çıktısı | yeni (2026-12-06) | Aday MF'lerin sentetik testi, 58 kontrol |
| `validation/stage4c_final_mf_synthetic.py` ve çıktısı | yeni (2026-12-06) | Nihai MF'lerin ve güncel girdi doğrulamasının sentetik testi, 65 kontrol |
| `pipeline/mf.py`, `pipeline/data.py` | değişti (2026-12-06) | `FINAL_MF`; [−1000, 1000] girdi sınırı |
| `pipeline/make_rules.py` | yeni (2026-12-06) | Gerçek veride fold bazında kural tablolarını üreten betik |
| `data/rules/` (4 dosya ve çalıştırma çıktısı) | yeni (2026-12-06) | 612 kural tablosu, tablo özeti, fold kaydı, manifest |
| `validation/stage4d_rules_real_check.py` ve çıktısı | yeni (2026-12-06) | Kural tablolarının bağımsız doğrulaması, 25 kontrol |
| Aşama 3 raporu, 4.3 tablosu (m = 5 satırı) ve `validation/rule_label_distribution_synthetic.py` | değişti (2026-12-06, onaylı) | 5.2'deki düzeltme |

**Değiştirilmeyenler:**
- `data/raw/` (23 dosya).
- Aşama 3 raporu ve doğrulama betikleri: 2026-12-06'daki onaylı m = 5 düzeltmesi dışında.

## 3. Veri akışı ve sızıntı önlemleri ✅

| Adım | Kullandığı veri | Ürettiği | Sızıntı önlemi |
|---|---|---|---|
| 1. Ham veriyi okuma | `processed.cleveland.data`, salt okunur | Ham tablo | SHA-256 kontrolü; analiz edilen baytlar hash'i alınan baytların aynısı |
| 2. Girdileri türetme | Her kayıt tek başına | age, cp_asym, HR% (Tanaka), oldpeak, exang | Öğrenilen parametre yok: formüller ve kodlama sabit. Geçersiz cp değerleri (eksik ya da 1–4 dışı) NaN olarak işaretleniyor ve sessizce 0'a dönmüyor |
| 3. Girdi doğrulaması | Yalnızca girdiler | Geçerli kayıtlar ve ret nedenleri | Hedef değişken kullanılmıyor |
| 4. Fold planı | Kayıt numaraları ve sınıf etiketleri | Fold CSV'si | Sınıf etiketi yalnızca katmanlama için kullanılıyor; model bilgisi yok. Dosya hash'le kilitli ve üzerine yazılamıyor |
| 5. Kural üretimi | **Yalnızca** ilgili eğitim kümesinin X ve y'si | Kural tablosu (m = 0,5 ve 2) | p0, S, Y, p̃, v, p* ve etiketler yalnızca eğitim kümesinden hesaplanıyor |
| 6. İç değerlendirme, m ve eşik seçimi (sonraki aşama) | İç doğrulama katları | Seçilen m ve eşik | Dış test katı görülmüyor |
| 7. Dış test (sonraki aşama) | Dış test katı | Ölçütler | Dondurulmuş seçimle ve tek seferde |

**Kurallar:**
- **Kural üretimi yalnızca eğitim verisini alıyor:** `generate_rules` fonksiyonuna sadece eğitim kümesinin X ve y'si veriliyor. Test ve doğrulama kayıtları bu fonksiyona hiç ulaşmıyor.
- **Fold'lar tek bir yoldan dağıtılıyor:** Fold'ları `run_consumer` dağıtıyor ve kodun hiçbir yerinde ikinci bir bölme üretilmiyor. Her bölme parmak iziyle kaydediliyor.
- **Üyelik fonksiyonları veriden öğrenilmiyor:** Parametreleri önceden ve sabit olarak belirleniyor, fold bazında yeniden hesaplanacak bir MF parametresi yok. İleride veriden hesaplanan bir parametre eklenirse (örneğin standardizasyon) bu parametre yalnızca eğitim katında hesaplanmalı.
- **Yer tutucu MF'ler gerçek veride kullanılamıyor:** Kod, "nihai" olarak işaretlenmemiş MF'lerle kural üretimini reddediyor. Yalnızca sentetik testler bu engeli açıkça kaldırabiliyor.

## 4. Fold planı ✅

- **Tasarım:**
  - Dış CV: 10 tekrar × katmanlı 5 kat, yani 50 dış kat.
  - İç CV: her dış eğitim kümesinde katmanlı 5 kat, yani 250 iç bölme.
  - Son model bloğu: 303 kaydın tamamında katmanlı 5 katlı CV. Aşama 3 raporu 6.1'de "aynı seçim işlemi 303 kaydın tamamına uygulanır" deniyor.
  - Toplam 306 bölme.
- **Bölücü:** scikit-learn `StratifiedKFold(shuffle=True)`.
- **Tohumlar:**
  - Taban tohum 20261205.
  - Her bölmenin tohumu NumPy `SeedSequence([taban, tekrar(, dış kat)])` ile türetiliyor.
  - 61 tohumun hepsi manifest dosyasında.
- **Kayıt kimliği:** Ham dosyada 1'den başlayan satır numarası. MATLAB'da doğrudan indeks olarak kullanılabilir.
- **Boyutlar (gerçek veri):**
  - Dış eğitim kümesi 242–243 kayıt, dış test katı 60–61 kayıt. Her test katında 27–28 hasta var.
  - İç eğitim kümesi 193–195, iç doğrulama katı 48–49 kayıt.
  - Son model bloğunda iç doğrulama katları 60–61 kayıt.
- **Bütünlük:**
  - Fold dosyasının ve parmak izi dosyasının SHA-256 değerleri manifestte. Manifest de veri dosyasının SHA-256 değerine bağlı.
  - Plan yüklenirken üçü de kontrol ediliyor; uyuşmazlık varsa yükleme durur.
  - Kaydedilmiş fold'ların üzerine farklı içerik yazılamaz.
- **Parmak izi:**
  - Her bölmenin eğitim ve değerlendirme kayıtlarının satır numaraları sıralanıp virgülle birleştiriliyor ve bu metnin SHA-256 değeri alınıyor.
  - MATLAB tarafı fold dosyasını okuduktan sonra aynı parmak izlerini üretebilmeli (⏳).
- **Yeniden üretilebilirlik:**
  - Kayıtlı tohumlar ve kurulu kütüphane sürümleriyle plan bayt bayt aynı yeniden üretiliyor.
  - Kütüphane sürümü değişirse yeniden üretim farklı sonuç verebilir. Bu yüzden asıl kaynak kaydedilmiş CSV dosyası; sürümler manifestte kayıtlı.

## 5. Fold bazında kural üretimi ✅ (sentetik; gerçek veri için Bölüm 9)

- **Algoritma:** Aşama 3 raporunun Bölüm 4'ünü birebir izliyor:
  - ağırlık w = min μ,
  - destek S ve hasta sayısı Y,
  - küçültme p̃ = (Y + m·p0)/(S + m) ve hücre ağırlığı v = S + m,
  - 270 komşu kısıtla ağırlıklı izotonik regresyon,
  - yuvarlanmamış p* ile < 0,35 / 0,35–0,65 / > 0,65 etiketleri.
- **Tablo sayısı:**
  - Her dış katta 6 eğitim kümesi var: 1 dış eğitim kümesi ve 5 iç eğitim kümesi. 2 m değeriyle bu, dış kat başına 12 tablo eder.
  - 50 dış katta 600 tablo, son model bloğunda 12 tablo.
  - Toplam 612 tablo, her biri 108 kural.
- **Kaydedilen bilgiler (CSV):**
  - Fold anahtarı ve m.
  - Kural numarası ve MF indeksleri (MATLAB'daki gibi 1'den başlıyor).
  - S, Y, p0, p̃, v.
  - p* (17 anlamlı basamak, yuvarlanmamış) ve etiket.
  - İşaretler: veri destekli (S ≥ 3), |p̃ − p*| > 0,05, eşiğe 1e-6'dan yakın.
  - KKT kalıntısı ve kullanılan çözücü.
- **Gerçek veri:** İlk aşamada çalıştırılmadı, 2026-12-06'da yapıldı (Bölüm 9). İlk aşamada çalıştırılmamasının gerekçeleri:
  1. Üyelik fonksiyonlarının kesin parametreleri henüz belirlenmedi (Aşama 3 raporu, Bölüm 2). Yer tutucu fonksiyonlarla üretilecek kural tabloları nihai modelde kullanılamaz.
  2. MF kararından önce gerçek verideki hücre ve etiket örüntülerini görmek MF seçimini etkileyebilir. Bu, tasarım düzeyinde sızıntı riski demek.

### 5.1 Çözücü sorunu ve düzeltmesi (metodoloji değişikliği değil)
- **Bulgu:**
  - SciPy 1.17.1 `optimize.nnls`, dual problemin bazı örneklerinde **uyarı ya da hata vermeden** optimum olmayan bir çözüm döndürdü.
  - KKT kontrolü bunu yakaladı. İlk örnekte kalıntı 0,149, p*'taki hata 0,14'e kadar çıkıyordu.
- **Sıklık (sentetik):**
  - Ana testte 612 tablonun 1'inde.
  - Ek stres testinde 6.120 çözümün 29'unda (%0,47).
  - Ayrı bir teşhis denemesinde 12.240 çözümün 38'inde (%0,31).
  - SciPy'nin BVLS çözücüsü de denendi, ama bazı örneklerde "SVD did not converge" hatasıyla durdu. Bu yüzden kullanılmadı.
- **Olası neden (doğrulanmadı, yorum):** Izgara yapısı nedeniyle komşu kısıtlar doğrusal bağımlı ve bu dual problemi dejenere yapıyor.
- **Düzeltme:**
  - `nnls` birincil çözücü olarak kaldı.
  - KKT sertifikası (kalıntı ≤ 1e-8) sağlanmazsa **kesin bölümleme algoritması** devreye giriyor. Algoritma her adımda bloğun ağırlıklı ortalamasına göre bir "üst küme" problemini LP ile çözüyor ve bloğu ikiye bölüyor. Sonuç blok ortalamalarından oluşuyor.
  - Bu çözüm de KKT ile doğrulanıyor; çarpanlar LP ile bulunuyor.
  - İki çözücü de sertifikayı sağlayamazsa kural üretimi durur.
- **Yedek çözücünün doğrulanması:**
  - 3 elle çözülebilen örnekte sonuç elle hesaplanan çözümle birebir aynı.
  - 612 tabloda `nnls` ile fark en çok 2,4e-15.
  - `nnls`'in başarısız olduğu bütün durumlarda bağımsız SLSQP çözücüsüyle fark en çok 2,9e-8.
  - KKT kalıntısı en çok 3,1e-14.
- **Neden metodoloji değişikliği değil:**
  - Problem aynı: ağırlıklı izotonik regresyon, aynı ağırlıklar ve aynı kısıtlar.
  - Çözüm tek.
  - Yalnızca sayısal çözücünün başarısız olduğu durumlarda başka bir kesin çözücü kullanılıyor ve her sonuç aynı ölçütle doğrulanıyor.
- **Makale için önerilen ifade:** "Weighted isotonic regression was solved through its non-negative least squares dual. Every solution was certified by the Karush–Kuhn–Tucker conditions (residual ≤ 10⁻⁸); when the NNLS solver did not satisfy the certificate, an exact partitioning algorithm was used instead."

### 5.2 Aşama 3 sentetik sonuçlarına etkisi ✅ (düzeltme onaylandı ve uygulandı)
- **`isotonic_synthetic.py`:** Her çözümü zaten KKT ile kontrol ediyordu. Etkilenmedi.
- **`mf_coverage_synthetic.py`:** Kullandığı 2 çözüm KKT'yi sağlıyor (≤ 1,1e-15). Etkilenmedi.
- **`rule_label_distribution_synthetic.py`** (Aşama 3 raporu, 4.3 tablosu):
  - 60 çözümden biri (m = 5, 15. tekrar) optimum değildi.
  - Düzeltilmiş sonuçta m = 5 satırının etiketleri 9,1 / 98,9 / 0,0. Raporda 9,2 / 98,8 / 0,1 yazıyor.
  - Mamdani AUC (0,663) ve p* AUC (0,747) değişmedi.
  - m = 0,5 ve m = 2 satırları birebir aynı. **m kararı etkilenmiyor.**
- Düzeltme 2026-12-06'da onaylandı ve uygulandı: Aşama 3 raporunun 4.3 tablosu güncellendi, betik KKT ile doğrulanan çözücüyü kullanıyor.

## 6. Testler ve sonuçlar

### 6.1 Sentetik doğrulama: 49/49 ✅
Betik: `validation/stage4_nested_cv_synthetic.py`. Sentetik veri gerçek veriyle aynı boyutta (n = 303); yer tutucu MF'ler kullanıldı. Çıktı yeniden çalıştırmada bayt bayt aynı.

| Bölüm | Test edilen | Sonuç |
|---|---|---|
| 1. Fold planı | Aynı tohum → bayt bayt aynı plan; farklı tohum → farklı plan; bloklar; bölümleme; ayrıklık; iç fold'ların dış eğitim kümesinin içinde kalması; katmanlama | 14/14 |
| 2. Kaydetme | Yeniden yükleme; üzerine yazma engeli; değiştirilmiş dosya (hash ile yakalandı); hash'i de güncellenmiş değiştirilmiş dosya (parmak iziyle yakalandı); yanlış veri dosyası | 6/6 |
| 3. Ortak fold'lar | Mamdani kural üretimi, ANFIS ve LR yer tutucuları ve diskten okuyan tüketici aynı 306 bölmeyi aldı | 4/4 |
| 4. Kural üretimi (612 tablo) | Her biri ayrı kontrol: KKT ≤ 5,1e-15; sıralama ihlali 0; p0 = o eğitim kümesinin oranı; S ve Y kayıt kayıt döngüyle aynı; cp alt kafesleri ayrı çözülünce fark ≤ 4,7e-15; Aşama 3 çözücüsüyle fark 0 (611 tablo); `nnls`'in başarısız olduğu 1 tabloda yedek çözücü KKT'yi sağladı ve SLSQP ile uyuştu; satır sırası sonucu değiştirmiyor; yeniden çalıştırma bayt bayt aynı; CSV'ye yazıp geri okuma birebir | 13/13 |
| 5. Sızıntı | Dış test kayıtları değiştirildi → o dış katın 600 tablosu bayt bayt aynı kaldı. İç doğrulama kayıtları değiştirildi → 510 tablonun 510'u aynı kaldı. Pozitif kontrol: aynı değişiklik o kayıtları eğitimde kullanan 510 tablonun 510'unu değiştirdi. Negatif kontrol: p0'ı tüm veriden alan kasıtlı sızıntılı sürüm 50 dış katın 50'sinde yakalandı | 4/4 |
| 6. Uç durumlar | Hepsi negatif ya da hepsi pozitif eğitim kümesi; n = 12 (86 boş hücre); geçersiz girdi ve etiket reddediliyor; cp kodlaması (5 ve eksik değer reddediliyor); yer tutucu MF engeli | 7/7 |
| 7. Çözücü dayanıklılığı | 6.120 çözüm; 29 `nnls` hatasının hepsi yedek çözücüyle çözüldü; KKT ≤ 3,1e-14; SLSQP ile fark ≤ 1,5e-8 | 2/2 |

**Not:** Sentetik verinin hastalık oranı %56,8, gerçek veride %45,9. Testler algoritmanın ve veri akışının doğruluğunu sınıyor. Etiket dağılımları gerçek veri hakkında bilgi vermiyor.

### 6.2 Gerçek fold planının doğrulanması: 18/18 ✅
Betik: `validation/stage4_folds_real_check.py`. Yalnızca kayıt kimlikleri ve katmanlama için sınıf etiketleri kullanıldı.
- **Bütünlük:** Ham dosya değişmemiş. Fold, parmak izi ve veri hash'leri manifestle uyumlu.
- **Girdi doğrulaması:** 303 kaydın hiçbiri reddedilmedi. Tanım aralığı dışında sonlu değer yok.
- **Yapı:** Bölümleme, ayrıklık, iç içelik, katmanlama ve tekrarların birbirinden farklı olması kontrollerinin hepsi geçti.
- **Yeniden üretilebilirlik:** Plan kayıtlı tohumlardan bayt bayt aynı yeniden üretildi.
- **Ortak fold'lar:** Üç model yuvası aynı 306 bölmeyi aldı. Parmak izleri kayıtlı dosyayla aynı.
- **Değişmezlik:** `make_folds.py` ikinci kez çalıştırıldığında hiçbir dosya değişmedi.

## 7. Kararlar

### 7.1 Onaylanan kararlar ✅ (2026-12-06)
1. **İç CV katmanlı.** Mevcut fold dosyası geçerli, yeniden üretilmedi.
2. **Son model bloğu.**
   - 303 kayıtta tek bir katmanlı 5 katlı CV (`repeat = 0`). Hiperparametre seçimi bu blokta yapılır.
   - Seçimden sonra son model 303 kaydın tamamıyla eğitilir.
   - Eşik bu CV'nin katlar dışı tahminlerinden seçilir.
3. **p0** eğitim kümesinin tamamındaki hastalık oranı olarak kalır. cp grupları arasında izotonik kısıt yok.
4. **m = 5 düzeltmesi** (5.2) onaylandı ve uygulandı.
   - Aşama 3 raporunun 4.3 tablosu ve `validation/rule_label_distribution_synthetic.py` güncellendi.
   - Betik artık `pipeline.rules.solve_isotonic` kullanıyor ve KKT bilgisini yazıyor.
5. **m ve epoch seçimi:** 5 iç katın AUC ortalaması.
   - Uygulama: `pipeline/selection.py`, `mean_inner_auc` ve `select_candidate`.
   - Önceden belirlenen aday (m = 2, epoch = 10) ancak diğer adayın ortalama AUC'si en az 0,005 daha yüksekse değişir (Aşama 3'teki eşitlik payı).
6. **Youden eşiği.**
   - Aday eşikler gözlenen skorlar. Skor ≥ t ise pozitif.
   - J değeri en yüksek J'nin `J_TIE_TOL = 1e-12` kadar altında kalan eşikler eşit sayılır. Bunlar arasından **en düşük** eşik seçilir.
   - Uygulama: `pipeline/selection.py`, `youden_threshold`.
7. **Ortam.**
   - Mamdani ve ANFIS'in nihai uygulaması ve değerlendirmesi MATLAB / Fuzzy Logic Toolbox'ta yapılacak.
   - Python veri hazırlığı, fold yönetimi, kural üretimi ve sonuç analizi için kullanılacak.

**Yeni dosyalar:**
- `pipeline/selection.py`
- `validation/stage4_selection_rules_synthetic.py` ve çıktısı: 12 kontrolün 12'si geçti.

### 7.2 Üyelik fonksiyonları ✅ (2026-12-06)
- Nihai parametreler onaylandı. `pipeline/mf.py` → `FINAL_MF`, `is_final=True`.
- Gerekçeler ve kaynaklı/operasyonel parametre ayrımı: `reports/stage4b_mf_parameter_justification_tr.md`.
- Girdi doğrulaması güncellendi: sürekli girdilerde [−1000, 1000] dışındaki değerler reddediliyor (Aşama 3 raporu, sürüm 4.3).
- Son doğrulama: `validation/stage4c_final_mf_synthetic.py`, 65 kontrolün 65'i geçti. Önceki testlerin çıktıları ve fold dosyaları değişmedi.
- Gerçek veride kural üretimi 2026-12-06'da onaylandı ve yapıldı (Bölüm 9).

## 8. Çalıştırma
```
.venv/bin/python -I validation/stage4_nested_cv_synthetic.py   # yaklaşık 3 dakika
.venv/bin/python -I pipeline/make_folds.py                     # fold'lar varsa hiçbir dosyayı değiştirmez
.venv/bin/python -I validation/stage4_folds_real_check.py
.venv/bin/python -I pipeline/make_rules.py                     # tablolar varsa hiçbir dosyayı değiştirmez
.venv/bin/python -I validation/stage4d_rules_real_check.py
```

## 9. Gerçek veride fold bazında kural tabloları ✅ (2026-12-06)

**Yapılan:** Yalnızca kural tablolarının üretimi ve doğrulanması. Model eğitilmedi, tahmin üretilmedi, performans hesaplanmadı, m seçimi yapılmadı. MATLAB kullanılmadı.

### 9.1 Neden 612 tablo
Fold planındaki her **eğitim kümesi** için ve her **m adayı** için bir tablo gerekiyor.

| Amaç | Eğitim kümesi | Kayıt sayısı | × m adayı | Tablo |
|---|---|---|---|---|
| m seçimi: dış blokların iç CV'si (50 blok × 5 iç kat) | 250 | 193–195 | 2 | 500 |
| Dış modeller: dış test katında değerlendirilecek (10 tekrar × 5 kat) | 50 | 242–243 | 2 | 100 |
| Son model bloğu: m seçimi ve katlar dışı tahminlerle eşik (5 kat) | 5 | 242–243 | 2 | 10 |
| Son model: 303 kaydın tamamı | 1 | 303 | 2 | 2 |
| **Toplam** | **306** | | | **612** |

- 306 eğitim kümesi = 51 blok (50 dış + 1 son model bloğu) × 6 (1 blok eğitim kümesi + 5 iç eğitim kümesi). Fold planındaki 306 parmak iziyle aynı.
- Hücre satırı: 612 × 108 = **66.096.**
- **55 tablo beklentisiyle farkı:** 50 dış + 5 son-blok tablosu, m seçildikten sonra **değerlendirmede kullanılacak** tablolar. Bunlara son model (303 kayıt) eklenince 56 ediyor.
  - m'nin iç CV'de seçilebilmesi için her iç eğitim kümesinde iki m adayıyla tablo gerekiyor: 500 tablo.
  - m seçimi performans (iç AUC) gerektirdiği için bu aşamada yapılmadı. Bu yüzden değerlendirmede kullanılacak tablolar da iki m için üretildi: 2 × 56 = 112.
  - 500 + 112 = 612. Değerlendirme aşamasında her blok için seçilen m'nin tablosu kullanılacak.

### 9.2 Dosyalar (`data/rules/`)
| Dosya | İçerik |
|---|---|
| `cleveland_rule_tables.csv` | 66.096 satır. Her satır bir tablo hücresi. Sütunlar: repeat, outer_fold, inner_fold, m, rule (1–108), beş girdinin küme indisi, n_train, p0, S, Y, p_tilde, v, p_star, out_mf, label, supported, changed, near_threshold, kkt, solver. Sayılar `%.17g` ile, yani kayıpsız yazıldı |
| `cleveland_rule_tables_summary.csv` | 612 satır, tablo başına özet: hücre ve kısıt sayısı, en küçük kısıt farkı, boş / destekli / değişen / eşiğe yakın hücre sayısı, etiket sayıları, KKT, çözücü |
| `cleveland_rule_tables_fold_log.csv` | Kural üretiminin aldığı 306 bölmenin parmak izleri |
| `cleveland_rule_tables_manifest.json` | Veri ve fold dosyalarının hash'leri, `FINAL_MF`'in bütün parametreleri, m adayları, p0 tanımı, dosya hash'leri, kütüphane sürümleri |
| `make_rules_output.txt` | İkinci çalıştırmanın çıktısı (dört dosya "unchanged": üretim deterministik) |

Betik var olan bir dosyanın üzerine farklı içerik yazmıyor.

### 9.3 Bağımsız doğrulama: 25 kontrolün 25'i geçti ✅
Betik: `validation/stage4d_rules_real_check.py`. Üyelikleri pipeline kodunu kullanmadan, kesişim noktaları ve h'den yeniden hesaplıyor. Komşuluk kısıtlarını da bağımsız olarak yeniden kuruyor.

| Konu | Doğrulanan |
|---|---|
| Parametre kaynağı | Manifestteki MF'ler = `FINAL_MF` (`is_final=True`). Aday tanım kullanılmadı |
| Dosyalar | Bütün hash'ler tutuyor. Ham veri değişmedi. Fold kaydı kayıtlı parmak izleriyle aynı |
| Yapı | 612 tablo = 306 eğitim kümesi × 2 m. Her tabloda 108 hücre, aynı hücre sırası. 270 komşuluk kısıtı |
| Yalnızca eğitim verisi | Her bölmede eğitim ve değerlendirme kayıtları ayrık. Dış test katı hiçbir dış tablonun eğitiminde yok. İç tabloların eğitim kümesi dış eğitim kümesinin içinde ve iç doğrulama katını içermiyor |
| Sızıntı testi | Eğitim dışındaki bütün kayıtların etiketleri ters çevrilip girdileri rastgele değiştirildiğinde 612 tablonun hepsi bit düzeyinde aynı kalıyor |
| p0 | Her tabloda ilgili eğitim kümesinin hastalık oranı (fark 0) |
| S, Y, p̃, v | Bağımsız hesapla aynı (en büyük fark 3,6e-15) |
| İzotonik çözüm | 270 kısıtın hepsi her tabloda sağlanıyor. En küçük fark −5,2e-15, kayan nokta yuvarlaması düzeyinde. KKT sertifikası her tabloda ≤ 1e-8 (en büyük 7,7e-15). Yeniden çözüm bit düzeyinde aynı. p* ∈ [0, 1] |
| Etiketler | Yuvarlanmamış p*'tan: < 0,35 Low, 0,35–0,65 Medium, > 0,65 High |
| Bayraklar ve özet | supported (S ≥ 3), changed (\|p̃ − p*\| > 0,05), near_threshold tutarlı. Özet CSV tablolarla tutarlı |

Önceki testlerin çıktıları değişmedi.

### 9.4 Tanımlayıcı özet (performans değil)
| Tablo türü | m | Tablo | n_train | Boş hücre | Destekli (S ≥ 3) | Değişen (\|p̃ − p*\| > 0,05) | Low / Medium / High | Yedek çözücü |
|---|---|---|---|---|---|---|---|---|
| İç (dış bloklar) | 0,5 | 250 | 193–195 | 10–29 | 16–26 | 51–78 | 8–33 / 32–65 / 29–53 | 1 |
| İç (dış bloklar) | 2 | 250 | 193–195 | 10–29 | 16–26 | 36–62 | 8–23 / 59–86 / 12–35 | 4 |
| Dış eğitim | 0,5 | 50 | 242–243 | 10–21 | 22–30 | 54–68 | 11–26 / 37–59 / 34–48 | 0 |
| Dış eğitim | 2 | 50 | 242–243 | 10–21 | 22–30 | 41–59 | 9–17 / 63–79 / 16–32 | 0 |
| Son blok CV | 0,5 | 5 | 242–243 | 10–22 | 25–27 | 57–70 | 10–20 / 49–58 / 35–47 | 0 |
| Son blok CV | 2 | 5 | 242–243 | 10–22 | 25–27 | 42–57 | 10–14 / 64–73 / 22–31 | 0 |
| Son model (303) | 0,5 | 1 | 303 | 9 | 31 | 60 | 15 / 52 / 41 | 0 |
| Son model (303) | 2 | 1 | 303 | 9 | 31 | 52 | 12 / 65 / 31 | 0 |

- p0 aralığı: 0,454–0,464. Son modelde 0,4587.
- Eşiğe 1e-6'dan yakın p* yok.
- Yedek çözücü 612 tablonun 5'inde kullanıldı. Bu, SciPy `nnls` sorunu için beklenen orandı (5.1). Beşinin hepsi iç CV tablosu ve hepsi KKT kontrolünden geçti:

  | repeat | outer_fold | inner_fold | m | n_train | KKT |
  |---|---|---|---|---|---|
  | 1 | 3 | 5 | 0,5 | 194 | 1,4e-15 |
  | 2 | 1 | 5 | 2 | 194 | 7,7e-15 |
  | 6 | 2 | 1 | 2 | 193 | 2,7e-15 |
  | 6 | 5 | 3 | 2 | 194 | 1,7e-15 |
  | 10 | 2 | 5 | 2 | 194 | 3,2e-15 |
- Son modelin iki tablosu (m = 0,5 ve 2) bütün hücreleriyle doğrulama çıktısında listelendi.

**Gözlemler (karar gerektirmiyor, değerlendirme aşamasında dikkate alınacak):**
- 108 hücrenin yalnızca 16–31'inin desteği 3'ün üzerinde, 9–29'u tamamen boş. Bu, 303 kayıtla 108 hücreli bir kural tabanı için beklenen bir seyreklik. Boş ve az destekli hücrelerin değeri p0'a çekilme ve izotonik kısıtlarla belirleniyor.
- İzotonik düzeltme p̃'ı 0,05'ten fazla değiştiriyor. Bütün tablolardaki hücrelerin %58,2'sinde (m = 0,5) ve %44,4'ünde (m = 2).
  - Değişen hücrelerin %87,8'i (m = 0,5) ve %80,1'i (m = 2) az destekli (S < 3).
  - Destekli hücrelerin (S ≥ 3) de %35,3'ü (m = 0,5) ve %43,9'u (m = 2) değişiyor. Destekli hücrelerde oran m = 2'de daha yüksek. Bunun nedeni incelenmedi.
  - Yani monoton kısıtlar yalnızca boş hücreleri doldurmuyor, verinin desteklediği hücreleri de belirgin biçimde etkiliyor. Makalede belirtilmeli.
- m = 2'de etiketler Medium'a daha çok yığılıyor. Bu, büzülmenin p0'a doğru beklenen etkisi. m seçimi iç CV'de, önceden onaylanan kuralla yapılacak.

## 10. Mevcut durum ve sonraki aşama (2026-12-06)

**Tamamlanan:**
- Fold planı: 306 bölme, SHA-256 ile kilitli.
- Nihai üyelik fonksiyonları (`FINAL_MF`) ve güncel girdi doğrulaması (|x| ≤ 1000).
- 612 kural tablosu. Hesap: 306 eğitim kümesi × 2 m adayı (0,5 ve 2); 66.096 hücre satırı (9.1).
- Bağımsız doğrulama: 25 kontrolün 25'i geçti (9.3). Kapsadığı noktalar:
  - Her tablo yalnızca kendi eğitim kümesini kullanıyor.
  - Sızıntı testi: eğitim dışı kayıtlar değiştirildiğinde 612 tablonun hepsi bit düzeyinde aynı kalıyor.
  - p0, ilgili eğitim kümesinin hastalık oranı.
  - Her tabloda 108 hücre ve 270 komşuluk kısıtı sağlanıyor.
  - KKT ≤ 1e-8.
- Deterministik tekrar: `pipeline/make_rules.py` ikinci kez çalıştırıldı; dört çıktı dosyasının dördü de değişmedi.

**Yapılmayan:**
- m seçimi ve eşik seçimi.
- Model eğitimi (Mamdani, ANFIS, LR).
- Tahmin ve performans hesabı.
- MATLAB'ın kurulması ve kullanılması. MATLAB tarafındaki kontroller (M1–M6, K1–K18, ortak fold'ların MATLAB'da doğrulanması) yapılmadı.

**Sonraki aşama (ayrı onay gerekiyor):**
- Her dış blok ve son model bloğu için m'nin onaylanan kuralla seçilmesi: 5 iç katın AUC ortalaması, eşitlik payı 0,005, eşitlikte m = 2.
- Ardından eşik seçimi (Youden, katlar dışı tahminler) ve değerlendirme süreci.
- Mamdani ve ANFIS'in nihai uygulaması ve değerlendirmesi MATLAB'da yapılacak (onaylı karar 7).
