# Proje Özeti: Yapılanlar, Plan ve Sonraki Adımlar

**Proje:** Heart Disease Risk Assessment Using Fuzzy Logic
**Güncelleme:** 14 Aralık 2026
**Şu anki yer:** Makale öncesindeki bütün işler bitti: ana analiz, duyarlılık analizleri, dış test, hocanın istediği makine öğrenmesi karşılaştırması (4.9–4.11) ve göğüs ağrısı adının düzeltilmesi. Ders raporunun (makale) Word metni 14 Aralık'ta yazıldı; PDF'i Word'den alınacak. Kalan iş PDF kontrolü ve sunum.

Bu belge aşama raporlarının yerini alır. Bağlayıcı kayıtlar ayrı dosyalarda durur (Bölüm 8); bu belge ile onlar çelişirse **bağlayıcı kayıt geçerlidir.**

| Bölüm | İçerik |
|---|---|
| 1 | Aşamaların durumu |
| 2 | Çalışmanın tanımı |
| 3 | Yapılanlar, aşama aşama |
| 4 | Sonuçlar |
| 5 | Değişmeyecek kararlar |
| 6 | Hocanın geri bildirimi, yeni plan ve makale |
| 7 | Makalede açıkça yazılacaklar |
| 8 | Kayıtlar ve eski raporlar |
| Ek A, B | Literatür tablosu; veri kümesi araştırması |
| Ek C | Üyelik fonksiyonu parametreleri ve kaynakları |
| Ek D | Makalenin İngilizce yöntem taslağı |
| Ek E | Kaynakça ve doğrulama durumu |

---

## 1. Aşamaların durumu

| Aşama | İçerik | Durum | Tarih |
|---|---|---|---|
| 1 | Literatür taraması | ✅ Açık erişimle ulaşılabilenler tamamlandı; doğrulanamayanlar işaretli (Ek A, Ek E) | 5–14 Aralık |
| 2 | Veri kümesi araştırması ve tanımlayıcı analiz | ✅ | 5 Aralık |
| 3 | Metodoloji | ✅ Son hali 13 Aralık | 5–13 Aralık |
| 4 | Fold planı, üyelik fonksiyonları, kural tabloları | ✅ | 5–6 Aralık |
| 5.1–5.2 | Python değerlendirme altyapısı, MATLAB kontrol scriptleri | ✅ | 13 Aralık |
| 5.3 | MATLAB kontrolleri | ⚠️ K19 başarısız (6 FAIL), kayıtta kalıyor | 13 Aralık |
| 5.4 | Ayarların dondurulması | ✅ | 13 Aralık |
| 5.5 | İç çapraz doğrulama, seçimlerin kilitlenmesi | ✅ | 13 Aralık |
| 5.6 | Cleveland dış katları: **ana sonuç** | ✅ | 13 Aralık |
| 5.7 | Tanılar ve duyarlılık analizleri (A–G) | ✅ Altı paketin hepsi | 13–14 Aralık |
| — | MATLAB ekran görüntüleri, 108 kuralın gözle kontrolü (M6), sonuç şekilleri | ✅ | 14 Aralık |
| 6 | Son modeller ve Macaristan dış testi | ✅ Bir kez çalıştırıldı | 14 Aralık |
| 7 | Göğüs ağrısı adının düzeltilmesi, makine öğrenmesi karşılaştırması | ✅ Sonuçlar 4.9–4.11'de | 14 Aralık |
| 8 | Makale ve sunum | ⏳ Yazılmadı | — |

---

## 2. Çalışmanın tanımı

**Soru:** İnvaziv olmayan, anjiyografi öncesi beş bilgiyle kalp hastalığı riski, kuralları okunabilen bir bulanık sistemle değerlendirilebilir mi? Bu sistem, aynı koşullarda ANFIS ve lojistik regresyona göre nasıl ayırt ediyor?

| Konu | Karar |
|---|---|
| Veri | UCI Cleveland, 303 kayıt (164 hastalık yok, 139 var). Girdilerde eksik değer yok |
| Hedef | Anjiyografide çap daralması (num > 0). Gelecekteki risk değil, o andaki hastalık durumu |
| Girdiler | Yaş; tipik anjina var mı (kodda `cp_asym`; ad yanıltıcı, bkz. 6.2); HR% = 100 × thalach / (208 − 0,7 × yaş); oldpeak; egzersiz anjinası (exang) |
| Dışarıda bırakılan | ca ve thal, çünkü ileri tetkik sonuçları. Kolesterol ve tansiyon bu veride zayıf ayırt ediyor |
| **Ana model** | **Mamdani: 5 girdi, 1 çıktı (0–100), 108 kural**, min / min / max / centroid |
| Karşılaştırma | ANFIS (32 kural, MATLAB `tunefis`) ve cezasız lojistik regresyon (Python) |
| Değerlendirme | 10 tekrar × 5 dış kat, her birinde 5 iç kat. Ana ölçüt: 50 dış katın ortalama AUC'si |
| Dış veri | UCI Macaristan, 293 kullanılabilir kayıt. Yalnızca en sonda, bir kez, taşınabilirlik testi için kullanıldı |

**Mamdani üyelik fonksiyonları:**

| Değişken | Kümeler | Kesişimler |
|---|---|---|
| Yaş | Genç / Orta / İleri | 50, 70 |
| HR% | Düşük / Azalmış / Yeterli | 70, 85 |
| oldpeak (mm) | Normal / Sınırda / Belirgin | 1, 2 |
| cp_asym, exang | 0 / 1 (keskin) | — |
| Çıktı | Düşük / Orta / Yüksek | 35, 65 |

Kaynağı olanlar: yaş 50 ve 70 (ESC 2021 yaş grupları, risk eşiği değil), HR% 85 (Lauer 1999, ama kaynak 220 − yaş kullanıyor), oldpeak 1 ve 2 mm (Fletcher 2013 ve Gibbons 2002, ama kaynaklarda ST eğimine bağlı). Diğerleri ve bütün geçiş genişlikleri operasyoneldir. Ayrıntı: Ek C.

Çalışma akademik bir prototiptir. Çıktısı tanı ya da olasılık değildir.

---

## 3. Yapılanlar

### Aşama 1: Literatür
- 12 bulanık mantık çalışması karşılaştırıldı (Ek A).
- **Bulunan boşluklar:** kuralların test edilen veriyle kurulması, yalnızca accuracy verilmesi, gerekçesiz üyelik sınırları, binlerce kurallı ya da yayımlanmamış kural tabanları, "risk" ile "tanı"nın karıştırılması, aynı koşullarda Mamdani–ANFIS karşılaştırmasının azlığı.
- **Katkımız:** yeni bir sistem iddiası değil, bu boşlukları kapatan şeffaf ve tekrarlanabilir bir değerlendirme.

### Aşama 2: Veri
- Aday veri kümeleri karşılaştırıldı ve Cleveland ana veri olarak seçildi (Ek B).
- En güçlü belirteçler: cp, exang, oldpeak, en yüksek kalp hızı. Kolesterol ve tansiyon zayıf (AUC yaklaşık 0,57), açlık şekeri ilişkisiz (p = 0,78).
- Türkiye'den açık erişimli bir hasta verisi bulunamadı. Hocanın 14 Aralık'taki isteğiyle Türkiye konusu makaleye girmeyecek.

### Aşama 3: Metodoloji
- Model, girdiler, değerlendirme yöntemi ve karşılaştırma koşulları belirlendi.
- **Kural tabanı veriden öğreniliyor:** her hücrenin hastalık oranı, eğitim kümesinin genel oranına doğru çekiliyor (gücü m), sonra klinik yönlere uyması için izotonik regresyon uygulanıyor. Yönler: yaş +, HR% −, oldpeak +, exang +. cp'de kısıt yok.
- 108 kurallı ANFIS karşılaştırmadan çıkarıldı: sonuç parametreleri bu veriyle tek olarak belirlenemiyor, veri desteği yetersiz, sentetik veride sayısal olarak kararsız.

### Aşama 4: Fold planı, üyelik fonksiyonları, kural tabloları
- 306 bölmelik fold planı kaydedildi ve SHA-256 ile korunuyor.
- Üyelik fonksiyonları kaynaklarıyla gerekçelendirildi ve kesinleşti (`FINAL_MF`).
- 612 kural tablosu üretildi (306 eğitim kümesi × 2 m adayı). Bağımsız kontrol 25/25 geçti.
- Son tabloda 108 kuralın 31'i veri destekli (S ≥ 3), 9'u boş. S ağırlık toplamıdır, hasta sayısı değildir.

### Aşama 5.1–5.4: Altyapı, MATLAB kontrolleri, dondurma
- Değerlendirme kodu yazıldı, 42/42 sentetik test geçti. Skorlar 9 ondalığa yuvarlanıyor, çünkü yuvarlama yapılmazsa gerçek eşitlikler bozuluyor ve Mamdani'nin AUC'si değişiyor.
- **MATLAB kontrolleri:** 85 PASS, 6 FAIL, 30 INFO, 1 MANUAL. Altı FAIL'in hepsi **K19**: MATLAB'ın ANFIS sabitleri tam en küçük kareler çözümünden sapıyor (sentetik veride en çok 6,8 puan). Sınır değiştirilmedi. ANFIS, bu başarısızlık açıkça raporlanarak karşılaştırmada kaldı.
- Gerçek veri sonuçları görülmeden önce bütün ayarlar ve 67 dosyanın hash'i donduruldu.

### Aşama 5.5: İç çapraz doğrulama
- 51 bloğun tamamında m, epoch ve eşikler seçilip kilitlendi. Uyarı, NaN ya da atlanan kat yok.
- m = 2 27 blokta, m = 0,5 23 blokta seçildi; tek bir m açıkça üstün değil. ANFIS'te 50 bloğun 43'ünde 10 epoch seçildi.

### Aşama 5.6: Cleveland dış katları
- 50 dış kat, kilitli seçimlerle bir kez puanlandı. Sonuçlar Bölüm 4.1'de.

### Aşama 5.7: Tanılar ve duyarlılık analizleri

| Paket | Analiz | Durum |
|---|---|---|
| 1 | A: kat tanıları. B: ana modelin monotonluğu | ✅ Commit `7719dac` |
| 2 | C: çarpım operatörü | ✅ Commit `81055c0` |
| 3 | D: 20 ANFIS başlangıcı | ✅ Commit `78470db` |
| 4 | E: yön kısıtları kapalı. F: HR% için 220 − yaş | ✅ Kod `f925385`, sonuç `9a0c093` |
| 5 | G: cp dört kategori, 216 kural | ✅ Kod `f925385`, sonuç `9a0c093` |
| 6 | Birleşik 5.7 raporu | ✅ Bölüm 4.2–4.6 |

**Paket 3'teki kesinti:** İlk gerçek çalıştırma (14 Aralık), bütün eğitim ve puanlamalar bittikten sonra karşılaştırma adımında durdu. Neden bir kod hatasıydı: "birbirine 1e-8'den yakın skorlar" kontrolü her başlangıç ve kat için ayrı değil, 60.600 skorun hepsine birden uygulanmıştı. Hiçbir ölçüt hesaplanmamıştı. Hata düzeltildi, sentetik testler yeniden geçti ve onayla bütün çalışma baştan yapıldı. **Dış katlar bu yüzden ikinci kez puanlandı.** Yeni skorlar ilkiyle bayt düzeyinde aynı. İlk çalıştırmanın dosyaları kanıt olarak `results/stage5_7/package3_stopped_run/` klasöründe, özeti [package3_stopped_run_record.txt](../results/stage5_7/package3_stopped_run_record.txt) dosyasında.

**Paket 4 ve 5:** E, F ve G birer kez çalıştırıldı; uyarı, yakınsama hatası ya da atlanan kat yok. Kod, gerçek çalıştırmalardan önce sentetik testlerden geçti (79/79, 47/47, MATLAB ile 35/35). Sonuçlar ayrı bir programla yeniden hesaplandı: E 11/11, F 17/17, G 12/12. G'nin ilk kontrolü 10/11 çıktı: hata saklanan tablolarda değil, kontrol programındaki ikinci çözücüdeydi. O çözücü çıkarıldı ve her tablonun en iyi çözüm olduğu ayrı bir eniyilik kanıtıyla gösterildi. Sonuç dosyaları değişmedi.

### MATLAB şekilleri
- Gerçek son model (m = 2, 303 kayıt, 108 kural) `.fis` dosyasına yazıldı ve Fuzzy Logic Designer'da açıldı. Ekran görüntülerini uygulama penceresinin kendisi kaydetti; hiçbiri düzenlenmedi.
- **M6:** 108 kuralın hepsi uygulamada görünüyor; metinleri ve ağırlıkları saklanan tabloyla aynı. 5.3'te MANUAL kalan madde böylece kapandı.
- Yedi sonuç şekli saklanan dosyalardan çizildi. Liste: [results/figures/README.md](../results/figures/README.md).

### Aşama 6: Son modeller ve Macaristan dış testi
- **Sıra:** önce kod ve sentetik test (45/45, commit `72cc04c`), sonra 303 kayıtla eğitilen son modeller (`8f17f45`), en son dış test (`b9b67de`). Modeller ve eşikler, Macaristan verisi puanlanmadan önce commit'lendi.
- Dış test **bir kez** çalıştırıldı. Uyarı, aralık dışı girdi ya da kırpma yok. Bağımsız kontrol 17/17.
- Sentetik testin bir denemesinde MATLAB açılırken çöktü (aynı anda iki MATLAB açıktı). Program doğru biçimde durdu, test tek başına yeniden çalıştırıldı. Gerçek veri etkilenmedi.

### Aşama 7: Makine öğrenmesi karşılaştırması ve göğüs ağrısının adı
- **Sıra:** protokol, kod ve sentetik testler (33/33, commit `870e4f6`); Cleveland çalıştırması (`5139b19`); kilitlenen son modeller (`803cf2a`); Macaristan testi (`65b3516`). Her adım **bir kez** çalıştırıldı, uyarı ya da atlanan kat yok.
- Eski üç model yeniden eğitilmedi ve puanlanmadı. Girdi önemi için saklanan parametreleri kullanıldı; önce saklanan skorları yeniden ürettikleri doğrulandı (en büyük fark 5e-10).
- Sonuçlar ayrı yazılmış bir programla yeniden hesaplandı: Cleveland 11/11, son modeller 5/5, Macaristan 7/7.
- Göğüs ağrısı girdisi teslim dosyasında ([heart_risk_mamdani.fis](../matlab/models/heart_risk_mamdani.fis)) `typical_angina` (No / Yes) oldu. Yalnızca adlar değişti; skorlar 12.768 yapay noktada ve 303 kayıtta birebir aynı. Uygulama ekran görüntüleri bu dosyayla yeniden alındı; 108 kuralın metni ve ağırlığı yine saklanan tabloyla aynı.

---

## 4. Sonuçlar

### 4.1 Ana sonuç (5.6)

50 dış katın ortalaması, parantezde standart sapma:

| Ölçüt | Mamdani | ANFIS | Lojistik regresyon |
|---|---|---|---|
| **AUC** | **0,829** (0,053) | **0,826** (0,053) | **0,853** (0,041) |
| Accuracy | 0,756 | 0,732 | 0,758 |
| Sensitivity | 0,774 | 0,705 | 0,716 |
| Specificity | 0,741 | 0,755 | 0,793 |
| Precision | 0,727 | 0,721 | 0,756 |
| F1 | 0,742 | 0,703 | 0,726 |

| AUC farkı | Ortalama | p (yaklaşık, Nadeau–Bengio) |
|---|---|---|
| Mamdani − ANFIS | +0,003 | 0,87 |
| Mamdani − lojistik regresyon | −0,025 | 0,12 |
| ANFIS − lojistik regresyon | −0,028 | 0,15 |

- En yüksek ortalama AUC lojistik regresyonda. Bulanık modellerin daha iyi ayırt ettiği söylenemez.
- Cleveland'da hiçbir AUC farkı için istatistiksel anlamlılık gösterilemedi. Bu, modellerin eşdeğer olduğunu kanıtlamaz. Macaristan'da durum farklı (4.8).

### 4.2 Monotonluk (5.7, B)
Kurallar sıralı olsa da skor her durumda sıralı değil. Risk faktörü kötüleşirken skorun düştüğü komşu nokta çiftlerinin oranı:

| | İhlal oranı | En büyük düşüş |
|---|---|---|
| Son model tablosu | %3,34 | 3,9 puan |
| 50 dış bloğun tabloları | %2,3–4,7 (medyan %3,5) | 5,8 puana kadar |

Oran yapay bir ızgarada ölçüldü; hastalarda görülme sıklığı değildir.

### 4.3 Çarpım operatörü (5.7, C)
- Ortalama AUC 0,835 (min ile 0,829). Fark +0,006, katlar arasında −0,071'e kadar ters yönde. Çarpımın üstün olduğunu kanıtlamaz.
- Monotonluk ihlali son model tablosunda %0. 50 dış tablonun birinde hâlâ ihlal var, yani garanti yok.
- 3.030 tahminin 172'sinde (%5,7) risk kategorisi değişti; 303 kaydın 59'u en az bir kez etkilendi.
- Kural tabloları min ile öğrenildi. Bu, ayrı eğitilmiş bir çarpım modeli değildir.

### 4.4 ANFIS başlangıç duyarlılığı (5.7, D)

| Ölçü (başlangıç 1–20) | Sonuç |
|---|---|
| Ortalama AUC | 0,8243–0,8273 (ana analiz 0,8256) |
| Eşik farkı | Medyan 2,1 puan, en çok 37,5 |
| Skor farkı | Medyan 0,72; 95. yüzdelik 4,74; en çok 471,7 |
| 20 başlangıç arasında 10 puandan fazla oynayan tahmin | %15,4 |
| Sınıfı değişen tahmin, başlangıcın kendi eşiğiyle | Başlangıç başına %2,4–6,0 (medyan %3,9) |
| Sınıfı değişen tahmin, kilitli ana eşikle | Başlangıç başına %0,6–2,2 (medyan %1,1) |

Ortalama AUC neredeyse sabitken tekil skorlar ve sınıflar değişiyor. Yalnızca AUC'ye bakmak bunu gizler. Yirmi başlangıcın hepsi raporlanır, en iyisi seçilmez.

### 4.5 Yön kısıtları, HR% formülü ve göğüs ağrısı kategorileri (5.7, E, F, G)

**E: yön kısıtları kapalı (Mamdani).** Kural tabloları, risk yönlerini zorlayan izotonik adım olmadan kuruldu.
- Ortalama AUC 0,833 (ana analiz 0,829). Fark +0,0045; katların orta %95'i −0,027 ile +0,040 arasında.
- Kısıt olmayınca kurallar klinik yönle çelişiyor: 270 komşu kural çiftinin 28'inde (m = 2) ya da 49'unda (m = 0,5) risk ters yönde (medyan). Ana modelde bu sayı 0.
- Kısıtların bu veride ortalama AUC'yi yükselttiği görülmedi. Katkıları, klinik yönle çelişmeyen ve okunabilir bir kural tabanı sağlamaları.

**F: HR% için 220 − yaş formülü (üç model).** Ana analiz Tanaka formülünü (208 − 0,7 × yaş) kullanıyor.
- Ortalama AUC farkı: Mamdani −0,005, ANFIS +0,001, lojistik regresyon −0,000.
- Lojistik regresyon formülden neredeyse hiç etkilenmiyor. Bulanık modellerde ortalama AUC az, tekil sınıflar daha çok değişiyor.
- Formül, 303 kaydın tamamına bakıldıktan sonra seçilmişti. Bu analiz o sızıntıyı gidermez, yalnızca sonucun formüle ne kadar bağlı olduğunu gösterir.

**G: dört göğüs ağrısı kategorisi, 216 kural (Mamdani).** Ana model yalnızca "tipik anjina (kod 4) / diğer" ayrımını kullanıyor.
- Ortalama AUC 0,827 (ana analiz 0,829). Fark −0,001; katların orta %95'i −0,051 ile +0,036 arasında.
- Sınıflar belirgin biçimde değişiyor: sensitivity 0,774'ten 0,698'e düşüyor, specificity 0,741'den 0,806'ya çıkıyor.
- Kurallar iki katına çıkıyor ama veri aynı: 216 kuralın medyan 28'i veri destekli, 87'si boş. Ana modelde 108 kuralın 26'sı destekli, 13,5'i boş. Bu, iki kategoriye indirme gerekçesini destekliyor.

### 4.6 Duyarlılık analizlerinin özeti

Fark = varyant − ana analiz. Aralık, 50 kat farkının 2,5 ve 97,5 yüzdelikleridir; güven aralığı değildir. Sınıflar, her tarafın kendi kilitli eşiğiyle hesaplandı.

| Analiz | Model | Ortalama AUC farkı | Kat aralığı | Sınıfı değişen tahmin | En az bir kez değişen kayıt |
|---|---|---|---|---|---|
| E: kısıtlar kapalı | Mamdani | +0,0045 | −0,027 / +0,040 | 283 (%9,3) | 105 / 303 |
| F: 220 − yaş | Mamdani | −0,0051 | −0,041 / +0,011 | 140 (%4,6) | 75 / 303 |
| F: 220 − yaş | ANFIS | +0,0008 | −0,014 / +0,014 | 150 (%5,0) | 84 / 303 |
| F: 220 − yaş | Lojistik regresyon | −0,0002 | −0,003 / +0,001 | 20 (%0,7) | 18 / 303 |
| G: dört cp kategorisi | Mamdani | −0,0013 | −0,051 / +0,036 | 347 (%11,5) | 109 / 303 |

C'de (çarpım) sınıf değil risk kategorisi karşılaştırıldı, D (ANFIS başlangıçları) ise 20 ayrı sonuç veriyor; ikisi 4.3 ve 4.4'te. C, E, F ve G'nin AUC farkları: [results_3_sensitivity.png](../results/figures/results_3_sensitivity.png).

- **Ortak bulgu:** Hiçbir varyant ortalama AUC'yi 0,007'den fazla değiştirmedi. Tekil kararlar ise değişiyor: Mamdani'de tahminlerin %5–12'si sınıf değiştirdi. Yalnızca AUC vermek bunu gizler.
- Ana model değişmedi. Hiçbir varyant performansına göre seçilmedi, p değeri hesaplanmadı.

### 4.7 ANFIS skorları
5.6'daki dış katlarda skorların %13,7'si (414 / 3.030) 0–100 dışında. Skorlar kırpılmaz; klinik risk puanı, olasılık ya da kişisel risk seviyesi olarak yorumlanmaz.

### 4.8 Macaristan dış testi

Cleveland'ın 303 kaydıyla eğitilmiş üç son model, kendi sabit eşikleriyle 293 kayıtta bir kez puanlandı. 106 kayıtta hastalık var (%36,2; Cleveland'da %45,9).

| Ölçüt | Mamdani | ANFIS | Lojistik regresyon |
|---|---|---|---|
| **AUC** (%95 güven aralığı) | **0,858** (0,813–0,903) | **0,848** (0,796–0,900) | **0,883** (0,841–0,926) |
| Accuracy | 0,758 | 0,833 | 0,795 |
| Sensitivity | 0,840 | 0,698 | 0,821 |
| Specificity | 0,711 | 0,909 | 0,781 |
| Precision | 0,622 | 0,813 | 0,680 |
| F1 | 0,715 | 0,751 | 0,744 |
| TP / FP / TN / FN | 89 / 54 / 133 / 17 | 74 / 17 / 170 / 32 | 87 / 41 / 146 / 19 |

| AUC farkı (DeLong) | Fark | %95 güven aralığı | p |
|---|---|---|---|
| Mamdani − ANFIS | +0,010 | −0,025 / +0,044 | 0,59 |
| **Mamdani − lojistik regresyon** | **−0,025** | −0,044 / −0,006 | **0,008** |
| ANFIS − lojistik regresyon | −0,035 | −0,070 / +0,000 | 0,053 |

- **Lojistik regresyon Mamdani'den anlamlı biçimde daha iyi ayırt ediyor.** Diğer iki farkta anlamlılık gösterilemedi; bu, eşdeğerlik demek değildir.
- Üç karşılaştırma için önceden planlanmış bir düzeltme yok. Sonradan Bonferroni uygulansa 0,008 değeri 0,025 olur ve 0,05'in altında kalır.
- Tekrarlanan kayıt çıkarılınca (292) AUC'ler 0,858 / 0,848 / 0,883; sonuçlar aynı.
- **Modeller farklı hatalar yapıyor:** Mamdani hastaların daha çoğunu yakalıyor ama daha çok yanlış alarm veriyor. ANFIS'te tersi.

**Hasta profili farklı:**

| | Cleveland | Macaristan |
|---|---|---|
| Yaş (medyan) | 56 | 49 |
| HR% (medyan) | 90,8 | 80,5 |
| HR% < 85 | %34,7 | %66,2 |
| oldpeak = 0 | %32,7 | %64,5 |
| Tipik anjina (kod 4, bkz. 6.2) | %47,5 | %42,0 |
| Anjina dışı ağrı (kod 2, bkz. 6.2) | %16,5 | %35,8 |
| Egzersiz anjinası | %32,7 | %30,4 |

- Dış testte AUC'nin Cleveland'dakinden yüksek çıkması modellerin orada "daha iyi" olduğunu göstermez. Hasta profili ve hastalık oranı farklı, Cleveland değeri de 50 küçük katın ortalaması.
- **Kural desteği:** 89 kayıtta (%30,4) en güçlü ateşlenen kuralın (eşit güçte birkaç kural varsa en az birinin) Cleveland'daki desteği düşük (S < 3), 2'sinde kural boş. Bu kayıtlarda Mamdani'nin puanı az veriyle öğrenilmiş kurallara dayanıyor.
- **ANFIS:** 36 skor (%12,3) 0–100 dışında; en uçları −376 ve 135. Skorlar kırpılmadı.
- **Mamdani yalnızca 106 farklı skor üretiyor.** Örneğin 62 kayıt tam 50 puan alıyor; ROC eğrisindeki uzun düz parçalar bundan.
- Bu bir taşınabilirlik testidir, klinik geçerlilik kanıtı değildir. Şekil: [results_2_external_roc.png](../results/figures/results_2_external_roc.png).

### 4.9 Makine öğrenmesi karşılaştırması (Aşama 7)

Üç yeni model aynı beş girdiyi, aynı 306 bölmeyi ve aynı eşik kuralını kullandı. Her birinin önceden yazılmış altı adayı vardı. **Bu modeller, ilk üç modelin sonuçları görüldükten sonra hocanın isteğiyle eklendi.**

**Cleveland, 50 dış katın ortalaması:**

| Model | AUC (SS) | Accuracy | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|
| Mamdani | **0,829** (0,053) | 0,756 | 0,774 | 0,741 | 0,742 |
| ANFIS | **0,826** (0,053) | 0,732 | 0,705 | 0,755 | 0,703 |
| Lojistik regresyon | **0,853** (0,041) | 0,758 | 0,716 | 0,793 | 0,726 |
| Random Forest | **0,851** (0,042) | 0,760 | 0,746 | 0,771 | 0,738 |
| SVM (RBF) | **0,848** (0,041) | 0,763 | 0,646 | 0,861 | 0,711 |
| Gradient boosting | **0,844** (0,042) | 0,754 | 0,702 | 0,798 | 0,720 |

**Macaristan, 293 kayıt, her yeni model bir kez puanlandı:**

| Model | AUC (%95 güven aralığı) | Accuracy | Sensitivity | Specificity | Kaçan hasta (106'da) | Yanlış alarm (187'de) |
|---|---|---|---|---|---|---|
| Mamdani | **0,858** (0,813–0,903) | 0,758 | 0,840 | 0,711 | 17 | 54 |
| ANFIS | **0,848** (0,796–0,900) | 0,833 | 0,698 | 0,909 | 32 | 17 |
| Lojistik regresyon | **0,883** (0,841–0,926) | 0,795 | 0,821 | 0,781 | 19 | 41 |
| Random Forest | **0,875** (0,832–0,918) | 0,833 | 0,708 | 0,904 | 31 | 18 |
| SVM (RBF) | **0,873** (0,828–0,917) | 0,826 | 0,651 | 0,925 | 37 | 14 |
| Gradient boosting | **0,883** (0,842–0,924) | 0,788 | 0,745 | 0,813 | 27 | 35 |

**Mamdani ile yeni modellerin AUC farkı** (üç karşılaştırma için Holm düzeltmesi önceden planlandı):

| Mamdani eksi | Cleveland farkı | Holm p | Macaristan farkı (%95 güven aralığı) | Holm p |
|---|---|---|---|---|
| Random Forest | −0,023 | 0,46 | −0,017 (−0,040 / +0,006) | 0,296 |
| SVM (RBF) | −0,020 | 0,46 | −0,015 (−0,035 / +0,006) | 0,296 |
| Gradient boosting | −0,016 | 0,46 | **−0,025** (−0,045 / −0,005) | **0,041** |

- **Cleveland'da** üç farkın hiçbirinde anlamlılık gösterilemedi. Bu, modellerin eşdeğer olduğunu kanıtlamaz.
- **Macaristan'da** gradient boosting Mamdani'den anlamlı biçimde daha iyi ayırt etti. Diğer iki farkta anlamlılık gösterilemedi. Tekrarlanan kayıt çıkarılınca sonuçlar aynı.
- **Daha karmaşık modeller lojistik regresyonu geçmedi:** ortalama AUC'si iki veride de en yüksek. Bu gözlem için test yapılmadı.
- Mamdani en az hastayı kaçırıyor ama en çok yanlış alarmı veriyor. Bu, büyük ölçüde eşiğin nereye düştüğüyle ilgili; daha iyi ayırt ettiği anlamına gelmez.
- 50 bloğun 46–47'sinde listedeki en basit aday seçildi. Veri az olduğu için basit ayarlar yetiyor. Liste sonradan genişletilmedi; daha basit bir ayarın daha iyi olup olmayacağı bilinmiyor.
- Şekil: [results_5_ml_auc.png](../results/figures/results_5_ml_auc.png).

**Hasta sıralama:** Hastaların yalnızca ilk %10, %20 ya da %30'una bakılabilse, gerçek hastaların yüzde kaçı yakalanır?

| Model | Cleveland: ilk %10 / %20 / %30 | Macaristan: ilk %10 / %20 / %30 |
|---|---|---|
| Mamdani | 18,8 / 39,5 / 55,8 | 22,8 / 46,8 / 65,3 |
| ANFIS | 18,6 / 37,9 / 54,8 | 24,8 / 49,1 / 67,9 |
| Lojistik regresyon | 21,2 / 40,6 / 57,3 | 26,7 / 48,7 / 67,9 |
| Random Forest | 20,8 / 39,9 / 57,1 | 25,8 / 47,7 / 66,9 |
| SVM (RBF) | 21,1 / 41,1 / 57,7 | 26,7 / 47,7 / 67,8 |
| Gradient boosting | 20,8 / 39,9 / 56,3 | 26,0 / 49,3 / 68,3 |
| *Kusursuz sıralama* | 21,8 / 43,6 / 65,4 | 27,6 / 55,3 / 82,9 |
| *Rastgele sıralama* | 10 / 20 / 30 | 10 / 20 / 30 |

- Bütün modeller rastgele sıralamadan çok daha iyi. Mamdani, Macaristan'da üç düzeyde de en geride; en büyük fark 4 puandan az.
- Olası bir neden, Mamdani'nin az sayıda farklı skor üretmesi (4.8): eşit puanlı hastalar kendi içinde sıralanamıyor.
- Tanımlayıcı bir ölçüm, test yapılmadı. Şekil: [results_6_ranking.png](../results/figures/results_6_ranking.png).

### 4.10 Girdilerin ağırlığı

**Ortak ölçü:** Bir girdinin değerleri hastalar arasında karıştırılınca AUC ne kadar düşüyor? 50 dış katın ortalaması; parantezde o girdinin payı.

| Model | Tipik anjina | oldpeak | HR% | Egzersiz anjinası | Yaş |
|---|---|---|---|---|---|
| Mamdani | 0,129 (%65) | 0,030 (%15) | 0,020 (%10) | 0,018 (%9) | 0,001 (%0) |
| ANFIS | 0,179 (%53) | 0,044 (%13) | 0,043 (%13) | 0,033 (%10) | 0,037 (%11) |
| Lojistik regresyon | 0,097 (%51) | 0,058 (%30) | 0,009 (%5) | 0,019 (%10) | 0,009 (%5) |
| Random Forest | 0,070 (%42) | 0,035 (%21) | 0,018 (%11) | 0,022 (%13) | 0,021 (%13) |
| SVM (RBF) | 0,096 (%53) | 0,031 (%17) | 0,018 (%10) | 0,032 (%18) | 0,005 (%3) |
| Gradient boosting | 0,109 (%55) | 0,054 (%27) | 0,006 (%3) | 0,018 (%9) | 0,011 (%6) |

**Modellerin kendi ağırlıkları** (son modeller; satırlar birbiriyle karşılaştırılamaz). ANFIS'te ve RBF çekirdekli SVM'de girdi başına ağırlık yok.

| Modelin kendi ağırlığı (%) | Tipik anjina | oldpeak | HR% | Egzersiz anjinası | Yaş |
|---|---|---|---|---|---|
| Mamdani: kural etiketinin değişimi | 35 | 17 | 18 | 17 | 13 |
| Lojistik regresyon: katsayı × SS | 31 | 29 | 12 | 16 | 11 |
| Random Forest: düğüm kazancı | 27 | 20 | 21 | 17 | 14 |
| Gradient boosting: düğüm kazancı | 46 | 27 | 9 | 13 | 5 |

- **Altı modelin hepsi en çok tipik anjinaya dayanıyor.** Bulanık sistem ile makine öğrenmesi aynı bilgiyi öne çıkarıyor.
- Mamdani bu girdiye diğerlerinden daha bağımlı görünüyor (payı %65; diğerlerinde %42–55). Yaşın Mamdani'deki etkisi neredeyse sıfır.
- **Kural tabanındaki ağırlık ile gerçek etki aynı şey değil.** Yaş, kural etiketlerinde %13 paya sahip ama karıştırılınca AUC neredeyse hiç düşmüyor. Kural ağırlığı, hiçbir hastanın düşmediği kuralları da eşit sayıyor.
- Girdiler birbiriyle ilişkili ve HR% yaşı içeriyor; karıştırma gerçekte olmayan hastalar üretebilir. Küçük bir değer, girdinin tıbben önemsiz olduğunu göstermez.
- Şekil: [results_7_input_importance.png](../results/figures/results_7_input_importance.png).

### 4.11 Hangisi daha uygun?

| Ölçüt | Mamdani | ANFIS | Lojistik regresyon | Random Forest, SVM, gradient boosting |
|---|---|---|---|---|
| Ayırt etme, Cleveland / Macaristan | 0,829 / 0,858 | 0,826 / 0,848 | **0,853 / 0,883** | 0,844–0,851 / 0,873–0,883 |
| Macaristan'da kaçan hasta / yanlış alarm | **17** / 54 | 32 / 17 | 19 / 41 | 27–37 / 14–35 |
| Karar elle izlenebiliyor mu? | Evet: klinik sözcüklerle yazılmış 108 kural | Hayır | Evet: altı sayılık formül | Pratikte hayır |
| Risk yönüne ters düşen ızgara çiftleri | %3,3 | %36,4 | **%0** | RF %6,8, SVM %17,3, GB %0,8 |
| Bilinen zayıflık | Kuralların çoğunda veri desteği düşük; az sayıda farklı skor | Aralık dışı skorlar, başlangıca duyarlılık, K19 | Etkileri toplamsal varsayar | İçi doğrudan okunamaz; modeller sonradan eklendi |

**Sonuç:**
1. **Amaç yalnızca ayırt etmekse** lojistik regresyon daha uygun. Daha karmaşık üç modelin AUC'si onunkini geçmedi.
2. **Amaç kararı klinik sözcüklerle, kural kural göstermekse** Mamdani daha uygun. Bunun ölçülen bedeli Macaristan'da yaklaşık 0,025 AUC (lojistik regresyona ve gradient boosting'e göre).
3. **ANFIS** AUC'de bir avantaj göstermedi; kuralları da Mamdani'ninki gibi okunmuyor.
4. "Bulanık mantık makine öğrenmesinden daha iyi" denemez. Savunulabilir cümle: Mamdani, sınırlı bir ayırt etme kaybına karşılık okunabilir kurallar sunuyor.

Lojistik regresyon da okunabilir bir modeldir; bu yüzden okunabilirlik tek başına Mamdani lehine bir kanıt sayılmaz. Uzmanların kuralları gerçekten daha kolay okuyup okumadığı bu çalışmada ölçülmedi.

---

## 5. Değişmeyecek kararlar

1. 5.6 ana sonuçtur. Cleveland dış katlarının ve Macaristan testinin sonuçları hiçbir parametreyi, eşiği ya da seçimi değiştirmek için kullanılamaz.
2. Dondurulmuş ayarlar, 306 bölmelik fold planı ve 612 kural tablosu korunur.
3. K19'un 6 FAIL sonucu gizlenmez ve yeniden tanımlanmaz.
4. m adayları {0,5, 2}. Yuvarlama 9 ondalık, durdurma sınırı 1e-8.
5. 5.7'de p değeri hesaplanmaz. Hiçbir varyant ya da başlangıç performansına göre seçilmez; hepsi raporlanır.
6. Her duyarlılık analizi dış katları bir kez puanlar. Yarım kalan çalışmanın skorları kullanılmaz; yeniden çalıştırma raporda yazılır.
7. Macaristan verisi geliştirme ya da ayar için kullanılmadı. Dış test bir kez yapıldı ve yeniden çalıştırılmaz.
8. Göğüs ağrısının adı yalnızca makalede, şekillerde ve teslim kopyasında düzeltilir; dondurulmuş dosyalar değişmez (6.2).
9. Makine öğrenmesi karşılaştırması [protokolüyle](../data/freeze/stage7_ml_protocol.json) sabit. Adaylar genişletilmez, üç yeni model Macaristan verisinde yeniden puanlanmaz, hiçbir model sonucu yüzünden çıkarılmaz.
10. Adım adım onay 14 Aralık 2026'ya kadar uygulandı. O gün kalan analizler, commit ve birleştirme için toplu yetki verildi; makale yazımından önce durulur. Yukarıdaki yöntem kuralları değişmedi.

**Hemen durdurulan durumlar:** hash uyuşmazlığı, MATLAB uyarısı ya da hatası, NaN/Inf, hiç kural ateşlenmemesi, MATLAB–Python farkının 1e-6'yı aşması, yakınsamayan lojistik regresyon, yuvarlama durdurma kuralı.

---

## 6. Hocanın geri bildirimi, yeni plan ve makale

### 6.1 Hocanın istekleri (14 Aralık 2026)

| İstek | Projedeki karşılığı |
|---|---|
| Veri Cleveland kalsın, Türkiye konusu karıştırılmasın | Ana veri Cleveland. Macaristan verisi yalnızca dış test. Türkiye makaleden çıktı |
| Bulanık mantık ile makine öğrenmesi karşılaştırılsın, hangisinin daha uygun olduğu yazılsın | ✅ Yapıldı: yöntem 6.3, sonuçlar 4.9–4.11 |
| İyi bir literatür taramasıyla farklılaşsın, iyi bir dergiye gönderilsin | 6.4 ve 6.5 |
| Ders teslimi: rapor (PDF), çalışan `.fis` ya da Python dosyası, 10 dakikalık sunum | 6.6 |

Önceki dönemden yarım kalan çalışma incelendi. Kodu, verisi ve metni kullanılmıyor. İki fikri uyarlanıyor: makine öğrenmesi karşılaştırması ve risk skoruyla hasta sıralama.

### 6.2 Önemli düzeltme: "asemptomatik" aslında tipik anjina

UCI belgesi göğüs ağrısı kodlarını 1 = tipik anjina … 4 = asemptomatik diye tanımlıyor. [Pattabhi 2026](https://doi.org/10.48550/arXiv.2611.33248) (ön baskı), bu adların ters olduğunu gösteriyor. Bu iddia UCI'nin kendi ham dosyalarında ayrıca kontrol edildi. Ham dosyalarda tipik anjinanın üç özelliği ayrı kayıtlı: göğüs kemiği arkasında olması, eforla gelmesi, dinlenince geçmesi.

| Kod 4 olan hastalar | Üç özelliğin üçü de var |
|---|---|
| Macaristan | 118 / 123 |
| Long Beach | 126 / 131 |
| İsviçre | 91 / 98 |

Cleveland'ın ham dosyasında bu alanlar boş. Orada kanıt, makalenin 1986 tarihli özgün Cleveland çalışmasıyla yaptığı karşılaştırma; bu kısım burada ayrıca doğrulanmadı.

- **Doğru okuma:** 4 = tipik anjina, 3 = atipik anjina, 2 = anjina dışı ağrı, 1 = ağrı yok.
- **Sonuçlarımız değişmiyor.** Model "kod 4 mü, değil mi" ayrımını kullanıyor; yalnızca bu ayrımın adı yanlıştı. Skorlar, eşikler ve AUC'ler aynı.
- **Yorum düzeliyor.** Önceden açıklaması zor olan "ağrısız hasta en riskli" sonucu, klinik beklentiyle uyumlu hale geliyor: tipik anjinası olan hastada hastalık daha sık (%72,9).
- **Yapıldı:** Teslim dosyası ve ekran görüntüleri düzeltilmiş adı kullanıyor (Aşama 7). Ham dosya kontrolü: [chest_pain_code_check.py](../validation/chest_pain_code_check.py). Dondurulmuş dosyalarda `cp_asym` adı duruyor. Makalede "typical angina" yazılacak.

**Başka çalışmalar kodu nasıl okumuş?** Tam metni açık iki Mamdani çalışmasına bakıldı:

| Çalışma | Okuma | Sonucu |
|---|---|---|
| Hegazi 2026 | Belgedeki adlar: Typical, Atypical, Non-anginal, Asymptomatic | 45 kuralın 15'i göğüs ağrısı kullanıyor. Örneğin R1, "yaşlı, Typical, belirgin ST çökmesi → High" diyor; düzeltilmiş okumaya göre "Typical" kümesi ağrısı olmayan hastalara denk geliyor. R4 ve R11'deki "Asymptomatic" ise aslında tipik anjina |
| Ali ve ark. 2024 | Kendi ölçeği: 1 = ağrı yok, 3 = anjina dışı, 5 = atipik, 7 = tipik | Sıra klinik yönle uyumlu. UCI kodlarından bu ölçeğe nasıl geçildiği metinde bulunamadı |

### 6.3 Yeni analiz: bulanık mantık mı, makine öğrenmesi mi?

14 Aralık'ta onaylandı ve tamamlandı. Burada yöntem var; sonuçlar 4.9–4.11'de.

**Soru:** Aynı hastalarda ve aynı koşullarda, okunabilir Mamdani sistemi yaygın makine öğrenmesi modellerine göre ne kaybediyor, ne kazandırıyor?

| Konu | Yapılan | Neden |
|---|---|---|
| Yeni modeller | Random Forest, SVM (RBF), gradient boosting | En sık kullanılan üç yaklaşım. Lojistik regresyon zaten var |
| Girdiler | Aynı beş girdi | Fark modelden gelsin, bilgiden değil |
| Bölmeler | Aynı 306 bölmelik plan | Eşleştirilmiş, adil karşılaştırma |
| Ayar seçimi | İç katlarda ortalama AUC; küçük ve önceden yazılmış aday listesi | Dış katlar seçime karışmaz |
| Eşik | Aynı Youden kuralı, 9 ondalık yuvarlama | Bütün modellerde aynı |
| Cleveland karşılaştırması | Mamdani ile üç yeni modelin AUC farkı; Nadeau–Bengio testi, üç karşılaştırma için Holm düzeltmesi | Çoklu karşılaştırma baştan hesaba katılır |
| Macaristan | Yeni modeller kilitlendikten sonra bir kez puanlandı. Eski üç model yeniden puanlanmadı | Dış test kuralı korunur |

**Ek ölçüm, hasta sıralama:** Yalnızca ilk %10, %20 ya da %30'a bakılabilse, her model gerçek hastaların yüzde kaçını yakalar? Saklanan skorlardan hesaplanır.

**Ek ölçüm, girdi önemi:** Kullanıcının isteğiyle eklendi. Modellerin kendi ağırlıkları birbiriyle karşılaştırılamaz: lojistik regresyonda katsayı, Random Forest'ta düğüm kazancı, bulanık sistemde kural var; RBF çekirdekli SVM'de girdi başına ağırlık yok. Bu yüzden altı modele aynı ölçü uygulanır: bir girdinin değerleri hastalar arasında karıştırılınca dış kat AUC'si ne kadar düşüyor? Modellerin kendi ağırlıkları ayrı bir tabloda verilir.

**Bağlayıcı kayıt:** [stage7_ml_protocol.json](../data/freeze/stage7_ml_protocol.json). Adaylar, tohumlar, seçim kuralı, testler ve ölçütler gerçek çalıştırmadan önce burada sabitlendi; kod ayarları bu dosyadan okur ve dosyanın değişmediğini denetler.

**"Daha uygun" nasıl belirlenecek?** Tek bir sayıyla değil, önceden yazılmış ölçütlerle:

| Ölçüt | Nasıl bakılacak |
|---|---|
| Ayırt etme | Cleveland ve Macaristan AUC'si |
| Hata türü | Kaçırılan hasta ve yanlış alarm |
| Sıralama | İlk %10, %20, %30'da yakalanan hastalar |
| Açıklanabilirlik | Karar okunabilir kurallarla izlenebiliyor mu? |
| Bilinen zayıflık | Monotonluk ihlali, az veriyle öğrenilmiş kurallar, aralık dışı skorlar |

**Kullanılmayan yöntem:** Makine öğrenmesine bulanık skorun kendisini tahmin ettirmek. Bu yalnızca formülün taklit edildiğini ölçer, hastalığın tahmin edildiğini göstermez.

### 6.4 Özgünlük: literatür taraması (14 Aralık 2026)

OpenAlex'te başlık ve özet taraması:

| Arama | Kayıt | Bulunan |
|---|---|---|
| Bulanık + kalp + iç içe çapraz doğrulama | 1 | Hegazi 2026 |
| Mamdani + kalp + makine öğrenmesi | 7 | En yakını yine Hegazi 2026 |
| Bulanık + kalp + dış doğrulama ya da Macaristan | 33 | Özetlerde çoğu aynı verileri ayrı ayrı sınıflandırıyor |
| Bulanık + izotonik ya da monotonluk kısıtı + tıp | 2 | İlgili çalışma yok |
| Bulanık + kalp + önceliklendirme | 26 | Holzer 2006; AHP ve bulanık TOPSIS çalışmaları |

**En yakın çalışmalar:**

| Çalışma | Ne yapmış | Bizim farkımız |
|---|---|---|
| [Hegazi 2026](https://doi.org/10.3390/math14193500) | Yazarın belirlediği 45 kurallı Mamdani; aynı katlarda Random Forest, SVM ve sinir ağıyla karşılaştırma. AUC: bulanık 0,848; Random Forest 0,894; SVM 0,886; sinir ağı 0,851 (13 girdi) | Kurallarımız veriden, klinik yönlere uyarak öğreniliyor. Dış testimiz var. ca ve thal kullanmıyoruz |
| [Bahani ve ark. 2021](https://doi.org/10.1016/j.sciaf.2021.e01019) (özet) | Kümelemeyle öğrenilen bulanık kurallar; beş makine öğrenmesi modeli | Özetinde bir merkezde eğitip diğerinde test etme geçmiyor |
| [Karakaya ve ark. 2026](https://doi.org/10.3390/diagnostics16233986) (özet) | Cleveland'da 10 × 5 iç içe çapraz doğrulama, altı model; en iyisi lojistik regresyon | Bulanık sistem yok |
| [Hussain 2026](https://doi.org/10.5281/zenodo.23841455) (ön baskı) | Dört hastanede sızıntı denetimi ve hastaneler arası test | Bulanık sistem yok |
| [Sengul & Kabataş 2026](https://doi.org/10.3390/sym18091466) (özet) | Uzay radyasyonu için Mamdani; skorda küçük monotonluk bozulmaları | Aynı olguyu klinik veride ve öğrenilmiş kurallarda ölçüyoruz |

**Savunulabilir katkılar:**
1. Kuralları veriden, klinik yön kısıtlarıyla öğrenen ve 108 kuralı açıkça yayımlanan bir Mamdani sistemi.
2. Bulanık sistem ile makine öğrenmesinin aynı katlarda karşılaştırılması ve bir kez yapılan dış test.
3. Kurallar sıralı olsa da skorun tam monoton olmadığının ölçülmesi.
4. Göğüs ağrısı kodunun doğru okunması. Kuralları belgedeki ada göre elle yazılan sistemlerde bu hata doğrudan kurala geçiyor (6.2'deki Hegazi 2026 örneği).

Bu taramada aynı tasarımda bir çalışma bulunmadı. Tarama tek veritabanını ve yalnızca başlık ile özetleri kapsıyor; makalede "ilk çalışma" denmez, "bildiğimiz kadarıyla" denir.

### 6.5 Dergi seçenekleri

| Dergi | Uygunluk | Dikkat |
|---|---|---|
| **International Journal of Fuzzy Systems** (önerilen ilk hedef) | Konu tam uyuyor; açık erişim ücreti zorunlu değil | Yöntem yeniliği iyi anlatılmalı |
| PeerJ Computer Science | Yöntemin sağlamlığı öne çıkıyor | Açık erişim ücreti yaklaşık 1.395 USD |
| BMC Medical Informatics and Decision Making | Klinik karar desteği | Ücret yaklaşık 3.090 USD; eski ve küçük veri eleştirilebilir |
| Turkish Journal of Electrical Engineering & Computer Sciences | Listelenmiş bir ücret görünmüyor | Son beş yılda benzer konulu kayıt bulunmadı |

Ücretler OpenAlex kaydıdır; gönderimden önce dergi sayfasından ve Web of Science listesinden doğrulanmalı. Journal of Intelligent & Fuzzy Systems'ın Web of Science durumu kaynaklarda çelişkili, doğrulanmadan hedeflenmemeli.

**Gerçekçi değerlendirme:** Veri 303 kayıtlı ve 1980'lerden kalma; bulanık sistem de en yüksek AUC'yi vermiyor. Çok üst sıradaki dergilerde kabul olasılığı düşük. En güçlü yanımız, değerlendirmenin titizliği.

### 6.6 Ders teslimi

| İstenen | Not | Durum |
|---|---|---|
| Çalışan `.fis` ya da Python dosyası | %15 | ✅ Hazır: [heart_risk_mamdani.fis](../matlab/models/heart_risk_mamdani.fis), girdi adı düzeltilmiş |
| Rapor: Title, Abstract, Introduction and Literature Review, Methodology and Application, Results and Discussion, References. Word'den PDF | %25 | Word metni hazır (yalnızca bu bilgisayarda, `paper/`); PDF ⏳ |
| Sunum, 10 dakika (PPTX ya da PDF) | %10 | ⏳ |

Üç teslim de zorunlu. Ders raporu ile dergi makalesi ayrı metinler olacak: önce ders raporu, sonra dergiye göre genişletilmiş hali.

### 6.7 Takvim

| Tarih | İş |
|---|---|
| 15–16 Aralık | ✅ 14 Aralık'ta bitti: göğüs ağrısı adı, `.fis` kopyası, ekran görüntüleri, makine öğrenmesi karşılaştırması |
| 17–18 Aralık | Ders raporu: metin 14 Aralık'ta yazıldı, PDF kontrolü kaldı |
| 19 Aralık | Sunum |
| 20 Aralık | Son kontrol ve PDF |

### 6.8 Makalenin bölümleri ve hazır malzeme

| Bölüm | Malzeme |
|---|---|
| Introduction and Literature Review | Bölüm 2, 6.4; Ek A, Ek E |
| Methodology | Ek D'deki İngilizce taslak; önce 6.9'daki düzeltmeler yapılmalı |
| Results and Discussion | Bölüm 4 ve 7; karar tablosu 4.11 |
| Abstract | En son yazılır |

### 6.9 Yöntem taslağında (Ek D) yapılacak düzeltmeler
1. **Tablo X, oldpeak:** "Operational" yerine kaynaklı ve koşullu dayanak yazılmalı (Ek C). Geçiş genişliği operasyonel kalıyor.
2. **3.10:** Üç DeLong karşılaştırması yapıldığı ve önceden planlanmış bir düzeltme olmadığı eklenmeli.
3. **3.12:** F'nin üç modele, E ve G'nin yalnızca Mamdani'ye uygulandığı; Paket 3'te dış katların ikinci kez puanlandığı yazılmalı.
4. **3.9:** Nadeau–Bengio düzeltmesinin tekrarlı çapraz doğrulamaya uyarlanması için Bouckaert & Frank 2004 kaynak gösterilebilir.
5. **Göğüs ağrısı (3.3, 3.7, 3.11):** "asymptomatic" yerine "typical angina (stored code 4)" yazılmalı; kodların ters belgelendiği kaynakla anlatılmalı (6.2).
6. **Makine öğrenmesi modelleri** 3.7'ye, Holm düzeltmesi, hasta sıralama ve girdi önemi 3.9'a, yeni dış test 3.10'a eklenmeli. Modellerin sonradan eklendiği belirtilmeli. Bütün ayrıntılar [protokolde](../data/freeze/stage7_ml_protocol.json).
7. **Son modellerin parametreleri** eklenmeli: Mamdani m = 2, eşik 47,28; ANFIS 10 epoch, eşik 49,80; lojistik regresyon eşiği 34,80. Katsayılar [logreg_coefficients.csv](../results/final_models/logreg_coefficients.csv) dosyasında.

### 6.10 Makaledeki şekiller

Ekran görüntüleri 14 Aralık'ta düzeltilmiş girdi adıyla yeniden alındı.

| Şekil | Dosya (`results/figures/`) |
|---|---|
| Sistem yapısı: 5 girdi, 1 çıktı (Şekil 3) | `app/app_2_fis_plot.png` |
| Üyelik fonksiyonları (Membership Function Editor) | `app/app_3_mf_*.png` |
| Kural listesi (Rule Editor) | `app/app_4_rules_*.png` |
| Kural çıkarımı (Şekil 5) | `app/app_5_rule_inference_*.png`; R2026b'de eski Rule Viewer yerine "Rule Inference" görünümü var |
| Yüzey grafiği | `app/app_6_surface.png` |
| Dış katların AUC'leri, dış test ROC eğrileri, duyarlılık analizleri, hasta profili | `results_1` – `results_4` |
| Altı modelin AUC'si, hasta sıralama, girdi önemi | `results_5` – `results_7` |

Ders raporunda kullanılan sürümler `results/figures/paper/` klasöründe: aynı sistem, A4 sayfada okunacak boyutta. Ayrıntı: [results/figures/README.md](../results/figures/README.md).

### 6.11 Literatürde açık kalanlar
- Tam metnine ulaşılamayan çalışmalar 🟡 ya da ⚠️ işaretli. Bunların sayıları makalede ancak "özette bildirildi" diye ya da kütüphaneden doğrulandıktan sonra kullanılabilir.
- Yalnızca özeti ya da künyesi görülen yöntem kaynakları Ek E'de. En önemlileri: DeLong 1988, Detrano 1989, Jang 1993, Mamdani & Assilian 1975, Youden 1950.
- MATLAB deneme lisansı 12 Ocak 2027'de bitiyor. Yeni bir ekran görüntüsü gerekirse o tarihten önce alınmalı.

---

## 7. Makalede açıkça yazılacaklar

1. **Hedef tanıdır, gelecekteki risk değil.** Cleveland hastaları anjiyografiye sevk edilmiş kişilerdir; genel nüfusu temsil etmez.
2. **Monotonluk garanti değil** (4.2). "Risk faktörü arttıkça skor hiç düşmez" yazılamaz.
3. **K19 başarısız** ve ANFIS buna rağmen, açıkça belirtilerek karşılaştırmada kaldı.
4. **ANFIS skorları** kişisel risk olarak yorumlanmaz; başlangıca duyarlıdır.
5. **Model karşılaştırması:** Cleveland'da hiçbir AUC farkı anlamlı çıkmadı; bu eşdeğerlik değildir, p değerleri yaklaşıktır ve katlar bağımsız değildir. Macaristan'da lojistik regresyon (4.8) ve gradient boosting (4.9) Mamdani'den anlamlı biçimde daha iyi ayırt etti. Bulanık sistemin üstün olduğu yazılamaz; savunulabilecek yanı okunabilir kurallarıdır.
6. **Tasarım sızıntısı:** Girdiler, cp'nin ikiye indirilmesi ve HR% formülü 303 kaydın tamamına bakıldıktan sonra seçildi. Sonuçlar bir miktar iyimser olabilir.
7. **Kural desteği:** "Orta" etiketi orta risk ya da yetersiz veri anlamına gelebilir. İzotonik adım veri destekli hücreleri de değiştirdi.
8. **Çarpım operatörü** ayrı eğitilmiş bir model değildir.
9. **Paket 3'te dış katlar ikinci kez puanlandı** (kod hatası; skorlar aynı çıktı).
10. **Duyarlılık analizleri** aynı 303 kaydı kullanır; bağımsız doğrulama değildir. Ortalama AUC neredeyse aynı kalırken tekil sınıflar değişiyor (4.6).
11. **Dış test taşınabilirliği ölçer, klinik geçerliliği değil.** Veri eski (1989'da yayımlandı) ve anjiyografi yapılmış hastalardan. Hasta profili Cleveland'dan farklı.
12. **Dış testte kural desteği:** kayıtların %30,4'ünde en güçlü kuralın Cleveland'daki desteği düşük.
13. **Göğüs ağrısı kodu:** UCI belgesindeki adlar ters. Kod 4'ün tipik anjina olarak okunduğu ve bunun nasıl doğrulandığı yazılır (6.2).
14. **Makine öğrenmesi modelleri sonradan eklendi:** ilk sonuçlar görüldükten sonra, hocanın isteğiyle. Makalede böyle yazılır.
15. **Yeni modellerin aday listesi küçük.** Çoğu blokta en basit aday seçildi; daha geniş bir aramanın sonucu bilinmiyor. Mamdani'nin iki, yeni modellerin altışar adayı vardı.
16. **Girdi önemi nedensellik göstermez** ve hiçbir model bu ölçüme göre değiştirilmedi (4.10).
17. **Okunabilirlik ölçülmedi.** Kuralların hekimler için daha anlaşılır olduğu bu çalışmanın bulgusu değildir (4.11).
18. **Tipik anjina tek başına güçlü:** Cleveland'da yalnızca bu soruyla hastaların %75,9'u doğru sınıflanıyor (sensitivity 0,755, specificity 0,762, AUC 0,759; geliştirme verisinde, çapraz doğrulamasız). Altı modelin accuracy'si 0,732–0,763. Diğer dört girdi evet/hayır kararına az şey katıyor, asıl katkıları sıralamada (AUC 0,826–0,853).
19. **Tipik anjina kural tabanını ikiye bölüyor:** Tipik anjina yokken hiçbir kural High değil (skor en çok 50), varken hiçbiri Low değil (skor en az 50). Macaristan'da 123 tipik anjinalı hastanın hepsi bu yüzden pozitif çıkıyor.
20. **Cinsiyet girdi değil:** Cleveland'da erkeklerin %55'i, kadınların %26'sı hasta. Eklenseydi kural sayısı 216'ya çıkardı; 108 kuralın zaten yalnızca 31'inin desteği yeterli.

---

## 8. Kayıtlar ve eski raporlar

**Bağlayıcı kayıtlar:**

| Kayıt | İçerik |
|---|---|
| [stage5_settings.json](../data/freeze/stage5_settings.json) | Dondurulmuş ayarlar ve 67 dosyanın hash'i |
| [5.7 protokolü](stage5_7_protocol_tr.md), sürüm 1.1 | 5.7'nin onaylı kuralları. Çalıştırma kodu bu dosyanın hash'ine bağlı. Durum satırındaki "Onay bekliyor" bu yüzden değiştirilmedi; protokol 13 Aralık'ta onaylandı |
| [selection_locked.json](../results/stage5_5/selection_locked.json) | 51 bloğun kilitli m, epoch ve eşikleri |
| [results/stage5_6/](../results/stage5_6/) | Ana sonuç; kat kat ölçütler `metrics_folds.csv` dosyasında |
| [results/stage5_7/](../results/stage5_7/) | Paket 1–5'in sonuçları ve manifestleri |
| [results/final_models/](../results/final_models/) | Dış testten önce sabitlenen üç son model ve eşikleri |
| [results/external_hungarian/](../results/external_hungarian/) | Macaristan dış testi: skorlar, ölçütler, DeLong, hasta profili |
| [stage7_ml_protocol.json](../data/freeze/stage7_ml_protocol.json) | Makine öğrenmesi karşılaştırmasının gerçek çalıştırmadan önce sabitlenen kuralları |
| [results/stage7_ml/](../results/stage7_ml/) | Karşılaştırmanın üç adımı: `cleveland`, `final`, `external`; skorlar, kilitli seçimler, ölçütler |
| [checks_public.csv](../matlab/results/checks_public.csv) | MATLAB kontrolleri, K19'un 6 FAIL sonucu. Dondurulan `checks.csv` iki hücrede yerel klasör yolu içerdiği için yalnızca bu bilgisayarda durur; kopyada yalnızca o yollar çıkarıldı |

**Silinen aşama raporları:** 14 Aralık 2026'da on iki rapor bu belgede birleştirilip silindi. Tam metinleri git geçmişinde, `81055c0` commit'inde duruyor. Örnek:

```
git show 81055c0:reports/stage3_final_methodology_tr.md
```

| Dosya (`reports/`) | Burada olmayan ayrıntı |
|---|---|
| `stage3_methodology_tr.md`, `stage3_final_methodology_tr.md` | İzotonik yöntemin doğrulaması, ANFIS yapı gerekçesi, Macaristan kuralları |
| `stage4_nested_cv_infrastructure_tr.md` | Fold planı ve kural tablosu kontrolleri |
| `stage4b_mf_parameter_justification_tr.md` | Üyelik fonksiyonlarında elenen seçenekler |
| `stage5_plan_tr.md`, `stage5_1_5_2_report_tr.md` | Aşama 5'in ilk planı, yuvarlama deneyleri |
| `stage5_3_report_tr.md`, `stage5_3_k19_impact_tr.md` | MATLAB kontrolleri, K19'un etki analizi |
| `stage5_4_freeze_tr.md` | Dondurulmuş ayarların açıklaması |
| `stage5_5_inner_cv_tr.md` | 51 bloğun seçim tablosu, ANFIS tanıları |
| `stage5_6_outer_test_tr.md` | Yüzdelikler, confusion matrix, test formülü |
| `stage5_7_scope_proposal_tr.md` | 5.7 analizlerinin gerekçeleri |

Kod açıklamalarında ve README dosyalarında bu adlara yapılan atıflar git geçmişindeki metinleri gösterir.

**Kod ve veri:** `pipeline/` (Python), `matlab/`, `validation/` (testler ve çıktıları), `data/splits/`, `data/rules/`, `data/freeze/`.

**Denetim komutu:** `python -I pipeline/make_freeze.py`

---

## Ek A. Literatür karşılaştırması

İlk tarama 5 Aralık, son güncelleme 14 Aralık 2026. ✅ tam metin ya da tam metnin ilgili bölümleri okundu · 🟡 özet, yayıncı sayfası ya da ikincil kaynak · ⚠️ doğrulanamadı ya da kaynaklar çelişkili. "—": bilgi bulunamadı.

| Çalışma | Yöntem | Veri | Girdi → çıktı | Üyelik | Kural | Sonuç | Durum |
|---|---|---|---|---|---|---|---|
| [Adeli & Neshat 2010](https://www.iaeng.org/publication/IMECS2010/IMECS2010_pp134-139.pdf), IMECS | Mamdani | UCI (Cleveland, VA Long Beach) | 13 → 0–4 | — | — | Veritabanıyla yaklaşık %94 uyum | 🟡 |
| [Ali, Sadi & Goni 2024](https://doi.org/10.1371/journal.pone.0293112), PLOS ONE | Mamdani | Cleveland'dan 260 kombinasyon, 1 saha vakası | 7 → 0–10 risk | Üçgen, yamuk | 4.320, yayımlanmamış | Accuracy %98,08; bağımsız test yok | ✅ |
| [Abushariah ve ark. 2014](https://doi.org/10.4236/jsea.2014.712093), JSEA | ANFIS, YSA | Cleveland, 303 | 13 → var/yok | — | — | ANFIS: eğitim %100, **test %75,93**; YSA: test %87,04 | ✅ |
| [Muflikhah ve ark. 2013](https://doi.org/10.4236/jsea.2013.67046), JSEA | Sugeno, kümeleme | Endonezya hastane kayıtları; 30 test | 6 → risk sınıfı | Gauss | 2 | En iyi accuracy %76,67 | ✅ |
| [Anooj 2012](https://dblp1.uni-trier.de/rec/journals/jksucis/K12.html), J. King Saud Univ. 24(1):27–40 | Ağırlıklı bulanık kurallar | UCI | → risk düzeyi | — | — | Accuracy, sensitivity, specificity raporlanmış | 🟡 |
| [Kasbe ve ark. 2022](https://doi.org/10.4114/intartif.vol25iss69pp122-138) (FRBF), Inteligencia Artificial | Mamdani | UCI | 10 → risk | — | 554 | Accuracy %95,2; sensitivity %87,04 (özet) | 🟡 |
| [Hegazi 2026](https://www.mdpi.com/2227-7390/14/19/3500), Mathematics 14(19):3500 | Mamdani, sabit kurallar, max–min, centroid | Cleveland, 297 (237 geliştirme, 60 ayrı test) | 13 → hastalık sınıfı | Üçgen, yamuk | 45, yazarca belirlenmiş | Accuracy: geliştirmede %79,3–79,7, ayrı testte %81,7; Random Forest ve SVM ayrı testte %83,3. AUC, ayrı test: bulanık 0,876; Random Forest 0,946; SVM 0,950 | ✅ |
| [Villamil ve ark. 2023](https://doi.org/10.3390/computation11070147), Computation 11(7):147 | Mamdani, genetik algoritma | 200 kayıt (Kolombiya) | 5 (kilo, yaş, boy, cinsiyet, sistolik tansiyon) → BMI ve risk | — | — | Risk hedefi benzetimle üretilmiş; accuracy verilmemiş | 🟡 |
| [Sugeno ve kümeleme, 2025](https://www.sciencedirect.com/science/article/pii/S2666521225000110) | Sugeno | UCI | — | — | — | Erişilemedi | ⚠️ |
| [Paul & Karn, COMDEM](https://doi.org/10.1922/comdem.v3i2S.18676) | ANFIS, subtractive clustering | Cleveland; 10 katlı CV | — | — | — | Accuracy %99,87 ve AUC 0,996 iddiası (özet); olağan dışı yüksek | ⚠️ |
| [Rajabzadeh ve ark. 2023](https://doi.org/10.47176/mjiri.37.46), MJIRI 37:46 | ANFIS, lojistik regresyon, FDA | MASHAD kohortu (İran), 7.385; %70/30 ayrım | 18 → koroner hastalık | — | — | AUC: ANFIS %83,4, lojistik regresyon %81,5, FDA %77,6. Accuracy: %83,4 / %72,4 / %77,7 | ✅ |
| [Casalino ve ark. 2021](https://dissem.in/p/142265523/balancing-accuracy-and-interpretability-through-neuro-fuzzy-models-for-cardiovascular-risk-assessment) | Nöro-bulanık | — | — | — | — | Yalnızca künye | 🟡 |

**Gözlemler:**
- Yüksek accuracy bildiren Mamdani çalışmalarının çoğunda bağımsız test kümesi görülmedi.
- Ayrı test kümesi kullanan ve tam metni okunan iki ANFIS/Sugeno çalışmasında test accuracy'si %76 dolayında.
- Bulanık sistemin klasik yöntemleri geçtiği her çalışmada görülmüyor. Hegazi 2026'da Random Forest ve SVM önde, bizim sonucumuzla aynı yönde; Rajabzadeh 2023'te ise ANFIS lojistik regresyonun önünde. İkincisi bizim sonucumuzun tersi; veri, girdiler ve değerlendirme farklı.
- 13 girdili çalışmalar ca ve thal'i de kullanıyor. Onların accuracy değerlerini bizim sonuçlarımızla doğrudan karşılaştırmak adil olmaz.

## Ek B. Veri kümesi araştırması (Aşama 2, 5 Aralık 2026)

### Adaylar

| Veri kümesi | Kayıt | Hedef | Eksik veri | Değerlendirme |
|---|---|---|---|---|
| **[UCI Cleveland](https://doi.org/10.24432/C52P4X)** | 303 | Anjiyografik hastalık | ca 4, thal 2; seçilen girdilerde yok | **Ana veri.** Lisansı açık (CC BY 4.0), klinik sürekli değişkenleri var |
| **UCI Macaristan** | 294 | Aynı | slope'un %65'i; seçilen girdilerde 1 kayıt | **Dış test.** slope kullanılmadığı için uygun |
| UCI İsviçre | 123 | Aynı | Bütün kolesterol değerleri 0 | Kullanılmadı |
| UCI VA Long Beach | 200 | Aynı | Yaklaşık 100 kullanılabilir kayıt, hastalık oranı %79 | Kullanılmadı |
| [Statlog Heart](https://doi.org/10.24432/C57303) | 270 | Var/yok | Yok | Cleveland'dan türemiş olabilir (doğrulanmadı); bağımsız test sayılamaz |
| Framingham (Kaggle) | Yaklaşık 4.240 | 10 yıllık risk | Var | Hedefi gerçek risk, ama kopyanın kaynağı ve lisansı belirsiz |
| Cardiovascular Disease (Kaggle) | 70.000 | Var/yok | — | Kolesterol ve glukoz zaten üç düzeyli; klinik kaynağı belirsiz |
| [Z-Alizadeh Sani](https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani) | 303 | Koroner hastalık | Yok | 54'ten fazla özellik; bulanık karşılaştırma tabanı zayıf |

### Cleveland'ın sürekli değişkenleri

| | Ortalama | Std. sapma | En küçük | Medyan | En büyük |
|---|---|---|---|---|---|
| Yaş (yıl) | 54,4 | 9,0 | 29 | 56 | 77 |
| Tansiyon (mmHg) | 131,7 | 17,6 | 94 | 130 | 200 |
| Kolesterol (mg/dl) | 246,7 | 51,8 | 126 | 241 | 564 |
| En yüksek kalp hızı (atım/dk) | 149,6 | 22,9 | 71 | 153 | 202 |
| oldpeak (mm) | 1,04 | 1,16 | 0 | 0,8 | 6,2 |

Hastalık oranı kod 4'te (tipik anjina, bkz. 6.2) %72,9, diğer kodlarda %18–30. Tam çıktı: [stage2_eda_output.txt](../analysis/stage2_eda_output.txt).

### Türkiye verisi

| Kaynak | Neden kullanılmadı |
|---|---|
| TEKHARF / TARF ([Sayılı ve ark. 2026](https://doi.org/10.1515/med-2026-1504)) | Veri yalnızca istek üzerine veriliyor; efor testi değişkenleri yok |
| TURK-HF ([Kocabaş ve ark. 2026](https://doi.org/10.1002/clc.70353)) | Yalnızca kalp yetmezliği tanılı hastalar; karşılaştırma grubu yok |
| WHO STEPS, TÜİK Sağlık Araştırması | Hedef kalp hastalığı değil ya da klinik ölçüm yok; ham veriye açık erişim bulunamadı |

**Karar (14 Aralık 2026):** Hocanın isteğiyle veri Cleveland olarak kalıyor ve Türkiye konusu makaleye girmiyor. Bu tablo yalnızca kayıt için duruyor.

## Ek C. Üyelik fonksiyonu parametreleri ve kaynakları

**Parametreler** (`FINAL_MF`, MATLAB [a b c d] gösterimi; ±1000 açık omuz demektir):

| Değişken | Küme | Tür | Parametreler |
|---|---|---|---|
| Yaş (yıl) | Genç | trapmf | [−1000 −1000 45 55] |
| | Orta | trapmf | [45 55 65 75] |
| | İleri | trapmf | [65 75 1000 1000] |
| HR% | Düşük | trapmf | [−1000 −1000 65 75] |
| | Azalmış | trapmf | [65 75 80 90] |
| | Yeterli | trapmf | [80 90 1000 1000] |
| oldpeak (mm) | Normal | trapmf | [−1000 −1000 0,5 1,5] |
| | Sınırda | trimf | [0,5 1,5 2,5] |
| | Belirgin | trapmf | [1,5 2,5 1000 1000] |
| cp_asym, exang | 0 | trapmf | [−1 −0,5 0,4 0,6] |
| | 1 | trapmf | [0,4 0,6 1,5 2] |
| Çıktı (0–100) | Düşük | trapmf | [0 0 20 50] |
| | Orta | trimf | [20 50 80] |
| | Yüksek | trapmf | [50 80 100 100] |

Model tanım aralıkları: yaş 25–80, HR% 40–130, oldpeak 0–6,5. Ulaşılabilir çıktı aralığı 18,31–81,69.

**Dayanaklar:**

| Parametre | Tür | Dayanak |
|---|---|---|
| Yaş 50 ve 70 | Kaynaklı yaş grubu sınırı | ESC 2021 önleme kılavuzu, Tablo 5 (< 50 / 50–69 / ≥ 70). **Klinik risk eşiği değil** |
| HR% 85 | Kaynaklı, koşullu | Lauer 1999, kronotropik yetersizlik. Kaynak 220 − yaş kullanıyor; Tanaka ölçeğindeki 85 **eşdeğer değil**. Örnek: 60 yaş, 136 atım/dk, 220 − yaş ile %85,0, Tanaka ile %81,9 |
| HR% 70 | Operasyonel | Klinik eşik olarak sunulmaz |
| oldpeak 1 ve 2 mm | Kaynaklı, koşullu | 1 mm: yatay ya da aşağı eğimli ST çökmesinde pozitif test sınırı (Fletcher 2013; Gibbons 2002). 2 mm: üstü "belirgin" (Fletcher) ya da "aşırı" (Gibbons) çökme. İki kaynak da ölçümü J noktasından 60–80 ms sonra ve eğime bağlı tanımlıyor. Parametre değişmedi |
| Geçiş yarı genişlikleri (5 yıl, 5 puan, 0,5 mm) | Operasyonel | Kaynak yok |
| Çıktı kümeleri, 35 ve 65; kural etiketi sınırları 0,35 ve 0,65 | Operasyonel | Klinik sınır değil |

**oldpeak sınırlılığı:** Pozitif egzersiz EKG'si tanımı ST segmentinin eğimine de bağlı, modelde ise eğim (slope) girdisi yok. 1 mm kesişimi pozitif EKG tanısı gibi yorumlanmaz.

## Ek D. Makalenin yöntem bölümü: İngilizce taslak

13 Aralık 2026 tarihli taslak, aynen aktarıldı. Sonuç içermez. Köşeli parantezdeki yer doğrulama bekliyor. 5.7 sonuçlarına göre güncellenecek.

### 3. Materials and Methods

#### 3.1 Study design
We developed an interpretable Mamdani fuzzy inference system (FIS) that assigns a relative heart disease risk score from five non-invasive, pre-angiography variables. We compared it with an adaptive neuro-fuzzy inference system (ANFIS) and logistic regression under identical conditions. Internal performance was estimated by repeated nested cross-validation, and transportability was examined in an independent dataset. The system is an academic prototype. Its output is neither a probability nor a diagnosis.

#### 3.2 Data
The development data were the processed Cleveland records of the UCI Heart Disease repository (Janosi et al., 1989; Detrano et al., 1989), comprising 303 patients. The outcome was angiographic disease status, dichotomised as absent (num = 0; n = 164) or present (num > 0; n = 139). The repository documentation defines disease as more than 50% diameter narrowing. None of the five model inputs had missing values.

The processed Hungarian dataset (294 records) was reserved for external evaluation. One record with missing inputs was excluded, leaving 293 records. Two records had identical values for all 13 features. Both were retained in the main analysis, and one was removed in a sensitivity analysis (n = 292). The Hungarian data were not used for model development, hyperparameter selection or threshold selection.

#### 3.3 Input variables
The inputs were age (years); chest pain type, coded 1 for asymptomatic and 0 for all other types; the percentage of age-predicted maximum heart rate achieved (HR%); exercise-induced ST depression relative to rest (oldpeak, mm); and exercise-induced angina (0/1). HR% was calculated with the equation of Tanaka et al. (2001):

HR% = 100 × (maximum heart rate achieved) / (208 − 0.7 × age).

One validation rule was applied before all models. Binary inputs had to equal 0 or 1, and continuous inputs had to be finite and within [−1000, 1000]. This wide limit is a technical safeguard, not a clinical range. Values were never clipped or imputed.

#### 3.4 Membership functions
Each continuous input was described by three fuzzy sets whose memberships sum to one at every point (Table X). The outermost sets extend well beyond the operating ranges (age 25–80 years, HR% 40–130, oldpeak 0–6.5 mm), so that an out-of-range value receives the same memberships as the nearest range limit. Binary inputs were represented by crisp sets.

**Table X.** Crossover points and transition half-widths of the input membership functions.

| Input | Fuzzy sets | Crossovers | Half-width | Basis of the crossovers |
|---|---|---|---|---|
| Age (years) | Young / Middle / Older | 50, 70 | 5 | Age-group boundaries in the 2021 ESC prevention guideline (Visseren et al., 2021); not risk thresholds |
| HR% | Low / Reduced / Adequate | 70, 85 | 5 | 85: chronotropic impairment criterion (Lauer et al., 1999); 70: operational |
| Oldpeak (mm) | Normal / Borderline / Marked | 1, 2 | 0.5 | Operational [source text to be verified] |

All half-widths were operational choices. The 85% criterion was originally defined with the 220 − age equation. Because we used the Tanaka equation, our crossover is not equivalent to the original criterion, and a sensitivity analysis used 220 − age.

#### 3.5 Fuzzy inference system
The FIS had five inputs, one output and 108 rules (3 × 2 × 3 × 3 × 2). It used the minimum operator for conjunction and implication, maximum aggregation and centroid defuzzification (Mamdani & Assilian, 1975). The output universe was 0–100, with the sets Low [0 0 20 50], Medium [20 50 80] and High [50 80 100 100]. Adjacent output sets intersect at 35 and 65, which served as operational category limits. Because of centroid defuzzification, attainable scores span a narrower range than 0–100 (18.3–81.7).

#### 3.6 Data-driven rule base with order constraints
Rule consequents were estimated from the training data only. For rule *r*, let *S_r* be the sum of the firing strengths of all training records and *Y_r* the corresponding sum over diseased records. The smoothed disease proportion was

p̃_r = (Y_r + m·p₀) / (S_r + m),

where *p₀* is the disease prevalence in the training set and *m* controls shrinkage towards it. Because neighbouring fuzzy sets overlap, *S_r* is a sum of soft weights, not a number of patients.

The final estimates p* minimised Σ_r (S_r + m)(q_r − p̃_r)² subject to order constraints: estimated risk could not decrease with higher age, higher ST depression or the presence of exercise-induced angina, nor with lower HR%. No constraint was imposed on chest pain type. This gave 270 constraints between neighbouring rules. The problem is equivalent to order-constrained least squares with a quadratic penalty of strength *m* towards *p₀*, and it has a unique solution.

The problem was solved through its non-negative least squares dual. Every solution was certified by the Karush–Kuhn–Tucker conditions (residual ≤ 10⁻⁸). When the certificate was not met, an exact recursive partitioning algorithm was used, similar in principle to that of Luss et al. (2012).

Rules were labelled Low (p* < 0.35), Medium (0.35–0.65) or High (p* > 0.65) using unrounded values. Estimates within 10⁻⁶ of a threshold were flagged.

The constraints guarantee that the rule labels are ordered. They do not guarantee a strictly monotone output score, because monotonicity also depends on the fuzzy operators and on the rule base (Van Broekhoven & De Baets, 2009). We therefore quantified departures from monotonicity in the final model and examined product operators in a sensitivity analysis (Section 3.12).

#### 3.7 Comparison models
The ANFIS (Jang, 1993) was a zero-order Sugeno system with two membership functions per input and 32 rules. Continuous inputs used generalised bell functions, and binary inputs used trapezoidal functions, whose parameters did not change during training in our synthetic checks. It was trained with the hybrid algorithm of the MATLAB Fuzzy Logic Toolbox, and its output was used as returned. In a prespecified numerical check on synthetic data, the trained constants deviated from the exact least-squares solution by more than the prespecified limit in 6 of 10 cases (by up to 6.8 points on the 0–100 scale). We did not change the limit and report the check as failed. The deviations were numerically consistent with least squares shrunk towards zero with a penalty of 10⁻⁶. ANFIS outputs are unbounded and, in synthetic data, were unstable for individual records where few training records determined the rules. They were therefore used only for discrimination and classification measures and are not presented as individual risk scores, probabilities or clinical risk levels. Logistic regression used the same five inputs without regularisation and was evaluated under the same nested cross-validation protocol.

A 108-rule ANFIS matching the granularity of the Mamdani system was considered but excluded before any of the compared models was evaluated, for three related reasons. First, its consequent parameters are not identifiable from these data: with crisp binary inputs, they separate into four blocks of 27, and the least-squares solution is not unique when a block contains fewer records than parameters. Second, the data support is insufficient: only 19 of the 303 Cleveland records combined non-asymptomatic chest pain with exercise-induced angina. Third, the estimation was numerically unstable in synthetic datasets of comparable size, with rank-deficient design matrices and very large condition numbers. The predictive performance of this structure on the real data was not evaluated, and we make no claim about it. This is a methodological limitation of the comparison: the ANFIS partitions the continuous inputs more coarsely than the Mamdani system, so the two models differ in granularity as well as in how they learn.

#### 3.8 Nested cross-validation
We used 10 repetitions of stratified five-fold outer cross-validation, with stratified five-fold inner cross-validation in each outer training set. All models used the same stored splits. The inner loop selected *m* ∈ {0.5, 2} for the Mamdani system and the maximum number of epochs ∈ {10, 50} for ANFIS, based on the mean area under the receiver operating characteristic curve (AUC) across inner folds. The prespecified defaults (*m* = 2; 10 epochs) were replaced only if the alternative improved the mean AUC by at least 0.005. Decision thresholds maximised the Youden index (Youden, 1950) on pooled inner validation scores. The selected configuration was then refitted on the full outer training set and applied once to the outer test fold.

Nested cross-validation separates hyperparameter selection from performance estimation (Varma & Simon, 2006). It estimates the performance of the modelling procedure, not of the final fitted model. The final model was obtained by applying the same selection procedure to all 303 records.

#### 3.9 Performance measures
The primary measure was the mean AUC over the 50 outer test folds, with tied scores counted as one half. Scores of all models were expressed on a 0–100 scale and rounded to nine decimals before the AUC was computed and thresholds were selected, so that floating-point error did not break true ties. Accuracy, sensitivity, specificity, precision and F1-score were secondary. Precision was reported as undefined for folds without positive predictions, and the number of such folds is given. We present two confusion matrices: the average over the 10 repetitions (303 patients) and the total over all outer-fold predictions (3030 predictions, each patient counted 10 times). We report standard deviations and 2.5th–97.5th percentiles across folds. These are not confidence intervals, because folds share training records. Models were compared by paired differences in AUC on identical folds and, where a test was reported, by the corrected resampled *t*-test (Nadeau & Bengio, 2003), which is approximate for repeated *k*-fold designs. ANFIS outputs were not clipped when computing AUC or thresholds. Calibration was not compared, because the Mamdani score is not a probability.

#### 3.10 External evaluation
The frozen final models and thresholds were applied once to the Hungarian records. AUCs were compared with the test for correlated curves of DeLong et al. (1988). No Hungarian value lay outside the operating ranges, so no clipping was needed. Following Debray et al. (2015), we first compared case mix between the datasets and then interpreted performance in that light. We also report the proportion of Hungarian records whose strongest-firing rule had low support in the Cleveland data (*S_r* < 3). If several rules shared the highest firing strength, all of them were examined, and the record was counted as low-support if at least one had low support. The analysis is a test of transportability, not a clinical validation.

#### 3.11 Design-level information leakage
Exploratory analyses that included the outcome, such as disease rates by input category and univariable AUCs, were performed on all 303 Cleveland records before the evaluation protocol was fixed. They informed the choice of inputs, the binary coding of chest pain and the heart rate equation. Disease rates had also been tabulated in HR% and oldpeak bands that coincide with the final crossover points. The candidate values of *m* were fixed using synthetic data only, before any rule table was generated from the Cleveland data. Nested cross-validation does not remove this source of optimism, and the Cleveland results should be read accordingly.

#### 3.12 Sensitivity analyses and software
Sensitivity analyses used four chest pain categories, the 220 − age equation, a rule base without order constraints and the Hungarian data without the duplicated record. A further analysis replaced the minimum with the product for conjunction and implication, using the same folds and the same rule tables. Because those tables had been built with minimum-based weights, this analysis isolates the effect of the inference operators and does not represent a system built entirely on the product operator. The main model was fixed regardless of its outcome. We also prespecified an analysis of the sensitivity of the ANFIS to its starting values: the nested procedure was repeated with 20 stored sets of starting membership functions (widths and centres perturbed by up to 10%), and changes in AUC, decision thresholds, predicted classes and scores are reported for all of them. No starting set was selected on the basis of its results. The fuzzy models were implemented in MATLAB R2026b (Update 3) with the Fuzzy Logic Toolbox 26.2. Data preparation, rule generation, logistic regression and all performance calculations used Python 3.11 with scikit-learn 1.9.1 and SciPy 1.17.1.

## Ek E. Kaynakça ve doğrulama durumu

**İçeriği okunanlar** (tam metin, ilgili bölüm ya da özet):

| Kaynak | Konu |
|---|---|
| Albert & Anderson 1984, Biometrika 71(1):1–10, [doi](https://doi.org/10.1093/biomet/71.1.1) | Lojistik regresyonda ayrışma |
| Bates ve ark. 2023, JASA 119(546):1434–1445, [doi](https://doi.org/10.1080/01621459.2023.2197686) | Çapraz doğrulamada varyans |
| Bouckaert & Frank 2004, LNCS 3–12, [doi](https://doi.org/10.1007/978-3-540-24775-3_3) | Tekrarlı k-katlı CV'de düzeltilmiş test; formül projedekiyle aynı |
| Brubaker & Kitzman 2011, Circulation 123(9):1010–1020, [doi](https://doi.org/10.1161/CIRCULATIONAHA.110.940577) | Kronotropik yetersizlik |
| Debray ve ark. 2015, J Clin Epidemiol 68(3):279–289, [doi](https://doi.org/10.1016/j.jclinepi.2014.06.018) | Dış doğrulamanın yorumu |
| Diamond & Forrester 1979, NEJM 300(24):1350–1358, [doi](https://doi.org/10.1056/NEJM197906143002402) | Test öncesi olasılık |
| Expert Panel (ATP III) 2001, JAMA 285(19):2486–2497, [doi](https://doi.org/10.1001/jama.285.19.2486) | Kolesterol, yaş |
| Fletcher ve ark. 2013, Circulation 128(8):873–934, [doi](https://doi.org/10.1161/CIR.0b013e31829b5b44) | oldpeak 1 ve 2 mm (s. 10, 12, 13) |
| Genders ve ark. 2011, EHJ 32(11):1316–1330, [doi](https://doi.org/10.1093/eurheartj/ehr014) | Test öncesi olasılık |
| Gibbons ve ark. 2002, ACC/AHA egzersiz testi kılavuzu, tam metin sürümü (s. 6, 8, 13); dergideki özet sürümü Circulation 106(14):1883–1892, [doi](https://doi.org/10.1161/01.CIR.0000034670.06526.15) | oldpeak 1 ve 2 mm |
| Hanley & McNeil 1982, Radiology 143(1):29–36, [doi](https://doi.org/10.1148/radiology.143.1.7063747) | AUC'nin anlamı |
| Hussain 2026, Zenodo (ön baskı), [doi](https://doi.org/10.5281/zenodo.23841455) | UCI kalp verisinde tekrar, sızıntı, hastaneler arası test |
| Khan ve ark. 2005, Am J Cardiol 96(9):1328–1333, [doi](https://doi.org/10.1016/j.amjcard.2005.06.082) | Kronotropik yetersizlik |
| Knuuti ve ark. 2020, EHJ 41(3):407–477, [doi](https://doi.org/10.1093/eurheartj/ehz425) | ESC 2019 kronik koroner sendrom |
| Lauer ve ark. 1999, JAMA 281(6):524, [doi](https://doi.org/10.1001/jama.281.6.524) | HR% 85 |
| Luss ve ark. 2012, Ann Appl Stat 6(1):253–283, [doi](https://doi.org/10.1214/11-AOAS504) | İzotonik regresyon |
| Mark ve ark. 1991, NEJM 325(12):849–853, [doi](https://doi.org/10.1056/NEJM199109193251204) | Duke skoru, egzersiz anjinası |
| Nadeau & Bengio 2003, Mach Learn 52(3):239–281, [doi](https://doi.org/10.1023/A:1024068626366) | Düzeltilmiş t-testi |
| Pattabhi 2026, arXiv (ön baskı), [doi](https://doi.org/10.48550/arXiv.2611.33248) | Göğüs ağrısı kodlarının ters belgelenmesi |
| Tanaka ve ark. 2001, JACC 37(1):153–156, [doi](https://doi.org/10.1016/S0735-1097(00)01054-8) | En yüksek kalp hızı formülü |
| Van Broekhoven & De Baets 2009, IEEE Trans Fuzzy Syst 17(5):1157–1174, [doi](https://doi.org/10.1109/TFUZZ.2009.2023328) | Monotonluk |
| Varma & Simon 2006, BMC Bioinformatics 7:91, [doi](https://doi.org/10.1186/1471-2105-7-91) | Nested çapraz doğrulama |
| Vergouwe ve ark. 2010, Am J Epidemiol 172(8):971–980, [doi](https://doi.org/10.1093/aje/kwq223) | Hasta profilinin etkisi |
| Visseren ve ark. 2021, EHJ 42(34):3227–3337, [doi](https://doi.org/10.1093/eurheartj/ehab484) | Yaş grupları |
| Janosi ve ark. 1989, UCI Heart Disease, [doi](https://doi.org/10.24432/C52P4X) | Veri kümesi |

**Yalnızca özeti ya da künyesi görülenler** (tam metin açık erişimde bulunamadı; içeriğine dayanan ayrıntılı bir iddia yazılmadan önce ilgili bölüm okunmalı):

| Kaynak | Konu |
|---|---|
| Breiman 2001, Mach Learn 45(1):5–32, [doi](https://doi.org/10.1023/A:1010933404324) | Random Forest, karıştırarak girdi önemi |
| Cortes & Vapnik 1995, Mach Learn 20(3):273–297, [doi](https://doi.org/10.1007/BF00994018) | SVM |
| DeLong ve ark. 1988, Biometrics 44(3):837–845, [doi](https://doi.org/10.2307/2531595) | İlişkili ROC eğrileri |
| Detrano ve ark. 1989, Am J Cardiol 64(5):304–310, [doi](https://doi.org/10.1016/0002-9149(89)90524-9) | Cleveland verisi |
| Friedman 2001, Ann Stat 29(5):1189–1232, [doi](https://doi.org/10.1214/aos/1013203451) | Gradient boosting |
| Gacto ve ark. 2011, Inf Sci 181(20):4340–4360, [doi](https://doi.org/10.1016/j.ins.2011.02.021) | Yorumlanabilirlik |
| Holm 1979, Scand J Stat 6(2):65–70 (DOI yok; sayı numarası doğrulanmalı) | Çoklu karşılaştırma düzeltmesi |
| Jang 1993, IEEE Trans Syst Man Cybern 23(3):665–685, [doi](https://doi.org/10.1109/21.256541) | ANFIS |
| Mamdani & Assilian 1975, Int J Man-Mach Stud 7(1):1–13, [doi](https://doi.org/10.1016/S0020-7373(75)80002-2) | Mamdani çıkarımı |
| Mencar & Fanelli 2008, Inf Sci 178(24):4585–4618, [doi](https://doi.org/10.1016/j.ins.2008.08.015) | Yorumlanabilirlik |
| Miller 1956, Psychol Rev 63(2):81–97, [doi](https://doi.org/10.1037/h0043158) | Küme sayısı |
| Ruspini 1969, Inf Control 15(1):22–32, [doi](https://doi.org/10.1016/S0019-9958(69)90591-9) | Bulanık bölümleme |
| Strobl ve ark. 2008, BMC Bioinformatics 9:307, [doi](https://doi.org/10.1186/1471-2105-9-307) | İlişkili girdilerde önem ölçüsü |
| Vrints ve ark. 2024, EHJ 45(36):3415–3537, [doi](https://doi.org/10.1093/eurheartj/ehae177) | ESC 2024 kronik koroner sendrom |
| Youden 1950, Cancer 3(1):32–35, [doi](https://doi.org/10.1002/1097-0142(1950)3:1%3C32::AID-CNCR2820030106%3E3.0.CO;2-3) | Eşik seçimi |

Literatür tablosundaki çalışmaların durumu Ek A'da. MathWorks belgeleri: [tunefis](https://www.mathworks.com/help/fuzzy/tunefis.html), [evalfis](https://www.mathworks.com/help/fuzzy/mamfis.evalfis.html), [mamfis](https://www.mathworks.com/help/fuzzy/mamfis.html), [ruleview](https://www.mathworks.com/help/fuzzy/ruleview.html).
