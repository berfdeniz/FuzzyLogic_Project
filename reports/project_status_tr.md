# Proje Özeti: Yapılanlar, Plan ve Sonraki Adımlar

**Proje:** Heart Disease Risk Assessment Using Fuzzy Logic
**Güncelleme:** 14 Aralık 2026
**Şu anki yer:** Aşama 5.7, Paket 3 tamamlandı. Sırada makale şekilleri ve Paket 4 var.

Bu belge aşama raporlarının yerini alır. Bağlayıcı kayıtlar ayrı dosyalarda durur (Bölüm 8); bu belge ile onlar çelişirse **bağlayıcı kayıt geçerlidir.**

| Bölüm | İçerik |
|---|---|
| 1 | Aşamaların durumu |
| 2 | Çalışmanın tanımı |
| 3 | Yapılanlar, aşama aşama |
| 4 | Sonuçlar |
| 5 | Değişmeyecek kararlar |
| 6 | Plan: kalan işler, sıra ve takvim |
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
| 1 | Literatür taraması | ✅ Yapıldı; bazı makaleler tam metinden doğrulanamadı (Ek A) | 5 Aralık |
| 2 | Veri kümesi araştırması ve tanımlayıcı analiz | ✅ | 5 Aralık |
| 3 | Metodoloji | ✅ Son hali 13 Aralık | 5–13 Aralık |
| 4 | Fold planı, üyelik fonksiyonları, kural tabloları | ✅ | 5–6 Aralık |
| 5.1–5.2 | Python değerlendirme altyapısı, MATLAB kontrol scriptleri | ✅ | 13 Aralık |
| 5.3 | MATLAB kontrolleri | ⚠️ K19 başarısız (6 FAIL), kayıtta kalıyor | 13 Aralık |
| 5.4 | Ayarların dondurulması | ✅ | 13 Aralık |
| 5.5 | İç çapraz doğrulama, seçimlerin kilitlenmesi | ✅ | 13 Aralık |
| 5.6 | Dış test: **ana sonuç** | ✅ | 13 Aralık |
| 5.7 | Tanılar ve duyarlılık analizleri | 🔄 Paket 1, 2, 3 bitti; 4, 5, 6 kaldı | 13 Aralık – |
| Sonra | MATLAB ekran görüntüleri, Macaristan dış testi, makale | ⏳ Başlamadı | — |

---

## 2. Çalışmanın tanımı

**Soru:** İnvaziv olmayan, anjiyografi öncesi beş bilgiyle kalp hastalığı riski, kuralları okunabilen bir bulanık sistemle değerlendirilebilir mi? Bu sistem, aynı koşullarda ANFIS ve lojistik regresyona göre nasıl ayırt ediyor?

| Konu | Karar |
|---|---|
| Veri | UCI Cleveland, 303 kayıt (164 hastalık yok, 139 var). Girdilerde eksik değer yok |
| Hedef | Anjiyografide çap daralması (num > 0). Gelecekteki risk değil, o andaki hastalık durumu |
| Girdiler | Yaş; göğüs ağrısı asemptomatik mi (cp_asym); HR% = 100 × thalach / (208 − 0,7 × yaş); oldpeak; egzersiz anjinası (exang) |
| Dışarıda bırakılan | ca ve thal, çünkü ileri tetkik sonuçları. Kolesterol ve tansiyon bu veride zayıf ayırt ediyor |
| **Ana model** | **Mamdani: 5 girdi, 1 çıktı (0–100), 108 kural**, min / min / max / centroid |
| Karşılaştırma | ANFIS (32 kural, MATLAB `tunefis`) ve cezasız lojistik regresyon (Python) |
| Değerlendirme | 10 tekrar × 5 dış kat, her birinde 5 iç kat. Ana ölçüt: 50 dış katın ortalama AUC'si |
| Dış veri | UCI Macaristan, 293 kullanılabilir kayıt. Yalnızca en sonda, taşınabilirlik testi için |

**Mamdani üyelik fonksiyonları:**

| Değişken | Kümeler | Kesişimler |
|---|---|---|
| Yaş | Genç / Orta / İleri | 50, 70 |
| HR% | Düşük / Azalmış / Yeterli | 70, 85 |
| oldpeak (mm) | Normal / Sınırda / Belirgin | 1, 2 |
| cp_asym, exang | 0 / 1 (keskin) | — |
| Çıktı | Düşük / Orta / Yüksek | 35, 65 |

Kaynağı olanlar: yaş 50 ve 70 (ESC 2021 yaş grupları, risk eşiği değil) ve HR% 85 (Lauer 1999, ama kaynak 220 − yaş kullanıyor). Diğerleri ve bütün geçiş genişlikleri operasyoneldir. Ayrıntı: Ek C.

Çalışma akademik bir prototiptir. Çıktısı tanı ya da olasılık değildir.

---

## 3. Yapılanlar

### Aşama 1: Literatür
- 11 bulanık mantık çalışması karşılaştırıldı (Ek A).
- **Bulunan boşluklar:** kuralların test edilen veriyle kurulması, yalnızca accuracy verilmesi, gerekçesiz üyelik sınırları, binlerce kurallı ya da yayımlanmamış kural tabanları, "risk" ile "tanı"nın karıştırılması, aynı koşullarda Mamdani–ANFIS karşılaştırmasının azlığı.
- **Katkımız:** yeni bir sistem iddiası değil, bu boşlukları kapatan şeffaf ve tekrarlanabilir bir değerlendirme.

### Aşama 2: Veri
- Aday veri kümeleri karşılaştırıldı ve Cleveland ana veri olarak seçildi (Ek B).
- En güçlü belirteçler: cp, exang, oldpeak, en yüksek kalp hızı. Kolesterol ve tansiyon zayıf (AUC yaklaşık 0,57), açlık şekeri ilişkisiz (p = 0,78).
- Türkiye'den açık erişimli bir hasta verisi bulunamadı. Türkiye yalnızca giriş ve tartışma bölümlerinde yer alacak.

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

### Aşama 5.6: Dış test
- 50 dış kat, kilitli seçimlerle bir kez puanlandı. Sonuçlar Bölüm 4.1'de.

### Aşama 5.7: Tanılar ve duyarlılık analizleri

| Paket | Analiz | Durum |
|---|---|---|
| 1 | A: kat tanıları. B: ana modelin monotonluğu | ✅ Commit `7719dac` |
| 2 | C: çarpım operatörü | ✅ Commit `81055c0` |
| 3 | D: 20 ANFIS başlangıcı | ✅ |
| 4 | E: yön kısıtları kapalı. F: HR% için 220 − yaş | ⏳ |
| 5 | G: cp dört kategori, 216 kural | ⏳ |
| 6 | Birleşik 5.7 raporu | ⏳ |

**Paket 3'teki kesinti:** İlk gerçek çalıştırma (14 Aralık), bütün eğitim ve puanlamalar bittikten sonra karşılaştırma adımında durdu. Neden bir kod hatasıydı: "birbirine 1e-8'den yakın skorlar" kontrolü her başlangıç ve kat için ayrı değil, 60.600 skorun hepsine birden uygulanmıştı. Hiçbir ölçüt hesaplanmamıştı. Hata düzeltildi, sentetik testler yeniden geçti ve onayla bütün çalışma baştan yapıldı. **Dış katlar bu yüzden ikinci kez puanlandı.** Yeni skorlar ilkiyle bayt düzeyinde aynı. İlk çalıştırmanın dosyaları kanıt olarak `results/stage5_7/package3_stopped_run/` klasöründe, özeti [package3_stopped_run_record.txt](../results/stage5_7/package3_stopped_run_record.txt) dosyasında.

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
- Hiçbir AUC farkı için istatistiksel anlamlılık gösterilemedi. Bu, modellerin eşdeğer olduğunu kanıtlamaz.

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

### 4.5 ANFIS skorları
Dış testte skorların %13,7'si (414 / 3.030) 0–100 dışında. Skorlar kırpılmaz; klinik risk puanı, olasılık ya da kişisel risk seviyesi olarak yorumlanmaz.

---

## 5. Değişmeyecek kararlar

1. 5.6 ana sonuçtur. Dış test sonuçları hiçbir parametreyi, eşiği ya da seçimi değiştirmek için kullanılamaz.
2. Dondurulmuş ayarlar, 306 bölmelik fold planı ve 612 kural tablosu korunur.
3. K19'un 6 FAIL sonucu gizlenmez ve yeniden tanımlanmaz.
4. m adayları {0,5, 2}. Yuvarlama 9 ondalık, durdurma sınırı 1e-8.
5. 5.7'de p değeri hesaplanmaz. Hiçbir varyant ya da başlangıç performansına göre seçilmez; hepsi raporlanır.
6. Her duyarlılık analizi dış katları bir kez puanlar. Yarım kalan çalışmanın skorları kullanılmaz; yeniden çalıştırma raporda yazılır.
7. Macaristan verisi geliştirme ya da ayar için kullanılmaz.
8. Adım adım onay 14 Aralık 2026'ya kadar uygulandı. O gün kalan analizler, commit ve birleştirme için toplu yetki verildi; makale yazımından önce durulur. Yukarıdaki yöntem kuralları değişmedi.

**Hemen durdurulan durumlar:** hash uyuşmazlığı, MATLAB uyarısı ya da hatası, NaN/Inf, hiç kural ateşlenmemesi, MATLAB–Python farkının 1e-6'yı aşması, yakınsamayan lojistik regresyon, yuvarlama durdurma kuralı.

---

## 6. Plan

### 6.1 Kalan işler ve önerilen sıra

| Sıra | İş | MATLAB | Çıktı |
|---|---|---|---|
| 2 | **M6 ve makale şekilleri:** 108 kuralın uygulamada gözle kontrolü; gerçek son modelin ekran görüntüleri | **Gerekli** | Şekiller, M6 sonucu |
| 3 | **Paket 4, E:** yön kısıtları kapalı Mamdani (500 iç + 50 dış puanlama) | **Gerekli** | Kısıtların etkisi |
| 4 | **Paket 4, F:** HR% için 220 − yaş, üç model (600 tablo, 550 ANFIS ve 300 LR eğitimi) | **Gerekli** | Formül seçiminin etkisi |
| 5 | **Paket 5, G:** cp dört kategori, 216 kurallı Mamdani (600 tablo; yeni kod) | **Gerekli** | cp'yi ikiye indirmenin etkisi |
| 6 | **Paket 6:** birleşik 5.7 raporu | — | Rapor |
| 7 | **Son modeller ve Macaristan dış testi** | **Gerekli** | Taşınabilirlik sonucu |
| 8 | Literatür eksiklerinin tamamlanması | — | Doğrulanmış kaynaklar |
| 9 | Makalenin yazılması (İngilizce) | — | Taslak, son metin |

**Neden ekran görüntüleri önce:** MATLAB deneme lisansı 12 Ocak 2027'de bitiyor. Görüntüler diğer analizlere bağlı değil ve sona kalırsa en kolay kaybedilecek iş bu.

### 6.2 MATLAB şekilleri
Depoda henüz gerçek modelden alınmış bir şekil yok. `matlab/results/mamdani_synthetic_check.fis` sentetik kurallar içerdiği için kullanılamaz. Gerçek son model (m = 2, 303 kayıt) için ayrı bir `.fis` dosyası üretilecek.

| Şekil | Yer |
|---|---|
| Sistem yapısı: 5 girdi, 1 çıktı (Şekil 3) | Fuzzy Logic Designer |
| Her girdi ve çıktı için üyelik fonksiyonları | Membership Function Editor |
| Kural listesi | Rule Editor |
| Kural çıkarımı (Şekil 5) | "Rule Inference" görünümü; R2026b'de eski Rule Viewer penceresi yok |
| Yüzey grafiği | Surface Viewer |

### 6.3 Macaristan dış testi
- **Önce eksik olan adım:** 303 kaydın tamamıyla son ANFIS ve lojistik regresyon modellerinin eğitilmesi. 5.6'da yalnızca 50 dış kat eğitildi. Mamdani'nin son kural tablosu hazır.
- 293 kayıt, dondurulmuş modeller ve eşiklerle **bir kez** puanlanır. Tekrarlanan bir kayıt çıkarılarak duyarlılık analizi yapılır (292).
- Önce hasta profilleri karşılaştırılır, sonra performans verilir. Düşük destekli kurallara düşen kayıtların oranı ayrıca raporlanır.
- Sonuç klinik geçerlilik kanıtı değildir.

### 6.4 Makale

| Bölüm | Durum |
|---|---|
| Yöntem (Materials and Methods) | İngilizce taslak var (Ek D). 5.7'deki gelişmelere göre güncellenecek |
| Giriş, literatür | Malzeme Ek A'da; yazılmadı |
| Sonuçlar, tartışma, sınırlılıklar | 5.7 ve dış test bitince |
| Özet ve sonuç | En son; bütün sonuçlar kesinleşmeden yazılmaz |

**Literatürde tamamlanacaklar** (çoğu için kütüphane erişimi gerekiyor):
- oldpeak 1 ve 2 mm için Fletcher 2013 (doi:10.1161/CIR.0b013e31829b5b44) ya da Gibbons 2002 (doi:10.1161/01.CIR.0000034670.06526.15) tam metni. Bulunamazsa "operational breakpoints" yazılır.
- Yalnızca künyesi doğrulanan kaynakların ilgili bölümleri (Ek E).
- Ek A'da 🟡 ve ⚠️ işaretli çalışmalar. Doğrulanamayan sayı makaleye girmez.
- Önceki öğrencinin yarım projesi gelirse incelenecek; henüz elimizde değil.

### 6.5 Takvim

Teslim 21 Aralık 2026 haftasında. Analizler ve şekiller art arda tamamlanır; makale yazımı ayrı bir adımdır. MATLAB deneme lisansı 12 Ocak 2027'de bitiyor.

**Zaman yetmezse:** Önce ekran görüntüleri ve dış test korunur. Yapılmayan duyarlılık analizi makalede nedeniyle yazılır.

---

## 7. Makalede açıkça yazılacaklar

1. **Hedef tanıdır, gelecekteki risk değil.** Cleveland hastaları anjiyografiye sevk edilmiş kişilerdir; genel nüfusu temsil etmez. "Asemptomatik" grubun en riskli çıkması bununla ilişkili olabilir.
2. **Monotonluk garanti değil** (4.2). "Risk faktörü arttıkça skor hiç düşmez" yazılamaz.
3. **K19 başarısız** ve ANFIS buna rağmen, açıkça belirtilerek karşılaştırmada kaldı.
4. **ANFIS skorları** kişisel risk olarak yorumlanmaz; başlangıca duyarlıdır.
5. **Anlamlı fark bulunmaması eşdeğerlik değildir.** p değerleri yaklaşıktır, katlar bağımsız değildir.
6. **Tasarım sızıntısı:** Girdiler, cp'nin ikiye indirilmesi ve HR% formülü 303 kaydın tamamına bakıldıktan sonra seçildi. Sonuçlar bir miktar iyimser olabilir.
7. **Kural desteği:** "Orta" etiketi orta risk ya da yetersiz veri anlamına gelebilir. İzotonik adım veri destekli hücreleri de değiştirdi.
8. **Çarpım operatörü** ayrı eğitilmiş bir model değildir.
9. **Paket 3'te dış katlar ikinci kez puanlandı** (kod hatası; skorlar aynı çıktı).
10. **Duyarlılık analizleri** aynı 303 kaydı kullanır; bağımsız doğrulama değildir.
11. **Türkiye:** Çalışma Türk hastalarda geliştirilmiş ya da doğrulanmış gibi sunulmaz.

---

## 8. Kayıtlar ve eski raporlar

**Bağlayıcı kayıtlar:**

| Kayıt | İçerik |
|---|---|
| [stage5_settings.json](../data/freeze/stage5_settings.json) | Dondurulmuş ayarlar ve 67 dosyanın hash'i |
| [5.7 protokolü](stage5_7_protocol_tr.md), sürüm 1.1 | 5.7'nin onaylı kuralları. Çalıştırma kodu bu dosyanın hash'ine bağlı. Durum satırındaki "Onay bekliyor" bu yüzden değiştirilmedi; protokol 13 Aralık'ta onaylandı |
| [selection_locked.json](../results/stage5_5/selection_locked.json) | 51 bloğun kilitli m, epoch ve eşikleri |
| [results/stage5_6/](../results/stage5_6/) | Ana sonuç; kat kat ölçütler `metrics_folds.csv` dosyasında |
| [results/stage5_7/](../results/stage5_7/) | Paket 1–3'ün sonuçları ve manifestleri |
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

## Ek A. Literatür karşılaştırması (Aşama 1, 5 Aralık 2026)

Doğrulama durumu o günkü taramaya aittir: ✅ tam metin okundu · 🟡 özet, yayıncı sayfası ya da ikincil kaynak · ⚠️ doğrulanamadı ya da kaynaklar çelişkili. "—": bilgi bulunamadı.

| Çalışma | Yöntem | Veri | Girdi → çıktı | Üyelik | Kural | Sonuç | Durum |
|---|---|---|---|---|---|---|---|
| [Adeli & Neshat 2010](https://www.iaeng.org/publication/IMECS2010/IMECS2010_pp134-139.pdf), IMECS | Mamdani | UCI (Cleveland, VA Long Beach) | 13 → 0–4 | — | — | Veritabanıyla yaklaşık %94 uyum | 🟡 |
| [Ali, Sadi & Goni 2024](https://doi.org/10.1371/journal.pone.0293112), PLOS ONE | Mamdani | Cleveland'dan 260 kombinasyon, 1 saha vakası | 7 → 0–10 risk | Üçgen, yamuk | 4.320, yayımlanmamış | Accuracy %98,08; bağımsız test yok | ✅ |
| [Abushariah ve ark. 2014](https://doi.org/10.4236/jsea.2014.712093), JSEA | ANFIS, YSA | Cleveland, 303 | 13 → var/yok | — | — | ANFIS: eğitim %100, **test %75,93**; YSA: test %87,04 | ✅ |
| [Muflikhah ve ark. 2013](https://doi.org/10.4236/jsea.2013.67046), JSEA | Sugeno, kümeleme | Endonezya hastane kayıtları; 30 test | 6 → risk sınıfı | Gauss | 2 | En iyi accuracy %76,67 | ✅ |
| [Anooj 2012](https://dblp1.uni-trier.de/rec/journals/jksucis/K12.html), J. King Saud Univ. | Ağırlıklı bulanık kurallar | UCI | → risk düzeyi | — | — | Accuracy, sensitivity, specificity raporlanmış | 🟡 |
| [Kasbe ve ark. 2022](https://doaj.org/article/0f0520608f7a4cb4bcc80782d0a03628) (FRBF) | Mamdani | Cleveland alt kümesi, 250 | 10 → risk | — | 554 | Accuracy %95,2; sensitivity %87,04 | ⚠️ |
| [Mathematics 14(19):3500, 2026](https://www.mdpi.com/2227-7390/14/19/3500) | Mamdani, sabit kurallar | Cleveland, 297 | 13 → hastalık sınıfı | — | 45 | Kuralların yazarlarca belirlenmesi sınırlılık sayılmış | 🟡 |
| [Villamil ve ark. 2023](https://doi.org/10.3390/computation11070147), Computation | Mamdani, genetik algoritma | — | 5 → 4 düzeyli risk | — | — | Doğrulanamadı | 🟡 |
| [Sugeno ve kümeleme, 2025](https://www.sciencedirect.com/science/article/pii/S2666521225000110) | Sugeno | UCI | — | — | — | Erişilemedi | ⚠️ |
| [Hibrit ANFIS, COMDEM](https://www.comdem.org/index.php/comdem/article/view/18676) | ANFIS | Cleveland | — | — | — | Accuracy %99,87 iddiası; olağan dışı yüksek | ⚠️ |
| [Casalino ve ark. 2021](https://dissem.in/p/142265523/balancing-accuracy-and-interpretability-through-neuro-fuzzy-models-for-cardiovascular-risk-assessment) | Nöro-bulanık | — | — | — | — | Yalnızca künye | 🟡 |

**Gözlemler:**
- Yüksek accuracy bildiren Mamdani çalışmalarının çoğunda bağımsız test kümesi görülmedi.
- Ayrı test kümesi kullanan ve tam metni okunan iki ANFIS/Sugeno çalışmasında test accuracy'si %76 dolayında.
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

Hastalık oranı asemptomatik göğüs ağrısında %72,9, diğer tiplerde %18–30. Tam çıktı: [stage2_eda_output.txt](../analysis/stage2_eda_output.txt).

### Türkiye verisi

| Kaynak | Neden kullanılmadı |
|---|---|
| TEKHARF / TARF ([Sayılı ve ark. 2026](https://doi.org/10.1515/med-2026-1504)) | Veri yalnızca istek üzerine veriliyor; efor testi değişkenleri yok |
| TURK-HF ([Kocabaş ve ark. 2026](https://doi.org/10.1002/clc.70353)) | Yalnızca kalp yetmezliği tanılı hastalar; karşılaştırma grubu yok |
| WHO STEPS, TÜİK Sağlık Araştırması | Hedef kalp hastalığı değil ya da klinik ölçüm yok; ham veriye açık erişim bulunamadı |

**Karar:** Türkiye bağlamı giriş ve tartışmada kaynaklarla işlenir; Türk hastalarda doğrulama gelecek çalışma olarak yazılır.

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
| oldpeak 1 ve 2 mm | Operasyonel | Fletcher 2013 ve Gibbons 2002'nin tam metni okunamadı; kaynaklı eşik olarak sunulmaz |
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
| Brubaker & Kitzman 2011, Circulation 123(9):1010–1020, [doi](https://doi.org/10.1161/CIRCULATIONAHA.110.940577) | Kronotropik yetersizlik |
| Debray ve ark. 2015, J Clin Epidemiol 68(3):279–289, [doi](https://doi.org/10.1016/j.jclinepi.2014.06.018) | Dış doğrulamanın yorumu |
| Diamond & Forrester 1979, NEJM 300(24):1350–1358, [doi](https://doi.org/10.1056/NEJM197906143002402) | Test öncesi olasılık |
| Expert Panel (ATP III) 2001, JAMA 285(19):2486–2497, [doi](https://doi.org/10.1001/jama.285.19.2486) | Kolesterol, yaş |
| Genders ve ark. 2011, EHJ 32(11):1316–1330, [doi](https://doi.org/10.1093/eurheartj/ehr014) | Test öncesi olasılık |
| Hanley & McNeil 1982, Radiology 143(1):29–36, [doi](https://doi.org/10.1148/radiology.143.1.7063747) | AUC'nin anlamı |
| Khan ve ark. 2005, Am J Cardiol 96(9):1328–1333, [doi](https://doi.org/10.1016/j.amjcard.2005.06.082) | Kronotropik yetersizlik |
| Knuuti ve ark. 2020, EHJ 41(3):407–477, [doi](https://doi.org/10.1093/eurheartj/ehz425) | ESC 2019 kronik koroner sendrom |
| Lauer ve ark. 1999, JAMA 281(6):524, [doi](https://doi.org/10.1001/jama.281.6.524) | HR% 85 |
| Luss ve ark. 2012, Ann Appl Stat 6(1):253–283, [doi](https://doi.org/10.1214/11-AOAS504) | İzotonik regresyon |
| Mark ve ark. 1991, NEJM 325(12):849–853, [doi](https://doi.org/10.1056/NEJM199109193251204) | Duke skoru, egzersiz anjinası |
| Nadeau & Bengio 2003, Mach Learn 52(3):239–281, [doi](https://doi.org/10.1023/A:1024068626366) | Düzeltilmiş t-testi |
| Tanaka ve ark. 2001, JACC 37(1):153–156, [doi](https://doi.org/10.1016/S0735-1097(00)01054-8) | En yüksek kalp hızı formülü |
| Van Broekhoven & De Baets 2009, IEEE Trans Fuzzy Syst 17(5):1157–1174, [doi](https://doi.org/10.1109/TFUZZ.2009.2023328) | Monotonluk |
| Varma & Simon 2006, BMC Bioinformatics 7:91, [doi](https://doi.org/10.1186/1471-2105-7-91) | Nested çapraz doğrulama |
| Vergouwe ve ark. 2010, Am J Epidemiol 172(8):971–980, [doi](https://doi.org/10.1093/aje/kwq223) | Hasta profilinin etkisi |
| Visseren ve ark. 2021, EHJ 42(34):3227–3337, [doi](https://doi.org/10.1093/eurheartj/ehab484) | Yaş grupları |
| Janosi ve ark. 1989, UCI Heart Disease, [doi](https://doi.org/10.24432/C52P4X) | Veri kümesi |

**Yalnızca künyesi doğrulananlar** (makaleden önce ilgili bölüm okunmalı):

| Kaynak | Konu |
|---|---|
| Bouckaert & Frank 2004, LNCS 3–12, [doi](https://doi.org/10.1007/978-3-540-24775-3_3) | Tekrarlı k-katlı CV'de test |
| DeLong ve ark. 1988, Biometrics 44(3):837–845, [doi](https://doi.org/10.2307/2531595) | İlişkili ROC eğrileri |
| Detrano ve ark. 1989, Am J Cardiol 64(5):304–310, [doi](https://doi.org/10.1016/0002-9149(89)90524-9) | Cleveland verisi |
| Fletcher ve ark. 2013, Circulation 128(8):873–934, [doi](https://doi.org/10.1161/CIR.0b013e31829b5b44) | oldpeak 1 ve 2 mm |
| Gacto ve ark. 2011, Inf Sci 181(20):4340–4360, [doi](https://doi.org/10.1016/j.ins.2011.02.021) | Yorumlanabilirlik |
| Gibbons ve ark. 2002, Circulation 106(14):1883–1892, [doi](https://doi.org/10.1161/01.CIR.0000034670.06526.15) | oldpeak 1 ve 2 mm |
| Jang 1993, IEEE Trans Syst Man Cybern 23(3):665–685, [doi](https://doi.org/10.1109/21.256541) | ANFIS |
| Mamdani & Assilian 1975, Int J Man-Mach Stud 7(1):1–13, [doi](https://doi.org/10.1016/S0020-7373(75)80002-2) | Mamdani çıkarımı |
| Mencar & Fanelli 2008, Inf Sci 178(24):4585–4618, [doi](https://doi.org/10.1016/j.ins.2008.08.015) | Yorumlanabilirlik |
| Miller 1956, Psychol Rev 63(2):81–97, [doi](https://doi.org/10.1037/h0043158) | Küme sayısı |
| Ruspini 1969, Inf Control 15(1):22–32, [doi](https://doi.org/10.1016/S0019-9958(69)90591-9) | Bulanık bölümleme |
| Vrints ve ark. 2024, EHJ 45(36):3415–3537, [doi](https://doi.org/10.1093/eurheartj/ehae177) | ESC 2024 kronik koroner sendrom |
| Youden 1950, Cancer 3(1):32–35, [doi](https://doi.org/10.1002/1097-0142(1950)3:1%3C32::AID-CNCR2820030106%3E3.0.CO;2-3) | Eşik seçimi |

Literatür tablosundaki çalışmaların durumu Ek A'da. MathWorks belgeleri: [tunefis](https://www.mathworks.com/help/fuzzy/tunefis.html), [evalfis](https://www.mathworks.com/help/fuzzy/mamfis.evalfis.html), [mamfis](https://www.mathworks.com/help/fuzzy/mamfis.html), [ruleview](https://www.mathworks.com/help/fuzzy/ruleview.html).
