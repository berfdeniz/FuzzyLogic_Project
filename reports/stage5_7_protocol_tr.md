# Aşama 5.7 Protokolü: Tanılar ve Duyarlılık Analizleri

**Sürüm:** 1.1, 13 Aralık 2026 (değişiklikler: Bölüm 11)
**Durum:** Onay bekliyor. **Uygulama onayı yok.** Hiçbir 5.7 analizi çalıştırılmadı.
**Kaynak:** [Kapsam önerisi](stage5_7_scope_proposal_tr.md) ve onaylanan sekiz karar. Fark olursa bu protokol geçerlidir; dondurma kaydıyla çelişirse [dondurma kaydı](../data/freeze/stage5_settings.json) geçerlidir.

## 1. Değişmez kurallar

1. **5.6 ana sonuçtur.** Ana analiz için yeniden hesaplanmaz.
2. Duyarlılık sonuçları ana modeli, dondurulmuş ayarları, m'yi, epoch'u ya da eşikleri değiştirmek için kullanılmaz.
3. Hiçbir varyant ya da ANFIS başlangıcı performansına göre seçilmez. Yapılan bütün analizler, sonucu ne olursa olsun raporlanır.
4. C–G'de her varyant dış katları **bir kez** puanlar.
5. 5.7'de **p değeri hesaplanmaz.** 5.6 raporundaki p değerleri ana değerlendirmeye aittir ve orada kalır.
6. **K19'un 6 FAIL sonucu korunur.** Hiçbir 5.7 sonucu onu geçmiş saymaz.
7. ANFIS skorları kırpılmaz ve dönüştürülmez. Risk puanı, olasılık ya da kişisel risk seviyesi olarak yorumlanmaz.
8. **Macaristan verisi kapsam dışıdır.**
9. Dondurulmuş 67 dosya, 612 kural tablosu, 5.5 ve 5.6 sonuçları değişmez. Yeni kod ve sonuçlar ayrı dosyalara yazılır.

## 2. Onaylanan kararlar

| No | Karar |
|---|---|
| **Karar 1** | Dış katlar C–G için yeniden puanlanabilir; her varyant bir kez |
| **Karar 2** | Duyarlılık analizlerinde p değeri yok |
| **Karar 3** | F üç modele de uygulanır |
| **Karar 4** | G yalnızca Mamdani'ye uygulanır |
| **Karar 5** | Monotonluk: son model tablosu (asıl) ve 50 dış bloğun seçilen tabloları; 135.864 noktalık ızgara; C'de iki operatör aynı tablolarda |
| **Karar 6** | Kategori değişimi: 3.030 tahmindeki oran ve en az bir kez değişen kayıt sayısı (303 içinde) |
| **Karar 7** | E, F ve G'de: 5.6'daki ölçütler, AUC farkı, m ve eşik seçimleri, sınıfı değişen tahminler |
| **Karar 8** | Son model bloğu (0/0) duyarlılık analizlerine girmez; yalnızca B'de ve C'nin monotonluk ölçümünde kullanılır |

Bu kararlar dış katları puanlama izni değildir. O izin her paket için ayrıca istenir (Bölüm 7).

## 3. Bölmeler ve iş yükü

**Ortak tanım:** 10 tekrar × 5 dış kat = **50 dış blok.** Her blokta 5 iç bölme ve 1 dış bölme var: 250 iç + 50 dış = **300 eğitim kümesi.** Son model bloğu (0/0) bu sayılarda **yok.**

### 3.1 F analizindeki sayıların doğrulanması

| İş | İç bölmeler | Dış bölmeler | Toplam | Ana analizde (0/0 dahil) |
|---|---|---|---|---|
| Kural tablosu | 50 × 5 × 2 m = 500 | 50 × 2 m = 100 | **600** | 612 (0/0: 12) |
| ANFIS eğitimi | 50 × 5 × 2 epoch = 500 | 50 × 1 seçilen epoch = 50 | **550** | 560 (0/0: 10) |
| LR eğitimi | 50 × 5 = 250 | 50 | **300** | 305 (0/0: 5) |

**Sonuç: Üç sayı da doğruydu ve son model bloğunu zaten içermiyordu.** Düzeltme gerekmedi.

Kural tablolarında dış bölmeler 50 değil 100: Aşama 4'teki gibi iki m adayının tablosu da m seçilmeden önce üretilir. Dış katta yalnızca seçilen m'nin 50 tablosu puanlanır; diğer 50'si dış katta kullanılmaz.

### 3.2 Bütün analizler

| Analiz | Kural tablosu | Eğitim | İç puanlama | Dış puanlama |
|---|---|---|---|---|
| **A, B** | Kayıtlı tablolar | Yok | Yok | **Yok** |
| **C** | Kayıtlı tablolar | Yok | 500 | **50** |
| **D** (yalnızca yeni; başlangıç 1–20) | — | 5.000 iç + 1.000 dış ANFIS | 5.000 | **1.000** (20 × 50) |
| **E** | Kayıtlı p̃ değerlerinden 600 etiket kümesi | Yok | 500 | **50** |
| **F** | 600 yeni tablo | 550 ANFIS + 300 LR | 500 Mamdani + 500 ANFIS + 250 LR | **150** (3 × 50) |
| **G** | 600 yeni tablo (216 kural) | Yok | 500 | **50** |
| **Toplam yeni dış puanlama** | | | | **1.300** |

C, kayıtlı 612 tablonun son model bloğu dışındaki 600'ünden iç bölmelerin 500'ünü ve dış bölmelerde seçilen 50'yi puanlar.

### 3.3 D analizi: mevcut ve yeni eğitimler

Dondurulmuş dosyada 21 başlangıç var: **başlangıç 0** ana analizin kendisidir, **1–20** ona ek olarak dondurulan 20 değiştirilmiş başlangıçtır.

| | Başlangıç | İç eğitim | Dış eğitim | Toplam | Kaynak |
|---|---|---|---|---|---|
| **Mevcut** | 0 | 250 | 50 | **300** | 5.5 ve 5.6; yeniden eğitilmez |
| **Yeni** | 1–20 | 20 × 250 = 5.000 | 20 × 50 = 1.000 | **6.000** | 5.7'de yapılacak |
| **Bütün koşullar** | 0–20 | 5.250 | 1.050 | **6.300** | — |

- Dondurma kaydındaki "20 x 50 x 6 = 6000 trainings" ifadesi yalnızca 1–20'yi sayar. Başlangıç 0 bu 6.000'in içinde değildir.
- 5.5'te başlangıç 0 için daha çok eğitim yapılmıştı (iki epoch adayı ve son model bloğu). D yalnızca 50 bloğun **kilitli epoch'undaki** 250 iç eğitimi kullanır.

## 4. Ortak hesaplama kuralları (C–G)

1. **Seçim yalnızca iç katlarda yapılır.** Aday kuralı (en az 0,005 fark), Youden eşiği, eşitlikte en düşük eşik ve 9 ondalık yuvarlama ana analizle aynıdır.
2. **Sıra:** Bütün iç skorlar → seçim ve eşikler dosyaya yazılıp hash'lenir → dış skorlar bir kez → ölçütler.
3. **Karşılaştırma:** Her varyant, aynı modelin 5.6'daki sonucuyla aynı 50 katta karşılaştırılır. Fark = varyant − ana analiz.
4. **AUC farkı özeti:** 50 kat farkının ortalaması, standart sapması, 2,5. ve 97,5. yüzdeliği, mutlak değerce en büyük kat farkı. Yüzdelikler güven aralığı değildir.
5. **p değeri engeli:** Dondurulmuş `evaluate()` fonksiyonu p değerlerini kendiliğinden hesaplıyor. Bu yüzden 5.7'de çağrılmaz. Aynı dondurulmuş ölçüt fonksiyonları yeni bir modülden kullanılır; sentetik testler çıktıda t ve p bulunmadığını doğrular.
6. **MATLAB:** Mamdani ve ANFIS skorları R2026b Update 3'ten gelir. Mamdani, Python referansıyla; ANFIS, kayıtlı model parametreleriyle en fazla 1e-6 farkla uyuşmalıdır.
7. **Bir kez puanlama:** Sonuç klasörü varsa çalıştırıcı başlamaz. Analiz yarıda durursa skorlar kullanılmaz ve ölçüt hesaplanmaz. Yeniden çalıştırma yalnızca sizin onayınızla olur ve raporda belirtilir.

## 5. Değişim ölçütleri ve paydaları

**Üç ayrı kavram:**
- **Sınıf değişimi (D, E, F, G):** Pozitif/negatif kararın ana analize göre değişmesi.
- **Kategori değişimi (yalnızca C):** Mamdani skorunun Düşük (< 35), Orta (35–65), Yüksek (> 65) kategorisinin değişmesi. 35 ve 65 işlemsel sınırlardır, klinik değildir.
- ANFIS skorları bu kategorilere **ayrılmaz.** D'de ölçülen değişim bu yüzden sınıf değişimidir.

**Temel birim:** Bir tahmin = bir kaydın bir tekrardaki dış test sonucu. 303 kayıt × 10 tekrar = **3.030 tahmin.**

### 5.1 D analizi: 20 ANFIS başlangıcı

| Kod | Ne raporlanır | Payda |
|---|---|---|
| **D-1** | Her başlangıç için sınıfı değişen tahmin sayısı ve oranı; 20 satırın hepsi | **3.030** |
| **D-2** | 20 başlangıcın D-1 oranlarının dağılımı: en küçük, medyan, en büyük | **20 oran** |
| **D-3** | 20 başlangıçta toplam değişen tahmin sayısı ve oranı | **60.600** (20 × 3.030) |
| **D-4a** | Her başlangıç için, 10 tekrarının en az birinde sınıfı değişen kayıt sayısı; 20 satırın hepsi | **303** |
| **D-4b** | Bütün başlangıçlarda, 200 karşılaştırmanın (20 × 10) en az birinde sınıfı değişen kayıt sayısı | **303** |

- **"20 başlangıç" her yerde 1–20'dir.** Başlangıç 0 karşılaştırmanın referansıdır. Kendisiyle karşılaştırılması her zaman sıfır değişim vereceği için paydalara ve dağılımlara katılmaz.
- **Beş ölçüt birleştirilmez;** her biri kendi paydasıyla ayrı verilir.
- Her ölçüt **iki eşikle ayrı** raporlanır: başlangıcın kendi eşiği (asıl) ve 5.5'te kilitlenen eşik (referans). İkisi toplanmaz.
- **D-4b, D-4a ile doğrudan karşılaştırılamaz.** Daha çok karşılaştırma içerdiği için yapısı gereği daha büyük çıkar ve "bir başlangıcın etkilediği kayıt oranı" diye yazılamaz.
- 60.600 tahmin bağımsız gözlem değildir; aynı 303 kayda aittir.

D'nin diğer ölçütleri:

| Konu | Ölçüt | Payda |
|---|---|---|
| AUC | Her başlangıcın 50 kat ortalaması ve ana analizden farkı. 20 ortalamanın en küçüğü, medyanı, en büyüğü | 50 kat; 20 ortalama |
| AUC, tek kat | Mutlak değerce en büyük fark | 1.000 (20 × 50) |
| Eşik | Ana eşikten mutlak farkın medyanı ve en büyüğü | 1.000 (20 × 50) |
| Skor farkı | Ana skordan mutlak farkın medyanı, 95. yüzdeliği, en büyüğü | Başlangıç başına 3.030; toplam 60.600 |
| Skor oynaklığı | Aynı tahminin 20 başlangıçtaki en büyük − en küçük skoru: medyan ve 10 puandan fazla oynayanların oranı | 3.030 |

Skor yorumunda medyan ve 95. yüzdelik esas alınır. En büyük değer uç kayıtlardan etkilenir; kırpılmadan yanında verilir.

### 5.2 Diğer analizler

| Analiz | Ölçüt | Paydalar |
|---|---|---|
| **C** | Kategorisi değişen tahmin oranı; en az bir tekrarda değişen kayıt sayısı | 3.030; 303 |
| **E, G** | Sınıfı değişen tahmin oranı; en az bir tekrarda değişen kayıt sayısı. Her taraf kendi kilitli eşiğiyle | 3.030; 303 |
| **F** | Aynı iki ölçüt, üç model için ayrı | Model başına 3.030; 303 |

## 6. Analizlerin tanımı

### A. Kat tanıları
- **Veri:** 50 dış bloğun seçilen kural tabloları, 5.5 ve 5.6 kayıtları. Yeni skor yok, MATLAB yok.
- **Mamdani:** Seçilen m, etiket dağılımı, boş ve destekli (S ≥ 3) kural sayısı, eşiğe yakın hücreler, farklı skor sayısı.
- **ANFIS:** Epoch, 0–100 dışı skor oranı, uyarılar, NaN/Inf, en büyük sabit, ikili fonksiyonların değişmediği.
- **LR:** Yakınsama, ayrışma, katsayıların yönü ve katlar arasındaki dağılımı.
- **Ortak:** Reddedilen kayıt, aralık dışı değer, tanımsız precision.
- S yumuşak ağırlık toplamıdır; hasta sayısı diye yazılmaz.

### B. Ana modelin monotonluğu
- **Tablolar:** Son model tablosu (asıl sonuç) ve 50 dış bloğun seçilen tabloları (yayılım).
- **Izgara:** Yaş 25–80 (34 nokta), HR% 40–130 (37), oldpeak 0–6,5 (27), cp ve exang 0/1. Toplam 135.864 nokta.
- **Yönler:** Yaş +, HR% −, oldpeak +, exang +. cp dahil değil.
- **Ölçütler:** İhlal eden komşu çift oranı (payda: tablo başına **462.824 çift**; ihlal: ters yönde 1e-9'dan büyük değişim), en büyük tek adım, en büyük toplam düşüş.
- Hasta kaydı kullanılmaz. Oran, ızgaraya bağlıdır; hastalarda görülme sıklığı değildir.

### C. Çarpım operatörü
- **Değişen:** Yalnızca AND ve implication çarpım olur. Aggregation (max), centroid, fold'lar ve kural tabloları aynıdır.
- m ve eşik, çarpım skorlarıyla iç katlarda yeniden seçilir.
- **Ölçütler:** AUC farkı, monotonluk ihlal oranı, en büyük düşüş, kategori değişimi.
- **Monotonluk:** İki operatör, B'deki **aynı tablolarda** ölçülür. Son model tablosu yalnızca burada kullanılır; puanlanmaz.
- Kurallar min ağırlıklarıyla öğrenildiği için sonuç yalnızca çıkarım operatörünün etkisidir.

### D. ANFIS başlangıç duyarlılığı
- **Yeni eğitilecek başlangıçlar:** `anfis_starts.csv` içindeki 1–20.
- **Başlangıç 0:** Ana analizdir. Yeniden eğitilmez ve yeniden puanlanmaz. Mevcut sonuçları yalnızca **referans** olarak okunur:

| Ne için | Okunan kayıt |
|---|---|
| Epoch ve referans eşik | 5.5 `selection_locked.json` |
| İç skorlar (kilitli epoch) | 5.5 `anfis_inner.csv` |
| Dış skorlar | 5.6 `anfis_outer.csv` |
| Kat AUC'leri | 5.6 `metrics_folds.csv` |
| Ana sınıflar | 5.6 `predictions.csv` |

- Bu dosyalar okunmadan önce hash'leri 5.5 ve 5.6 manifestleriyle karşılaştırılır; uyuşmazlıkta durulur. Başlangıç 0 raporda ayrı bir referans satırı olur ve 20 başlangıcın dağılımına katılmaz.
- **Epoch:** Her blokta 5.5'te kilitlenen değer. Yalnızca eşik yeniden seçilir.
- **İşlem sırası:**
  1. Başlangıç 0'ın mevcut kayıtları hash'leriyle doğrulanır ve okunur.
  2. Başlangıç 1–20 için 5.000 yeni iç eğitim yapılır.
  3. 1.000 eşik (20 × 50) seçilir, dosyaya yazılır ve hash'lenir.
  4. Başlangıç 1–20 için 1.000 yeni dış eğitim yapılır; her dış kat başlangıç başına bir kez puanlanır.
  5. Her başlangıç, başlangıç 0 ile karşılaştırılır.
- Her eğitimde rank ve koşul sayısı kaydedilir; tek başlarına durdurma nedeni değildir.
- Hata veren başlangıç atılmaz ve değiştirilmez; analiz durur, başlangıç ve bölme adıyla raporlanır.
- Kabul sınırı yoktur, analiz betimseldir. Çözücü sapması (K19) her başlangıçta vardır ve burada ayrıca ölçülmez.

### E. Yön kısıtları kapalı
- **Model:** Yalnızca Mamdani, 108 kural.
- **Etiketler:** Kayıtlı tablolardaki p̃ ile, aynı 0,35 ve 0,65 sınırlarıyla (p* = p̃). Ana tablolar değişmez.
- m ve eşik iç katlarda yeniden seçilir.
- Bütün kısıtlar birlikte kapanır; sonuç yalnızca yaşa atfedilmez. **Boş hücreler Orta (Medium) olarak etiketlenir.**

### F. HR% için 220 − yaş
- **Modeller:** Mamdani, ANFIS ve lojistik regresyon.
- **Değişen:** Yalnızca HR% = 100 × thalach / (220 − yaş). Üyelik fonksiyonları, ANFIS başlangıcı, adaylar ve diğer girdiler aynıdır.
- m, epoch ve eşikler iç katlarda yeniden seçilir. Sayılar Bölüm 3.1'dedir.
- **Ön kontrol:** Bütün yeni HR% değerleri sonlu ve 40–130 aralığında olmalıdır. Değilse tablo üretilmeden durulur ve raporlanır.
- Üç modelin sonucu yan yana verilir; modeller bu varyanta göre sıralanmaz ya da seçilmez.
- Bu analiz, formül seçiminin tam veri görülerek yapılmasından doğan tasarım sızıntısını gidermez.

### G. cp dört kategori
- **Model:** Yalnızca Mamdani. 3 × 4 × 3 × 3 × 2 = **216 kural.**
- **cp kümeleri:** Ham cp değeri 1, 2, 3, 4 için keskin gösterim: [0 0,5 1,4 1,6], [1,4 1,6 2,4 2,6], [2,4 2,6 3,4 3,6], [3,4 3,6 4,5 5]. Tam sayılarda üyelik tam 0 ya da 1'dir.
- **Kısıtlar:** cp kategorileri arasında kısıt yok. Diğer yönler aynı; 540 komşu çift.
- m ve eşik iç katlarda yeniden seçilir.
- 216 kurallı kod yeni yazılır ve ayrıca sınanır; 108 kurallı dondurulmuş kod değişmez.
- Veri desteği (boş ve S ≥ 3 kural sayısı) sonuçla birlikte verilir. Düşük performans tek başına "dört kategori gereksiz" diye yorumlanmaz.

## 7. Sıra ve onay noktaları

| Paket | İçerik |
|---|---|
| **0** | Bu protokol |
| **1** | A + B |
| **2** | C |
| **3** | D |
| **4** | E, sonra F |
| **5** | G |
| **6** | Birleşik 5.7 raporu |

**Her pakette ayrı ayrı istenecek onaylar:**
1. **Kodlama ve sentetik test için.**
2. **Gerçek veri için:** Sentetik test raporundan sonra. C–G'de bu, dış katları puanlama iznidir.
3. **Sonraki paket için:** Sonuçlar, hata kayıtları ve hash'ler raporlandıktan sonra.
4. **Yerel commit için.** Push yapılmaz.

**Hemen durdurup raporlama:** Hash, fold ya da tablo uyuşmazlığı; MATLAB hatası ya da uyarısı; NaN/Inf; hiç kural ateşlenmemesi; MATLAB–Python farkının 1e-6'yı aşması; LR'nin yakınsamaması ya da ayrışması; yuvarlama durdurma kuralı. Hiçbir kat ya da başlangıç atlanmaz.

**Takvim:** MATLAB deneme lisansı 12 Ocak 2027'de bitiyor. Makale ekran görüntüleri ve M6 gözle kontrolü 5.7'ye ait değildir; D'den sonra, G'den önce ayrı onayla yapılması önerilir.

## 8. Yorum kuralları

- Analizler aynı 303 kaydı ve aynı katları kullanır. **Ana bulgunun bağımsız doğrulaması değildir.**
- Küçük bir fark "eşdeğerlik" ya da "sağlamlık kanıtı" diye yazılmaz. Önceden bir eşdeğerlik sınırı belirlenmedi ve sonradan konamaz.
- Daha iyi çıkan bir varyant "geliştirilmiş model" diye sunulmaz.
- Sensitivity ve specificity farklarından üstünlük iddiası çıkarılmaz.
- Yapılmayan bir analiz olursa makalede nedeniyle yazılır.

## 9. Protokolde netleştirdiğim ayrıntılar

Sekiz karar bu noktaları açıkça söylemiyordu. Kapsamı değiştirmiyorlar, ama incelemeniz için ayrı yazıyorum:

1. "En az bir değişim" iki ayrı ölçüt: başlangıç başına (D-4a) ve bütün başlangıçlarda (D-4b).
2. `evaluate()` p değeri hesapladığı için 5.7'de çağrılmayacak (Bölüm 4, madde 5).
3. Kategoriler, AUC ve eşikte olduğu gibi 9 ondalığa yuvarlanmış skorla belirlenir.
4. E, F ve G'de sınıf değişimi, her tarafın kendi kilitli eşiğiyle hesaplanır.
5. G'nin cp kümeleri ve 540 kısıt; ana modeldeki ikili cp gösteriminin aynı mantıkla genişletilmiş hali.
6. F'de 40–130 dışında bir değer çıkarsa durulur.
7. A'da son model bloğu yeniden incelenmez.
8. Kodlama ve sentetik test için de ayrı onay istenir. Öneride üç onay noktası vardı.

## 10. Bağlı dosyalar ve değişiklik kuralı

| Dosya | SHA-256 |
|---|---|
| `data/freeze/stage5_settings.json` | `a917b66542538b64c8af913de2d993699d71fd026601510e06f089769d3adae2` |
| `data/freeze/anfis_starts.csv` | `570f531a88714b2a9d1ae66c812d33217b77989d533132fe33feff1a76919f4f` |
| `data/splits/cleveland_nested_cv_folds.csv` | `6ad79ef664cfc093b9191c1d5c0078af66217b96e7899cb901b0f9b9491189db` |
| `data/rules/cleveland_rule_tables.csv` | `b38d6bbd0bbd9267be5037feb35faa70dfc1abb224f82acc0fd6e45b43c07ba2` |
| `results/stage5_5/selection_locked.json` | `74ea1fd209b692692800735702575da3d716133cdc1648dfd67fc3d33a9b3a66` |
| `results/stage5_6/manifest.json` | `71626c174d3c1753689ab8c1b59720e94cc66992901432891f410b2d2072cdd5` |
| `results/stage5_6/predictions.csv` | `0f6a3c16d895c3824cc93dd23a06666c72919576bbdbca939bdc650eb5ba5a94` |
| `matlab/results/checks.csv` (K19 kaydı) | `ac5905939b9118d8e0385f33951204102641da822a39d6d22df237732f75993e` |

Her paketten önce ve sonra bu hash'ler ve 67 dondurulmuş dosya denetlenir.

**Değişiklik kuralı:** Protokol onaylandıktan sonra metni değişirse yeni sürüm numarası, tarih ve gerekçe yazılır. Bir analizin sonucu görüldükten sonra yapılan değişiklik "protokolden sapma" olarak raporlanır.

## 11. Sürüm geçmişi

**1.0 → 1.1** (13 Aralık 2026; hiçbir analiz çalıştırılmadan önce)

| Bölüm | Değişiklik |
|---|---|
| 6, E | "Boş hücreler eğitim kümesinin hastalık oranını alır" ifadesi kaldırıldı. Öneride yazdığı gibi boş hücreler Orta (Medium) olarak etiketlenir. Metodolojik karar değişmedi |
| 3.2, 3.3, 5.1, 6 (D) | Mevcut ve yeni eğitimler ayrıldı: 300 mevcut, 6.000 yeni, toplam 6.300 koşul. Başlangıç 0'ın hangi kayıtlardan ve nasıl kullanılacağı ile işlem sırası yazıldı |

Sürüm 1.0'ın SHA-256 değeri: `16e4344e63f7658f35af397bf13a634e5cdd3e97a61a1e3bcaab9e56585c769b`
