# Aşama 5.7 Kapsam Önerisi

**Tarih:** 13 Aralık 2026
**Durum:** Sekiz karar 13 Aralık 2026'da onaylandı. Geçerli metin artık [5.7 protokolü](stage5_7_protocol_tr.md); bu belge öneri olarak saklanıyor. Hiçbir analiz çalıştırılmadı.
**Dayanak:** [Dondurma kaydı](../data/freeze/stage5_settings.json), [metodoloji](stage3_final_methodology_tr.md) (4.4, 4.5, 6.1) ve [dondurma açıklaması](stage5_4_freeze_tr.md) (Bölüm 6).

**Değişmeyecekler:** Ana sonuç 5.6'dır. m, epoch, eşikler, ana model ve dondurulmuş dosyalar 5.7'nin sonuçlarına göre değişmez.

## 1. Özet

| Kod | Analiz | Dış katlar yeniden puanlanır mı? | Yeni eğitim | MATLAB | Protokolü hazır mı? |
|---|---|---|---|---|---|
| **A** | Kat tanıları | **Hayır** | Yok | Hayır | Evet |
| **B** | Ana modelin monotonluğu | **Hayır** (yapay ızgara) | Yok | Evet | Kısmen |
| **C** | Çarpım operatörü | **Evet:** 50 puanlama | Yok | Evet | Büyük ölçüde |
| **D** | 20 ANFIS başlangıcı | **Evet:** 1.000 puanlama (20 × 50) | 6.000 ANFIS | Evet | Evet |
| **E** | Yön kısıtları kapalı | **Evet:** 50 puanlama | Yok; etiketler kayıtlı p̃ değerlerinden | Evet | Kısmen |
| **F** | HR% için 220 − yaş | **Evet:** 150 puanlama (3 model × 50) | 600 kural tablosu, 550 ANFIS, 300 LR | Evet | Kısmen |
| **G** | cp dört kategori (216 kural) | **Evet:** 50 puanlama | 600 kural tablosu | Evet | Hayır |

- **5.7 dışında kalmalı:** Macaristan'daki tekrar eden kaydın çıkarılması (n = 292). Önce dış testin kendisi yapılmalı ve o ayrı bir onay istiyor.
- **Önerim:** A'dan G'ye bu sırayla. Her paket ayrı onayla.
- **Sizden önce gereken:** Bölüm 6'daki sekiz karar. Bunlar sonuç görülmeden yazılı olarak sabitlenmeli.

## 2. Dış katların yeniden puanlanması ne anlama geliyor?

C–G analizleri aynı 50 dış katı **başka ayarlarla** yeniden puanlar. Bunu otomatik yapmayacağım; her biri için açık izin gerekiyor.

- **Ana sonuç korunur.** 5.6 skorları okunur, yeniden üretilmez.
- **Her varyant kendi içinde sızıntısızdır.** m ve eşik yine yalnızca iç katlarda seçilir; sonra dış kat bir kez puanlanır.
- **Asıl risk seçimdir.** Aynı katlara defalarca bakılınca bazı varyantlar şans eseri daha iyi görünebilir. Bu yüzden daha iyi çıkan bir varyant ana model olmaz ve "geliştirilmiş model" diye sunulmaz.
- **Bağımsız kanıt değildir.** Katlar ve kayıtlar aynı olduğu için bu analizler ana bulguyu doğrulamaz. Yalnızca sonucun bir tasarım kararına ne kadar bağlı olduğunu gösterir.

## 3. Analizler

### A. Kat tanıları
- **Soru:** Modeller 50 katta nasıl davrandı? Kural tabanının ne kadarı veriye dayanıyor?
- **Neden gerekli:** Metodoloji 4.4 bunların raporlanmasını istiyor. Mamdani'nin yorumlanabilirlik iddiası, kuralların veri desteği bilinmeden yazılamaz.
- **Veri:** 5.5 seçimleri, 5.6 skorları, kayıtlı kural tabloları ve LR katsayıları. Yeni skor yok.
- **Çıktı:** Seçilen tablolarda Düşük/Orta/Yüksek dağılımı, boş ve destekli kural sayısı, farklı skor sayısı. LR katsayılarının yönü ve kattan kata değişimi. ANFIS tanıları büyük ölçüde 5.6'da raporlandı.
- **Sınırlılık:** Betimseldir. S değeri yumuşak ağırlık toplamıdır, hasta sayısı değildir. Son tabloda 108 kuralın yalnızca 31'i veri destekli.

### B. Ana modelin monotonluğu
- **Soru:** Risk faktörü kötüleştiğinde Mamdani skoru ne sıklıkta ve ne kadar düşüyor?
- **Neden gerekli:** Kural etiketleri sıralı, ama skorun sıralı olması garanti değil. Şimdiye kadar yalnızca sentetik tablolarda ölçüldü (ihlal oranı m = 0,5'te %5,2; m = 2'de %1,6). Makale taslağı bu ölçümün son modelde yapıldığını söylüyor, yani yapılması gerekiyor.
- **Veri:** Kayıtlı kural tabloları ve yapay girdi ızgarası. Hasta kaydı ve dış kat kullanılmaz.
- **MATLAB:** Gerekli. Dondurma kaydına göre resmi Mamdani skorları MATLAB'dan gelir, Python ile fark ≤ 1e-6 olmalı.
- **Sınırlılık:** Oran, seçilen ızgaraya bağlıdır; hastalarda ihlal görülme sıklığı değildir.

### C. Çarpım operatörü
- **Soru:** Sonuç ve monotonluk, min yerine çarpım kullanılsaydı nasıl değişirdi?
- **Neden gerekli:** min, monotonluk ihlallerinin bilinen kaynağı. Sentetik tablolarda çarpımla ihlaller neredeyse kayboldu. Operatör seçiminin bedeli bilinmeli.
- **Veri:** Aynı fold'lar ve **aynı 612 kural tablosu.** Karşılaştırma için 5.6 Mamdani skorları. Yeni: 500 iç puanlama (50 blok × 5 iç kat × 2 m), m ve eşiğin yeniden seçimi, 50 dış puanlama.
- **Çıktı (dondurulmuş):** Eşleştirilmiş AUC farkı, ihlal oranı, en büyük düşüş, kategorisi değişen hasta oranı.
- **MATLAB:** Gerekli. `build_mamdani` çarpımı destekliyor ve sentetik M4 kontrolünü geçti (fark en fazla 1,1e-13).
- **Sınırlılık:** Kurallar min ağırlıklarıyla öğrenildi. Analiz yalnızca çıkarım operatörünün etkisini gösterir, baştan çarpımla kurulmuş bir modeli göstermez.

### D. 20 ANFIS başlangıcı
- **Soru:** ANFIS'in AUC'si, eşiği, sınıfları ve skorları başlangıç üyelik fonksiyonlarına ne kadar bağlı?
- **Neden gerekli:** Ana sonuç tek bir başlangıçtan geliyor. Sentetik veride AUC neredeyse sabit kaldı (0,7215–0,7253), ama eşik 63–74 arasında oynadı ve 303 kaydın 28'ine kadarının sınıfı değişti.
- **Veri:** Dondurulmuş 20 başlangıç, 5.5'te kilitlenen epoch ve eşikler, 5.6 skorları (karşılaştırma için). Yeni: 5.000 iç + 1.000 dış eğitim.
- **Çıktı (dondurulmuş):** AUC, eşik, sınıf (hem kendi eşiğiyle hem kilitli eşikle) ve skor değişimi. 20 başlangıcın hepsi raporlanır.
- **MATLAB:** Gerekli. 5.5'teki hıza göre en fazla yaklaşık 30 dakika (tahmin).
- **Riskler:**
  - **Durma olasılığı:** 6.000 eğitimden birinde bile MATLAB uyarısı, NaN ya da Inf çıkarsa analiz durur. Başlangıç atılmaz ve değiştirilmez; durum size raporlanır. 5.5'te rank eksikliği görülen iç bölme (8/5, iç kat 3) her başlangıçta yeniden kullanılacak. Rank eksikliği tek başına durdurmaz.
  - **Uç skorlar:** En büyük skor farkını birkaç kayıt belirleyebilir. Yorum medyan ve %95 yüzdeliğe dayanmalı; en büyük değer kırpılmadan yanında verilir.
  - **K19:** Çözücü sapması her başlangıçta var. Bu analiz onu ölçmez ve K19'u geçmiş saymaz.
  - **İstatistik:** 20 başlangıç 20 bağımsız deney değildir. p değeri hesaplanmaz, en iyi başlangıç seçilmez, ortalaması yeni sonuç diye sunulmaz.

### E. Yön kısıtları kapalı
- **Soru:** "Yaş, oldpeak ve exang arttıkça, HR% düştükçe risk azalmaz" varsayımı sonucu ne kadar etkiliyor?
- **Neden gerekli:** Yaş yönü tartışmalı. Cleveland'da hastalık oranı 55–64 yaşta %63,0, 65 ve üstünde %48,8 (n = 41).
- **Veri:** Kayıtlı tablolardaki p̃ değerleri (kısıttan önceki oranlar). İzotonik çözüm gerekmez; aynı 0,35/0,65 sınırlarıyla yeni etiket çıkar. Yeni: 500 iç + 50 dış Mamdani puanlaması.
- **MATLAB:** Gerekli. 108 kurallı yapı aynı.
- **Sınırlılık:** Bütün kısıtlar birlikte kapanır, yani fark yalnızca yaşa atfedilemez. Kısıtsız tablolar klinik beklentiye aykırı kurallar içerebilir. Boş hücreler "Orta" etiketi alır.

### F. HR% için 220 − yaş
- **Soru:** Sonuç, en yüksek kalp hızı formülüne bağlı mı?
- **Neden gerekli:** 85 kesişiminin kaynağı (Lauer 1999) 220 − yaş kullanıyor, modelimiz Tanaka formülünü. İkisi eşdeğer değil: 40 yaşında aynı sonucu verir. 56 yaşında beklenen hız 164 ve 168,8'dir; kaynağın %85'i bizim ölçeğimizde %82,6'ya denk gelir.
- **Veri:** HR% ham veriden yeniden hesaplanır. Üyelik ağırlıkları değiştiği için **yeni kural tabloları gerekir.** Ana 612 tabloya dokunulmaz, yenileri ayrı klasöre yazılır.
- **MATLAB:** Gerekli (Mamdani ve ANFIS).
- **Sınırlılık:** Yalnızca formül değişir; 65/75/80/90 sınırları aynı kalır. Formül seçimi tam veriye bakıldıktan sonra yapılmıştı; bu analiz o tasarım sızıntısını gidermez.
- **Ön kontrol:** Yeni HR% değerlerinin 40–130 aralığında kaldığı önce doğrulanmalı.

### G. cp dört kategori
- **Soru:** cp'yi ikiye indirmek bilgi kaybettirdi mi?
- **Neden gerekli:** Bu karar 303 kaydın tamamına bakılarak verildi (p = 0,479).
- **Veri:** Ham cp değeri, 216 kural, yeni kısıt yapısı ve 600 yeni tablo.
- **MATLAB:** Gerekli.
- **En pahalı ve en riskli analiz:** Kural üretimi, Python referansı ve MATLAB kurucusu 108 kurala sabit. Hepsinin 216 kurallı yeni sürümü yazılıp sıfırdan sınanmalı; dondurulmuş dosyalar değişmez.
- **Sınırlılık:** 108 kuralda bile yalnızca 31 kural destekli. 216 kuralda destek daha da zayıflar; düşük bir sonuç "dört kategori gereksiz" değil, "veri yetersiz" anlamına da gelebilir.

## 4. İstatistiksel yorum kuralları

- **Önerim: duyarlılık analizlerinde p değeri hesaplanmasın.** Aynı katlarda çok sayıda karşılaştırma yapılacak. Nadeau–Bengio düzeltmesi katların bağımlılığını yaklaşık olarak ele alır, çoklu karşılaştırmayı ele almaz.
- **Bunun yerine:** Eşleştirilmiş AUC farkının ortalaması, standart sapması, 2,5–97,5 yüzdelikleri ve en büyük kat farkı.
- "Fark gösterilemedi", "sonuç sağlam" ya da "modeller eşdeğer" demek değildir. Önceden bir eşdeğerlik sınırı konmadı; sonuç görüldükten sonra konamaz.
- Sensitivity ve specificity farklarından üstünlük iddiası çıkarılmaz.
- ANFIS skorları risk puanı ya da olasılık olarak yorumlanmaz.
- Bütün analizler sonucu ne olursa olsun raporlanır. Yapılmayan olursa makalede nedeni yazılır.

## 5. Önerilen sıra ve onay noktaları

| Paket | İçerik | Neden bu sırada |
|---|---|---|
| **0** | Bölüm 6'daki kararların yazılı protokole dönüşmesi ve hash'lenmesi | Kurallar sonuçtan önce sabitlenmeli |
| **1** | A + B | Dış katlara dokunmaz; makalenin yorumlanabilirlik bölümü için gerekli |
| **2** | C | Küçük iş; yeni puanlama altyapısını sınar |
| **3** | D | ANFIS iddiaları için en önemli analiz; en çok MATLAB süresi |
| **4** | E, sonra F | Kısıt ve formül kararlarını sınar |
| **5** | G | En çok yeni kod, en zayıf veri desteği. Süre daralırsa ertelenebilecek tek analiz |
| **6** | 5.7 birleşik raporu | Bütün sonuçlar tek yerde |

**Her pakette üç onay noktası:**
1. **Gerçek veriden önce:** Kod yazılır, yalnızca sentetik veriyle sınanır, sonucu raporlanır. Dış katları puanlamak için onay istenir. (Paket 1'de dış kat yok, ama gerçek kural tabloları kullanıldığı için yine sorulur.)
2. **Sonuçtan sonra:** Sonuçlar, hata kayıtları ve hash'ler raporlanır. Sonraki pakete geçmek için onay istenir.
3. **Commit:** Yerel commit için ayrı onay. Push yok.

**Anında durma:** MATLAB uyarısı, NaN/Inf, hash uyuşmazlığı, MATLAB–Python farkının 1e-6'yı aşması ya da hiç kural ateşlenmemesi.

**Takvim:** MATLAB deneme lisansı 12 Ocak 2027'de bitiyor. B–G'nin hepsi MATLAB istiyor. Makale ekran görüntüleri ve M6 kontrolü de (108 kuralın uygulamada göründüğünün gözle doğrulanması) o tarihe bağlı. Bunlar 5.7'ye ait değil; **Paket 3'ten sonra, G'den önce** ayrı bir adım olarak yapılmasını öneriyorum.

## 6. Sonuçlardan önce sabitlenmesi gereken kararlar

Dondurma kaydı bu noktaları açık bırakıyor.

| No | Soru | Önerim | Gerekçe |
|---|---|---|---|
| **Karar 1** | Dış katlar C–G için yeniden puanlanabilir mi? | Evet, her varyant bir kez; sonuçlar ayrı klasörde | Başka yolu yok; ana sonuç değişmiyor |
| **Karar 2** | Duyarlılık analizlerinde p değeri olsun mu? | Hayır | Bölüm 4 |
| **Karar 3** | F hangi modellere uygulansın? | Üç modele de | HR% ortak girdi; tek modelde değiştirmek karşılaştırmayı bozar |
| **Karar 4** | G hangi modellere uygulansın? | Yalnızca Mamdani | Kayıttaki "216 hücre" Mamdani'ye ait. ANFIS 64 kurala çıkardı ve katsayılar daha az veriye dayanırdı |
| **Karar 5** | Monotonluk hangi tablolarda ve ızgarada ölçülsün? | Son model tablosu (asıl) ve 50 dış bloğun seçilen tabloları. Aşama 3'teki 135.864 noktalık ızgara. C'de iki operatör aynı tablolarda | Izgara sonuçtan önce tanımlanmıştı; aynı tablo, operatörün etkisini ayırır |
| **Karar 6** | "Kategorisi değişen hasta oranı" nasıl sayılsın? | 3.030 tahmindeki oran ve en az bir kez değişen hasta sayısı (303 içinde) | D analizindeki sınıf ölçütüyle aynı mantık. 35 ve 65 klinik sınır değil |
| **Karar 7** | E, F ve G'de ne raporlansın? | 5.6'daki ölçütler, AUC farkı, m ve eşik seçimleri, sınıfı değişen tahminler | Kayıt yalnızca analizlerin adını veriyor |
| **Karar 8** | Son model bloğu (0/0) duyarlılık analizlerine girsin mi? | Hayır; yalnızca B'de ve C'nin monotonluk ölçümünde | D protokolü zaten dışarıda bırakıyor |

## 7. Eklenmesini önermediklerim

- **Yeni analizler:** Sensitivity farkı testi, kalibrasyon, Brier skoru, başka m adayları, 108 kurallı ANFIS, ANFIS skorlarını kırpma. Bir kısmı önceden dışlandı. Diğerleri sonuçlar görüldükten sonra eklenmiş olur; yapılırsa "keşifsel" diye işaretlenmeli.
- **Yalnızca yaş kısıtını kapatan varyant:** E'nin sonucu merak uyandırabilir, ama önceden planlanmadı.
- **Macaristan verisi:** Dış test, düşük destekli kural oranı ve n = 292 analizi ayrı bir aşama olarak kalmalı.
