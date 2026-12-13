# Aşama 3: Son Metodoloji Raporu

**Proje:** Heart Disease Risk Assessment Using Fuzzy Logic
**Tarih:** 2026-12-13
**Durum:** 13 Aralık kararlarınız ve onaylarınız işlendi (Bölüm 0). Aşama 5.1 ve 5.2 sentetik veriyle tamamlandı, ayrıntılar `reports/stage5_1_5_2_report_tr.md` belgesinde. 5.3 MATLAB kontrolleri yapıldı (K19: 6 FAIL) ve ayarlar 5.4'te donduruldu: `reports/stage5_4_freeze_tr.md`. Gerçek veride model, tahmin ya da performans üretilmedi.

**Okuma rehberi:** Bölüm 1–6 ve 8 sizin için yazıldı. Bölüm 7, makale okurları için İngilizce yöntem taslağıdır.

**İşaretler:**
- **[D]** Doğrulandı: kaynak metni, özeti ya da resmi belge okundu veya sayı dosyadan kontrol edildi.
- **[K]** Yalnızca künyesi doğrulandı (Crossref). İçerik iddiası okunmadı.
- **[S]** Yalnızca sentetik veriyle gösterildi.
- **[M]** MATLAB'da doğrulanması gerekiyor.
- **[V]** Varsayım ya da operasyonel seçim.

---

## 0. Kararlar (2026-12-13)

| # | Konu | Karar | Ayrıntı |
|---|---|---|---|
| 1 | m adayları | **{0,5, 2}**, eşitlikte m = 2. Aşama 3 ve 4 kayıtlarıyla aynı | 1.3 |
| 2 | 108 kurallı ANFIS (B′) | Ana karşılaştırmadan çıkarıldı. Gerekçe: tanımlanabilirlik, yetersiz veri desteği, rank eksikliği ve sayısal kararsızlık. 32 kurallı A için K8–K11 korunuyor | 5.3 |
| 3 | Monotonluk | min/max ana model. Çarpım operatörü yalnızca duyarlılık analizi | 6.1 |
| 4 | Lojistik regresyon | Python'da, diğer iki modelle aynı nested CV protokolünde | 5.1 |
| 5 | Raporlama | Tanımsız precision, iki confusion matrix, Macaristan'da düşük destekli kural oranı | 3.3, 4.3 |
| 6 | Macaristan | Kırpmasız yaklaşım ve taşınabilirlik kuralları | Bölüm 3 |
| 7 | MATLAB | Kontroller bitmeden Mamdani ve ANFIS'in nihai uygulamasına geçilmez | 6.2, 8 |

**Koşullu onaylar:**

| Konu | Onaylanan kural | Durum |
|---|---|---|
| Skor yuvarlama (4.3) | AUC ve eşikten önce 9 ondalık, üç modelde aynı | Uygulandı ve sentetik veride sınandı. **Yeni bulgu var:** ANFIS tipi bir modelde 9 ondalık nadiren yetmeyebilir. Ayrıntı 4.3'te |
| En güçlü kuralda eşitlik (3.3) | Eşit güçteki bütün kurallar incelenir; en az biri düşük destekliyse kayıt düşük destekli sayılır | Uygulandı ve sınandı |
| 1.4'teki belge düzeltmeleri | Hepsi onaylandı | Uygulandı |

**5.3 sonrası kararlar (13 Aralık 2026):**
- **Yuvarlama kesinleşti:** üç modelde de AUC ve eşikten önce 9 ondalık; 1e-8 durdurma kuralı geçerli. Sonuçlara göre değiştirilmez.
- **K19 başarısız kalıyor** (6 FAIL, sınır değişmedi). ANFIS yine de karşılaştırmada; başarısızlık ve sınırlılıklar açıkça raporlanır.
- **ANFIS çıktısı** kişisel risk skoru, olasılık ya da klinik risk düzeyi olarak yorumlanmaz ve 0–100 risk ölçeğinde gösterilmez.
- **Başlangıç hassasiyeti** önceden tanımlı bir analizdir (4.5).

Bu belgede 5.3 öncesini anlatan yerlerle çelişki olursa `data/freeze/stage5_settings.json` geçerlidir.

---

## 1. Mevcut proje durumu

### 1.1 Depo, mesajınızın varsaydığı noktadan daha ileride
Mesajınız "Aşama 3'ün son düzeltmeleri" diyor ve fold ile kural tablosu üretilmemesini istiyor. Bu ikisi 5–6 Aralık'ta üretilmiş ve `5d72ea1` commit'iyle kaydedilmiş.

| İş | Durum | Yer |
|---|---|---|
| Aşama 3 raporu (sürüm 4.3) | Var | `reports/stage3_methodology_tr.md` |
| Nihai üyelik fonksiyonları (`FINAL_MF`) | Var, 6 Aralık'ta onaylı | `pipeline/mf.py`, Aşama 4b raporu |
| Nested CV fold planı (306 bölme) | Var | `data/splits/` |
| Gerçek veride 612 kural tablosu (m = 0,5 ve 2) | Var, 25 bağımsız kontrolden geçti | `data/rules/` |
| m ve eşik seçimi | Yapılmadı | — |
| Mamdani, ANFIS, LR eğitimi ve performansı | Yapılmadı | — |
| MATLAB kontrolleri (K1–K19, M1–M6, P1) | Yapıldı: 85 PASS, 6 FAIL (K19), M6'nın gözle kontrolü bekliyor | `reports/stage5_3_report_tr.md` |

Bu dosyalara dokunmadım ve yeniden üretmedim. Karşılaştırılacak üç modelin hiçbirinin performansı henüz görülmedi, yani metodoloji hâlâ bu bilgi olmadan dondurulabilir. Görülmüş olan, Aşama 2 ve 3'teki tanımlayıcı analizler: tek değişkenli AUC'ler ve HR% için küçük lojistik modeller (2.4).

### 1.2 Bu turda yaptığım kontroller
- **Aşama 3 scriptleri:** Yedi sentetik scripti (biri Aşama 4'ün seçim kuralları testi) ve Macaristan uyum kontrolünü yeniden çalıştırdım. Macaristan kontrolü hedef değişkeni kullanmıyor.
  - Sekiz çıktının yedisi kayıtlı dosyayla birebir aynı.
  - `anfis108_stability_synthetic` çıktısındaki bütün sayılar aynı, ama kayıtlı dosyanın son satırı ("oracle AUC 0.788") mevcut scriptte üretilmiyor. Değeri ayrıca hesapladım: 0,7881. Yani sayı doğru, eksik olan yalnızca onu yazdıran satır.
- **Fold ve veri dosyaları:** Fold, parmak izi ve ham veri dosyalarının SHA-256 değerleri manifestle aynı.
- **Çalıştırmadıklarım:** Aşama 4'ün fold ve kural tablosu scriptleri ile testleri (`stage4_nested_cv_synthetic`, `stage4b`, `stage4c`, `stage4_folds_real_check`, `stage4d_rules_real_check`, `make_folds`, `make_rules`). Bunların sonuçlarını kayıtlı çıktılardan aktarıyorum.
- **Yeni script:** `validation/stage3_review_synthetic.py` ve çıktısı. Yalnızca sentetik veri kullanıyor, 6 kontrolün 6'sı geçti. Çıktısı iki çalıştırmada aynı.

### 1.3 m kararı
**Karar:** m ∈ {0,5, 2}, eşitlikte m = 2. m = 0,5 ancak iç CV'deki ortalama AUC'si en az 0,005 daha yüksekse seçilir. Mevcut 612 tablo iki adayı da kapsıyor, yeni tablo gerekmiyor.

**Kararın geçmişi:** {0,5, 2} 5 Aralık'ta kaydedildi, gerçek kural tabloları 6 Aralık'ta üretildi. 13 Aralık'ta {2, 5} yeniden gündeme geldi ve aynı gün geri alındı. Arada hesaplama yapılmadı, dosya değişmedi.

**Gerekçe** (izotonik adımdan önce, hastalık oranı %45,9 iken formülden; S hücrenin ağırlıklı desteği):

| | m = 0,5 | m = 2 | m = 5 (aday değil) |
|---|---|---|---|
| Tamamı hasta olan hücrenin "Yüksek" olması için gereken S | > 0,27 | > 1,09 | > 2,73 |
| S = 3 iken verinin payı | %86 | %60 | %38 |
| Sentetik etiketler, Düşük / Orta / Yüksek [S] | 18,9 / 45,0 / 44,0 | 15,1 / 82,4 / 10,5 | 9,1 / 98,9 / 0,0 |
| Sentetik Mamdani AUC [S] | 0,731 | 0,705 | 0,663 |

- Son tabloda 108 hücrenin yalnızca 31'inde S ≥ 3 olduğu için m = 5'in etiketleri "Orta"ya yığması beklenir. Bu, gerçek veride denenmedi.
- Sentetik sayılar yer tutucu üyelik fonksiyonlarıyla elde edildi.

**Bilinen sınırlılık:** m = 0,5 gürültüye daha açık. Bir hastanın çeyrek ağırlığı bile bir hücreyi "Yüksek" yapabilir ve skorun monotonluk ihlalleri daha sık (6.1). Bu riski m = 2'nin varsayılan olması sınırlıyor. Her dış katta etiket dağılımı raporlanır (4.4).

### 1.4 Mevcut belgelerde bulduğum tutarsızlıklar
Düzeltmeleri onayladınız, 13 Aralık 2026'da uygulandı. Aşağıdaki liste düzeltmeden önceki durumu anlatıyor.
1. Aşama 3 raporunun başlığı "gerçek veride kural üretimi henüz yapılmadı" diyor. 6 Aralık'tan sonra bu geçerli değil.
2. Aşama 4 raporu 5.2'nin son maddesi "Aşama 3 raporu ve betikleri değiştirilmedi, onay verirseniz…" diyor. Aynı bölümün başlığı ise düzeltmenin uygulandığını söylüyor.
3. Aşama 3 raporu hedefi "darlık ≥ %50" diye yazıyor. UCI belgesinde tanım "> 50% diameter narrowing" [D, `data/raw/heart-disease.names`]. Makalede kaynağın ifadesi kullanılmalı.
4. Aşama 3 raporunda "doğrulanamadı" diye geçen iki konu artık çözüldü: Nadeau & Bengio DOI'si ve `NumSamplePoints` varsayılanı (6.3).

---

## 2. Kesinleşen metodoloji kararları

### 2.1 Özet

| Konu | Karar | Gerekçe |
|---|---|---|
| Ana veri | UCI Cleveland, 303 kayıt. Hedef: num > 0 (164 negatif, 139 pozitif) | Beş girdinin hiçbirinde eksik değer yok [D] |
| Değerlendirme | 10 tekrar × 5 katlı nested CV. 70/30 bölme yok | 303 kayıtta tek bir bölme kararsız sonuç verir. Ayar seçimi ile performans tahmininin ayrılması seçim yanlılığını önler (Varma & Simon 2006) [D] |
| Girdiler | age, cp_asym, HR%, oldpeak, exang | İnvaziv olmayan, anjiyografi öncesi bilgiler. Macaristan verisinde de neredeyse tam |
| cp | İki kategori: cp = 4 → 1, cp = 1–3 → 0 | cp = 1, 2, 3 arasında hastalık oranı farkı gösterilemedi (p = 0,479). Kural sayısı 216 yerine 108. Tam veriyle görüldüğü için sızıntı beyanında yer alıyor |
| HR% | 100 × thalach / (208 − 0,7 × yaş) | Tanaka ve ark. 2001 [D]. 220 − yaş duyarlılık analizinde |
| Ana model | Mamdani, 108 kural, min / min / max / centroid. Çarpım operatörü yalnızca duyarlılık analizinde | Kurallar sözel ve tek tek okunabilir. Monotonluk sınırlılığı 6.1'de |
| Yön kısıtları | age +, HR% −, oldpeak +, exang +; cp kısıtsız | Klinik beklenti [V]. Cleveland'da yaşın tek başına ilişkisi her yerde artan değil: hastalık oranı 55–64 yaşta %63,0, ≥ 65 yaşta %48,8 (n = 41). Bu yüzden kısıtsız duyarlılık analizi önemli |
| m | {0,5, 2}, iç CV'de seçilir, eşitlikte 2 | 1.3 |
| ANFIS | A: her girdide 2 küme, 32 kural, epoch {10, 50}. 108 kurallı B′ çıkarıldı | 5.3 |
| Lojistik regresyon | Python'da, cezasız, aynı nested CV protokolü | 5.1, 5.2 |
| Macaristan | Yalnızca taşınabilirlik testi | Bölüm 3 |

### 2.2 Üyelik fonksiyonları (onaylı, `FINAL_MF`)

| Girdi | Kümeler ve parametreler | Kesişimlerin dayanağı |
|---|---|---|
| age | Genç [−1000 −1000 45 55], Orta [45 55 65 75], İleri [65 75 1000 1000] | 50 ve 70: ESC 2021 yaş **grupları** [D]. Klinik risk eşiği değil |
| HR% | Düşük [−1000 −1000 65 75], Azalmış [65 75 80 90], Yeterli [80 90 1000 1000] | 85: Lauer 1999 [D], ama kaynak 220 − yaş kullanıyor. 70: operasyonel [V] |
| oldpeak | Normal [−1000 −1000 0,5 1,5], Sınırda [0,5 1,5 2,5] (trimf), Belirgin [1,5 2,5 1000 1000] | 1 ve 2 mm: operasyonel. Kaynak metni okunamadı [V] |
| cp_asym, exang | [−1 −0,5 0,4 0,6] ve [0,4 0,6 1,5 2] | Yalnızca 0/1 için keskin gösterim |
| Çıktı (0–100) | Düşük [0 0 20 50], Orta [20 50 80], Yüksek [50 80 100 100] | Operasyonel [V]. 35 ve 65 komşu kümelerin kesişim noktaları |

Bütün geçiş genişlikleri operasyoneldir.

### 2.3 İzotonik kural tabanı: son gözden geçirme

**Adımlar** (her eğitim kümesinde ayrı uygulanır):
1. w_ir = min_j μ_j(x_ij): i kaydının r hücresindeki ağırlığı.
2. S_r = Σ_i w_ir ve Y_r = Σ_i w_ir·y_i.
3. p̃_r = (Y_r + m·p₀) / (S_r + m) ve v_r = S_r + m. p₀, o eğitim kümesinin hastalık oranı.
4. p* = argmin Σ_r v_r (q_r − p̃_r)², 270 komşu çift için q_r ≤ q_r′ kısıtıyla.
5. Etiket **yuvarlanmamış** p* ile: p* < 0,35 Düşük, 0,35–0,65 Orta, > 0,65 Yüksek. Yuvarlama yalnızca raporlama için.
6. 0,35 ya da 0,65'e 1e-6'dan yakın hücreler işaretlenir.

**Matematiksel kontrol:**

| Soru | Sonuç |
|---|---|
| Neden v = S + m? | Adım 3 ve 4 birlikte tek bir problemi çözer: Σ S_r (q_r − Y_r/S_r)² + m Σ (q_r − p₀)². İki amaç fonksiyonu yalnızca sabit bir sayı kadar farklı. Cebirle gösterilebiliyor, sayısal olarak da doğrulandı (fark ≤ 6e-14) [S]. Yani ağırlık keyfi değil: m, p₀'a doğru cezanın gücü |
| Çözüm tek mi? | Evet. m > 0 olduğu için her v_r > 0, amaç fonksiyonu kesin konveks, kısıt kümesi konveks |
| p* aralık dışına çıkar mı? | Hayır. Blok içi ağırlıklı ortalamalardan oluşur, [0, 1] içinde kalır |
| Boş hücre? | p̃ = p₀, ağırlık m. Değeri komşu kısıtlar belirler. Kısıt etkilemezse etiketi "Orta" olur |
| Sayısal güvenilirlik | Her çözüm KKT koşullarıyla onaylanıyor (≤ 1e-8). NNLS başarısız olursa kesin bölümleme algoritması devreye giriyor. Benzer bir özyinelemeli bölümleme Luss ve ark. (2012) tarafından tanımlanmış [D, özet] |
| 1e-6 işareti yeterli mi? | Evet. Çözücü hatası 1e-14 düzeyinde, yani işaretlenmeyen bir hücrenin etiketi sayısal hatayla değişemez |

**Makalede açık yazılması gereken üç nokta:**
- **S_r hasta sayısı değil.** Geçiş bölgesindeki bir kayıt birden çok hücreye ağırlık veriyor. Sentetik veride Σ S_r / n ortalama 1,18 [S]. "S_r ≥ 3", "en az 3 hasta" diye yazılmamalı.
- **"Orta" etiketi iki anlama gelebilir:** orta düzey risk ya da yetersiz veri. Kural tablosunda S_r ve "veri destekli" işareti birlikte verilmeli.
- **Monotonluk garantisi kural tablosu için geçerli, model skoru için değil** (6.1).

**Sentetik doğrulama sonuçları** (`isotonic_synthetic.py`, bu turda yeniden çalıştırıldı, aynı sonuç) [S]:

| Test | Sonuç |
|---|---|
| Elle çözülebilen 3 örnek | Birebir aynı |
| Kısıt yapısı | 108 hücre, 270 kısıt, cp grupları arasında kısıt yok |
| Bilerek eklenen sıra ihlali | Düzeltildi (0,05 → 0,80) |
| KKT kalıntısı (40 çözüm) | ≤ 1,4e-15 |
| Hücre sırasını karıştırma | Fark ≤ 1,7e-15 |
| Bağımsız çözücü (SLSQP) | Fark ≤ 1,2e-8 |
| Etiketlerde sıra ihlali | 0 |
| Eşiğe 1e-6'dan yakın hücre | 0 |

Bu testler m ∈ {2, 5} ile yapıldı ve algoritmanın doğruluğunu sınıyor; sonuç m değerine bağlı değil. Kayıtlı gerçek veri tablolarında da (m = 0,5 ve 2) eşiğe bu kadar yakın hücre yok (Aşama 4 raporu, 9.4).

### 2.4 Tasarım düzeyinde sızıntı (makalede yazılacak)
Nested CV, veriye bakılarak önceden verilmiş kararların etkisini ortadan kaldırmaz. Aşama 2 ve 3'te 303 kaydın tamamında hastalık oranları ve tanımlayıcı AUC'ler incelendi (ör. tek başına HR% 0,717; örneklem içi yaş + HR% (220 − yaş) modeli 0,751):
- Girdi seçimi, cp'nin ikiye indirilmesi ve HR% formülü bu analizlerden sonra kararlaştırıldı.
- **Önceki raporda yeterince açık yazılmayan nokta:** HR% için < 70 / 70–84 / 85–99 / ≥ 100 ve oldpeak için 0 / (0,1] / (1,2] / > 2 dilimlerindeki hastalık oranları görülmüştü. Bunlar nihai kesişimlerle (70/85 ve 1/2) örtüşüyor. Kesişimlerin gerekçesi kaynak ya da operasyonel seçim olsa da, bu dilimlerin sonuçla ilişkisi önceden biliniyordu.
- Yaş kesişimleri (50/70) incelenen yaş dilimleriyle (45/55/65) örtüşmüyor.
- m adayları gerçek kural tabloları üretilmeden önce, yalnızca sentetik sonuçlarla belirlendi (1.3).

Beklenen etki, Cleveland performansının bir miktar iyimser olması. Büyüklüğü bu tasarımla ölçülemez.

---

## 3. Macaristan verisi için kırpmasız yaklaşım

### 3.1 Aralık dışı değer var mı?
Yalnızca girdiler, hedef kullanılmadı [D, `hungarian_compat_output.txt`]:

| Girdi | Model tanım aralığı | Cleveland min–max | Macaristan min–max | Model aralığı dışında | Cleveland gözlemi dışında |
|---|---|---|---|---|---|
| age | 25–80 | 29–77 | 28–66 | 0 | 1 kayıt (28 yaş) |
| HR% | 40–130 | 44,1–114,6 | 47,8–104,4 | 0 | 0 |
| oldpeak | 0–6,5 | 0–6,2 | 0–5,0 | 0 | 0 |

28 yaş, Genç kümesinin tam üyelik bölgesinde (≤ 45). 29 yaşla aynı üyelikleri alıyor. **Kırpma gerekmiyor.**

### 3.2 Aralık dışında fonksiyonlar nasıl davranıyor?
Macaristan'da böyle bir değer yok, ama davranış teknik olarak incelendi. Tablo, tek bir girdi aralık dışına çıkarıldığında kırpılmamış ve kırpılmış çıktı arasındaki en büyük farkı gösteriyor (0–100 ölçeğinde, 400 sentetik kayıt) [S]:

| Değer | Mamdani | ANFIS A | Lojistik regresyon |
|---|---|---|---|
| age 81 (sınır + 1) | 0 | 2,8 | 1,8 |
| age 85 (sınır + 5) | 0 | 12,1 | 8,7 |
| HR% 145 (sınır + 15) | 0 | 19,6 | 18,9 |
| oldpeak 7 (sınır + 0,5) | 0 | 10,4 | 7,2 |

- **Mamdani:** Açık omuzlar yüzünden dıştaki küme üyeliği 1'de kalıyor. Aralık dışı değer, sınırdaki değerle aynı sonucu veriyor.
- **Kapalı omuz kullanılsaydı** hiçbir kural ateşlenmez ve çıktı sessizce 50 olurdu. Açık omuz ve `NoRuleFiredMessage = "error"` bu yüzden seçildi.
- **ANFIS:** gbell fonksiyonları hiçbir yerde sıfır olmadığı için sonuç üretiyor, ama bu bir ekstrapolasyon. Sayılar başlangıç fonksiyonlarıyla hesaplandı; eğitimden sonra değişir [M].
- **LR:** Log-odds doğrusal olarak uzuyor.
- **±1000 dışı:** Girdi doğrulaması reddediyor, kırpmıyor.

**Neden otomatik kırpma yok:** Kırpma Mamdani'yi hiç etkilemezken ANFIS ve LR'nin çıktısını değiştirir. Yani üç modele eşit davranmaz ve karşılaştırmayı bozar.

**MATLAB tarafı:** Belge, aralık dışı girdide "corresponding rules in the fuzzy system can have unexpected firing strengths" diyor ve varsayılan davranış uyarı vermek [D]. Girdinin kırpıldığına dair bir ifade bulunamadı. Bu, kırpılmadığı anlamına gelmez; denenecek (M5) [M].

### 3.3 Asıl risk aralık değil, veri desteği
Bir hastanın her değeri aralık içinde olabilir, ama değerlerin **birleşimi** Cleveland'da hiç görülmemiş olabilir. 303 kayıtla üretilen son tabloda 108 hücrenin 9'u boş, yalnızca 31'i veri destekli (S ≥ 3).

S, m'ye bağlı değil. Bu yüzden bu sayılar iki m adayı için de aynı.

**Karar:** Modeller dondurulduktan sonra, Macaristan'da düşük destekli kurallara düşen kayıtların oranı raporlanır.
- Her kayıt için en güçlü ateşlenen kural bulunur.
- Son modelin S değerine göre üç grup ayrı verilir: veri destekli (S ≥ 3), az destekli (0 < S < 3), boş (S = 0). **Düşük destekli oranı**, son iki grubun toplamıdır.
- Yalnızca girdileri kullanan bir tanıdır. Hiçbir ayarı etkilemez ve kayıt çıkarmak için kullanılmaz.
- **Eşitlik kuralı (onaylı):** İki ya da daha fazla kural en yüksek güçte ateşlenebilir (örneğin tam 50 yaşında). Bu durumda eşit güçteki **bütün** kurallar incelenir, hiçbiri diğerine tercih edilmez. En az biri düşük destekliyse kayıt düşük destekli olarak işaretlenir. Uygulama: `pipeline/mamdani.py`, `support_summary`.

### 3.4 Kurallar
1. `processed.hungarian.data` kullanılır. Girdisi eksik 1 kayıt çıkarılır: **293 kayıt.**
2. 13 özelliği birebir aynı olan çift (satır 101 ve 102) ana analizde kalır. Aynı hasta mı yoksa iki ayrı hasta mı olduğu bilinmiyor. Duyarlılık analizinde biri çıkarılır: **292 kayıt.**
3. Üç model aynı kayıtlarda, dondurulmuş parametreler ve dondurulmuş eşiklerle **bir kez** değerlendirilir.
4. Bir model geçerli sonuç üretemezse kayıt sessizce çıkarılmaz. Değerlendirme durur ve raporlanır.
5. Kırpma, aralık dışı değer olmadığı için gerekmiyor. İleride zorunlu olursa yalnızca duyarlılık analizi olur ve üç modele birlikte uygulanır.
6. Birincil ölçüt AUC. Model farkları aynı kayıtlar üzerindeki ilişkili ROC eğrileri için DeLong testiyle incelenir [K].

### 3.5 Sonuçların yorumlanması

| Farklılık | Cleveland | Macaristan | Olası etkisi |
|---|---|---|---|
| Hastalık oranı (UCI belgesi) [D] | 139/303 = %45,9 | 106/294 = %36,1 | Precision ve accuracy doğrudan etkilenir |
| Medyan yaş | 56 | 49 | Hasta profili farklı |
| Medyan HR% | 90,8 | 80,5 | Aynı eşik farklı orana "düşük" der |
| oldpeak = 0 | %33 | %64 | Daha fazla eşit skor, daha az ayrım |
| oldpeak'teki farklı değer sayısı | 40 | 10 | Macaristan'da ölçüm daha kaba kaydedilmiş |
| Beta bloker | Bilinmiyor | 18/292 | HR%'yi düşürebilir |

**Yorum sırası** (Debray ve ark. 2015'in üç adımı [D, özet]):
1. Önce iki grubun girdi dağılımları karşılaştırılır.
2. Sonra performans raporlanır.
3. Sonra performans, profil farkı ışığında yorumlanır.

- AUC hastalık oranına doğrudan bağlı değildir. Rastgele bir hasta ile rastgele bir sağlıklı kişinin doğru sıralanma olasılığıdır (Hanley & McNeil 1982) [D, özet]. Ama hasta profili değişince AUC de değişebilir (Vergouwe ve ark. 2010) [D, özet].
- Bu yüzden düşük bir AUC tek başına "model yanlış", yüksek bir AUC da "model klinik olarak geçerli" demek değildir.
- Dondurulmuş eşikle bulunan sensitivity ve specificity'nin kayması, eşiğin taşınamadığını gösterebilir. AUC ile ayrı yorumlanır.
- Macaristan'ın egzersiz protokolü kodları çözülemedi. Protokol hakkında iddia yazılmayacak.

**Beyan:** Macaristan'ın genel hastalık oranı (%36,1) Aşama 2'de görüldü ve zaten UCI belgesinde yayımlı. Proje scriptlerinde girdilerle hedef arasındaki ilişkiyi inceleyen bir analiz bulmadım.

---

## 4. Nested CV değerlendirme protokolü

### 4.1 Sabit tanımlar

| Öğe | Değer |
|---|---|
| Dış döngü | 10 tekrar × katmanlı 5 kat = 50 dış kat. Eğitim 242–243, test 60–61 kayıt |
| İç döngü | Her dış eğitim kümesinde katmanlı 5 kat. Eğitim 193–195, doğrulama 48–49 kayıt |
| Son model bloğu | 303 kaydın tamamında katmanlı 5 kat (`repeat = 0`) |
| Bölücü | scikit-learn `StratifiedKFold(shuffle=True)` |
| Tohum | 20261205. Alt tohumlar `SeedSequence([20261205, tekrar(, kat)])` ile; 61 tohum manifestte |
| Asıl kaynak | `data/splits/cleveland_nested_cv_folds.csv`, SHA-256 `6ad79ef6…89db` |
| Sürümler | Python 3.11.2, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, pandas 3.1.2 |

Plan kayıtlı. Yeniden üretilmeyecek, yalnızca okunacak. Kütüphane sürümü değişirse tohum aynı sonucu vermeyebilir, bu yüzden bağlayıcı olan CSV dosyasıdır.

### 4.2 Adımlar
Her dış kat (t, k) için:

1. **Okuma.** Fold dosyası okunur, hash ve parmak izleri kontrol edilir.
2. **Doğrulama.** Üç modele aynı girdi kontrolü uygulanır. İkili girdi 0/1, sürekli girdi sonlu ve |x| ≤ 1000 olmalı.
3. **İç döngü.** Her iç kat j ve her aday için model, j dışındaki iç katlarda eğitilir; j'deki skorlar kaydedilir.
   - Mamdani adayları: m ∈ {0,5, 2}
   - ANFIS adayları: epoch ∈ {10, 50}
   - LR: tek model, aday yok. İç döngü yalnızca eşik için gereken skorları üretir
4. **Aday seçimi.** Ölçüt, 5 iç katın AUC **ortalamasıdır.** Önceden belirlenen aday (m = 2, epoch = 10) ancak diğeri en az 0,005 daha iyiyse değişir.
5. **Eşik seçimi.** Seçilen adayın iç doğrulama skorları birleştirilir; her kayıt bir kez yer alır. Youden indeksini en yüksek yapan eşik alınır, eşitlikte en düşük eşik. Kural: skor ≥ eşik ise pozitif.
6. **Yeniden eğitim.** Seçilen ayarla model dış eğitim kümesinin tamamında eğitilir. Seçim ve eşik dondurulur.
7. **Dış test.** Dış test katı **bir kez** puanlanır. Sonuç görüldükten sonra hiçbir şey değiştirilmez.
8. **Kayıt.** Skorlar, ölçütler ve tanılar kaydedilir (4.4).

**Son model:** 3–6. adımlar son model bloğunda uygulanır. Bu model kural tablosu, MATLAB şekilleri ve Macaristan testi için kullanılır. Performansı nested CV'nin sonucu olarak sunulmaz.

**Toplam iş:** Mamdani 612 tablo (hazır), ANFIS 561 eğitim (255 × 2 + 51), LR 306 eğitim (255 + 51).

### 4.3 Ölçütler ve özetleme

| Konu | Kural | Neden |
|---|---|---|
| Birincil ölçüt | 50 dış katın AUC ortalaması | Önceden sabitlendi |
| AUC'de eşit skorlar | Eşit çift ½ sayılır. Üç model için **tek** Python fonksiyonu | Mamdani çok sayıda eşit skor üretiyor: sentetik testte 61 kayıttan ortalama 23–36 farklı skor [S]. Araçlar eşitliği farklı işlerse karşılaştırma bozulur |
| Skorların yuvarlanması (kesinleşti) | AUC ve eşikten önce skorlar 0–100 ölçeğinde 9 ondalığa yuvarlanır. Üç modele aynı kural uygulanır. Kural etiketleri yine yuvarlanmamış p* ile belirlenir | Gerçekte eşit skorlar ~1e-14 farkla hesaplanabiliyor. Sentetik bir katta 61 kaydın 41'i 50,0 aldı, ama bu grup dörde bölündü ve AUC 0,57 yerine 0,45 çıktı [S]. m seçimindeki 0,005 payı bundan etkilenir. Yuvarlamayla 6, 9 ve 12 ondalık aynı sonucu verdi |
| Diğer ölçütler | Accuracy, sensitivity, specificity, precision, F1 | CLAUDE.md |
| Tanımsız precision | Pozitif tahmin yoksa "tanımsız" yazılır, 0 yazılmaz. Ortalama, tanımlı katlar üzerinden alınır ve tanımsız kat sayısı yanında verilir | 0 yazmak ortalamayı gizlice düşürürdü |
| Confusion matrix | İkisi birlikte verilir: (1) 10 tekrarın **ortalama** matrisi, toplamı 303; (2) bütün dış kat tahminlerinin **toplam** matrisi, toplamı 3030 | Ortalama matris hasta ölçeğinde okunur, toplam matris ham sayıları gösterir. Toplam matriste her hasta 10 kez yer alır; altına "3030 tahmin, 303 hasta" yazılır. Toplam, ortalamanın 10 katıdır, yani ek kanıt değildir |
| Belirsizlik | Standart sapma ve 2,5–97,5 yüzdelikleri. "Güven aralığı" denmez | Katlar ortak kayıt kullandığı için bağımsız değil; olağan varyans tahmini fazla küçük (Bates ve ark. 2023) [D, özet] |
| Model farkı | Aynı katlarda eşleştirilmiş AUC farkı | Kat zorluğu iki modelde aynı |
| Test (gerekirse) | Düzeltmeli t: ortalama(d) / √[(1/50 + n_test/n_eğitim) · s²_d], serbestlik derecesi 49 | Formül Nadeau & Bengio (2003) metninde okundu [D]. Makale formülü rastgele tekrarlı bölme için veriyor. Tekrarlı k-katlı CV'ye uygulanması yaklaşıktır (Bouckaert & Frank 2004 [K]) |

**Yuvarlama kontrollerinin sonucu** (5.1, yalnızca sentetik veri):
- Mamdani'de yuvarlama gerçek eşitlikleri geri getiriyor. AUC, seçilen aday ve eşik, kesirli aritmetikle hesaplanan gerçek sıralamanın verdiğiyle birebir aynı.
- Hiçbir modelde farklı iki skor yanlışlıkla eşitlenmedi.
- **Sınırlılık:** ANFIS'in yerini tutan Sugeno modelinde bazı skorlar matematiksel olarak tam 0, ama çözücü bunları küçük bir hatayla hesaplıyor. 12.200 skor kümesinden 1'inde hata 1,6e-9'a çıktı ve 9 ondalık eşitliği geri getirmedi (AUC 0,7517; doğrusu 0,7526).
- **Koruma:** Birbirine 1e-8'den yakın iki skor yuvarlamadan sonra hâlâ farklıysa hesap durur ve raporlanır.
- **Bu korumanın sınırı:** Yalnızca küçük hataları yakalar. Çözücünün hatası 1e-8'den büyükse eşitlik bozulur ve koruma bunu görmez. Python denemesinde klasik özyinelemeli en küçük kareler yönteminin hatası 1e-4'ün üzerine çıktı. O düzeyde hiçbir ondalık sayısı yetmez.
- MATLAB'ın hangi yöntemi kullandığı belgede yazmıyor. Bu yüzden K19 gerçek veriden önce zorunlu.

### 4.4 Her dış katta kaydedilecek tanılar
- **Mamdani:** Seçilen m, etiket dağılımı, boş ve destekli hücre sayısı, eşiğe yakın hücreler, hiç kural ateşlenmeyen kayıt (beklenen 0), farklı skor sayısı.
- **ANFIS:** Seçilen epoch, [0, 1] dışı tahmin oranı, NaN/Inf, uyarılar, en büyük sonuç parametresi, ikili üyelik parametrelerinin değişip değişmediği.
- **LR:** Yakınsama, katsayılar, ayrışma (separation) belirtisi.
- **Ortak:** Reddedilen kayıtlar ve nedenleri, aralık dışı değer sayısı, precision'ın tanımsız olup olmadığı.

**Durdurma kuralı:** NaN/Inf, MATLAB tekillik uyarısı, yakınsamayan LR ya da hash uyuşmazlığında çalışma durur ve size raporlanır. Kat atlanmaz.

### 4.5 Duyarlılık analizleri
Aynı fold'larla ve aynı protokolle yapılır. Ana model bunlara göre seçilmez.
1. cp dört kategorili (216 hücre)
2. HR% için 220 − yaş
3. Yön kısıtları kapalı (p* = p̃)
4. Macaristan'da tekrar eden kayıt çıkarılmış (n = 292)
5. AND ve implication için çarpım operatörü (kurallar 6.1'de)
6. ANFIS başlangıç hassasiyeti: 20 sabit başlangıç; AUC, eşik, sınıf ve skor değişimi (protokol: `reports/stage5_4_freeze_tr.md`, Bölüm 6)

---

## 5. Mamdani–ANFIS–lojistik regresyon karşılaştırması

### 5.1 Adil karşılaştırma için ortak koşullar

| Koşul | Uygulama |
|---|---|
| Aynı kayıtlar ve aynı bölmeler | Tek fold dosyası; parmak iziyle kontrol. MATLAB tarafı aynı parmak izlerini üretmeli [M] |
| Aynı bilgi | Beş girdi ve aynı türetme formülleri. Hiçbir model ek değişken görmez |
| Aynı girdi kontrolü | Tek doğrulama kuralı; modele özgü kayıt çıkarma yok |
| Benzer ayar bütçesi | Mamdani 2 aday, ANFIS 2 aday, LR 0. Aynı seçim ölçütü ve aynı eşitlik payı |
| Aynı eşik yöntemi | Youden; her modelin kendi ham skorunda, yalnızca iç CV skorlarıyla |
| Aynı ölçüt kodu | Skorlar dışa aktarılır, bütün ölçütler tek Python kodunda hesaplanır |
| Kırpma yok | ANFIS çıktısı AUC, eşik ve sınıflandırma ölçütleri için ham kullanılır. 0–100 risk ölçeğinde gösterilmez |
| Aynı aşama | LR Python'da, Mamdani ve ANFIS MATLAB'da çalışır, ama üçü aynı aşamada değerlendirilir. LR sonucu önceden görülmez |
| Sonuçtan sonra değişiklik yok | Dış test sonucu görüldükten sonra hiçbir modelin ayarı değişmez |

### 5.2 Eşitlenemeyen farklar

| Özellik | Mamdani | ANFIS A | Lojistik regresyon |
|---|---|---|---|
| Öğrenilen | 108 kural etiketi (3 seviye) | 32 sabit + 18 gbell parametresi | 6 katsayı |
| Önceden verilen bilgi | Üyelik fonksiyonları ve risk yönleri | Yalnızca yapı | Doğrusal log-odds biçimi |
| Çıktı | 0–100 skor, olasılık değil | Sınırsız sayı | Olasılık |
| Yön garantisi | Kural tablosunda var, skorda yok (6.1) | Yok | Her girdide tek yön, ama yönü veri belirler |
| Yorumlanabilirlik | Sözel kurallar | Sayısal sonuçlu kurallar | Odds oranları |

**Makale için iki sonuç:**
- Mamdani uzman bilgisi alıyor, diğerleri almıyor. Bu bir haksızlık değil, yöntemin parçası. Ama açıkça yazılmalı.
- Gözlenen fark **tek bir algoritmaya atfedilmez.** Kural sayısı, operatörler, öğrenme yöntemi ve kısıtlar aynı anda değişiyor.

Kalibrasyon ve Brier skoru karşılaştırılmaz, çünkü Mamdani skoru bir olasılık değil.

**Lojistik regresyon:** Cezasız en büyük olabilirlik. Tam ya da yarı-tam ayrışmada katsayılar sonlu olmaz (Albert & Anderson 1984) [D, özet]; bu yüzden her katta kontrol edilir. scikit-learn'de cezasız model `C=np.inf` ile kurulur [D].

### 5.3 ANFIS yapısı

**Karar:** Karşılaştırmadaki tek ANFIS yapısı A (32 kural). 108 kurallı B′ çıkarıldı, duyarlılık analizi olarak da eklenmeyecek.

**Gerekçe:**
1. **Tanımlanabilirlik:** Sonuç parametreleri bu veriyle tek olarak belirlenemiyor.
2. **Yetersiz veri desteği:** Bir blokta 27 sabit için yalnızca 19 kayıt var.
3. **Rank eksikliği ve sayısal kararsızlık:** Benzer boyuttaki sentetik verilerde görüldü [S].

[0, 1] dışı tahminler ve sentetik AUC gerekçe **değildir**.

**Nasıl ortaya çıkıyor:** İkili girdiler keskin olduğu için sonuç parametreleri dört ayrı bloğa bölünür (cp_asym × exang). Bir blokta kayıt sayısı sabit sayısından azsa en küçük kareler çözümü tek olamaz.

| | **A: [2 2 2 2 2], 32 kural** | **B′: [3 2 3 3 2], 108 kural** |
|---|---|---|
| Blok başına sabit | 8 | 27 |
| En küçük blokta Cleveland kaydı (cp_asym = 0, exang = 1) [D, `stage3_analysis_output.txt`] | 19 | 19 |
| Tüm veride zorunlu rank eksikliği | Sayımdan doğmuyor | **En az 8** (27 − 19) |
| İç eğitimde bu blokta beklenen kayıt (19 × 0,64) | yaklaşık 12 | yaklaşık 12 |
| Sentetik rank eksikliği, medyan (n = 194 / 242 / 303) [S] | 0 / 0 / 0 | 12 / 7 / 4 |
| Sentetik koşul sayısı, medyan [S] | yaklaşık 4e2–7e2 | yaklaşık 3e19–2e20 |
| Toplam normalize ateşlemesi 0,5'ten küçük kural, medyan [S] | 2 / 1 / 0 (32 kural içinde) | 64 / 60 / 55 (108 kural içinde) |

- B′ için çözüm tek olmadığından sonuç, çözücünün sonsuz çözüm arasından hangisini seçtiğine bağlı olurdu.
- Aynı 108 hücre Mamdani'de sorun değil: her hücre p₀'a doğru çekiliyor ve sıra kısıtları var, bu yüzden çözüm tek (2.3).

**Makalede nasıl raporlanacak:** Karşılaştırmanın **metodolojik sınırlılığı** olarak, yukarıdaki üç gerekçeyle yazılır. Sayısal kararsızlığın yalnızca sentetik veride görüldüğü ve B′'nin gerçek veri performansının değerlendirilmediği açıkça belirtilir. [0, 1] dışı tahmin ve AUC bulguları depoda kayıtlı kalır (`anfis108_stability_synthetic_output.txt`), makalede gerekçe olarak kullanılmaz.

**A'nın durumu:**
- 50 etkin parametre (18 gbell + 32 sabit); iç eğitimde parametre başına yaklaşık 3,9 kayıt.
- Sentetik testte kararlı, ama tek tekrarlarda rank eksikliği 2'ye, koşul sayısı 5e17'ye kadar çıktı [S].
- En küçük blokta 8 sabit için yaklaşık 12 kayıt var, yani pay dar. **K8–K11 bu yüzden korunuyor.** A'nın gerçek veride güvenilir olduğu henüz gösterilmedi.

**A için MATLAB'da doğrulanacak noktalar:**

| Nokta | Belgede yazan | Ne yapılacak |
|---|---|---|
| Eğitim fonksiyonu | `anfis` R2026a'dan beri önerilmiyor, yerine `tunefis` [D] | K2: ikisi sentetik veride karşılaştırılacak |
| **İkili girdileri sabit tutma** | `tunefis`, ANFIS yönteminde `paramset`'i yok sayıyor: "ANFIS requires all input and output membership function parameters to be tunable" [D] | Parametreler ayarla dondurulamıyor. Tek yol, 0 ve 1'de gradyanı sıfır olan trapmf. K6 bu yüzden belirleyici |
| Sonuç türü | `genfis` varsayılanı `"linear"` [D] | `"constant"` **açıkça** yazılmalı; yoksa A'da 32 yerine 192 sonuç parametresi oluşur |
| Epoch'un anlamı | Dönen model, **eğitim** hatasının en küçük olduğu epoch'a ait [D] | Epoch {10, 50} üst sınırdır. `ValidationData` boş bırakılmalı |
| Varsayılanlar | Epoch 10, adım 0,01, azalma 0,9, artış 1,1, hibrit yöntem [D] | Değiştirilmeyecek, açıkça yazılacak |
| Başlangıç fonksiyonları | "uniformly partitioning the input variable ranges"; formül yok [D] | K4: aralıkların model tanım aralığı olduğu doğrulanacak |
| En küçük kareler yöntemi | Belgede yok | K8–K11: rank, koşul sayısı, uyarı, NaN |

**Karar sırası değişmedi:** trapmf (K6 geçerse) → F0 (K6 kalır, K7 geçerse) → F3, yani Python'da ANFIS (ikisi de kalırsa). Trapmf gradyanının sıfır olduğu şu ana kadar **yalnızca Python'da** gösterildi. MATLAB doğrulaması değildir.

---

## 6. Henüz doğrulanması gereken teknik konular

### 6.1 Kural tablosu monoton, model skoru değil
İzotonik adım, risk artınca kural etiketinin düşmemesini garanti ediyor. Mevcut raporlarda Mamdani **skorunun** da böyle davrandığı hiç sınanmamıştı. Sınadım ve böyle olmadığını gördüm.

**Somut örnek** (sentetik tablo; yalnızca oldpeak değişiyor, diğer girdiler sabit):

| oldpeak | 0,50 | 0,75 | 1,00 | 1,25 | 1,50 | 2,00 | 2,50 |
|---|---|---|---|---|---|---|---|
| Skor | 19,7 | 28,1 | **31,6** | **28,1** | 28,1 | 36,1 | 50,0 |

ST depresyonu 1,00'den 1,25 mm'ye çıkınca skor 3,5 puan **düşüyor.** Nedeni: 1,00'de iki Düşük kural yarı yarıya ateşleniyor, 1,25'te biri 0,75'e çıkıyor. max yalnızca en güçlüsünü aldığı için "Düşük" ağırlaşıyor.

**Ne kadar yaygın** (40 sentetik tablo, 135.864 noktalık ızgara) [S]:

| m | Operatör | İhlal içeren tablo | İhlal eden komşu çift | En büyük toplam düşüş |
|---|---|---|---|---|
| 0,5 | min (ana model) | 20/20 | %5,2 | 5,8 puan |
| 2 | min (ana model) | 20/20 | %1,6 | 4,8 puan |
| 0,5 | çarpım (referans) | 15/20 | %0,02 | 1,4 puan |
| 2 | çarpım (referans) | 0/20 | %0 | 0 |

- Örnekleme 101'den 1001 noktaya çıkınca ihlaller sürüyor, yani sayısal bir yapaylık değil.
- **Literatürle uyumlu:** Van Broekhoven & De Baets (2009), monoton kural tabanının tek başına yetmediğini söylüyor. Birden çok girdide çarpım t-normunu ve "smooth" bir kural tabanını öneriyor [D, özet; tam metin okunmadı].
- Gerçek veri tablolarında bu kontrolü yapmadım, çünkü bu turun kapsamı dışında.

**Metodolojik etkisi:**
- **Korunan:** Kural etiketlerinin sırası. Tek bir kuralın tam ateşlendiği noktalarda skor da sıralı (18,3 / 50 / 81,7).
- **Bozulan:** Kümeler arası geçiş bölgeleri. Skorları yakın iki hastanın sırası değişebilir, 35 ya da 65 sınırındaki bir hasta kategori değiştirebilir.
- **Sonucu:** Makalede "risk faktörü arttıkça skor hiç düşmez" yazılamaz.

**Karar:** min/max ana model olarak kalır. Makalede skorun monotonluğunun garanti edilmediği açıkça yazılır. Gerekçe:
- Onaylı tasarım bu ve mevcut tabloların ağırlıkları min ile hesaplandı.
- Klasik Mamdani yapısı ve MATLAB'ın varsayılanı [D], yani literatürle karşılaştırılabilir.
- Çarpım operatörü de her kural tabanında tam garanti vermiyor.

**Çarpım operatörüyle duyarlılık analizinin kuralları** (önceden sabitlendi):
1. Yalnızca AND ve implication çarpım olur. Aggregation (max) ve centroid aynı kalır.
2. Aynı fold'lar ve ana modelle **aynı kural tabloları** kullanılır. Bu analiz için ayrı tablo üretilmez.
3. m ve eşik, çarpım skorlarıyla iç CV'de yeniden seçilir.
4. Eşleştirilmiş AUC farkı, monotonluk ihlal oranı, en büyük ters düşüş ve kategori değiştiren hasta oranı raporlanır.
5. Sonuç ne olursa olsun ana model **değişmez.**

**Açıkça raporlanacak sınırlılık:** Kural tabloları min ağırlıklarıyla oluşturuldu. Bu yüzden analiz yalnızca çıkarım operatörünün etkisini gösterir, baştan çarpımla kurulmuş bir modelin sonucunu göstermez.

### 6.2 MATLAB'a bağlı konular
**Güncelleme:** Kontroller 5.3'te çalıştırıldı; sonuçlar `reports/stage5_3_report_tr.md` belgesinde. K6 ve M4 geçti, K19 başarısız. Aşağıdaki liste kontrollerden önce yazıldı. Aşama 3 raporundaki K1–K18 ve M1–M6 listesine 5.2'de iki kontrol eklendi: K19 (ANFIS çözücüsünün hata düzeyi) ve P1 (fold'ların MATLAB'da aynı okunması). En kritik olanlar:

| Kontrol | Neden kritik |
|---|---|
| K6, K7 | ANFIS'te ikili girdi yöntemini belirliyor |
| K8–K11 | ANFIS'in sayısal olarak güvenilir olup olmadığını gösteriyor |
| K16, M4 | Python ile MATLAB aynı sonucu veriyor mu (≤ 1e-6) |
| M2 | `NoRuleFiredMessage = "error"` gerçekten durduruyor mu |
| M5 | Aralık dışı girdi kırpılıyor mu |
| K19 | 9 ondalık yuvarlama ANFIS için yeterli mi |

**K8 için not:** `evalfis`, birden çok satır verildiğinde kural ateşlemesini yalnızca **son satır** için döndürüyor [D]. Ateşleme matrisi kayıt kayıt çağrılarak kurulmalı.

**Ekran görüntüleri için not:** R2026b'de eski Rule Viewer penceresi yok. [`ruleview`](https://www.mathworks.com/help/fuzzy/ruleview.html), Fuzzy Logic Designer'ın "Rule Inference" belgesini açıyor ve ileride kaldırılacak [D]. Makalenin Rule Viewer şekli bu sürümde oradan alınır.

### 6.3 Bu turda netleşen konular
- **`NumSamplePoints` varsayılanı 101** [D]. MATLAB'ın centroid formülü Σμx/Σμ, Python'dakiyle aynı [D]. Ulaşılabilir skor aralığı 18,31–81,69 bu belgeyle uyumlu. Ama MATLAB'da ölçülene kadar (M3) MATLAB sonucu olarak sunulmayacak.
- **Nadeau & Bengio (2003)** DOI'si doğrulandı: 10.1023/A:1024068626366.

### 6.4 Kaynakla desteklenmeyen ya da doğrulanmamış iddialar

| İddia | Durum | Makalede nasıl yazılmalı |
|---|---|---|
| oldpeak 1 ve 2 mm klinik eşik | Fletcher 2013 ve Gibbons 2002 tam metni okunamadı | "operational breakpoints" |
| HR% 70 klinik eşik | Operasyonel | "operational" |
| HR% 85 = kronotropik yetersizlik | Kaynak 220 − yaş kullanıyor, model Tanaka | Eşdeğer olmadığı yazılmalı |
| Yaş 50/70 risk eşiği | Kılavuzda yaş grubu, risk eşiği değil | "age-group boundaries" |
| p* eşikleri 0,35 / 0,65 ve çıktı kümeleri | Operasyonel | Klinik risk sınırı denmemeli |
| Geçiş genişlikleri (5 yıl, 5 puan, 0,5 mm) | Operasyonel | "operational" |
| Yaş yönü + | Cleveland'da ≥ 65 grubunda tek değişkenli oran düşüyor | Varsayım ve kısıtsız duyarlılık analizi |
| ANFIS A gerçek veride iyi çalışır | Gösterilmedi | İddia edilmemeli |
| ANFIS B′ gerçek veride kötü tahmin yapar | Değerlendirilmedi. Gösterilenler: çözümün tek olmaması, veri desteğinin yetersizliği ve sentetik veride sayısal kararsızlık | İddia edilmemeli |
| NNLS hatasının nedeni dejenere problem | Yorum | Neden yazılmamalı ya da "muhtemelen" denmeli |
| Düzeltmeli t-testinin tekrarlı k-katlı CV'ye uygunluğu | Yaklaşık | "approximate" |

Makaleden önce oldpeak için Fletcher 2013 (doi:10.1161/CIR.0b013e31829b5b44) ya da Gibbons 2002 (doi:10.1161/01.CIR.0000034670.06526.15) tam metnine kütüphane erişimi gerekiyor.

---

## 7. Makale için yöntem bölümü taslağı

> Köşeli parantezdeki yerler doğrulama bekliyor. Taslak 13 Aralık kararlarını içerir. Sonuç içermez.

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

---

## 8. Bir sonraki aşamada yapılması gerekenler

**Tamamlanan:** 5.1, 5.2, 5.3 (MATLAB kontrolleri; K19 başarısız) ve 5.4 (ayarların dondurulması).

**Sıradaki adım:** 5.5, gerçek veriyle iç CV. Ayrıca onay bekleniyor. Bütün adımlar `reports/stage5_plan_tr.md` belgesinde.

**Neden MATLAB önce:** Mamdani sonuçları ANFIS yöntemi kesinleşmeden görülürse, ANFIS kararını bilinçsizce etkileyebilir. Aynı nedenle LR de tek başına önceden çalıştırılmaz. m seçimi Mamdani skoru gerektirdiği için o da bu kontrolleri bekler.

**Bu raporla duruyorum. Onayınız olmadan gerçek veri üzerinde uygulamaya geçilmeyecek.**

---

## Kaynaklar

**İçeriği okunan [D]** (tam metin, özet ya da resmi belge):
- Albert A, Anderson JA (1984). Biometrika 71(1):1–10. https://doi.org/10.1093/biomet/71.1.1 (özet)
- Bates S, Hastie T, Tibshirani R (2023). JASA 119(546):1434–1445. https://doi.org/10.1080/01621459.2023.2197686 (özet)
- Debray TPA ve ark. (2015). J Clin Epidemiol 68(3):279–289. https://doi.org/10.1016/j.jclinepi.2014.06.018 (özet)
- Hanley JA, McNeil BJ (1982). Radiology 143(1):29–36. https://doi.org/10.1148/radiology.143.1.7063747 (özet)
- Lauer MS ve ark. (1999). JAMA 281(6):524. https://doi.org/10.1001/jama.281.6.524 (Aşama 4b'de okundu)
- Luss R, Rosset S, Shahar M (2012). Ann Appl Stat 6(1):253–283. https://doi.org/10.1214/11-AOAS504 (özet)
- Nadeau C, Bengio Y (2003). Mach Learn 52(3):239–281. https://doi.org/10.1023/A:1024068626366 (ilgili bölüm)
- Tanaka H ve ark. (2001). JACC 37(1):153–156. https://doi.org/10.1016/S0735-1097(00)01054-8 (Aşama 4b'de okundu)
- Van Broekhoven E, De Baets B (2009). IEEE Trans Fuzzy Syst 17(5):1157–1174. https://doi.org/10.1109/TFUZZ.2009.2023328 (özet)
- Varma S, Simon R (2006). BMC Bioinformatics 7:91. https://doi.org/10.1186/1471-2105-7-91 (Aşama 3'te doğrulandı)
- Vergouwe Y ve ark. (2010). Am J Epidemiol 172(8):971–980. https://doi.org/10.1093/aje/kwq223 (özet)
- Visseren FLJ ve ark. (2021). Eur Heart J 42(34):3227–3337. https://doi.org/10.1093/eurheartj/ehab484 (Aşama 4b'de okundu)
- Janosi A, Steinbrunn W ve ark. (1989). Heart Disease [veri kümesi]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X; tanımlar `data/raw/heart-disease.names`
- MathWorks R2026b: [evalfis](https://www.mathworks.com/help/fuzzy/mamfis.evalfis.html), [evalfisOptions](https://www.mathworks.com/help/fuzzy/fuzzy.evalfis.evalfisoptions.html), [defuzzification methods](https://www.mathworks.com/help/fuzzy/defuzzification-methods.html), [trapmf](https://www.mathworks.com/help/fuzzy/trapmf.html), [mamfis](https://www.mathworks.com/help/fuzzy/mamfis.html), [anfis](https://www.mathworks.com/help/fuzzy/anfis.html), [anfisOptions](https://www.mathworks.com/help/fuzzy/anfisoptions.html), [tunefis](https://www.mathworks.com/help/fuzzy/tunefis.html), [genfisOptions](https://www.mathworks.com/help/fuzzy/genfisoptions.html)
- scikit-learn: [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

**Yalnızca künyesi doğrulanan [K]** (makaleden önce ilgili bölümleri okunmalı):
- Bouckaert RR, Frank E (2004). LNCS, 3–12. https://doi.org/10.1007/978-3-540-24775-3_3
- DeLong ER ve ark. (1988). Biometrics 44(3):837–845. https://doi.org/10.2307/2531595
- Detrano R ve ark. (1989). Am J Cardiol 64(5):304–310. https://doi.org/10.1016/0002-9149(89)90524-9
- Jang JSR (1993). IEEE Trans Syst Man Cybern 23(3):665–685. https://doi.org/10.1109/21.256541
- Mamdani EH, Assilian S (1975). Int J Man-Mach Stud 7(1):1–13. https://doi.org/10.1016/S0020-7373(75)80002-2
- Youden WJ (1950). Cancer 3(1):32–35. https://doi.org/10.1002/1097-0142(1950)3:1%3C32::AID-CNCR2820030106%3E3.0.CO;2-3
