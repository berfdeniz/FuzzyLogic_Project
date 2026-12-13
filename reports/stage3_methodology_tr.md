# Aşama 3 — Metodoloji Raporu (sürüm 4, son hâl)

**Proje:** Heart Disease Risk Assessment Using Fuzzy Logic
**Tarih:** 2026-12-05
**Durum:** Aşama 3 metodoloji kararları. Fold planı ve gerçek veride kural tabloları Aşama 4'te üretildi. Model eğitimi, performans değerlendirmesi ve MATLAB uygulaması **henüz yapılmadı.** Bu rapordaki test sonuçlarının hepsi **sentetik veriyle** elde edildi. Tek istisna Macaristan uyum kontrolü; orada da hedef değişken kullanılmadı.
**Not:** Bu çalışma belgesi Türkçedir. Makale İngilizce yazılacak.

İşaretler: ✅ kesinleşmiş karar · ⏳ MATLAB doğrulamasına bağlı

---

## 0. Değişiklik günlüğü

**Sürüm 4.5** (2026-12-13, onaylı düzeltme; model kararı değişmedi):
- **5.2, 108 kurallı ANFIS (B′):** Çıkarma gerekçesi tanımlanabilirlik, veri desteği ve sayısal kararsızlık (rank eksikliği) olarak yeniden yazıldı. [0, 1] dışı tahminler gerekçeden çıkarıldı.

**Sürüm 4.4** (2026-12-13, onaylı düzeltme; metodoloji değişmedi):
- **Durum satırı:** Fold planı ve kural tablolarının Aşama 4'te üretildiği yazıldı.
- **Bölüm 1, hedef:** "≥ %50" ifadesi UCI belgesindeki tanımla değiştirildi.
- **Bölüm 2, çıktı aralığı:** `NumSamplePoints` varsayılanı (101) MathWorks belgesinden eklendi. MATLAB ölçümü (M3) hâlâ bekleniyor.
- **Bölüm 11:** Nadeau & Bengio (2003) DOI'si doğrulandı ve kaynak doğrulananlar listesine taşındı.

**Sürüm 4.3** (2026-12-06, onaylı güncelleme):
- **3.1 girdi doğrulaması:** Sürekli girdilerde yalnızca −1000 ≤ x ≤ 1000 aralığındaki sonlu değerler kabul ediliyor (sınırlar dahil). Dışındakiler nedeniyle reddediliyor, kırpılmıyor. Üç model için ortak. Uygulama `pipeline/data.py`, test `validation/stage4c_final_mf_synthetic.py`. K18 buna göre güncellendi.
- Üyelik fonksiyonlarının nihai parametreleri Aşama 4b raporunda.

**Sürüm 4.2** (2026-12-06, onaylı düzeltme):
- **Bölüm 2, kırılma noktaları:** "Kaynakları Aşama 3 raporunda verildi" cümlesi kaldırıldı, çünkü bu rapor o kaynakları içermiyordu. Yerine Aşama 4b MF gerekçelendirme belgesine yönlendirme kondu.

**Sürüm 4.1** (2026-12-06, onaylı düzeltme):
- **4.3 tablosu, m = 5 satırı:** Etiket dağılımı 9,2 / 98,8 / 0,1 yerine 9,1 / 98,9 / 0,0.
  - Nedeni: 60 izotonik çözümden biri (m = 5, 15. tekrar) SciPy `nnls` tarafından uyarı verilmeden optimum olmayan şekilde çözülmüştü. Ayrıntılar Aşama 4 raporunda, 5.1 ve 5.2 bölümlerinde.
  - Değişmeyenler: AUC değerleri ile m = 0,5 ve m = 2 satırları. m kararı etkilenmiyor.
  - Betik: `validation/rule_label_distribution_synthetic.py` artık KKT ile doğrulanan çözücüyü kullanıyor.

**Sürüm 4** (son hâl):
- **m aday kümesi kesinleşti:** m ∈ {0,5, 2}, eşitlikte m = 2. O1 ve O3 seçenekleri kaldırıldı (4.3, 6.1).
- **Girdi doğrulaması kesinleşti** ve üç modelin tamamına uygulanıyor (3):
  - İkili girdiler sadece 0 ya da 1 olabilir.
  - Sürekli girdiler sonlu olmalı; NaN ve ±Inf reddedilir.
  - Aralık dışındaki sonlu değerler reddedilmez.
  - Reddedilen kayıtlar nedenleriyle raporlanır.
  - Sentetik testte ±Inf ve aralık dışı sonlu değerler de denendi (4.2).
- **Çıktı ölçeği:**
  - Çıktı evreni 0–100. Centroid'in ulaşabildiği aralık bundan dar (101 örnek noktası varsayımıyla yaklaşık 18,31–81,69) ve bu iki kavram artık ayrı yazılıyor.
  - Bu aralık MATLAB'da doğrulanana kadar MATLAB sonucu gibi sunulmayacak.
  - 35 ve 65'in çıktı kümelerinin kesişim noktaları olduğu açıkça belirtildi (2).
- **Sonuçların yorumu:** Kural sayısı ve çıkarım mekanizması farkları yorum kuralı olarak eklendi. Performans farkı tek bir algoritmaya atfedilmeyecek (5.3, 6.4).
- **Macaristan:** Üç model aynı kayıt kümesinde değerlendirilecek. DeLong testi bu ortak kümedeki ilişkili (eşleştirilmiş) ROC eğrilerine uygulanacak (8.2).
- **Üyelik fonksiyonları:** Kapsama özellikleri genel bir fuzzy sistem özelliği olarak değil, bu çalışmada tasarlanan fonksiyonların doğrulanmış özelliği olarak ifade edildi (4.2).

**Sürüm 3:**
- B′ çıkarıldı, R1 kabul edildi.
- Açık omuzlar ve `NoRuleFiredMessage = "error"` eklendi.
- Girdi aralıkları "model tanım aralıkları" olarak adlandırıldı.
- Kapsama testi ve ANFIS skor ölçeği ayrımı eklendi.
- MATLAB kontrol listeleri yazıldı.
- Centroid aralığı düzeltildi.

**Sürüm 2:** 108 kurallı ANFIS kararlılık testi, kırpmasız yaklaşım ve Macaristan kuralları eklendi.

**Sürüm 1:** 70/30 bölme yerine nested CV, izotonik kural tabanı, ANFIS'te ikili girdiler.

---

## 1. Kapsam ve veri ✅

| Konu | Karar |
|---|---|
| Kapsam | Tetkik öncesi, yorumlanabilir risk değerlendirmesi. İnvaziv olmayan, anjiyografi öncesi (seviye B). ca ve thal kapsam dışında |
| Ana veri | UCI Cleveland, `processed.cleveland.data` (303 kayıt, SHA-256 `a74b7efa…427c8`) |
| Hedef | num > 0 (ikili). UCI belgesinde 0: < %50, 1: > %50 çap daralması |
| Dış veri | UCI Macaristan. Sadece taşınabilirlik testi için (Bölüm 8) |
| Türkiye | Sadece literatür ve tartışma bölümlerinde yer alacak. Çalışma Türk hastalarda geliştirilmiş ya da doğrulanmış gibi sunulmayacak |

## 2. Girdiler, tanım aralıkları ve çıktı ✅

| Girdi | Kodlama | Model tanım aralığı | Fuzzy setler |
|---|---|---|---|
| age | yıl | 25–80 | Genç / Orta / İleri |
| cp_asym | cp=4 → 1, cp=1–3 → 0 | {0, 1} | Semptomatik / Asemptomatik |
| HR% | 100 × thalach / (208 − 0,7 × yaş), Tanaka | 40–130 | Düşük / Azalmış / Yeterli |
| oldpeak | mm | 0–6,5 | Normal / Sınırda / Belirgin |
| exang | 0/1 | {0, 1} | Yok / Var |

- **Duyarlılık analizinde değişenler:** cp için 4 kategori, HR% için 220 − yaş (Bölüm 9).
- **Tanım aralıkları:** Bunlar **operasyonel model tanım aralıkları.** Klinik eşik değiller ve makalede öyle adlandırılmayacaklar. Mamdani ve ANFIS'te aynı aralıklar kullanılacak.
- **Kırılma noktaları:** Üyelik fonksiyonlarının kesin parametreleri bu raporda belirlenmedi. Bu raporun kaynak listesi (Bölüm 11) yalnızca HR% formülünün kaynağını (Tanaka 2001) içeriyor; kırılma noktalarının kaynağını içermiyor. Kırılma noktalarının kaynakları ve hangi parametrelerin operasyonel olduğu `reports/stage4b_mf_parameter_justification_tr.md` belgesinde ele alınıyor. Kaynakla desteklenmeyen hiçbir değer "klinik eşik" olarak sunulmayacak.
- **Açık omuzlu dış fonksiyonlar:** Her sürekli girdinin en dış iki kümesinin parametreleri tanım aralığının çok dışına uzatılır. Örneğin İleri yaş: trapmf [55 65 1000 1000]. Bu tasarımın kapsama özellikleri 4.2'de doğrulandı.

**Çıktı:**
- **Çıktı değişkeni:** Göreli risk skoru. Bu bir olasılık değil ve tanı değil.
- **Çıktı evreni:** 0–100. Bu, çıktı değişkeninin tanım aralığı.
- **Çıktı fonksiyonları:** Düşük [0 0 20 50], Orta [20 50 80], Yüksek [50 80 100 100]. Komşu kümelerin üyelik toplamı 1 (Ruspini bölümlemesi).
- **Kategori sınırları 35 ve 65:** Bunlar komşu çıktı kümelerinin **kesişim noktaları.** 35'te Düşük ve Orta, 65'te Orta ve Yüksek kümeleri 0,5 üyelikte kesişir. Bu yüzden skoru en yüksek üyelikli kümeye atamak ile < 35 / 35–65 / > 65 sınırlarını kullanmak aynı sonucu verir.
- **Centroid'in ulaşabildiği aralık:** Çıktı evreninden dar.
  - Centroid, aggregate edilmiş kümenin ağırlık merkezidir. Bu yüzden en düşük değeri yalnızca Düşük kümesinin tam ateşlendiği durumda, en yüksek değeri yalnızca Yüksek kümesinin tam ateşlendiği durumda alır.
  - Sürekli integralle bu sınırlar 18,57–81,43. Önceki raporlardaki "18,6–81,4" bu değerin yuvarlanmış hali.
  - Python'da 101 eşit aralıklı örnek noktasıyla **yaklaşık 18,31–81,69.**
  - MathWorks belgesine göre varsayılan örnekleme sayısı 101. MATLAB'da ölçülmesi bekleniyor (M3). Bu aralık doğrulanana kadar **kesin bir MATLAB sonucu olarak sunulmayacak** (M3). Python uygulaması doğrulanan MATLAB örneklemesine uydurulacak.
  - Sonuç olarak skorlar 0 ya da 100'e ulaşmaz. Makalede bu açıkça yazılacak.

## 3. Ana model: Mamdani FIS ✅

- Tek katman, 5 girdi ve 1 çıktı.
- AND = min, implication = min, aggregation = max, durulaştırma = centroid.
- **Uygulanan ve değerlendirilen model, 108 kuralın tamamı.** Sadeleştirilmiş tablo sadece okunabilirlik için sunulacak. İki versiyon arasındaki en büyük çıktı farkı raporlanacak.
- **`NoRuleFiredMessage = "error"`:** Hiçbir kural ateşlenmediğinde model sessizce 50 üretemez; değerlendirme hata vererek durur. Bu çalışmanın fonksiyonlarıyla bu durumun hiç oluşmaması bekleniyor (4.2).

### 3.1 Girdi doğrulaması ✅
Aynı kural **üç modelin tamamına** (Mamdani, ANFIS, lojistik regresyon) uygulanır, model değerlendirilmeden önce.

| Girdi | Geçerli | Reddedilen (nedenle raporlanır) |
|---|---|---|
| cp_asym, exang | Yalnızca 0 ya da 1 | Diğer her değer (0,5, 3, −1, NaN, …) |
| age, HR%, oldpeak | Sonlu ve −1000 ≤ x ≤ 1000 (sınırlar dahil) | NaN, +Inf, −Inf; \|x\| > 1000 |

- Operasyonel tanım aralıklarının dışında kalan ama [−1000, 1000] içindeki sonlu sürekli değerler **reddedilmez.** Açık omuzlu fonksiyonlarla değerlendirilir. Bu değerlerin sayısı ayrıca raporlanır.
- **[−1000, 1000] dışındaki değerler reddedilir** (sürüm 4.3, onaylı). Değerler kırpılmaz ya da otomatik düzeltilmez. Gerekçe: açık omuzlar ±1000'de bitiyor; bu sınırın dışında hiçbir küme üyelik almıyor ve hiçbir kural ateşlenmiyor (Aşama 4b raporu, 0.6).
- Her veri kümesi için (Cleveland eğitim/test katları, Macaristan) reddedilen kayıt sayısı ve nedeni raporlanır. Örnek nedenler: "cp_asym 0/1 değil", "oldpeak sonlu değil".
- Cleveland'da ve Macaristan'ın tam kayıtlarında bu kuralla reddedilen kayıt beklenmiyor (Bölüm 8.1). Kural yanlış girdiye karşı güvence sağlıyor.
- Gerekçe (sentetik test, 4.2): Geçersiz ikili değerler Mamdani'de anlamsız ara üyelik (cp = 0,5 → 0,5 / 0,5), ANFIS'te NaN (cp = 3, exang = −1) üretiyor.

## 4. Kural tabanı algoritması ✅

**Gösterim:**
- Hücre r, beş seviyeden oluşan bir kombinasyon (108 hücre).
- Yön işaretleri: yaş +1, HR% −1, oldpeak +1, exang +1, cp 0 (kısıtsız).
- Kısmi sıralama: r ⪯ r′ ancak kısıtlı her j için d_j·l_j ≤ d_j·l′_j ve l_cp = l′_cp ise geçerli.

**Adımlar** (her eğitim kümesinde aynı şekilde uygulanır):
1. Ağırlık: w_ir = min_j μ_j,l_j(x_ij).
2. Destek ve hasta sayısı: S_r = Σ_i w_ir, Y_r = Σ_i w_ir·y_i.
3. Küçültme: p̃_r = (Y_r + m·p₀)/(S_r + m), hücre ağırlığı v_r = S_r + m. p₀ eğitim kümesindeki hastalık oranı. **m ∈ {0,5, 2}** iç CV'de seçilir. Eşitlik durumunda (AUC farkı < 0,005) **m = 2** seçilir (4.3).
4. Ağırlıklı izotonik regresyon: p* = argmin Σ v_r (q_r − p̃_r)², kısıt: r ⪯ r′ ise q_r ≤ q_r′. Kısıtlar 270 komşu çift için yazılır. Çözüm tektir.
5. Etiketleme **yuvarlanmamış p\*** ile yapılır: p* < 0,35 Düşük, 0,35 ≤ p* ≤ 0,65 Orta, p* > 0,65 Yüksek. Dört ondalık sadece raporlamada kullanılır. Eşiklere 1e-6'dan yakın p* değerleri işaretlenir.
6. Raporlama:
   - S_r ≥ 3 olan hücreler "veri destekli" olarak işaretlenir.
   - |p̃ − p*| > 0,05 olan hücreler listelenir.
   - Her dış katta etiket dağılımı kaydedilir.

### 4.1 İzotonik algoritma: sentetik test sonuçları
Script: `validation/isotonic_synthetic.py`. Geçici üyelik fonksiyonları ve sentetik veri kullanıldı (n = 240, 20 veri seti × m ∈ {2, 5}). Bu testler algoritmanın doğruluğunu sınıyor ve m değerinden bağımsız.

| Test | Sonuç |
|---|---|
| Elle çözülebilen örnekler: zincir, 2×2 ızgara, iki dolu hücre arasında boş hücre | Elle hesaplanan sonuçla aynı. Zincirde sklearn'ün PAV sonucuyla da aynı ✔ |
| Kısıt yapısı | 108 hücre, 270 kısıt, cp grupları arasında kısıt yok ✔ |
| Bilerek eklenen ihlal (en riskli hücrenin değeri 0,05) | Düzeltildi, p* = 0,80 ✔ |
| KKT optimallik kalıntısı | ≤ 1,4e-15, yani tek global optimum ✔ |
| Hücre sırası karıştırılınca | Fark ≤ 1,7e-15 ✔ |
| İki cp grubunu ayrı çözmek | Fark ≤ 1,1e-15 ✔ |
| Bağımsız çözücü (SLSQP) | Fark ≤ 1,2e-8 ✔ |
| Etiketlerin sıralamayı koruması (yuvarlanmamış p*) | 0 ihlal ✔ |
| Eşiğe 1e-6'dan yakın p* | 0 |

### 4.2 Bu çalışmadaki üyelik fonksiyonlarının kapsama özellikleri: sentetik doğrulama
Script: `validation/mf_coverage_synthetic.py`.

**Önemli:** Aşağıdaki özellikler fuzzy sistemlerin genel bir özelliği değil. Bunlar **bu çalışmada yapılan tasarım seçimlerinin sonucu** ve burada doğrulandı. Tasarım seçimleri:
- Komşu kümelerin üyelik toplamının 1 olması (Ruspini bölümlemesi)
- Açık omuzlu dış kümeler
- İkili girdiler için keskin kümeler

Başka fonksiyonlarla (örneğin üyelik toplamı 1 olmayan Gauss kümeleri ya da kapalı omuzlar) bu özellikler sağlanmayabilir.

**Test kurulumu:**
- Yer tutucu fonksiyonlar (nihai değil): kesişim noktaları yaş 45/60, HR% 70/85, oldpeak 1/2, açık omuzlar ±1000.
- 130.944 noktalık ızgara: sürekli girdiler tanım aralığının alt sınırının %50 altından üst sınırının %50 üstüne kadar taranıyor. Aralık sınırları, sınırların ±1 ulp komşuları ve bütün kırılma noktaları dahil.

| Doğrulanan özellik | Sonuç |
|---|---|
| Her girdide her değer en az bir kümeye ≥ 0,5 derecesiyle giriyor, üyelikler toplamı 1 | 5 girdinin hepsinde ✔ |
| 108 kurallı Mamdani: her noktada en az bir kural ateşleniyor | En güçlü ateşleme ≥ 0,5. Hiç kural ateşlenmeyen nokta 0 ✔ |
| Çıktı sonlu ve centroid sınırları içinde (101 örnek noktası) | İzotonik etiketlerle ✔. Üç etiketi de içeren 20 rastgele kural tablosuyla gözlenen aralık 18,31–81,69, NaN 0 ✔ |
| Aralık dışındaki noktalarda çıktı = aralık sınırındaki çıktı | 107.688 noktada en büyük fark 0 ✔ |
| Aralık dışı sonlu değerler (yaş 120, −5, 18; HR% 160, 10; oldpeak 8, 7,5) | Kabul ediliyor. Monoton kural tablosuyla çıktılar 81,69 / 18,31 / 50,00, aralık sınırındaki çıktılarla aynı. Hiç kural ateşlenmeyen durum 0 ✔ |
| Karşılaştırma için kapalı omuz | Aralık içinde hiç kural ateşlenmeyen nokta 0, **aralık dışında 107.688** |
| ANFIS A (32 kural): toplam ateşleme > 0, çıktı sonlu | En küçük toplam ateşleme 0,134. NaN/Inf 0 ✔. Ham çıktının %55,6'sı [0, 1] dışında (genişletilmiş ızgarada; tanı amaçlı bir değer) |
| Girdi doğrulaması | cp = 0,5 / 3 / NaN, exang = −1, HR% = NaN, yaş = +Inf, oldpeak = −Inf: 7 durumun hepsi nedeniyle reddediliyor. Izgaradaki geçerli noktaların hepsi kabul ediliyor ✔ |

**Sınırlılık:** Fonksiyonlar yer tutucu. Nihai parametreler belirlendikten sonra aynı test aynı scriptle tekrar çalıştırılacak ve bu bir kabul ölçütü olacak.

### 4.3 Küçültme gücü m: kesinleşmiş karar ✅
**Karar:** m ∈ {0,5, 2}. Seçim iç CV'de yapılır. Eşitlik durumunda (AUC farkı < 0,005) daha muhafazakâr olan **m = 2** seçilir. Her dış katta etiket dağılımı tanı olarak raporlanır.

**Gerekçe** (sentetik, script: `validation/rule_label_distribution_synthetic.py`). Yer tutucu fonksiyonlar, n = 240, test için n = 2000, 20 tekrar:

| m | Hücre başına ortalama destek S_r | Etiketler Düşük / Orta / Yüksek (ortalama) | Mamdani AUC | Hücre düzeyinde p* AUC (referans) | Ulaşılabilecek en iyi AUC |
|---|---|---|---|---|---|
| 0,5 | 2,71 | 18,9 / 45,0 / 44,0 | 0,731 | 0,749 | 0,777 |
| 2 | 2,71 | 15,1 / 82,4 / 10,5 | 0,705 | 0,748 | 0,777 |
| 5 | 2,71 | 9,1 / 98,9 / 0,0 | 0,663 | 0,747 | 0,777 |

- Hücre başına destek küçük olduğunda m = 5'te küçültme baskın geliyor. Hücrelerin büyük çoğunluğu "Orta" oluyor ve Mamdani'nin ayrım gücü düşüyor.
- p*'ın sıralama bilgisi korunuyor. Kayıp, p*'ın üç etikete indirgenmesinden kaynaklanıyor.
- m = 0,5'te de kalan fark (0,731'e karşı 0,749), üç etiketli klasik Mamdani tasarımının yorumlanabilirlik bedeli olarak raporlanacak.
- Bu karar gerçek veri görülmeden, sadece sentetik gerekçeyle verildi. Bu yüzden gerçek veriden sızıntı taşımıyor.
- **Sınırlılık:** Veri sentetik ve fonksiyonlar yer tutucu. Gerçek verideki destek dağılımı bu aşamada hesaplanmadı.

## 5. Karşılaştırma modelleri

### 5.1 Lojistik regresyon ✅
Aynı 5 girdi, cezasız, ayar yok. Aynı girdi doğrulaması uygulanır.

### 5.2 ANFIS ✅ (yapı) / ⏳ (ikili girdi yöntemi)

**Yapı:** A modeli. Grid bölümleme, her girdide 2 küme, sabit sonuç, 32 kural.
- Sürekli girdiler gbellmf. İkili girdiler sıfır gradyan trapmf: Yok [−1 −0,5 0,4 0,6], Var [0,4 0,6 1,5 2].
- Başlangıç fonksiyonları model tanım aralıklarına yerleştirilir.
- İki aday var: epoch ∈ {10, 50}. Seçim **sadece iç CV'de** yapılır. Eşitlik durumunda (AUC farkı < 0,005) 10 seçilir.

**B′ hakkında makalede kullanılacak ifade** (sürüm 4.5): "Mamdani ile aynı ayrıntı düzeyindeki 108 kurallı ANFIS yapısı (B′) üç nedenle kapsam dışında bırakılmıştır. Birincisi, sonuç parametreleri bu veriyle tek olarak belirlenemiyor (tanımlanabilirlik sorunu). İkincisi, veri desteği yetersiz: ikili girdiler 108 sabiti 27'lik dört bloğa ayırıyor ve bloklardan birinde 303 Cleveland kaydının yalnızca 19'u var. Üçüncüsü, benzer boyuttaki sentetik verilerde rank eksikliği ve çok yüksek koşul sayıları, yani sayısal kararsızlık görülmüştür. B′ gerçek veride değerlendirilmemiştir ve tahmin performansı hakkında bir sonuç ileri sürülmemektedir."

**A modeli hakkında:** A'nın gerçek veride başarılı olacağı **henüz gösterilmedi.** Sentetik testte de bazı sınırlılıklar görüldü:
- Test tahminlerinin %10–12'si [0, 1] dışında.
- Eğitim kümesi küçükken (n = 194 ve 242) bazı tekrarlarda koşul sayısı çok yükseldi (en çok yaklaşık 5e17).

Bunlar MATLAB'da (10.1) ve gerçek veride her dış katta izlenecek (6.3).

**Sentetik kararlılık testi (A ve B′):** Script: `validation/anfis108_stability_synthetic.py`. Test edilen kısım en küçük kareler adımı. Başlangıç fonksiyonları kullanıldı, 50 tekrar yapıldı, ulaşılabilecek en iyi AUC 0,788.

| | A: 32 kural | B′: 108 kural (ana karşılaştırmadan çıkarıldı) |
|---|---|---|
| Rank eksikliği (medyan, n = 194 / 242 / 303) | 0 / 0 / 0 (en çok 2) | 12 / 7 / 4 (en çok 21) |
| Koşul sayısı (medyan) | ~4e2–7e2 | ~1e19–1e20 |
| [0, 1] dışında kalan test tahminleri | %10–12 | %28–40 |
| Test AUC | 0,73–0,74 | 0,60–0,65 |
| NaN / Inf | 0 | 0 |

B′'nin çıkarılma gerekçesi rank eksikliği ve koşul sayısı satırlarına dayanıyor. [0, 1] dışı tahmin ve AUC satırları yalnızca tanı amaçlı; gerekçe değil.

Bu testin sınırlılıkları: sentetik veri, gradyan aşaması simüle edilmedi, MATLAB'ın en küçük kareler yöntemi ve başlangıç formülü bilinmiyor.

**İkili girdi yöntemi ⏳:** Karar sırası trapmf → F0 → F3. Bu sıra MATLAB doğrulamasından sonra kesinleşecek (10.1, K6–K7).
- Analitik bulgu (sentetik olarak doğrulandı, fark ≤ 8,9e-16): Grid bölümleme, çarpım AND ve en küçük karelerle sonuç kestirimi kullanıldığında ikili girdinin üyelik fonksiyonu şekli tahminleri değiştirmiyor. Sadece kuralların yorumunu etkiliyor.
- Yedek planların karşılaştırmaya etkisi:
  - F0: Tahminler aynı kalır.
  - F1: Yapı farklılaşır. Kullanılması planlanmıyor.
  - F2: Artık ANFIS değil. Kullanılması planlanmıyor.
  - F3: Python'da yazılmış ANFIS. MATLAB'la eşdeğer olduğu gösterilmeli.

### 5.3 Mamdani ve ANFIS'in yapısal farkları ✅

| Özellik | Mamdani (ana model) | ANFIS A (karşılaştırma) |
|---|---|---|
| Kural sayısı | 108 | 32 |
| Kural koşulu AND | min | çarpım |
| Kural sonucu | Fuzzy küme (Düşük / Orta / Yüksek) | Sabit sayı (sıfırıncı dereceden Sugeno) |
| Implication / aggregation | min / max | ağırlıkla çarpım / ağırlıklı toplam |
| Durulaştırma | centroid | ağırlıklı ortalama |
| Çıktı ölçeği | Evren 0–100. Centroid'in ulaşabildiği aralık daha dar (yaklaşık 18,31–81,69, 101 örnek noktası varsayımıyla; MATLAB'da doğrulanacak) | Sınırsız, [0, 1] dışına çıkabilir |
| Kural öğrenme | Ağırlıklı oran + küçültme + izotonik regresyon (sıralama garantili) | En küçük kareler + gradyan (sıralama garantisi yok) |
| Üyelik fonksiyonları | Sabit | Sürekli girdilerde eğitimle değişir, ikili girdilerde sabit (⏳) |

Bu farklar metodoloji bölümünde yazılacak ve sonuçların yorumunda kurala bağlanacak (6.4).

## 6. Değerlendirme protokolü ✅

### 6.1 Nested CV
- **Tekrarlı nested CV**, 303 kaydın tamamında: dışta katmanlı 5 katlı CV ve 10 tekrar (50 dış kat), içte 5 katlı CV.
- Bölmeler sabit tohumlarla oluşturulur ve dosyada saklanır. Üç model aynı bölmeleri kullanır.
- **İç döngüde seçilenler:**
  - Mamdani için m ∈ {0,5, 2} (eşitlikte 2)
  - ANFIS için epoch ∈ {10, 50} (eşitlikte 10)
  - Her model için karar eşiği (6.2)
- **Ölçütler:** Birincil ölçüt 50 dış katın AUC ortalaması. Ayrıca accuracy, sensitivity, specificity, precision, F1 ve birleştirilmiş confusion matrix. Belirsizlik için standart sapma ve 2,5–97,5 yüzdelikleri verilir ("güven aralığı" denmez).
- **Karşılaştırma:** Aynı dış katlarda eşleştirilmiş AUC farkları. Gerekirse Nadeau–Bengio düzeltmeli t-testi. Ana mesaj fark büyüklüğü olacak.
- **Son model:** Aynı seçim işlemi 303 kaydın tamamına uygulanır. Bu model kural tablosu, MATLAB görselleri ve Macaristan testi için kullanılır.
- **Makalede ifade:** "Nested CV, son modelin değil yöntemin performansını tahmin eder. Sonuçlar bağımsız bir test sonucu olarak sunulmaz."

### 6.2 Skor ölçekleri, eşik ve kırpma

| İşlem | Mamdani | ANFIS | Lojistik regresyon |
|---|---|---|---|
| AUC | Centroid skoru (0–100 evreninde) | **Ham çıktı** (kırpılmamış) | Olasılık |
| İkili sınıflandırma eşiği | İç CV'nin katlar dışı tahminlerinde Youden indeksi, centroid skoru üzerinde | İç CV'de Youden indeksi, **ham çıktı ölçeğinde.** Dış kata aynı ham ölçekte uygulanır | İç CV'de Youden indeksi, olasılık üzerinde |
| 0–100 skora dönüşüm | Doğrudan centroid skoru | 100 × clip(ham, 0, 1). **Sadece** skor dönüşümü ve kategori ataması için | 100 × p |
| Düşük / Orta / Yüksek | Skor < 35 / 35–65 / > 65 (çıktı kümelerinin kesişim noktaları) | 0–100 skor üzerinde aynı sınırlar | 0–100 skor üzerinde aynı sınırlar |
| Ek tanı | — | [0, 1] dışında kalan ham tahminlerin oranı her dış katta ve Macaristan'da raporlanır | — |

[0, 1] kırpması AUC ve ikili eşik hesaplarında **hiç kullanılmaz.**

### 6.3 Her dış katta kaydedilecek tanılar (gerçek veri aşamasında)
- **Mamdani:**
  - Etiket dağılımı
  - Veri destekli hücre sayısı
  - Kısıt düzeltmesi yapılan hücreler
  - Eşiğe yakın p* değerleri
  - Hiç kural ateşlenmeyen durumlar (beklenen: 0; `"error"` ayarı nedeniyle oluşursa değerlendirme durur)
- **ANFIS:**
  - [0, 1] dışı ham tahmin oranı
  - NaN/Inf sayısı
  - Eğitim uyarıları
  - En büyük sonuç parametresi
  - İkili girdi parametrelerinin değişip değişmediği
- **Ortak:**
  - Girdi doğrulamasıyla reddedilen kayıt sayısı ve nedenleri (beklenen: 0)
  - Tanım aralığı dışındaki sonlu değerlerin sayısı

### 6.4 Sonuçların yorumlanması: kural ✅
Mamdani ile ANFIS arasında gözlenen herhangi bir performans farkı **yalnızca "Mamdani algoritmasına" ya da "ANFIS algoritmasına" atfedilmeyecek.** İki model aynı anda şu yönlerden farklı:
1. Kural sayısı (108'e karşı 32)
2. Çıkarım mekanizması: AND operatörü, implication, aggregation, durulaştırma
3. Kural sonucunun türü (fuzzy küme ya da sabit)
4. Öğrenme yöntemi ve sıralama kısıtı
5. Üyelik fonksiyonlarının sabit ya da eğitilebilir olması

Bu çalışmanın deney tasarımı bu etkileri birbirinden ayırmıyor.

**Makalede kullanılacak ifade:** "Gözlenen farklar, iki sistemin bir bütün olarak karşılaştırılmasını yansıtmaktadır; kural sayısı, çıkarım mekanizması ve öğrenme yöntemindeki farklılıklar ayrıştırılmamıştır."

Aynı kural lojistik regresyonla karşılaştırmalar için de geçerli.

## 7. Veri sızıntısı beyanı ✅
Aşama 2 ve 3'teki keşif analizleri 303 kaydın tamamında yapıldı. Bunlara dayanan kararlar şunlar:
- Girdi seçimi
- cp'nin ikili kodlanması
- HR% formülü tercihi
- Tanım aralıklarının ve bazı kırılma noktalarının kontrolü

Bu tasarım düzeyindeki sızıntıyı nested CV ortadan kaldırmaz. Makalede açıkça yazılacak ve her tasarım kararı için duyarlılık analizi raporlanacak (Bölüm 9).

Açık omuzlu fonksiyonlarla tanım aralığı sınırları çıktıyı etkilemediği için sınırların seçimi sonuçlara sızıntı taşımaz (4.2).

m aday kümesi (4.3) sadece sentetik gerekçeye dayanıyor.

## 8. Macaristan taşınabilirlik testi ✅

### 8.1 Uyum kontrolü (hedef değişken kullanılmadı)
Script: `validation/hungarian_compat.py`.
- **Kodlama:** cp (1–4) ve exang (0/1) aynı. Aynı belge ve aynı 76 değişkenlik protokol. 5 girdi açısından processed ve reprocessed dosyalar aynı.
- **Eksik veri:** 1 satırda thalach ve exang eksik. Tam kayıt sayısı **293.** Tam kayıtlarda ikili girdiler sadece 0/1 değerlerini alıyor.
- **Tekrar:** 13 özellikte birebir aynı olan 1 çift var (satır 101 ve 102).
- **Hasta profili ve ölçüm farkları (sadece dağılımlar):**
  - Macaristan daha genç (medyan yaş 49'a karşı 56).
  - HR% medyanı daha düşük (80,5'e karşı 90,8).
  - oldpeak = 0 oranı daha yüksek (%64'e karşı %33) ve kayıtlar daha kaba.
  - Atipik göğüs ağrısı oranı daha yüksek (%36'ya karşı %17).
  - Beta bloker kullanımı Macaristan'da 18/292. Cleveland'da bilinmiyor.
- **Egzersiz protokolü:** Ham dosyadaki `proto` değerlerinin anlamı **doğrulanamadı.** Makalede protokol hakkında hiçbir iddia yapılmayacak.

### 8.2 Önceden tanımlı kurallar
- **Ortak değerlendirme kümesi:**
  - Processed dosyanın tam kayıtlarından girdi doğrulamasını geçenler alınır. Ana analizde bu 293 kayıt; duyarlılık analizinde tekrar eden satırın bir kopyası çıkarılarak 292 kayıt.
  - Bu küme değerlendirmeden **önce** tanımlanır ve **üç model bu kümedeki aynı kayıtlarda** değerlendirilir.
  - Modele özgü kayıt çıkarma yapılmaz. Bir model herhangi bir kayıtta geçerli tahmin üretmezse (NaN/Inf ya da hiç kural ateşlenmemesi) kayıt sessizce çıkarılmaz; değerlendirme durur ve durum raporlanır.
- **Hazırlık:** cp ikiye indirilir, HR% Tanaka formülüyle hesaplanır.
- **Değerler kırpılmaz.** Etkilenen kayıt sayısı **0** olarak raporlanır.
- **Değerlendirme:**
  - Dondurulmuş modeller ve dondurulmuş eşikler uygulanır.
  - Birincil ölçüt AUC.
  - Eşikli ölçütler (accuracy, sensitivity, specificity, precision, F1) dondurulmuş eşiklerle hesaplanır.
  - ANFIS için [0, 1] dışı ham tahmin oranı raporlanır.
- **DeLong testi:**
  - Model AUC'leri DeLong ve ark. (1988) testiyle karşılaştırılır.
  - Test, **aynı kayıtlar üzerinde hesaplanan ilişkili (eşleştirilmiş) ROC eğrileri** için uygulanır.
  - Bu yüzden ortak değerlendirme kümesi bir ön koşul.
  - Karşılaştırmalar: Mamdani–ANFIS, Mamdani–LR, ANFIS–LR. Çoklu karşılaştırma olduğu belirtilir. Ana mesaj yine fark büyüklüğü olacak.
  - Duyarlılık analizinde (292 kayıt) aynı karşılaştırmalar tekrarlanır.
- **Macaristan hedef değişkeni** model seçimi, eğitim, eşik belirleme veya herhangi bir parametre ayarı için **kullanılmaz.** Model dondurulana kadar hastalıkla ilişkili hiçbir analiz yapılmaz.
- Sonuçlar "farklı hasta profili ve ölçüm koşulları altında taşınabilirlik testi" olarak sunulur. Bölüm 6.4'teki yorum kuralı burada da geçerli.

### 8.3 Kırpmasız yaklaşım
Scriptler: `validation/out_of_range_mf_synthetic.py`, `validation/mf_coverage_synthetic.py`
1. Model tanım aralıkları Macaristan değerlerinin **tamamını** kapsıyor (dışarıda kalan değer sayısı: 0). Cleveland'ın gözlenen min/max değerlerinin dışında kalan tek değer yaş = 28.
2. MATLAB belgelerine göre aralık dışı bir girdide `evalfis` uyarı veriyor ve "corresponding rules … can have unexpected firing strengths" diyor. Girdinin kırpıldığı belirtilmiyor. Hiçbir kural ateşlenmezse çıktı "mean range value" değerine ayarlanıyor.
3. Bu çalışmanın açık omuzlu fonksiyonlarıyla aralık dışındaki girdinin çıktısı, aralık sınırındaki değerin çıktısıyla birebir aynı (107.688 noktada fark 0). Kapalı omuzla aynı noktalarda hiç kural ateşlenmiyor.
4. Sonuç: Orijinal değerler korunur. Kırpma gerekmediği için kırpmaya ait bir duyarlılık analizi de yapılmaz.
5. ANFIS için: gbell fonksiyonları aralık sınırının hemen dışında düzgün davranıyor. Çok uzakta (örneğin yaş 2000) ağırlıklar eşitleniyor. Macaristan değerleri için bu durum geçerli değil.

## 9. Duyarlılık analizleri (ana model seçiminden bağımsız) ✅
1. 4 kategorili cp
2. HR% için 220 − yaş
3. Yön kısıtları kapalı (p* = p̃)
4. Macaristan'da tekrar eden satır çıkarılmış hali (292 kayıt, ortak küme)

## 10. MATLAB'a erişildiğinde yapılacak doğrulamalar ⏳
MATLAB şu an kurulu değil ve şimdilik kurulmayacak. Aşağıdaki kontrollerin hepsi **sentetik veriyle** yapılacak (validation scriptlerindeki üreteçlerle oluşturulan veriler MATLAB'a aktarılacak). Gerçek veriye geçilmeyecek.

### 10.1 ANFIS (A, 32 kural) kontrol listesi

**Kurulum ve kayıt**
- [ ] **K1.** MATLAB ve Fuzzy Logic Toolbox sürümlerini kaydet (`ver`).
- [ ] **K2.** Eğitim fonksiyonunu belirle: `tunefis(Method="anfis")` mı, `anfis` mı? `anfis` "önerilmiyor" olarak işaretli ve R2024b'den beri FIS yapısını desteklemiyor. İkisinin sentetik veride aynı sonucu verip vermediğini karşılaştır.

**Başlangıç FIS'i**
- [ ] **K3.** `genfis` grid ayarları: NumMembershipFunctions = 2, InputMembershipFunctionType = `["gbellmf","trapmf","gbellmf","gbellmf","trapmf"]`, sabit çıktı. Beklenen: 32 kural ve 32 sabit.
- [ ] **K4.** `genfis`'in girdi aralığını nereden aldığını belirle. Aralıkları model tanım aralıklarına ayarla (25–80, 40–130, 0–6,5; ikili girdiler [0 1]). gbell başlangıç parametrelerinin bu aralıklara göre hesaplandığını doğrula. Beklenen formül a = (üst − alt)/2, b = 2, c ∈ {alt, üst}; bu formül bellekten, doğrulanacak.
- [ ] **K5.** Parametreleri tanım aralığının dışında kalan trapmf'nin kabul edildiğini doğrula ([−1 −0,5 0,4 0,6] ve [0,4 0,6 1,5 2], aralık [0 1]). Uyarıları kaydet.

**İkili girdilerin sabit kalması**
- [ ] **K6.** İkili girdi parametreleri eğitim öncesi ve sonrası birebir aynı mı (`isequal`)? Epoch 10 ve 50 için ayrı ayrı kontrol et.
- [ ] **K7.** K6 başarısızsa F0'ı dene: keskin forma dönüştürülmüş modelin tahminleri eğitilmiş modelinkilerle ≤ 1e-9 farkla aynı mı?

**Sayısal kararlılık**
- [ ] **K8.** Normalize ateşleme matrisini `evalfis`'in kural ateşleme çıktısından oluştur (bu çıktı argümanının varlığı belgede doğrulanacak). Matrisin rankını ve koşul sayısını eğitim öncesi ve sonrası, n = 194, 242 ve 303 eğitim boyutları için kaydet.
- [ ] **K9.** Eğitim sırasında çıkan bütün uyarıları (rank eksikliği, tekil matris vb.) yakala ve say.
- [ ] **K10.** Geçersiz tahminler: NaN/Inf sayısı (kabul ölçütü 0). [0, 1] dışı ham tahmin oranı eğitim, sentetik test ve kapsama ızgarası için ayrı ayrı raporlanır; bu bir kabul ölçütü değil.
- [ ] **K11.** En büyük sonuç parametresini kaydet. Epoch başına eğitim hatasını ve adım boyunu kaydet. Hata artışı veya ıraksama var mı kontrol et.

**Başlangıç koşullarının etkisi**
- [ ] **K12.** gbell başlangıç parametrelerine (a, c) sabit tohumla ±%10 rastgele sapma uygula, 20 tekrar yap. AUC dağılımını, tahminler arasındaki en büyük farkı ve [0, 1] dışı oranı raporla.
- [ ] **K13.** InitialStepSize'ı varsayılan değerinin 0,5 ve 2 katıyla dene. Sadece raporlanır, ayar olarak seçilmez.
- [ ] **K14.** Satır sırası değişince sonuç aynı kalıyor mu? (Hibrit yöntem toplu çalışıyorsa aynı kalmalı; belgede bu yazmıyor.)
- [ ] **K15.** Aynı girdiyle iki çalıştırma birebir aynı sonucu veriyor mu?

**Eşdeğerlik, kapsama ve girdi doğrulama**
- [ ] **K16.** Aynı parametrelerle MATLAB `evalfis` ve Python tahminleri ≤ 1e-6 farkla aynı mı?
- [ ] **K17.** Kapsama ızgarasında (aralık sınırları, ±1 ulp ve aralığın %50 dışı) NaN yok ve toplam ateşleme > 0 mı? `OutOfRangeInputValueMessage` uyarıları sayılır.
- [ ] **K18.** Geçersiz girdiler (ikili 0,5 / 3 / −1, sürekli NaN / ±Inf, \|x\| > 1000) `evalfis`'e verilmeden girdi doğrulamasıyla nedenleriyle reddediliyor mu? [−1000, 1000] içindeki aralık dışı sonlu değerler kabul ediliyor mu?

**Karar kuralları**
- K6 geçerse trapmf kullanılır. K6 başarısız, K7 geçerse F0 kullanılır. İkisi de başarısızsa F3 kullanılır.
- K9'da tekillik uyarısı ya da K10'da NaN/Inf görülürse: dur, raporla, onayınız olmadan devam etme.
- K12–K15 yöntem kararını değiştirmez. Sonuçlar makalede ANFIS'in başlangıca duyarlılığı olarak raporlanır.

### 10.2 Mamdani kontrol listesi
- [ ] **M1.** Açık omuz parametreleri (±1000) kabul ediliyor mu?
- [ ] **M2.** `NoRuleFiredMessage = "error"`: açık omuzlu modelde ızgaranın hiçbir noktasında hata çıkmıyor mu? Kapalı omuzlu kontrol modelinde aralık dışında hata çıkıyor mu? (İkincisi ayarın gerçekten çalıştığını gösterir.)
- [ ] **M3.** `NumSamplePoints` varsayılanını belgeden ve deneyle belirle. Centroid'in ulaşabildiği aralığı MATLAB'da ölç: yalnız Düşük ve yalnız Yüksek kümesi tam ateşlendiğinde çıktı ne oluyor? Sonuç ancak bu ölçümden sonra MATLAB değeri olarak raporlanır. Python örneklemesi buna uydurulur.
- [ ] **M4.** MATLAB ve Python tahminleri 108 kural ve kapsama ızgarasında ≤ 1e-6 farkla aynı mı?
- [ ] **M5.** `evalfis` aralık dışı girdileri kırpıyor mu? Açık omuzla sonucu etkilemez, ama davranış belgelenecek.
- [ ] **M6.** 108 kural Rule Editor ve Rule Viewer'a doğru yükleniyor mu? (Ekran görüntüleri için gerekli.)

## 11. Kaynaklar
**Doğrulananlar:**
- Varma & Simon (2006), BMC Bioinformatics 7:91, doi:10.1186/1471-2105-7-91
- Bates, Hastie & Tibshirani (2023), JASA, doi:10.1080/01621459.2023.2197686
- DeLong ve ark. (1988), Biometrics 44(3):837–845, doi:10.2307/2531595
- Tanaka ve ark. (2001), JACC 37(1):153–156, doi:10.1016/S0735-1097(00)01054-8
- Nadeau & Bengio (2003), Machine Learning 52(3):239–281, doi:10.1023/A:1024068626366
- MathWorks R2026b belgeleri: [evalfisOptions](https://www.mathworks.com/help/fuzzy/fuzzy.evalfis.evalfisoptions.html), [evalfis](https://www.mathworks.com/help/fuzzy/mamfis.evalfis.html), [trapmf](https://www.mathworks.com/help/fuzzy/trapmf.html), [trimf](https://www.mathworks.com/help/fuzzy/trimf.html), [fisvar](https://www.mathworks.com/help/fuzzy/fisvar.html), [genfisOptions](https://www.mathworks.com/help/fuzzy/genfisoptions.html), [anfis](https://www.mathworks.com/help/fuzzy/anfis.html), [anfisOptions](https://www.mathworks.com/help/fuzzy/anfisoptions.html), [tunefis](https://www.mathworks.com/help/fuzzy/tunefis.html)

**Doğrulanamayanlar:**
- MATLAB'ın ANFIS'te kullandığı en küçük kareler yöntemi ve `genfis` gbell başlangıç formülü. Bunlar MATLAB'da doğrulanacak.

## 12. Doğrulama dosyaları
Hepsi sentetik veriyle çalışıyor. Tek istisna `hungarian_compat.py`: Macaristan verisini kullanıyor, ama hedef değişkene hiç dokunmuyor. Her scriptin çıktısı aynı klasörde `*_output.txt` dosyasında.

| Script | Amaç |
|---|---|
| `validation/isotonic_synthetic.py` | İzotonik kural tabanının doğruluğu, tekliği ve etiketlerin sıralamayı koruması |
| `validation/mf_coverage_synthetic.py` | Bu çalışmanın fonksiyonlarında kapsama, çıktı geçerliliği ve girdi doğrulaması (aralık dışı sonlu değerler ve ±Inf dahil) |
| `validation/rule_label_distribution_synthetic.py` | Küçültme gücü m'nin etiket dağılımına ve Mamdani AUC'sine etkisi |
| `validation/anfis_binary_gradient_synthetic.py` | İkili girdi fonksiyonlarının gradyanı ve şeklin tahminlere etkisizliği |
| `validation/anfis108_stability_synthetic.py` | 32 ve 108 kurallı ANFIS'te en küçük kareler adımının kararlılığı |
| `validation/out_of_range_mf_synthetic.py` | Kapalı ve açık omuzlarda tanım aralığı dışındaki davranış |
| `validation/hungarian_compat.py` | Macaristan verisinin kodlama, eksik veri ve aralık uyumu |

Çalıştırma: `.venv/bin/python -I validation/<script>.py` (`hungarian_compat.py` için sonuna `data/raw` eklenir).
