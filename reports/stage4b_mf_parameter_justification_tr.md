# Aşama 4b: Üyelik Fonksiyonu Parametrelerinin Gerekçelendirilmesi

**Proje:** Heart Disease Risk Assessment Using Fuzzy Logic
**Tarih:** 2026-12-06 (sürüm 4)
**Durum:** Üyelik fonksiyonu parametreleri **nihai model tasarımı olarak onaylandı** (2026-12-06). Kodda `pipeline/mf.py` → `FINAL_MF`, `is_final=True`. Kaynaklı ve operasyonel parametre ayrımı aşağıda korunuyor (0.2).

**Sürüm 2 (2026-12-06):** Kararlarınız işlendi.
- Yaş 45/55 reddedildi. Cinsiyetten bağımsız eşikler için literatür taraması genişletildi. Yeni seçenekler 2.4'te.
- HR% 70/85 koşullu onaylandı. %70 ve ±5 operasyonel olarak işaretlendi. Formül uyuşmazlığı 4.3'te kesinleştirildi.
- oldpeak A′ koşullu onaylandı. Slope sınırlılığı eklendi (5.5).
- cp_asym ve exang değişmedi.
- Güncellenmiş öneri tablosu Bölüm 0'da.

**Sürüm 3 (2026-12-06):** Kararlarınız işlendi.
- Yaş için E1 seçildi. E2 ve O ana modelden çıkarıldı.
- HR% ve oldpeak kararları koşullu olarak işlendi.
- İkili girdilerde trimf yerine ANFIS için onaylanmış keskin trapmf önerildi.
- Aday tanım sentetik testlerle doğrulandı: 58 kontrolün 58'i geçti.
- Bölüm 0 yeniden yazıldı.

**Sürüm 4 (2026-12-06):** Onaylar işlendi.
- 0.1 tablosu nihai. `FINAL_MF` (`is_final=True`) tanımlandı. `CANDIDATE_V2` aynı kümeleri gösteren, nihai olmayan bir kayıt olarak bırakıldı.
- Mamdani'de de keskin trapmf onaylandı. İki modelin ikili gösterimi aynı.
- ±1000 için seçenek 2 onaylandı. Girdi doğrulaması güncellendi (0.6).
- Son doğrulama: 65 kontrolün 65'i geçti (0.8). Önceki Aşama 4 testlerinin çıktıları değişmedi.

**Bu rapor hazırlanırken yapılmayanlar:**
- Gerçek veride kural üretilmedi.
- Model eğitilmedi.
- Performans hesaplanmadı.
- Gerçek veriden yeni bir istatistik hesaplanmadı.
- MATLAB kullanılmadı. Commit ya da push yapılmadı.

**Not:** Bu çalışma belgesi Türkçe. Makale İngilizce yazılacak.

**Kaynak işaretleri:**
- **[D]:** Doğrulandı. Crossref üst verisi ve ilgili cümle (özet ya da tam metin) bu oturumda okundu.
- **[Ü]:** Yalnızca üst veri doğrulandı. Künye doğru, ancak öne sürülen içerik metinde okunmadı.
- **[X]:** Doğrulanamadı. Erişim engellendi, bilgi bir görüntünün içinde ya da metinde bulunamadı. Bu durumdaki bir değer makalede "kaynaklı klinik eşik" olarak sunulamaz.

---

## 0. Nihai üyelik fonksiyonları (sürüm 4) ✅

**Durum:** Nihai model tasarımı olarak onaylandı (2026-12-06). Kodda `pipeline/mf.py` → `FINAL_MF`, `is_final=True`. Bu tanımla gerçek veride kural üretimi teknik olarak mümkün, ancak ayrı bir onay olmadan başlatılmayacak.

**Gösterim:** MATLAB fonksiyonu [a b c d]. −1000 / 1000 açık omuz (1.5). Ruspini koşulu nedeniyle her sürekli girdinin parametreleri iki kesişim noktası (c₁, c₂) ve yarı genişlik h ile belirleniyor: geçişler [c − h, c + h].

### 0.1 Kümeler ve parametreler

| Girdi | Küme | MATLAB türü | Parametreler | Tam üyelik (=1) bölgesi |
|---|---|---|---|---|
| age (yıl) | Genç | trapmf | [−1000 −1000 45 55] | ≤ 45 |
| | Orta | trapmf | [45 55 65 75] | 55–65 |
| | İleri | trapmf | [65 75 1000 1000] | ≥ 75 |
| cp_asym | Semptomatik | trapmf | [−1 −0,5 0,4 0,6] | 0 değeri |
| | Asemptomatik | trapmf | [0,4 0,6 1,5 2] | 1 değeri |
| HR% | Düşük | trapmf | [−1000 −1000 65 75] | ≤ 65 |
| | Azalmış | trapmf | [65 75 80 90] | 75–80 |
| | Yeterli | trapmf | [80 90 1000 1000] | ≥ 90 |
| oldpeak (mm) | Normal | trapmf | [−1000 −1000 0,5 1,5] | ≤ 0,5 |
| | Sınırda | trimf | [0,5 1,5 2,5] | yalnız 1,5 |
| | Belirgin | trapmf | [1,5 2,5 1000 1000] | ≥ 2,5 |
| exang | Yok | trapmf | [−1 −0,5 0,4 0,6] | 0 değeri |
| | Var | trapmf | [0,4 0,6 1,5 2] | 1 değeri |

Tanım aralıkları operasyonel model tanım aralıkları (Aşama 3, onaylı): age 25–80, HR% 40–130, oldpeak 0–6,5, ikili girdiler [0 1].

### 0.2 Her parametrenin kaynağı

| Girdi | Parametre | Değer | Tür | Kaynak ve durumu |
|---|---|---|---|---|
| age | c₁ | 50 | **Kaynaklı yaş grubu sınırı** | ESC 2021 önleme kılavuzu Tablo 5 (<50 / 50–69 / ≥70) [D]. **ESC 2021 yaş grupları klinik kalp hastalığı risk eşiği değildir; öyle sunulmayacak** |
| age | c₂ | 70 | **Kaynaklı yaş grubu sınırı** | Aynı |
| age | h | 5 yıl | **Operasyonel** | Kaynak yok. Kılavuzun "age is obviously continuous" ifadesi yalnızca yumuşak geçişi kavramsal olarak destekliyor |
| HR% | c₂ | 85 | **Kaynaklı (koşullu)** | Lauer 1999, kronotropik yetersizlik [D]. Kaynak 220 − yaş kullanıyor; Tanaka ölçeğindeki %85 bu klinik kriterle **tamamen eşdeğer değil** (4.3, 4.5b) |
| HR% | c₁ | 70 | **Operasyonel** | Klinik eşik olarak sunulmayacak |
| HR% | h | 5 puan | **Operasyonel** | — |
| oldpeak | c₁ | 1 mm | **Operasyonel olarak kabul edildi; kaynak desteği kesinleşmedi** | Fletcher 2013, Gibbons 2002 egzersiz EKG referansı. Tam metin doğrulanmadan kesin literatür desteği iddia edilmeyecek (0.3) |
| oldpeak | c₂ | 2 mm | **Operasyonel olarak kabul edildi; kaynak desteği kesinleşmedi** | Aynı. Daha yüksek ST depresyonu şiddetini temsil eden ikinci referans (0.3) |
| oldpeak | h | 0,5 mm | **Operasyonel** | — |
| cp_asym, exang | 0/1 kodlaması | — | Kategorik tanım | UCI kodlaması; cp = 4 → 1 (Aşama 3, onaylı) |
| cp_asym, exang | trapmf köşeleri (−1, −0,5, 0,4, 0,6, 1,5, 2) | — | **Operasyonel gösterim** | Yalnızca 0 ve 1'de tam keskinlik sağlamak için. Klinik anlamı yok |
| Bütün sürekli girdiler | Açık omuz | ±1000 | **Operasyonel** | Aşama 3, onaylı |
| Bütün sürekli girdiler | Orta kümenin köşeleri | — | Türetilmiş | c₁, c₂ ve h'den hesaplanıyor (Ruspini) |

### 0.3 oldpeak kaynak doğrulamasının durumu ⏳
| Kaynak | Künye (Crossref) | 1 mm cümlesi | 2 mm cümlesi | Denenen erişim |
|---|---|---|---|---|
| Fletcher ve ark. 2013, Circulation 128(8):873–934, doi:10.1161/CIR.0b013e31829b5b44 | Doğrulandı | **Okunamadı** | **Okunamadı** | ahajournals.org 403; Europe PMC'de açık tam metin yok (PMID 23877260) |
| Gibbons ve ark. 2002, Circulation 106(14):1883–1892, doi:10.1161/01.CIR.0000034670.06526.15 | Doğrulandı | **Okunamadı** | **Okunamadı** | ahajournals.org 403; JACC ve ScienceDirect 403; acc.org PDF yolu 404; Europe PMC'de açık tam metin yok (PMID 12356646) |
| ESC 2019 KKS (dolaylı) | Doğrulandı | 0,1 mV yalnızca istirahat EKG'sinde yorumu bozan bulgu olarak geçiyor [D] | — | — |

**Sonuç:**
- 1 mm ve 2 mm **operasyonel parametre olarak kabul edildi** (2026-12-06). Kaynak desteği kesinleşmiş olarak sunulmayacak.
- Makalede bu iki değer, tam metin doğrulanana kadar "egzersiz EKG'sinde yaygın kullanılan değerler; birincil kaynak tam metni doğrulanmadı" olarak anılmalı.
- Doğrulama için ilgili bölüm ve sayfa numarası gerekiyor. Tam metin erişimi olan biri bunu sağlayabilir.
- Ek sınırlılık: modelde slope yok. Bu yüzden 1 mm sınırı kesin bir pozitif EKG tanısı gibi yorumlanmamalı (5.5).

### 0.4 İkili girdiler: neden trimf değil trapmf
- **Kararınız:** Keskin ikili gösterim korunacak, onaylanan keskin trapmf yaklaşımı değişmeyecek.
- **Durum tespiti:**
  - Aşama 3 raporunda keskin trapmf [−1 −0,5 0,4 0,6] / [0,4 0,6 1,5 2], **ANFIS'in** ikili girdileri için tanımlanmış (Bölüm 5.2).
  - Mamdani'nin ikili girdileri için raporda yalnızca "keskin kümeler" yazıyor, şekil belirtilmemiş.
  - Aşama 3 kapsama testi ve yer tutucu kod Mamdani'de trimf [−1 0 1] / [0 1 2] kullanıyordu.
- **Öneri:** trimf'e gerek yok. Mamdani'de de ANFIS'teki keskin trapmf kullanılsın. Böylece iki model aynı ikili gösterimi paylaşır.
- **Testle gösterilen (C bölümü):**
  - 0 değerinde üyelikler tam olarak (1, 0), 1 değerinde (0, 1).
  - Bu değerler trimf biçimiyle birebir aynı. Sentetik veride iki biçim bit düzeyinde aynı kural tablolarını üretiyor (test E2, E5). Yani bu değişiklik geçerli veride hiçbir sonucu değiştirmiyor.
  - Ara değerlerde trapmf kısmi üyelik veriyor: 0,45 → (0,75, 0,25), 0,5 → (0,5, 0,5). Bu nedenle geçersiz değerlerin reddedilmesi zorunlu.
  - Girdi doğrulaması her ikili girdi için 13 geçersiz değerin hepsini nedenleriyle reddediyor: 0,5, 0,4, 0,6, 1e-9, 1 ± 1e-12, −1, 2, 3, 4, NaN, ±Inf.

### 0.5 Sentetik doğrulama: 58 kontrolün 58'i geçti ✅
Betik: `validation/stage4b_mf_candidate_synthetic.py`. Çıktı aynı klasörde. Gerçek veri okunmuyor. Çıktı iki çalıştırmada byte düzeyinde aynı.

| Bölüm | Doğrulanan özellik | Sonuç |
|---|---|---|
| A | Kod 0.1 tablosuyla birebir aynı. Parametreler sıralı. 5 girdi, 3-2-3-3-2 küme. Gerçek veride kural üretimi engelli | 5/5 ✅ |
| B: kapsama | Her girdi değeri en az bir kümeye ≥ 0,5 ile giriyor. Üyelik toplamı 1 (en büyük sapma 0). Sürekli girdi başına yaklaşık 60.000 nokta: tanım aralığının %50 dışına kadar, bütün kırılma noktaları ve ±1 ulp komşuları dahil | 3 girdi ✅ |
| B: örtüşme | En çok iki küme örtüşüyor ve bunlar komşu. Örtüşme tam olarak (c − h, c + h) aralıklarında | ✅ |
| B: kesişim | 50/70, 70/85 ve 1/2'de üyelikler 0,5 / 0,5. En yüksek üyelikli küme, kesişim noktaları dışında, keskin kategoriyle her noktada aynı | ✅ |
| B: çekirdek | Tam üyelik yalnızca 0.1'deki bölgelerde | ✅ |
| B: monotonluk | Alt küme azalan, üst küme artan | ✅ |
| B: sınır | Tanım aralığı sınırlarında dış küme 1. Aralık dışındaki sonlu değerler en yakın sınırla aynı üyeliği alıyor (girdi başına 30.002 nokta) | ✅ |
| C | İkili girdiler (0.4) | 8/8 ✅ |
| D | 161.840 noktalık tam faktöriyel ızgara: her noktada en güçlü kural ≥ 0,5 ile ateşleniyor. Bir noktada en çok 8 kural ateşleniyor. Hiç kural ateşlenmeyen nokta 0 | 3/3 ✅ |
| E | Sentetik veride (n = 600) kural üretimi: KKT ≤ 1e-8. Kural tablosu yaş, HR%, oldpeak ve exang yönünde monoton. Mamdani çıktısı her noktada sonlu, aralığı 18,31–81,69. Aralık dışı noktaların çıktısı, sınıra kırpılmış noktayla aynı (fark 0) | 9/9 ✅ |

### 0.6 Testte görülen sınır davranışı ✅ (karar: seçenek 2)
- Açık omuzlar ±1000'de bitiyor. |x| > 1000 olan bir değerde (ör. yaş 1001) **hiçbir küme üyelik almıyor.** Bu durumda hiçbir kural ateşlenmez.
- Mevcut girdi doğrulaması sonlu her değeri kabul ediyor (Aşama 3, onaylı). Yani böyle bir değer reddedilmiyor.
- Fizyolojik olarak böyle bir değer olanaksız. Cleveland'da bunun olmadığı yükleme sırasındaki aralık kontrolünden zaten biliniyor (aralık dışı değer 0). Ancak yeni veride bir veri hatası bu duruma yol açabilir.
- Python tarafında bu durumda çıktı NaN olur. MATLAB'da `NoRuleFiredMessage = "error"` ayarı hata verir (Aşama 3, M2). `evalfis` girdileri tanım aralığına kırpıyorsa durum hiç oluşmaz (M5, ⏳).
- **Seçenekler (metodoloji değişikliği, onayınızı gerektirir):**
  1. Değişiklik yapılmaz, bu sınır makalede belgelenir.
  2. Girdi doğrulamasına |x| > 1000 için ret nedeni eklenir.
  3. Değerlendirmeden önce sürekli girdiler tanım aralığına kırpılır. Testle gösterildi ki bu, aralık dışındaki sonlu değerlerin çıktısını değiştirmiyor.
- **Önerim:** 2. Açık omuz tasarımına dokunmuyor ve tanılanabilir bir ret nedeni üretiyor.
- **Karar (2026-12-06): seçenek 2 onaylandı.** Sürekli girdilerde −1000 ≤ x ≤ 1000 aralığındaki sonlu değerler kabul ediliyor (sınırlar dahil). Dışındakiler "<girdi> outside [-1000, 1000]" nedeniyle reddediliyor. NaN ve ±Inf "<girdi> not finite" nedeniyle reddediliyor. Değerler kırpılmıyor ve düzeltilmiyor. Üç model için ortak. Bu, Aşama 3'teki genel girdi doğrulama kararının açık bir güncellemesi (Aşama 3 raporu, sürüm 4.3).

### 0.7 Kararlar (2026-12-06) ✅
1. 0.1 tablosu nihai model tasarımı olarak onaylandı.
2. Mamdani'de de keskin trapmf onaylandı.
3. ±1000 dışındaki değerler için seçenek 2 (ret) onaylandı.

oldpeak 1/2 mm, nihai tanımda "operasyonel olarak kabul edilmiş, kaynak desteği kesinleşmemiş" olarak işaretli kalıyor (0.3).

### 0.8 Son doğrulama: 65 kontrolün 65'i geçti ✅
Betik: `validation/stage4c_final_mf_synthetic.py`. Çıktı aynı klasörde. Gerçek veri okunmuyor. Çıktı iki çalıştırmada byte düzeyinde aynı.

| Bölüm | Doğrulanan | Sonuç |
|---|---|---|
| A: nihai tanım | `FINAL_MF` nihai işaretli, 0.1 tablosuyla ve doğrulanan adayla birebir aynı. İkili kümeler Aşama 3'teki ANFIS trapmf'iyle aynı. Kabul sınırı = açık omuz ucu = 1000. Kural üretimi `FINAL_MF`'i kabul ediyor, yer tutucu ve aday tanımları hâlâ reddediyor | 9/9 ✅ |
| B: kapsama ve örtüşme | Her sürekli girdi için [−1000, 1000] üzerinde yaklaşık 72.000 nokta: −1000, 1000, sınırların hemen içi, bütün kırılma noktaları ve ±1 ulp komşuları. Üyelik toplamı 1 (sapma 0). En yüksek üyelik ≥ 0,5. Yalnızca komşu kümeler, yalnızca (c − h, c + h) aralığında örtüşüyor. Kesişimlerde 0,5 / 0,5. En yüksek üyelikli küme keskin kategoriyle aynı. Tam üyelik yalnızca çekirdeklerde. −1000 ve 1000'de dış küme 1 | 24/24 ✅ |
| C: sürekli girdi doğrulaması | −1000, 1000 ve hemen içi kabul. Hemen dışı (±1 ulp), ±1000,5, ±1e6, 1e300 "outside" nedeniyle ret. NaN, ±Inf "not finite" nedeniyle ret. Veri değiştirilmiyor (kırpma yok). Bir kayıtta birden çok geçersiz alan varsa hepsi raporlanıyor | 13/13 ✅ |
| D: ikili girdiler | 0 → yalnız ilk küme, 1 → yalnız ikinci küme (tam olarak). 0,4, 0,45, 0,5, 0,55, 0,6, 1e-9, 1 ± 1e-12, −1, 2, 3, 4, NaN, ±Inf: 15 değerin hepsi ret | 4/4 ✅ |
| E: ortak doğrulama yolu | Sentetik veride reddedilen 5 kayıt satır numarası ve nedeniyle listeleniyor. Tam 1000 değeri kabul. Fold planı yalnızca doğrulanmış kayıtları içeriyor. Mamdani, ANFIS ve lojistik regresyon yuvaları aynı bölmeleri ve aynı kayıt kümesini alıyor. Kural üretimi reddedilen kaydı içeren eğitim kümesini reddediyor | 6/6 ✅ |
| F: 108 kural | 93.000 noktalık geçerli ızgarada en güçlü kural ≥ 0,5. Kuralsız nokta 0. **108 kuralın her biri** ızgarada 1 ateşleme gücüne ulaşıyor. Her kuralın çekirdek noktasında yalnızca o kural 1 ile ateşleniyor. 200.000 rastgele geçerli girdide en güçlü kural ≥ 0,5, en çok 8 kural ateşleniyor | 5/5 ✅ |
| G: kural üretimi ve çıktı | Sentetik veride m = 0,5 ve 2: KKT ≤ 1e-8, tablo yaş, HR%, oldpeak ve exang yönünde monoton. Mamdani çıktısı sonlu, 18,31–81,69. ±1000'deki çıktı tanım aralığı sınırındaki çıktıyla aynı | 4/4 ✅ |

**Önceki testler (değişmedi):** Aşağıdaki çıktıların hepsi yeniden çalıştırıldı ve kayıtlı çıktılarla byte düzeyinde aynı:
- `stage4_nested_cv_synthetic` (49/49)
- `stage4_folds_real_check` (18/18)
- `stage4_selection_rules_synthetic` (12/12)
- `stage4b_mf_candidate_synthetic` (58/58)

Fold dosyalarının SHA-256 değerleri değişmedi. Girdi doğrulamasındaki yeni kural Cleveland'da hiçbir kaydı reddetmiyor: gerçek fold planı kontrolünün "plan, doğrulamadan geçen kayıtları tam olarak kapsıyor" maddesi geçti.

**Sınırlılık ⏳:**
- ANFIS ve Mamdani MATLAB'da uygulanacak; lojistik regresyon henüz uygulanmadı.
- Doğrulanan şu: üç model için tek bir doğrulama fonksiyonu var (`pipeline/data.py`, `validation_reasons`). Fold planı yalnızca bu fonksiyondan geçen kayıtlardan oluşuyor ve üç model aynı fold planını alıyor.
- MATLAB tarafında aynı kuralların uygulandığı K18 maddesiyle doğrulanacak.

---

## 1. Ortak tasarım ilkeleri

Bu ilkeler Aşama 3'te onaylandı. Burada yalnızca parametreleri nasıl kısıtladıkları gösteriliyor.

### 1.1 Ruspini bölümlemesi
- Her sürekli girdide komşu kümelerin üyelik toplamı her noktada 1'dir [Ruspini 1969, Ü].
- Bunun sonucu: bir girdinin parametreleri yalnızca iki sayıyla belirlenir.
  - Her **kesişim noktası** c (komşu iki kümenin 0,5'te kesiştiği yer).
  - Her geçişin **yarı genişliği** h.
- Geçiş [c − h, c + h] aralığında doğrusaldır.
- Orta küme bu iki geçiş arasında kalır. Ayrıca serbest parametresi yoktur.

### 1.2 Kesişim noktası = klinik eşik
- Kesişim noktası klinik eşiğe konursa, "en yüksek üyelikli küme" ile "keskin klinik kategori" her girdi değeri için aynı sonucu verir.
- Çıktıda 35/65 için aynı tasarım kullanıldı (Aşama 3, Bölüm 2).
- Yorumlanabilirlik açısından en güçlü argüman bu: kural tabanındaki "HR% Düşük" ifadesi, klinik literatürdeki tanımla aynı noktadan bölünür.
- Bu yüzden **kaynak gereken parametre kesişim noktasıdır.** Geçiş genişliği klinik bir eşik değildir.

### 1.3 Geçiş genişliği
- Literatürde bir eşiğin "bulanıklık genişliği" yayımlanmış değildir. Bu parametre **operasyonel** olarak işaretlenir.
- Yine de keyfi olmaması için dolaylı bir ölçüte dayandırılması öneriliyor. Ölçüt her girdi için ayrı verildi (yaş: Framingham 5 yıllık dilimleri; HR%: tahmini HRmax'ın belirsizliği).
- Genişlik orta kümenin çekirdeğini belirler. 2h, iki kesişim noktası arasındaki mesafeden büyükse orta küme tepe noktası tek bir değer olan bir üçgene dönüşür. Bu durumda Ruspini özelliği korunur ama orta küme hiçbir değerde tek başına 1 olmaz.

### 1.4 Küme sayısı
- Sürekli girdiler için 3, ikili girdiler için 2 küme. Kural sayısı 3·2·3·3·2 = 108 (Aşama 3, onaylı).
- 3 küme, insan kısa süreli belleği için sık atıf yapılan 7 ± 2 sınırının çok altında [Miller 1956, Ü]. Yorumlanabilirlik literatüründe az sayıda ve ayırt edilebilir küme önerilir [Mencar & Fanelli 2008, Ü; Gacto ve ark. 2011, Ü].
- Küme sayısının değiştirilmesi metodoloji değişikliğidir. Aşağıda bunu gerektiren seçenekler ayrıca belirtildi.

### 1.5 Açık omuzlar
- En dış kümeler tanım aralığının çok dışına uzatılır: kodda ±1000 (Aşama 3, 4.2'de doğrulandı).
- MATLAB'da `evalfis` aralık dışı girdileri kırpıyorsa sonuç aynıdır (M5, ⏳).
- Aşağıdaki tablolarda bu uçlar "−∞ / +∞" ile gösterildi.

### 1.6 Tasarım düzeyinde sızıntı uyarısı (makalede belirtilecek)
- Yer tutucu kırılma noktaları (yaş 45/60, HR% 70/85, oldpeak 1/2) Aşama 3'teki keşifsel analizde, **303 kaydın tamamında** görülmüş dağılım dilimleriyle örtüşüyor.
- Nihai parametreler **yalnızca dış kaynağa** dayanmalı. Verinin görülmüş olması bir seçeneği haklı çıkarmak için kullanılmamalı.
- Veriye dayalı bir seçenek seçilirse (aşağıdaki "D" seçenekleri), parametreler her dış ve iç eğitim katında yeniden hesaplanmalı. Bu, Aşama 4 altyapısında bir değişiklik gerektirir.
- Makalede bu durum açıkça yazılacak.

---

## 2. Yaş (age, yıl, tanım aralığı 25–80)

**Kümeler ve yön:** Genç / Orta / İleri. Risk yönü +1.

### 2.1 Kaynaklar
| Kaynak | İçerik | Durum |
|---|---|---|
| NCEP ATP III Executive Summary, JAMA 2001;285(19):2486–2497, doi:10.1001/jama.285.19.2486 | Risk faktörü listesinde "Age (men ≥45 years; women ≥55 years)" (At-A-Glance belgesinde birebir okundu) | [D] |
| Aynı kaynak, Framingham puan tabloları | Yaş 5 yıllık dilimlerle puanlanıyor (20–34, 35–39, …, 75–79) | [D] |
| Diamond & Forrester 1979, NEJM 300(24):1350–1358, doi:10.1056/NEJM197906143002402 | Test öncesi olasılık yaş, cinsiyet ve semptomla belirlenir | [D] (özet); yaş dilimlerinin sınırları [X] |
| Genders ve ark. 2011, EHJ 32(11):1316–1330, doi:10.1093/eurheartj/ehr014 | Diamond–Forrester modeli ≥70 yaşa genişletildi | [D] (özet) |
| ESC 2019 KKS kılavuzu, Knuuti ve ark., EHJ 41(3):407–477, doi:10.1093/eurheartj/ehz425 | Tablo 5: test öncesi olasılık yaş, cinsiyet ve semptoma göre. Yaş dilimleri görüntünün içinde | Başlık [D], dilimler [X] |
| WHO "60+" kullanımı | Resmi bir yaşlı tanımı değil | Gerekçe olarak önerilmiyor |

### 2.2 Seçenekler

**A. Kesişimler 45 ve 55 (ATP III)**
- **Gerekçe:**
  - Her iki sayı da aynı kılavuzun aynı cümlesinden geliyor [D].
  - Cinsiyet bu modelde girdi değil. Bu yüzden iki eşik birlikte şöyle yorumlanabiliyor:
    - < 45: yaş hiçbir cinsiyet için ATP III risk faktörü değil → **Genç.**
    - 45–55: yaş yalnız erkekler için risk faktörü → **Orta.** Cinsiyet bilinmediğinde belirsizlik bölgesi.
    - > 55: yaş iki cinsiyet için de risk faktörü → **İleri.**
  - Bu, orta kümeye doğrudan klinik bir anlam veriyor. Bunun için cinsiyet girdi olarak eklenmek zorunda değil.
- **Parametre alt seçenekleri:**

| Alt seçenek | Genç | Orta | İleri |
|---|---|---|---|
| A1: h = 2,5 (geçiş = 5 yıl = Framingham dilim genişliği) | trapmf [−∞ −∞ 42,5 47,5] | trapmf [42,5 47,5 52,5 57,5] | trapmf [52,5 57,5 +∞ +∞] |
| A2: h = 5 | trapmf [−∞ −∞ 40 50] | trimf [40 50 60] | trapmf [50 60 +∞ +∞] |

  - A1'de orta kümenin çekirdeği 47,5–52,5. Geçiş genişliği Framingham'ın yaşı puanlarken kullandığı çözünürlükle aynı. Bu dolaylı bir gerekçe, klinik eşik değil.
  - A2'de orta küme üçgen: yalnızca 50 yaşta tam üyelik.
- **Sınırlılıklar:**
  - ATP III birincil korunmadaki asemptomatik bireyler için 10 yıllık KKH riski içindir. Cleveland ise anjiyografiye sevk edilen hastalardan oluşur. Yani yaşın **rolü** kaynakla destekleniyor, ancak eşiğin bu popülasyona aktarımı bir varsayım. Makalede böyle yazılmalı.
  - 45 ve 55 cinsiyete özgü eşikler. Bunların tek bir cinsiyetsiz eksende birlikte kullanılması bizim yorumumuz, kılavuzun önerisi değil.
  - 45–55 dar bir orta bant. Bu bantta kayıt az olursa ilgili kuralların desteği düşük olur. Bunu kontrol etmek kural üretimi gerektirdiği için şimdi yapılmadı. Aşama 3'teki kapsama testi (4.2) yeni parametrelerle kabul ölçütü olarak yeniden çalıştırılacak.

**B. Kesişimler 45 ve 60 (yer tutucu)**
- Siz onaylamadınız. Belgeleme için listeleniyor.
- 60 için doğrulanmış klinik kaynak bulunamadı. WHO'nun 60+ kullanımı bir istatistik raporlama alışkanlığı.
- Ayrıca 1.6'daki sızıntı uyarısı bu seçenek için geçerli.
- **Önerilmiyor.**

**C. Diamond–Forrester / ESC on yıllık dilimleri (ör. 50/60 ya da 50/70)**
- Bu modellerin yaş dilimleri bu oturumda okunamadı [X]. Tabloların gövdesi görüntü.
- Üç kümeye indirmek için hangi dilim sınırlarının seçileceği de ayrıca kaynaksız bir karar olur.
- **Şimdilik önerilmiyor.** Kılavuz tablolarını tam metinden doğrulayabilirseniz yeniden değerlendirilebilir.

**D. Veriye dayalı (her eğitim katında üçte birlikler)**
- Kaynak gerektirmez ve kümeleri dengeli doldurur.
- Ancak kesişim noktaları her katta farklı olur. Bu yüzden "Genç" ifadesi tek bir klinik anlam taşımaz.
- Aşama 4 altyapısında değişiklik gerektirir (1.6).
- **Önerilmiyor.** Yorumlanabilirlik bu projenin temel amacı.

### 2.3 Önerim (sürüm 1, geçersiz: 45/55 reddedildi, bkz. 2.4)
- **A1.**
- **Neden:** İki kesişim noktası doğrulanmış tek bir kaynaktan geliyor. Orta kümenin klinik bir anlamı var. Geçiş genişliği de bir kaynakla ilişkilendirilebiliyor.

---

### 2.4 Sürüm 2: cinsiyetten bağımsız yaş seçenekleri ✅ (karar: E1)

**Kararınız:** 45/55 nihai klinik eşik olarak onaylanmadı, çünkü ATP III eşikleri cinsiyete bağlı. Yaşın monoton risk yönü (+1) korunuyor. Cleveland verisinden yeni eşik türetilmeyecek.

**Genişletilmiş tarama sonuçları:**

| Kaynak | Cinsiyetten bağımsız yaş sınırı | Durum |
|---|---|---|
| ESC 2021 KVH önleme kılavuzu, Visseren ve ark., EHJ 42(34):3227–3337, doi:10.1093/eurheartj/ehab484 | Tablo 5: sütunlar "<50 years", "50–69 years", "≥70 years". Tabloda erkek/kadın ayrımı yok | [D] birebir |
| Aynı kaynak, Bölüm 3.2.3 | "Age is the major driver of CVD risk." · "Different age ranges may be considered for men and women and may differ according to geographic region." | [D] birebir |
| Aynı kaynak, Bölüm 3.2.3.3 | Eşikler "to avoid undertreatment in the young and to avoid overtreatment in older persons" farklı. Üç yaş grubuna bölme "results in a discontinuous increase in risk thresholds"; "In reality, age is obviously continuous" | [D] birebir |
| Aynı kaynak, Bölüm 3.2.3.5 | "Age is the dominant driver of CVD risk…" | [D] birebir |
| Aynı kaynak, Bölüm 3.2.3.2 | SCORE2 40–69 yaş, SCORE2-OP ≥70 yaş için | [D] birebir |
| Diamond–Forrester, Genders 2011, ESC 2019 ve 2024 KKS test öncesi tabloları | On yıllık yaş dilimleri (iki cinsiyet için aynı dilimler, farklı olasılıklar) | Dilim sınırları [X]: tablo gövdeleri görüntü |
| ACC/AHA 2019 birincil korunma kılavuzu, doi:10.1161/CIR.0000000000000678 | Önerilerin uygulandığı yaş aralıkları | [X]: tam metin erişilemedi (Europe PMC 500, NCBI'da yalnızca kısa sürüm) |

**Sonuç:**
- Doğrulanmış ve cinsiyete göre ayrılmamış tek yaş sınırı kümesi **ESC 2021'in <50 / 50–69 / ≥70 grupları.**
- Ancak bu bir **klinik risk eşiği değil.** Kılavuz bu grupları, sağlıklı görünen bireylerde **tedavi eşiklerinin** değiştiği yaş grupları olarak kullanıyor.
- Kılavuz ayrıca erkek ve kadın için farklı yaş aralıklarının düşünülebileceğini söylüyor. Yani tam anlamıyla "cinsiyetten bağımsız klinik eşik" değil, cinsiyete göre ayrılmamış bir **yaş gruplaması.**
- Bu nedenle bu raporun önerisi: 50/70 kesişimleri "kaynaktan alınmış yaş grubu sınırları" olarak sunulsun, "klinik risk eşiği" olarak sunulmasın.
- Kılavuzun "age is obviously continuous" ve "discontinuous increase" ifadeleri, keskin sınırlar yerine yumuşak geçiş kullanılmasını **kavramsal olarak** destekliyor. Geçiş genişliği yine operasyonel.

**Seçenekler:**

| Seçenek | Genç | Orta | İleri | Kaynaklı | Operasyonel |
|---|---|---|---|---|---|
| **E1: 50/70, h = 5** (önerim) | trapmf [−∞ −∞ 45 55] | trapmf [45 55 65 75] | trapmf [65 75 +∞ +∞] | 50, 70 (ESC 2021 yaş grupları) | h = 5; orta çekirdek 55–65 |
| **E2: 50/70, h = 2,5** | trapmf [−∞ −∞ 47,5 52,5] | trapmf [47,5 52,5 67,5 72,5] | trapmf [67,5 72,5 +∞ +∞] | 50, 70 | h = 2,5; geçiş 5 yıl |
| **O: tamamen operasyonel** | trapmf [−∞ −∞ 38,33 48,33] | trapmf [38,33 48,33 56,67 66,67] | trapmf [56,67 66,67 +∞ +∞] | Yok | Model tanım aralığı 25–80'in üç eşit parçası: kesişimler 43,33 ve 61,67; h = 5 |
| A: 45/55 | | | | | Reddedildi (sizin kararınız) |
| B: 45/60 | | | | | Reddedildi |
| C: on yıllık dilimler | | | | | Dilimler doğrulanamadı |

**Seçeneklerin değerlendirmesi:**
- **E1:**
  - Kesişimler doğrulanmış bir kılavuzdan geliyor. Kural metni "Genç ≈ 50 yaş altı, İleri ≈ 70 yaş ve üstü" olarak okunuyor.
  - Orta küme 20 yıllık bir bandı kapsıyor. h = 5 ile 10 yıllık bir çekirdek kalıyor. Bu, orta kümenin gerçekten baskın olduğu bir bölge bırakıyor.
  - **Sınırlılıklar:**
    - Grupların kaynağı birincil korunmadaki sağlıklı görünen bireyler. Cleveland ise semptomatik, anjiyografiye sevk edilmiş hastalar.
    - Kılavuz bu gruplarla eşikleri yaşla birlikte **yükseltiyor** (yaşlılarda aşırı tedaviden kaçınmak için). Bizim modelimiz yalnızca grup sınırlarını kullanıyor, eşik değerlerini kullanmıyor. Riskin yönü (+1) kılavuzun "age is the dominant driver of CVD risk" ifadesiyle uyumlu.
    - ≥70 grubunda Cleveland'da az kayıt olabilir. Bu, İleri kümesine ait kuralların desteğini düşürür. Kontrol için gerçek veride işlem gerektiği için yapılmadı. Karar sonrasında kapsama testi (Aşama 3, 4.2) yeniden çalıştırılacak.
    - Cleveland yaşları tam sayı. Tam 50 ve 70 yaşta iki komşu kümenin üyeliği eşit (0,5). Bu yalnızca "en yüksek üyelikli küme" yorumunu etkiliyor, Mamdani çıkarımını etkilemiyor.
- **E2:** Kesişimler aynı. Geçiş daha dar, kümeler keskin gruplamaya daha yakın. Kılavuzun "age is obviously continuous" vurgusuyla E1 daha uyumlu.
- **O:**
  - Hiçbir klinik iddia taşımıyor. Veriye de dayanmıyor, yalnızca operasyonel tanım aralığına dayanıyor.
  - Ancak tanım aralığı 25–80'in kendisi de operasyonel. Bu yüzden kesişimler bu seçimin bir yan ürünü ve klinik olarak yorumlanamıyor.
  - Yuvarlanırsa (45/60) reddedilen yer tutucuyla aynı oluyor. Bu nedenle yuvarlanmamış hali verildi.
- **Önerim (karar sizin): E1.** Kaynaklı kısım (kesişimler) ile operasyonel kısım (h) birbirinden açıkça ayrılabiliyor.

**Sürüm 3 kararı:** E1 seçildi: kesişimler 50 ve 70, h = 5. 50 ve 70 ESC 2021 yaş grubu sınırları olarak sunulacak, klinik kalp hastalığı risk eşiği olarak sunulmayacak. h = 5 operasyonel. E2 ve O ana modelden çıkarıldı.

## 3. cp_asym (göğüs ağrısı tipi, ikili)

**Kodlama:** cp = 4 (asemptomatik) → 1, cp = 1–3 → 0 (Aşama 3, onaylı).

**Kümeler:** Semptomatik [0] / Asemptomatik [1].

**Şekil ve parametreler:**
- Semptomatik: trimf [−1 0 1]. Asemptomatik: trimf [0 1 2]. Tanım aralığı [0 1].
- Girdi yalnızca 0 ya da 1 olabiliyor. Bu değerlerde üyelikler tam olarak (1, 0) ya da (0, 1). Model fiilen **keskin** (crisp).
- Ara değerler girdi doğrulamasında reddediliyor (Aşama 3, 4.2).

**Gerekçe:**
- Göğüs ağrısı tipi kategorik bir değişken. Kategoriler arasında anlamlı bir "kısmi üyelik" yok.
- Bulanıklaştırmak, ölçülmemiş bir belirsizliği modele eklemek olur.
- Semptom niteliğinin test öncesi olasılıktaki rolü kaynakla destekleniyor [Diamond & Forrester 1979, D; Knuuti 2019 Tablo 5 başlığı, D].
- Dört kategoriden ikiye indirilmesi Aşama 3'te onaylandı (kural sayısı). Dört kategorili sürüm duyarlılık analizinde kullanılıyor.

**Reddedilen alternatifler:**
- **Tekil (singleton) ya da sabit fonksiyon:** MATLAB Mamdani girdilerinde aynı sonucu verir. trimf, Membership Function Editor'da daha anlaşılır görünüyor.
- **4 keskin küme:** Ana modelde kural sayısını 216'ya çıkarır. Duyarlılık analizinde zaten var.

**Yorumlanabilirlik:** Kural metni doğrudan klinik kategoriyle aynı. Kayıp yok.

**Karar gereken parametre yok.** Yalnızca bu gösterimin onayı gerekiyor.

---

## 4. HR% (yaşa göre öngörülen maksimum kalp hızının yüzdesi, tanım aralığı 40–130)

**Tanım:** HR% = 100 × thalach / (208 − 0,7 × yaş) [Tanaka ve ark. 2001, D].

**Kümeler ve yön:** Düşük / Azalmış / Yeterli. Risk yönü −1 (düşük HR% → yüksek risk).

### 4.1 Kaynaklar
| Kaynak | İçerik | Durum |
|---|---|---|
| Lauer ve ark. 1999, JAMA 281(6):524, doi:10.1001/jama.281.6.524 | Kronotropik yetersizlik: "failure to achieve 85% of the age-predicted maximum heart rate" (özet). Ölüm için bağımsız öngörücü | [D] |
| Brubaker & Kitzman 2011, Circulation 123(9):1010–1020, doi:10.1161/CIRCULATIONAHA.110.940577 (PMC3065291) | Kronotropik yetersizlik için kullanılan kesim noktaları: %85, %80 ve "less commonly" %70. 220 − yaş tahmininin standart sapması yaklaşık ±11 atım/dk | [D] |
| Tanaka ve ark. 2001, JACC 37(1):153–156, doi:10.1016/S0735-1097(00)01054-8 | HRmax = 208 − 0,7 × yaş. 220 − yaş formülü yaşlılarda HRmax'ı olduğundan düşük tahmin eder | [D] |
| Khan ve ark. 2005, Am J Cardiol 96(9):1328–1333, doi:10.1016/j.amjcard.2005.06.082 | ≤%62 kalp hızı **rezervi** | [D], ancak **kullanılamaz:** veride istirahat kalp hızı yok |
| Gibbons ve ark. 2002 (ACC/AHA egzersiz testi), Circulation 106(14):1883–1892, doi:10.1161/01.CIR.0000034670.06526.15 | %85'in "yeterli test" ölçütü olarak kullanımı | [X] (erişim 403) |
| ESC 2024 KKS kılavuzu, Vrints ve ark., EHJ 45(36):3415–3537, doi:10.1093/eurheartj/ehae177 | "after reaching 85% of the maximal predicted heart rate" | [X] (yalnızca aracın özetinde görüldü, birebir okunamadı) |
| Erken MI sonrası submaksimal testte %70 sonlanım noktası | | [X] |

### 4.2 Kesişim noktalarının rolü
- **85: Azalmış | Yeterli.** Lauer 1999'un kronotropik yetersizlik tanımı. %85'in altı "kronotropik yetersizlik". Kesişim tam bu noktada olduğu için "Yeterli" kümesinin en yüksek üyelikli küme olduğu bölge, kaynağın "yetersizlik yok" bölgesiyle aynı.
- **70: Düşük | Azalmış.** Brubaker'ın listelediği en katı (en düşük) kesim noktası. Yorum: "en katı tanıma göre bile yetersiz" → Düşük. %70–85 arası, tanımların bir kısmına göre yetersiz → Azalmış.
  - **Sınırlılık:** Brubaker %70'i yalnızca "daha seyrek kullanılan" bir kesim noktası olarak anıyor. Bunu bir şiddet derecelendirmesi olarak önermiyor. "Düşük = daha ağır" yorumu bizim. Makalede böyle yazılmalı.
  - **Alternatif:** 80 (Brubaker'ın ikinci kesim noktası). Ancak 80–85 arası 5 puanlık bir bant. Geçişler eklendiğinde orta küme hiçbir değerde tek başına baskın olmaz. **Önerilmiyor.**

### 4.3 Formül uyuşmazlığı (makalede belirtilecek)
- Lauer 1999'daki %85 eşiği, öngörülen maksimumun **220 − yaş** ile hesaplandığı bir çalışmadan geliyor. Bizim modelimiz Tanaka formülünü kullanıyor (Aşama 3'te onaylı).
- 40 yaşta iki formül aynı (180). 40 yaşın üstünde Tanaka daha yüksek HRmax veriyor. Bu yüzden aynı kalp hızı daha düşük bir HR% olarak hesaplanıyor.
- **Örnek:** 60 yaş, 136 atım/dk. 220 − yaş ile 136/160 = %85,0. Tanaka ile 136/166 = %81,9.
- Yani Tanaka ölçeğinde 85'i kesişim noktası yapmak, kaynağın tanımından biraz daha geniş bir "yetersizlik" bölgesi demek.
- **Seçenekler:**
  1. **Tanaka korunur, uyuşmazlık sınırlılık olarak yazılır.** Metodoloji değişmez. 220 − yaş zaten duyarlılık analizinde var (Aşama 3, Bölüm 9). Bu analiz uyuşmazlığın etkisini de gösterir.
  2. **Ana model 220 − yaş'a geçer.** Eşik kaynakla birebir uyumlu olur, ancak Tanaka'nın daha doğru HRmax tahmininden vazgeçilir. Bu bir metodoloji değişikliği.
- **Önerim:** 1.

### 4.4 Geçiş genişliği
- Brubaker'a göre 220 − yaş tahmininin standart sapması yaklaşık ±11 atım/dk [D]. HRmax 150–180 aralığında bu, HR%'de yaklaşık ±6–7 puan demek.
- Yani bir hastanın gerçek maksimumuna göre "%85'te mi" olduğu, tahminin kendi belirsizliği yüzünden zaten yaklaşık ±6–7 puan belirsiz.
- Bu, geçişin sıfır olmamasını ve birkaç puan genişlikte olmasını destekleyen **dolaylı** bir gerekçe. Tanaka formülünün standart sapması bu oturumda doğrulanmadı.

### 4.5 Seçenekler
| Seçenek | Düşük | Azalmış | Yeterli | Not |
|---|---|---|---|---|
| **A1: 70/85, h = 5** (yer tutucu ile aynı) | trapmf [−∞ −∞ 65 75] | trapmf [65 75 80 90] | trapmf [80 90 +∞ +∞] | Azalmış çekirdeği 75–80 |
| **A2: 70/85, h = 7** (±11 atım/dk'ya yakın) | trapmf [−∞ −∞ 63 77] | trapmf [63 77 78 92] | trapmf [78 92 +∞ +∞] | Azalmış çekirdeği yalnızca 77–78 |
| **B: 80/85** | | | | Orta bant çok dar. Önerilmiyor |
| **C: Yalnız 85'te 2 küme** | trapmf [−∞ −∞ 80 90] | — | trapmf [80 90 +∞ +∞] | Doğrulanmamış %70'e ihtiyaç kalmaz. Ancak kural sayısı 72'ye iner. **Metodoloji değişikliği** |
| **D: Veriye dayalı** | | | | 2.2 D ile aynı sakıncalar. Önerilmiyor |

**Yer tutucu ile ilişki:** Yer tutucudaki HR% 70/85 zaten A1 ile aynı. Ancak bu sayılar keşifsel analizde tüm veride görülen dilimlerle de örtüşüyordu (1.6). A1 seçilirse gerekçe yalnızca 4.1'deki kaynaklar olacak.

**Ek yorum notu:**
- Cleveland'daki thalach, testte ulaşılan **en yüksek** kalp hızı. Test semptom ya da ST değişikliği nedeniyle erken durdurulmuş olabilir.
- Bu durumda düşük HR% saf kronotropik yetersizliği değil, iskemi nedeniyle kısa kalan bir testi de yansıtabilir.
- Bu, "Düşük HR%" kümesinin yorumunu etkiliyor ve makalede belirtilmeli. Riskin yönü (−1) değişmez.

### 4.5b Sürüm 2: kararlarınız ve rapordaki ifade
- **Koşullu onay:** 70/85 kesişimleri, h = 5.
- **%85:** Lauer ve ark. 1999'un kronotropik yetersizlik referansına dayanıyor.
- **%70:** Klinik eşik olarak **sunulmayacak.** Operasyonel üyelik fonksiyonu sınırı. Brubaker 2011'deki "less commonly 70%" ifadesi yalnızca bu değerin literatürde de kullanıldığını göstermek için anılabilir, gerekçe olarak değil.
- **h = 5:** Operasyonel parametre.
- **Formül:** Ana modelde Tanaka korunuyor. 220 − yaş duyarlılık analizinde korunuyor.
- **Makalede kullanılacak ifade (Türkçe taslak):** "Kesişim noktası, Lauer ve ark. (1999) tarafından kronotropik yetersizlik için kullanılan %85 referansına göre seçilmiştir. Bu referans öngörülen maksimum kalp hızını 220 − yaş ile tanımlar. Modelimiz ise Tanaka formülünü kullanır. Bu nedenle modeldeki %85 sınırı kaynaktaki klinik kriterle eşdeğer değildir. 40 yaşın üzerindeki hastalarda aynı kalp hızı Tanaka formülüyle daha düşük bir yüzde olarak hesaplanır. Örneğin 60 yaşında ve 136 atım/dk için 220 − yaş ile %85,0, Tanaka ile %81,9 elde edilir. Bu farkın etkisi 220 − yaş ile yapılan duyarlılık analiziyle gösterilmektedir."

### 4.6 Önerim (sürüm 1; kararınız 4.5b'de)
- **A1 + formül seçeneği 1.**
- **Neden:** 85 doğrulanmış bir tanıma dayanıyor. 70'in kaynağı zayıf ama doğrulanmış ve sınırlılığı yazılabilir. h = 5, tahmin belirsizliğinin (±6–7) biraz altında ve Azalmış kümesine gerçek bir çekirdek bırakıyor.
- %70'in kaynağını yeterli bulmazsanız **C** tek tutarlı alternatif, ancak metodoloji değişikliği.

---

## 5. oldpeak (egzersizle oluşan ST depresyonu, mm, tanım aralığı 0–6,5)

**Kümeler ve yön:** Normal / Sınırda / Belirgin. Risk yönü +1.

### 5.1 Kaynaklar
| Kaynak | İçerik | Durum |
|---|---|---|
| UCI / Detrano ve ark. 1989, Am J Cardiol 64(5):304–310, doi:10.1016/0002-9149(89)90524-9 | oldpeak: "ST depression induced by exercise relative to rest". Ölçüm noktası (J + 60/80 ms), eğim türü ve derivasyon belirtilmemiş | Künye [Ü]; tanım UCI açıklamasında |
| ESC 2019 KKS, Bölüm 3.1.5.3 | "≥0.1 mV ST-segment depression on resting ECG": egzersiz EKG'sinin **yorumlanamadığı** durum (dışlama ölçütü) | [D] birebir |
| Mark ve ark. 1991, NEJM 325(12):849–853, doi:10.1056/NEJM199109193251204 | Duke treadmill skoru ST sapmasını (mm) **sürekli** bir terim olarak kullanıyor. Eşik yok | [D] (özet) |
| ESC 2019 KKS, Bölüm 3.1.6 | "ST-segment depression at a low workload combined with exertional symptoms" yüksek risk. Sayısal eşik verilmiyor | [D] birebir |
| Pozitif test = yatay/aşağı eğimli ≥1 mm (0,1 mV) ST depresyonu | ACC/AHA 2002 (Gibbons) ve Fletcher 2013'te bulunması beklenen tanım | [X] (403; ESC metninde bulunamadı) |
| ≥2 mm ST depresyonu = yüksek risk / belirgin anormallik | | [X] |

### 5.2 Kesişim noktalarının rolü ve kaynak durumu
- **1 mm: Normal | Sınırda.**
  - Klinikte yaygın bilinen pozitif test eşiği. Ancak bu oturumda birincil kaynaktan **doğrulanamadı.**
  - Doğrulanan tek ilgili bilgi dolaylı: ESC 2019, 0,1 mV (1 mm) ST depresyonunu egzersiz EKG'sinin yorumunu bozacak büyüklük olarak kullanıyor. Bu, 1 mm'nin kılavuzda klinik olarak anlamlı kabul edilen ST büyüklüğü olduğunu gösteriyor. Ancak bu bir egzersiz testi pozitiflik tanımı değil.
- **2 mm: Sınırda | Belirgin.** Hiçbir kaynakta doğrulanamadı.
- **Ölçüm uyuşmazlığı:** Klinik tanımlar ST depresyonunun ölçüm noktasını ve eğimini de içerir. Cleveland'da bunlar yok. Yalnız bir "slope" değişkeni var ve o modelde kullanılmıyor. Yani 1 mm doğrulansa bile, kesişim yalnızca **büyüklük** ölçütünü taşır. Tam klinik "pozitif test" tanımını taşımaz.

### 5.3 Seçenekler
| Seçenek | Normal | Sınırda | Belirgin | Durum |
|---|---|---|---|---|
| **A: 1/2 mm, h = 0,5** (yer tutucu ile aynı) | trapmf [−∞ −∞ 0,5 1,5] | trimf [0,5 1,5 2,5] | trapmf [1,5 2,5 +∞ +∞] | 1 mm dolaylı, 2 mm [X] |
| **A': A, ancak kaynak sizin tarafınızdan doğrulandıktan sonra** | aynı | aynı | aynı | Gibbons 2002 ya da Fletcher 2013 tam metnine kütüphane erişimi gerekiyor |
| **B: 1/2 mm, h = 0,25** | trapmf [−∞ −∞ 0,75 1,25] | trapmf [0,75 1,25 1,75 2,25] | trapmf [1,75 2,25 +∞ +∞] | Sınırda kümesine çekirdek (1,25–1,75) bırakır. Kaynak durumu A ile aynı |
| **C: Yalnız 1 mm'de 2 küme** | trapmf [−∞ −∞ 0,5 1,5] | — | trapmf [0,5 1,5 +∞ +∞] | Doğrulanamayan 2 mm gerekmez. Kural sayısı 72'ye iner (HR% C ile birlikte 48). **Metodoloji değişikliği** |
| **D: Veriye dayalı** | | | | 2.2 D ile aynı sakıncalar |

**Geçiş genişliği:**
- h = 0,5 mm için doğrulanmış bir gerekçe yok. Operasyonel.
- EKG'de ST ölçümünün okuyucular arası değişkenliği bir gerekçe olabilirdi, ancak bu oturumda kaynak aranmadı ve doğrulanmadı.

**Yorumlanabilirlik:**
- A'da Sınırda üçgen: yalnızca 1,5 mm'de tam üyelik. "Sınırda" ifadesi fiilen "1 ile 2 mm arası" anlamına geliyor.
- B bu bandı daha keskin yapıyor.
- C en basit kural metnini veriyor ("ST depresyonu var/yok"), ancak ST depresyonunun büyüklüğüne dair bilgiyi (Duke skorundaki sürekli terim gibi) atıyor.

### 5.4 Önerim (sürüm 1; kararınız 5.5'te)
- **A'.** Yani 1/2 mm, h = 0,5.
- **Koşul:** Gibbons 2002 ya da Fletcher 2013 tam metninden 1 mm ve 2 mm ölçütlerinin doğrulanması. Bunu benim erişimimle yapamadım.
- Doğrulama yapılamazsa iki yol var:
  1. **A**, makalede "yaygın klinik konvansiyon; birincil kaynaktan doğrulanmadı" diye açıkça yazılarak kullanılır.
  2. **C** kullanılır (metodoloji değişikliği). Bu durumda 1 mm de yalnızca dolaylı destekli kalıyor.
- Seçim sizin.

---

### 5.5 Sürüm 2: kararlarınız ve sınırlılıklar
- **Koşullu onay:** A′. Kesişimler 1 ve 2 mm, h = 0,5.
- **1 mm:** Fletcher ve ark. 2013 (AHA bildirisi) ve Gibbons ve ark. 2002 (ACC/AHA kılavuzu) egzersiz EKG referansı.
- **2 mm:** Daha yüksek ST depresyonu şiddetini temsil eden ikinci referans.
- **Geçiş genişlikleri:** Kaynaklı klinik eşik değil, operasyonel tasarım parametresi.

**Kaynak doğrulama durumu:**
- Sürüm 2 için yeniden denendi: ahajournals.org (403), acc.org PDF yolu (404), Europe PMC sayfası (403), NCBI Bookshelf (otomatik erişim engeli). Europe PMC kayıtlarına göre iki belgenin de açık erişimli tam metni yok (PMID 23877260 ve 12356646).
- Bu yüzden iki kaynağın künyesi doğrulandı, ancak 1 mm ve 2 mm'yi içeren cümleler **bu oturumda okunamadı** [Ü].
- Sizin kararınızla bu kaynaklar referans olarak kullanılıyor. Makaleye geçmeden önce ilgili cümle ve sayfa numarasının tam metinden doğrulanmasını öneriyorum. Bu yapılmazsa makalede bu eşikler kaynaklı olarak sunulmamalı.

**Slope sınırlılığı (eklendi):**
- Klinik pozitif egzersiz EKG'si tanımı yalnızca ST depresyonunun büyüklüğüne değil, ST segmentinin eğimine (yatay ya da aşağı eğimli) ve ölçüm noktasına da dayanır.
- Modelde slope girdisi yok. Cleveland'ın oldpeak değişkeninde de ölçüm noktası belirtilmemiş.
- Bu nedenle 1 mm kesişimi **kesin bir pozitif EKG tanısı gibi yorumlanmamalı.** "Sınırda" ya da "Belirgin" üyeliği yalnızca ST depresyonunun büyüklüğünü ifade ediyor.
- Örneğin yukarı eğimli 1,5 mm ST depresyonu da modelde "Sınırda/Belirgin" bölgesine düşer. Klinik tanımda ise genellikle pozitif sayılmaz. Bu son cümle de yukarıdaki doğrulanamayan kaynaklara dayanıyor.
- Makalenin Limitations bölümüne eklenecek.

## 6. exang (egzersizle oluşan angina, ikili)

**Kümeler:** Yok [0] / Var [1].

**Şekil ve parametreler:**
- Yok: trimf [−1 0 1]. Var: trimf [0 1 2]. Tanım aralığı [0 1]. Fiilen keskin.
- Gerekçe, reddedilen alternatifler ve yorumlanabilirlik cp_asym ile aynı (Bölüm 3).

**Klinik rol:**
- Egzersiz sırasında angina, Duke treadmill skorunun bileşenlerinden biri [Mark 1991, D (özet)].
- ESC 2019, düşük iş yükünde semptomla birlikte ST depresyonunu yüksek risk olarak tanımlıyor [D].

**Karar gereken parametre yok.** Yalnızca bu gösterimin onayı gerekiyor.

---

## 7. Kapsam dışı
- **Çıktı fonksiyonları** (Düşük/Orta/Yüksek, kesişimler 35/65) Aşama 3'te onaylandı ve bu raporda değişmiyor.
- **ANFIS başlangıç fonksiyonları** (gbell, `genfis`) Aşama 3'teki planla belirleniyor. ANFIS bu parametreleri eğitimde değiştirir. Bu nedenle buradaki kaynaklı kesişimler yalnızca Mamdani modelini ve ANFIS'in başlangıç noktasını tanımlıyor.

---

## 8. Durum

Bu raporun bütün karar noktaları kapandı (0.7).

**Sonraki adım (ayrı onay gerekiyor):** Gerçek veride, `FINAL_MF` ile fold bazında 612 kural tablosunun üretilmesi ve doğrulanması. Performans hesaplanmaz.

**Açık kalan ⏳:** oldpeak 1/2 mm için Fletcher 2013 ya da Gibbons 2002 tam metin doğrulaması (0.3).

---

## 9. Kaynaklar

**Doğrulananlar (Crossref üst verisi ve ilgili içerik):**
- Visseren FLJ ve ark. (2021). EHJ 42(34):3227–3337. doi:10.1093/eurheartj/ehab484 (Tablo 5, Bölüm 3.2.3, 3.2.3.2, 3.2.3.3, 3.2.3.5 birebir okundu)
- Lauer MS ve ark. (1999). JAMA 281(6):524. doi:10.1001/jama.281.6.524
- Brubaker PH, Kitzman DW (2011). Circulation 123(9):1010–1020. doi:10.1161/CIRCULATIONAHA.110.940577 · https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3065291/
- Tanaka H ve ark. (2001). JACC 37(1):153–156. doi:10.1016/S0735-1097(00)01054-8
- Khan MN ve ark. (2005). Am J Cardiol 96(9):1328–1333. doi:10.1016/j.amjcard.2005.06.082
- Expert Panel (NCEP ATP III) (2001). JAMA 285(19):2486–2497. doi:10.1001/jama.285.19.2486. At-A-Glance belgesi: https://www.nhlbi.nih.gov/files/docs/guidelines/atglance.pdf
- Diamond GA, Forrester JS (1979). NEJM 300(24):1350–1358. doi:10.1056/NEJM197906143002402
- Genders TSS ve ark. (2011). EHJ 32(11):1316–1330. doi:10.1093/eurheartj/ehr014
- Knuuti J ve ark. (2019/2020). EHJ 41(3):407–477. doi:10.1093/eurheartj/ehz425
- Mark DB ve ark. (1991). NEJM 325(12):849–853. doi:10.1056/NEJM199109193251204

**Yalnızca üst verisi doğrulananlar (içerik iddiası bu oturumda okunmadı):**
- Vrints C ve ark. (2024). EHJ 45(36):3415–3537. doi:10.1093/eurheartj/ehae177
- Gibbons RJ ve ark. (2002). Circulation 106(14):1883–1892. doi:10.1161/01.CIR.0000034670.06526.15
- Fletcher GF ve ark. (2013). Circulation 128(8):873–934. doi:10.1161/CIR.0b013e31829b5b44
- Detrano R ve ark. (1989). Am J Cardiol 64(5):304–310. doi:10.1016/0002-9149(89)90524-9
- Ruspini EH (1969). Information and Control 15(1):22–32. doi:10.1016/S0019-9958(69)90591-9
- Mencar C, Fanelli AM (2008). Information Sciences 178(24):4585–4618. doi:10.1016/j.ins.2008.08.015
- Gacto MJ, Alcalá R, Herrera F (2011). Information Sciences 181(20):4340–4360. doi:10.1016/j.ins.2011.02.021
- Miller GA (1956). Psychological Review 63(2):81–97. doi:10.1037/h0043158

**Doğrulanamayan iddialar ([X]):**
- Pozitif egzersiz testi için ≥1 mm yatay/aşağı eğimli ST depresyonu ölçütü.
- ≥2 mm ST depresyonunun yüksek risk ölçütü olması.
- %85'in kılavuzlarda "yeterli test" ölçütü olarak geçmesi (ESC 2024'te yalnızca araç özetinde görüldü).
- Erken MI sonrası testte %70 sonlanım noktası.
- Diamond–Forrester ve ESC tablolarındaki yaş dilimlerinin sınırları.
- ACC/AHA 2019 birincil korunma kılavuzundaki yaş aralıkları (doi:10.1161/CIR.0000000000000678; künye Europe PMC'de görüldü, tam metin okunamadı).
- Tanaka formülünün standart sapması.

**Erişim notu:**
- ACC/AHA kılavuzlarının JACC ve ScienceDirect sayfaları 403 döndürdü.
- ESC tablolarının gövdeleri görüntü olduğu için okunamadı.
