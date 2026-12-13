# Aşama 5.4: Ayarların dondurulması

**Tarih:** 13 Aralık 2026
**Durum:** Ayarlar donduruldu, iş durduruldu. 5.5 (gerçek veriyle iç CV) için ayrıca onay bekleniyor.
**Bağlayıcı kayıt:** `data/freeze/stage5_settings.json`. Bu belge onun açıklamasıdır; fark olursa JSON geçerlidir.
**JSON dosyasının SHA-256 değeri:** `a917b66542538b64c8af913de2d993699d71fd026601510e06f089769d3adae2`

Bu adımda gerçek veriyle eğitim, tahmin ya da performans hesabı yapılmadı. Gerçek veri dosyaları yalnızca hash ve yapı denetimi için okundu. Üç modelin hiçbirinin gerçek veri sonucu henüz yok.

## 1. Modeller ve ortam

| | Mamdani (ana model) | ANFIS | Lojistik regresyon |
|---|---|---|---|
| Yapı | 5 girdi, 108 kural, `FINAL_MF`, 101 çıktı örneği | 5 girdi, 2'şer küme, 32 kural, sabit sonuçlar | Sabit terim + 5 katsayı, cezasız |
| Ortam | MATLAB R2026b Update 3, Fuzzy Logic Toolbox 26.2 | Aynı MATLAB | Python 3.11.2, scikit-learn 1.9.1 |
| Öğrenilen | Kural etiketleri (kayıtlı tablolardan) | 32 sabit, 18 gbell parametresi | 6 katsayı |
| Adaylar | m: 0,5 ve 2 | En çok 10 ya da 50 epoch | Yok |
| Eşitlikte | m = 2 | 10 epoch | — |

- Girdiler: yaş, cp_asym, HR%, oldpeak, exang. Kırpma ve doldurma yok.
- Mamdani skorları Python referansıyla da hesaplanır; fark 1e-6'yı aşarsa durulur.
- Aday seçimi, eşik ve bütün ölçütler üç model için aynı Python kodunda yapılır.
- Gerçek veri skorları tamamlanana kadar MATLAB ve Python sürümleri değişmez.

## 2. Mamdani: ana yöntem ve duyarlılık analizi
- **Ana yöntem:** AND = min, implication = min, aggregation = max, centroid.
- **Duyarlılık analizi:** Yalnızca AND ve implication çarpım olur. Aynı fold planı ve aynı kural tabloları kullanılır; m ve eşik iç katlarda yeniden seçilir.
- Sonuç ne olursa olsun ana model min/max kalır.

## 3. m adayları
m ∈ {0,5, 2}. m = 0,5 ancak iç AUC ortalaması en az 0,005 daha yüksekse seçilir; yoksa m = 2.

## 4. ANFIS
- **Eğitim:** `tunefis`, yöntem "anfis", hibrit. Adım 0,01, azalma 0,9, artış 1,1, hata hedefi 0, doğrulama verisi yok. Kayıtlar satır numarasına göre sıralı.
- **Girdi fonksiyonları:** İkili girdilerde `trapmf` (K6 geçti, yedek yöntemler kullanılmayacak); sürekli girdilerde gbell.
- **Epoch adayları:** {10, 50}; 50 ancak iç AUC en az 0,005 daha yüksekse seçilir.
- MATLAB'ın verdiği sabitler olduğu gibi kullanılır, yeniden hesaplanmaz.

**Çıktının yorumu**
- Kişisel risk skoru, olasılık ya da klinik risk düzeyi **değildir.**
- 0'ın altındaki ve 100'ü aşan çıktılar 0–100 risk ölçeğinde gösterilmez; oranları raporlanır.
- Ham çıktı yalnızca AUC, eşik ve sınıflandırma ölçütleri için kullanılır.
- Karşılaştırmada kalması klinik açıdan güvenilir olduğu anlamına gelmez.

## 5. Yuvarlama
- Üç modelde de skorlar, AUC ve eşik seçiminden **önce** 0–100 ölçeğinde 9 ondalığa yuvarlanır.
- Birbirine 1e-8'den yakın iki skor yuvarlamadan sonra hâlâ farklıysa iş durur.
- Kural sonuçlara göre değiştirilmez.

## 6. Başlangıç hassasiyeti protokolü

| Konu | Kural |
|---|---|
| Başlangıç sayısı | 20, ek olarak ana analizin kendi başlangıcı |
| Değişiklik | Sürekli girdilerin gbell fonksiyonlarında genişlik ±%10; merkez, genişliğin ±%10'u kadar kayar. Eğim, ikili girdiler ve başlangıç sabitleri aynı |
| Sayılar | `data/freeze/anfis_starts.csv` dosyasında sabit |
| Kapsam | 50 dış blok ve iç katları: 20 × 50 × 6 = 6000 eğitim. Bir başlangıç bütün bölmelerde aynı |
| Epoch | Ana analizde o blok için kilitlenen epoch. Böylece yalnızca başlangıcın etkisi ölçülür |
| Zamanı | Üç modelin ana skorları tamamlandıktan sonra |

**Raporlanacaklar (20 başlangıcın hepsi için):**
- **AUC:** 50 blok ortalaması ve ana analizden farkı; tek bir bloktaki en büyük fark.
- **Eşik:** Blok başına ana eşikten farkın ortancası ve en büyüğü.
- **Sınıf:** 3030 dış tahminden kaçının sınıfı değişti, sayı ve oran. İki şekilde verilir, böylece iki etki ayrılır:
  - **Kendi eşiğiyle (asıl):** her başlangıcın kendi Youden eşiği. Skor ve eşik değişiminin birlikte etkisi.
  - **Referans eşikle:** o dış blok için ana analizde (5.5) kilitlenen eşik, bütün başlangıçlara aynı. Yalnızca skor değişiminin etkisi.
  - Ayrıca 303 hastadan kaçının en az bir kez etkilendiği.
- **Skor:** Mutlak farkın ortancası, %95'i ve en büyüğü; 20 başlangıç arasında 10 puandan fazla oynayan tahminlerin oranı.

**Kurallar:** En iyi başlangıç seçilmez. Ana sonuç her zaman ana başlangıçtan gelir. Hata veren başlangıç atılmaz; iş durur ve raporlanır. Kabul sınırı yok, analiz betimseldir.

## 7. K19 ve ANFIS'in sınırlılıkları
**K19: 6 FAIL. Kayıt aynen korunuyor, kabul sınırı (5e-10) değişmedi.**

| Sentetik küme | Doğru skor | En büyük sapma (0–100) |
|---|---|---|
| one194, 10 epochs | 100 | 5.96e-02 |
| one194, 50 epochs | 100 | 2.61e-02 |
| one303, 10 epochs | 100 | 1.56e-04 |
| one303, 50 epochs | 100 | 1.11e-04 |
| mix303, 10 epochs | 0 | 6.78e+00 |
| mix303, 50 epochs | 0 | 5.66e+00 |

Plan, 5.3 için "hiçbir kontrol FAIL değil" koşulunu koymuştu. ANFIS, bu koşul **sağlanmadan**, 13 Aralık 2026 tarihli kararla karşılaştırmada kaldı. Makalede böyle yazılacak.

**Raporlanacak sınırlılıklar** (sayılar sentetik veriden):
1. MATLAB'ın sabitleri tam en küçük kareler çözümünden sapıyor. Sapma, λ = 1e-6 ile sıfıra çekme formülüyle sayısal olarak uyumlu.
2. Az kayıtla belirlenen kurallarda tekil tahminler kararsız; skorlar −1193 ile 2117 arasına kadar çıktı.
3. Başlangıç %10 değişince AUC neredeyse aynı kaldı, ama eşik 63–74 arasında oynadı ve 303 kaydın 28'ine kadarının sınıfı değişti.

## 8. Hash değerleri
JSON dosyasında 67 dosyanın SHA-256 değeri var. Başlıcaları:

| Dosya | İçerik | SHA-256 |
|---|---|---|
| `data/raw/processed.cleveland.data` | Cleveland verisi | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |
| `data/raw/processed.hungarian.data` | Macaristan verisi | `d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796` |
| `data/splits/cleveland_nested_cv_folds.csv` | Fold planı | `6ad79ef664cfc093b9191c1d5c0078af66217b96e7899cb901b0f9b9491189db` |
| `data/splits/cleveland_nested_cv_fingerprints.csv` |  | `6c5cbbbfa397c956fdfa8651825378ab2c17b017742c5094b0cc05462a13bf28` |
| `data/rules/cleveland_rule_tables.csv` | 612 kural tablosu | `b38d6bbd0bbd9267be5037feb35faa70dfc1abb224f82acc0fd6e45b43c07ba2` |
| `data/rules/cleveland_rule_tables_summary.csv` |  | `674f823cea32679f9b846df468bbfbfdca7dea53a5ac6faad9fd1fef2c69809e` |
| `data/rules/cleveland_rule_tables_fold_log.csv` |  | `6ef1f09f895cfdac34efc8f6e1d346a50824737e52071577c280d71401068921` |
| `pipeline/mf.py` | `FINAL_MF` | `a13b53dbfecc973d4c07108685e2d9982bf00c3446fbe3f60ebb8ea332b5c1a8` |
| `pipeline/rules.py` |  | `40029d1f36d3039ab0118c136d69fc79e8cdbc926d2cfff5252b7bceb84acb52` |
| `pipeline/selection.py` | Aday ve eşik seçimi | `63a19529c8a1b3e011a3a86314373be4e13476caf847fa641d80c060a8fdd36d` |
| `pipeline/metrics.py` | Yuvarlama ve ölçütler | `017c9b4ca1904c66fbf6c9679b4cce3636895a46dcbb9679eaef1e96d5bc4667` |
| `pipeline/mamdani.py` |  | `e68583ce66d7ecfe049156d7a6f67894989b99a376c41583afce7c15ac5e64ae` |
| `pipeline/logreg.py` |  | `be0f6e2664390355cdf4040bb6f4de259e9187a60e3daca6d4d854bcf3ae9698` |
| `pipeline/evaluate.py` |  | `494cb68235a8adc43437b1279fb806e5a426591eeb25d97306c823043cfdf7d0` |
| `matlab/build_mamdani.m` |  | `33066f54e5e53a46c98f7b6de94a593651641a408ed384b07115242b034958c8` |
| `matlab/build_anfis.m` |  | `c4d42dd91d3d4c68e2ed62fbd4203e241a1738cce4ce3e4c812b3a24799341e2` |
| `matlab/train_anfis.m` | ANFIS eğitimi | `3710da240cb2dda15700ebdb9c5ef45f94bfe1b1e5da086a7c7351450f6ea5d0` |
| `matlab/fixtures/mf_parameters.csv` |  | `e433ec6ba2058f229723e8a406c7632461b72e77db0dd7fd5a960a56032d27e4` |
| `matlab/fixtures/anfis_parameters.csv` |  | `e6aae6f4a2bd7777f014a02445ad115fadbd9db4a9d86d141ee87883eb1d4ec9` |
| `matlab/results/checks.csv` | K19 kaydı | `ac5905939b9118d8e0385f33951204102641da822a39d6d22df237732f75993e` |
| `data/freeze/anfis_starts.csv` | 20 başlangıç | `570f531a88714b2a9d1ae66c812d33217b77989d533132fe33feff1a76919f4f` |

**Denetim sonucu** (`pipeline/make_freeze.py`, çıktısı `data/freeze/make_freeze_output.txt`): bütün denetimler geçti.
- Ham veri, fold planı, kural tabloları ve `FINAL_MF`, `5d72ea1` commit'iyle birebir aynı.
- Fold planı ve kural tabloları kendi manifestleriyle uyuşuyor: 306 bölme, 612 tablo, 66.096 satır.
- MATLAB'ın okuduğu üyelik fonksiyonları `FINAL_MF` ile aynı.
- Onaylı kararlar kodda da aynı.
- Denetim, geçici bir kopyada bilerek yapılan beş değişikliğin beşini de yakaladı: yuvarlama, ANFIS ayarı, tek bir kural etiketi, K19 sonucu, başlangıç sayısı.

Aynı komut yeniden çalıştırılınca dosya yazmaz, yalnızca denetler:

```
python -I pipeline/make_freeze.py
```

## 9. Benim eklediğim ayrıntılar
Üçü de 13 Aralık 2026'da onaylandı:
1. Başlangıç analizinde epoch, ana analizde seçilen değerde sabit.
2. Her ANFIS eğitiminde rank ve koşul sayısı tanı olarak kaydedilir. Tek başına durdurma nedeni değildir; MATLAB uyarısı, NaN ve Inf durdurur.
3. Sınıf değişiminde asıl ölçüt, her başlangıcın kendi eşiği. Aynı referans eşikle sonuç da raporlanır (Bölüm 6).

## 10. 5.5'ten önce açık olanlar
1. **Onayınız.**
2. **MATLAB'ın gerçek veri skorlarını yazan scripti henüz yok.** 5.5'in ilk işi olarak yazılır ve önce sentetik veriyle sınanır.
3. `pipeline/evaluate.py` gerçek veriyi hâlâ engelliyor. Dondurulan dosyalarda planlanan tek değişiklik bu engelin kaldırılması; yeni hash kaydedilir.
4. **M6:** 108 kuralın Fuzzy Logic Designer'da göründüğü henüz gözle kontrol edilmedi. Sayısal sonuçları etkilemez, makale şekillerinden önce yapılmalı.
5. **Deneme lisansı 12 Ocak 2027'de bitiyor.** 5.5–5.7 ve ekran görüntüleri o tarihe kadar bitmeli.
6. Aşama 5 dosyaları commit edilmedi. Gerçek veriden önce bir commit, ayarların sonuçlardan önce dondurulduğunu tarihli olarak gösterir.
