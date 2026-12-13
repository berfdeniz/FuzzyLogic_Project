# Aşama 5.3: MATLAB kontrolleri

**Tarih:** 13 Aralık 2026
**Durum:** Bütün kontrol grupları çalıştı. **K19'da 6 FAIL var, iş durduruldu.** 5.3 tamamlanmış sayılmıyor. **Karar (13 Aralık 2026): K19 başarısız kalıyor, kabul sınırı değişmiyor.** Ek kontrol yapıldı: `reports/stage5_3_k19_impact_tr.md`.
**Ortam:** MATLAB R2026b Update 3 (26.2.0.3476561), Fuzzy Logic Toolbox 26.2, macOS 15.5, Apple silicon.

Yalnızca sentetik veri kullanıldı. Gerçek projeden okunan tek dosya fold planı; içinde kayıt numaraları var, hasta bilgisi yok. Scriptler yazıldıkları gibi, değiştirilmeden çalıştı. Buradaki AUC ve hata değerleri **gerçek sonuçlar hakkında bilgi vermez.**

Satır satır sonuçlar: `matlab/results/checks.csv` (85 PASS, 6 FAIL, 30 INFO, 1 MANUAL).

## 1. Geçen kontroller

| Kontrol | Sonuç |
|---|---|
| P1 Fold planı | 306 bölmenin 306'sı Python ile aynı |
| K18 Girdi doğrulaması | 26 kayıtta kararlar Python ile aynı |
| M1–M3 Mamdani kurulumu | Parametreler değişmeden saklandı. 101 örnek. Ulaşılabilir aralık 18,3052–81,6948 |
| M4 Mamdani skorları | 7 kural tablosu, 2 operatör: Python ile en büyük fark 1,1e-13 (sınır 1e-6) |
| M6 Kural tabanı | 108 kural doğru saklandı. Kaydedilip açılan dosya aynı skorları verdi |
| K3–K5 ANFIS kurulumu | 32 kural, sabit sonuçlar, beklenen üyelik fonksiyonları |
| K16 ANFIS hesabı | Python ile en büyük fark 2,8e-14 (sınır 1e-6) |
| K17 Aralık dışı girdiler | 288 noktada NaN ya da Inf yok |
| K2 `tunefis` ve `anfis` | 6 eğitimin 6'sında tahminler aynı |
| K6 İkili girdiler | trapmf parametreleri eğitimde değişmedi. F0 ya da F3'e gerek görünmüyor |
| K7 F0 dönüşümü | Tahminleri koruyor (fark en çok 7,8e-16) |
| K9–K11 Eğitim | Uyarı, NaN ve ıraksama yok |
| K15 Tekrarlanabilirlik | Aynı girdiyle iki eğitim birebir aynı |

## 2. Başarısız kontrol: K19

K19, tam en küçük kareler çözümünde skoru kesin olarak 0 ya da 100 çıkan kayıtlara bakar. MATLAB'ın bu değerden ne kadar saptığını ölçer. Kabul sınırı 5e-10'du (0–100 ölçeği).

| Sentetik küme | Doğru skor | MATLAB, 10 epoch | MATLAB, 50 epoch | Python, özyinelemeli EKK | Python, SVD |
|---|---|---|---|---|---|
| zero194 | 0 | 0 | 0 | 0 | 4,1e-12 |
| zero303 | 0 | 0 | 0 | 0 | 1,0e-11 |
| one194 | 100 | **6,0e-2** | **2,6e-2** | 6,6e-2 | 3,7e-12 |
| one303 | 100 | **1,6e-4** | **1,1e-4** | 1,8e-4 | 1,0e-11 |
| mix303 | 0 | **6,8** | **5,7** | 7,1 | 6,1e-11 |

Python sütunları 5.2'de, başlangıç üyelik fonksiyonlarıyla hesaplanmıştı. EKK: en küçük kareler.

**Ölçülen:**
- Sapma yuvarlama hatası düzeyinde değil; en kötü durumda 100 üzerinden 6,8 puan.
- Rastgele değil: aynı girdiyle eğitim birebir aynı sonucu veriyor (K15).
- 9 ondalık bu eşitlikleri geri getirmiyor. 8 ondalık ya da daha kaba makul bir yuvarlama da getirmez.

**Çıkarım (bu aşamada kanıtlanmamıştı; ek kontrolde sınandı):** Sapmalar, başlangıç değeri 1e6 olan özyinelemeli en küçük kareler yöntemininkiyle aynı büyüklükte. Bu yöntem sabitleri hafifçe sıfıra çeker (çok küçük bir ridge cezasına denktir). Etki, az kayıtla belirlenen kurallarda büyür. MathWorks belgesinde yöntem yazmıyor.

**Anlamı:** MATLAB ANFIS, tam en küçük kareler modelinden biraz farklı bir model üretiyor. K19'un aradığı eşitlikler tam çözüme ait; MATLAB'ın kendi modelinde bulunmuyor. Mamdani'de durum farklı: oradaki eşitlikler modelin kendisine ait ve MATLAB ile Python 1,1e-13 düzeyinde uyuşuyor.

## 3. Dikkat edilecek diğer bulgular
- **Başlangıca duyarlılık (K12):** Başlangıç üyelik fonksiyonları ±%10 oynatılınca AUC az değişti (0,7215–0,7253), ama tek bir kaydın tahmini 0–1 ölçeğinde 0,74'e kadar değişti. Tekil ANFIS tahminleri kararsız olabilir.
- **[0, 1] dışı tahminler (K10):** Sentetik test kayıtlarında %2,6–8,9. Yalnızca kayıt; onaylı gerekçeler arasında değil.
- **Kayıt sırası (K14):** Sıra değişince tahmin en çok 5,5e-11 değişti. Bu, 0–100 ölçeğinde 5,5e-9 eder ve 9 ondalığın yarım biriminden (5e-10) büyüktür. Kayıt sırası sabit tutulmalı.
- **Aralık dışı girdi (M5):** `evalfis` girdiyi aralığa kırpmıyor. Açık omuzlu fonksiyonlar bu yüzden gerekli (M2c, kapalı omuzda hata verdi).
- **Elle kontrol (M6):** 108 kuralın uygulamada görünmesi henüz gözle kontrol edilmedi.

## 4. Karar bekleyen konu: ANFIS ve ortak yuvarlama kuralı

**Not:** Aşağıdaki A önerisi kabul edilmedi. Önce hatanın etkisi ölçüldü; sonuçlar ek kontrol raporunda. B seçeneği (sabitleri yeniden hesaplamak) kullanılmayacak.

| Seçenek | Artısı | Eksisi |
|---|---|---|
| **A. MATLAB çıktısını ANFIS'in skoru kabul etmek.** 9 ondalık üç modelde de kalır, K19 ölçüm olarak raporlanır | Standart araç olduğu gibi kullanılır. Üç modelin kuralı aynı kalır | Kabul ölçütü sonuç görüldükten sonra değişir; bu, makalede açıkça yazılmalı |
| **B. Eğitimden sonra 32 sabiti tam en küçük karelerle yeniden hesaplamak** | K19'un aradığı eşitlikler geri gelebilir | Standart MATLAB ANFIS olmaktan çıkar. Yeni kod ve kontrol gerekir. Az veriyle belirlenen sabitler büyüyebilir |
| **C. Daha kaba yuvarlama** | — | Sorunu çözmez: sapma 6,8 puana kadar çıkıyor |

**Öneri: A**, ama önce yalnızca sentetik veriyle küçük bir ek kontrol: MATLAB'ın sabitleri ile tam en küçük kareler sabitleri arasındaki AUC ve eşik farkı ölçülür, yukarıdaki çıkarım da sınanır. Fark küçükse A kesinleşir. Büyükse karar yeniden konuşulur.

## 5. Yapılmayanlar
- Gerçek veriyle eğitim, tahmin ya da performans hesabı yapılmadı.
- Fold planı, `FINAL_MF`, 612 kural tablosu, scriptler, kabul ölçütleri ve yuvarlama kuralı değişmedi.
- 5.4'e geçilmedi. Commit yapılmadı.
