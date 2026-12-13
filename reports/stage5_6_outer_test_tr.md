# Aşama 5.6 Raporu: Dış Test Değerlendirmesi (Cleveland)

**Tarih:** 13 Aralık 2026
**Sonuç:** Tamamlandı. 50 dış test katı, 5.5'te kilitlenen seçimlerle bir kez puanlandı. Hata yok, atlanan kat yok.
**Durum:** Burada duruldu. 5.7 ve ek analizler için ayrı onay gerekiyor.

## 1. Ana sonuç

| Model | AUC (50 katın ortalaması) | Standart sapma | 2,5.–97,5. yüzdelik |
|---|---|---|---|
| Lojistik regresyon | **0,853** | 0,041 | 0,768–0,910 |
| Mamdani | **0,829** | 0,053 | 0,719–0,906 |
| ANFIS | **0,826** | 0,053 | 0,724–0,915 |

- En yüksek ortalama AUC lojistik regresyonda. Mamdani ortalamada 0,025 geride.
- Üç model arasındaki AUC farklarının hiçbiri istatistiksel olarak gösterilemedi (Bölüm 3.3). Bu, modellerin eşdeğer olduğu anlamına gelmez.
- Bulanık modellerin lojistik regresyondan daha iyi ayırt ettiği söylenemez.
- Yüzdelikler katlar arasındaki dağılımı gösterir; güven aralığı değildir.

## 2. Kontroller

| Kontrol | Sonuç |
|---|---|
| Sentetik testler (gerçek veriden önce) | 38/38 PASS |
| Gerçek çalışma | 18.59.16–18.59.41, çıkış kodu 0 |
| Skorlar | Model başına 3.030 (303 kayıt × 10 tekrar) |
| ANFIS eğitimi | 50/50; uyarı, NaN ve Inf yok |
| Lojistik regresyon | 50/50 yakınsadı; sınıf ayrışması yok |
| MATLAB–Python en büyük skor farkı | Mamdani 9,9e-14; ANFIS 5,3e-13 (sınır 1e-6) |
| Yuvarlama durdurma kuralı | Tetiklenmedi (150 skor kümesi) |
| Sonuçların ayrı kodla yeniden hesabı | 7/7 PASS |

Sentetik testler şunları kapsadı: kayıt eşleşmesi, yalnızca kilitli aday ve eşiğin kullanılması, sızıntı, yanlış m/epoch/parametre, MATLAB hatasında durma, değişmiş kilit dosyası ve ikinci kez çalıştırmanın reddi. Kayıtlar: [test](../validation/stage5_6_outer_synthetic.py), [çıktısı](../validation/stage5_6_outer_synthetic_output.txt).

**Bir kez puanlama:** Çalıştırıcı, sonuç klasörü varsa başlamıyor. Gerçek katları denetim için de yeniden puanlamadım. Tekrar üretilebilirliği yalnızca sentetik veriyle sınadım (bayt düzeyinde aynı). Gerçek sonuçları, kayıtlı skorlardan ve model parametrelerinden yeniden hesapladım.

## 3. Performans tabloları

### 3.1 Kilitli Youden eşikleriyle ölçütler

50 katın ortalaması (standart sapma):

| Ölçüt | Mamdani | ANFIS | Lojistik regresyon |
|---|---|---|---|
| AUC | 0,829 (0,053) | 0,826 (0,053) | 0,853 (0,041) |
| Accuracy | 0,756 (0,039) | 0,732 (0,045) | 0,758 (0,051) |
| Sensitivity (recall) | 0,774 (0,110) | 0,705 (0,123) | 0,716 (0,122) |
| Specificity | 0,741 (0,092) | 0,755 (0,107) | 0,793 (0,097) |
| Precision | 0,727 (0,073) | 0,721 (0,074) | 0,756 (0,078) |
| F1 | 0,742 (0,051) | 0,703 (0,061) | 0,726 (0,071) |

2,5.–97,5. yüzdelikler:

| Ölçüt | Mamdani | ANFIS | Lojistik regresyon |
|---|---|---|---|
| AUC | 0,719–0,906 | 0,724–0,915 | 0,768–0,910 |
| Accuracy | 0,675–0,820 | 0,656–0,817 | 0,658–0,836 |
| Sensitivity | 0,552–0,929 | 0,476–0,929 | 0,449–0,885 |
| Specificity | 0,610–0,956 | 0,517–0,933 | 0,587–0,939 |
| Precision | 0,636–0,925 | 0,608–0,861 | 0,628–0,915 |
| F1 | 0,643–0,814 | 0,589–0,798 | 0,561–0,820 |

- Tanımsız precision değeri yok.
- Accuracy Mamdani ve lojistik regresyonda neredeyse aynı.
- Mamdani'nin ortalama sensitivity'si daha yüksek, specificity'si daha düşük. Bu fark seçilen eşiklere de bağlı. Bu ölçütlerde model farkı için test yapılmadı; "daha iyi" sonucu çıkarılmamalı.
- Sensitivity ve specificity kattan kata çok değişiyor. 5.5'te görülen eşik değişkenliğiyle uyumlu.

### 3.2 Confusion matrix

Toplam 3.030 tahmin. Bunlar 303 kişinin 10 tekrarıdır, 3.030 farklı kişi değildir. Parantezde tekrar başına ortalama (303 kayıt):

| | Mamdani | ANFIS | Lojistik regresyon |
|---|---|---|---|
| Doğru pozitif (TP) | 1.077 (107,7) | 980 (98,0) | 995 (99,5) |
| Yanlış negatif (FN) | 313 (31,3) | 410 (41,0) | 395 (39,5) |
| Doğru negatif (TN) | 1.215 (121,5) | 1.239 (123,9) | 1.301 (130,1) |
| Yanlış pozitif (FP) | 425 (42,5) | 401 (40,1) | 339 (33,9) |

### 3.3 Eşleştirilmiş AUC farkları

Nadeau–Bengio düzeltilmiş yeniden örnekleme t-testi (yaklaşık), serbestlik derecesi 49:

| Fark | Ortalama | t | p |
|---|---|---|---|
| Mamdani − ANFIS | +0,003 | 0,17 | 0,87 |
| Mamdani − lojistik regresyon | −0,025 | −1,57 | 0,12 |
| ANFIS − lojistik regresyon | −0,028 | −1,48 | 0,15 |

**Yöntem:** 50 kat aynı kayıtları paylaştığı için sıradan eşleştirilmiş t-testi uygun değil. Önceden belirlenen düzeltme kullanıldı:

t = ortalama(d) / √[(1/50 + n_test/n_eğitim) · s²_d]

- d: aynı katta iki modelin AUC farkı. n_test/n_eğitim = 0,25; varyans çarpanı 0,27.
- Formül Aşama 3 metodolojisinde yazılıydı ve sonuçlar görülmeden önce donduruldu (`72c62e0`). Kod o tarihten beri aynı.
- Kayıtlı t ve p değerleri, kat AUC'lerinden ayrı kodla yeniden hesaplandı ve aynı çıktı ([denetim](../validation/stage5_6_corrected_t_check.py), [çıktısı](../validation/stage5_6_corrected_t_check_output.txt)).
- Düzeltilmemiş eşleştirilmiş test kullanılmadı. O test t değerini 3,67 kat büyütür ve katlar arasındaki bağımlılığı yok saydığı için p değerlerini olduğundan küçük gösterirdi.
- **Sınırlılık:** Nadeau & Bengio (2003) formülü rastgele tekrarlı bölmeler için veriyor. Tekrarlı 5 katlı CV'ye uygulanması yaklaşıktır; p değerleri kesin değil, yol gösterici sayılmalı.

Bu tablo plan belgesinde 5.7 altında geçiyordu. Dondurma kaydındaki ana değerlendirmenin parçası ve dondurulmuş `evaluate()` fonksiyonu ölçütlerle birlikte hesaplıyor. Ek bir analiz yapmadım.

## 4. ANFIS: sınırlılıklar ve tanılar

| Ölçü | Dış test (50 eğitim) |
|---|---|
| Ham skor aralığı | −1163 ile 557 |
| 0–100 dışındaki skorlar | 414 / 3.030 (%13,7); 50 katın 50'sinde |
| 10'dan fazla taşan | 185 skor, 45 kayıt |
| 100'den fazla taşan | 28 skor, 9 kayıt |
| 1000'den fazla taşan | 1 skor |
| Rank | Hepsinde 32 (tam) |
| Koşul sayısı | Medyan 5,1e2; en büyük 1,1e3 |

- Skorlar kırpılmadı ve 0–100 aralığına dönüştürülmedi. Ham haliyle yalnızca AUC ve sınıflandırma ölçütlerinde kullanıldı.
- **ANFIS skoru klinik risk puanı, olasılık ya da kişisel risk seviyesi değildir.**
- 5.5'teki iç doğrulama skorlarının aralığı daha genişti: −5109 ile 3423.
- **Rank eksikliği:** 5.5'te bir iç bölmede görüldü (tekrar 8, dış kat 5, iç kat 3; iki epoch ayarında da rank 31, koşul sayısı 8,2e16 ve 2,2e17). MATLAB uyarı vermedi. Bu bölmenin skorları 8/5 bloğunun epoch ve eşik seçiminde kullanıldı.
- **K19: 6 FAIL olarak duruyor.** MATLAB'ın ANFIS sabitleri tam en küçük kareler çözümünden sapıyor. Yukarıdaki MATLAB–Python uyumu bu sapmayı ölçmez ve K19'u geçmiş saymaz.

Diğer modeller: Mamdani skorları 18,31–81,69 arasında. Lojistik regresyon skorları 1,98–99,81 arasında.

## 5. Değişmeyen kararlar ve hash kontrolleri

| Öğe | Sonuç |
|---|---|
| Kilit dosyası `74ea1fd2…3b3a66` | Önce ve sonra aynı. m, epoch ve eşikler aynen kullanıldı |
| Dondurma kaydı `a917b665…3adae2` ve 67 dosya | Değişmedi |
| 5.5'in 10 sonuç dosyası | Değişmedi |
| Fold planı `6ad79ef6…9189db`, kural tabloları `b38d6bbd…c07ba2` | Değişmedi |
| Skor dosyaları | Ölçütlerden önce hash'lendi ([scores_manifest.json](../results/stage5_6/scores_manifest.json)) |
| MATLAB | Dondurulan sürüm (R2026b Update 3) |

Dış test sonuçları görüldükten sonra hiçbir parametre, eşik ya da seçim değiştirilmedi. Son model bloğu (0/0) için performans hesaplanmadı.

| Dosya | SHA-256 |
|---|---|
| [anfis_outer.csv](../results/stage5_6/anfis_outer.csv) | `976b203f314fcb68a9423c319d3ff7926009cfbdcd1138d16e1e432000817d0b` |
| [anfis_outer_diagnostics.csv](../results/stage5_6/anfis_outer_diagnostics.csv) | `d105de0102ca288b37aa98496dd50b6628ce86fff0a6892482f24aa1a6588279` |
| [anfis_outer_models.csv](../results/stage5_6/anfis_outer_models.csv) | `fc4b1577b1820d6d53cc45385cdcc94f88725c18e5f13905625e3a8838039232` |
| [auc_differences.csv](../results/stage5_6/auc_differences.csv) | `1027d85f9ef07a529461d9f3fb8898102f148a7dc2f4651077be79c7d789d953` |
| [confusion.json](../results/stage5_6/confusion.json) | `181766ccec86efc58dc9580d6aad1e428dce09648ad0c2571280d1b082342467` |
| [inputs.csv](../results/stage5_6/inputs.csv) | `7d81a0fc5aac692365144f679b8c2a1bf214b9f4400918015afa52ebb8d83d7c` |
| [logreg_outer.csv](../results/stage5_6/logreg_outer.csv) | `99722cb304a4ac972c332f10efde8e0a55097c1369bf47e1c47fe172a7557326` |
| [logreg_outer_models.csv](../results/stage5_6/logreg_outer_models.csv) | `3e13ee3036e3b1eef8d1c3fcfef74485825981efce4ffe5a66db1d3c9f33b619` |
| [mamdani_outer.csv](../results/stage5_6/mamdani_outer.csv) | `74f08e693910c55aca953ee925ccc86c4b36f945b7620245cb40f0fd20b678fa` |
| [matlab_info.csv](../results/stage5_6/matlab_info.csv) | `1951c8515349ab2c84b0ed79deee8f1dd43b2b5aa4e8df97085d2b307b215398` |
| [metrics_folds.csv](../results/stage5_6/metrics_folds.csv) | `446b7764fc663ec4230114f4c90366ed688a989f6f3425aefa5a46062eabe107` |
| [metrics_summary.csv](../results/stage5_6/metrics_summary.csv) | `edc8d0af835176c60edebf1a0f7ffb5801f494e504ebdea2812dbfa26a97732a` |
| [predictions.csv](../results/stage5_6/predictions.csv) | `0f6a3c16d895c3824cc93dd23a06666c72919576bbdbca939bdc650eb5ba5a94` |
| [scores_manifest.json](../results/stage5_6/scores_manifest.json) | `69b1e9275ee4116ee8287d358c47fc7954f23c70f57ae0214990b412b973f1e8` |
| [selection_used.csv](../results/stage5_6/selection_used.csv) | `19007f497c41709d2dd81053cec2ea562cf6a6a7179eaeac9b19ccb770ad7718` |

## 6. Hata kayıtları

Boş. Durdurma, uyarı, NaN/Inf, geçersiz çıktı ya da atlanan kat yok. Günlük: [run_log.txt](../results/stage5_6/run_log.txt).

## 7. Yorumlarken dikkat

- 50 kat aynı 303 kaydı paylaşıyor; birbirinden bağımsız değiller. p değerleri bu yüzden yaklaşık.
- Sonuçlar tek merkezli ve küçük bir veri kümesine ait. Dış veride (Macaristan) sınanmadı.
- Çalışma akademik bir prototiptir; tahminler tanı değildir.

## 8. Yeni dosyalar

| Dosya | Görev |
|---|---|
| [score_outer.m](../matlab/score_outer.m) | Dış kat skorları (MATLAB) |
| [run_outer.py](../pipeline/run_outer.py) | Denetim, puanlama, ölçütler |
| [stage5_6_recheck.py](../validation/stage5_6_recheck.py) | Ölçütlerin ayrı kodla hesabı |
| [stage5_6_outer_real_check.py](../validation/stage5_6_outer_real_check.py) | Gerçek sonucun denetimi ([çıktısı](../validation/stage5_6_outer_real_check_output.txt)) |
| [stage5_6_corrected_t_check.py](../validation/stage5_6_corrected_t_check.py) | AUC farkları testinin doğrulanması |
| [results/stage5_6/](../results/stage5_6/) | Skorlar, ölçütler, tahminler, hash'ler (salt okunur) |

## Ek: Katlara göre AUC

| Tekrar/dış kat | m | Epoch | Mamdani | ANFIS | Lojistik regresyon |
|---|---|---|---|---|---|
| 1/1 | 2 | 10 | 0,818 | 0,837 | 0,834 |
| 1/2 | 2 | 10 | 0,846 | 0,843 | 0,905 |
| 1/3 | 0,5 | 10 | 0,894 | 0,855 | 0,908 |
| 1/4 | 0,5 | 10 | 0,718 | 0,776 | 0,747 |
| 1/5 | 0,5 | 10 | 0,859 | 0,808 | 0,896 |
| 2/1 | 2 | 10 | 0,858 | 0,872 | 0,878 |
| 2/2 | 0,5 | 10 | 0,723 | 0,787 | 0,765 |
| 2/3 | 2 | 10 | 0,811 | 0,799 | 0,821 |
| 2/4 | 2 | 10 | 0,869 | 0,866 | 0,875 |
| 2/5 | 0,5 | 50 | 0,881 | 0,917 | 0,901 |
| 3/1 | 2 | 10 | 0,894 | 0,906 | 0,894 |
| 3/2 | 2 | 10 | 0,786 | 0,767 | 0,789 |
| 3/3 | 0,5 | 10 | 0,905 | 0,866 | 0,903 |
| 3/4 | 0,5 | 10 | 0,860 | 0,879 | 0,869 |
| 3/5 | 2 | 10 | 0,647 | 0,635 | 0,779 |
| 4/1 | 2 | 50 | 0,871 | 0,855 | 0,906 |
| 4/2 | 0,5 | 10 | 0,782 | 0,811 | 0,842 |
| 4/3 | 0,5 | 10 | 0,813 | 0,839 | 0,845 |
| 4/4 | 0,5 | 10 | 0,849 | 0,818 | 0,818 |
| 4/5 | 2 | 10 | 0,878 | 0,862 | 0,876 |
| 5/1 | 0,5 | 10 | 0,841 | 0,823 | 0,853 |
| 5/2 | 0,5 | 10 | 0,838 | 0,823 | 0,859 |
| 5/3 | 2 | 50 | 0,824 | 0,788 | 0,865 |
| 5/4 | 0,5 | 10 | 0,802 | 0,848 | 0,856 |
| 5/5 | 2 | 10 | 0,848 | 0,838 | 0,845 |
| 6/1 | 2 | 10 | 0,878 | 0,918 | 0,921 |
| 6/2 | 2 | 10 | 0,820 | 0,847 | 0,843 |
| 6/3 | 2 | 10 | 0,906 | 0,867 | 0,874 |
| 6/4 | 2 | 10 | 0,747 | 0,752 | 0,828 |
| 6/5 | 2 | 10 | 0,773 | 0,791 | 0,798 |
| 7/1 | 0,5 | 10 | 0,914 | 0,874 | 0,907 |
| 7/2 | 2 | 50 | 0,824 | 0,830 | 0,844 |
| 7/3 | 0,5 | 50 | 0,837 | 0,823 | 0,870 |
| 7/4 | 2 | 50 | 0,816 | 0,831 | 0,846 |
| 7/5 | 0,5 | 10 | 0,770 | 0,788 | 0,786 |
| 8/1 | 2 | 10 | 0,843 | 0,828 | 0,856 |
| 8/2 | 2 | 10 | 0,861 | 0,887 | 0,910 |
| 8/3 | 0,5 | 10 | 0,786 | 0,737 | 0,790 |
| 8/4 | 0,5 | 10 | 0,845 | 0,881 | 0,870 |
| 8/5 | 2 | 10 | 0,837 | 0,767 | 0,871 |
| 9/1 | 2 | 50 | 0,872 | 0,852 | 0,864 |
| 9/2 | 0,5 | 10 | 0,844 | 0,835 | 0,890 |
| 9/3 | 0,5 | 10 | 0,732 | 0,760 | 0,833 |
| 9/4 | 2 | 10 | 0,813 | 0,721 | 0,790 |
| 9/5 | 2 | 10 | 0,838 | 0,843 | 0,873 |
| 10/1 | 0,5 | 10 | 0,858 | 0,872 | 0,892 |
| 10/2 | 0,5 | 10 | 0,839 | 0,777 | 0,867 |
| 10/3 | 2 | 10 | 0,784 | 0,778 | 0,818 |
| 10/4 | 0,5 | 10 | 0,821 | 0,845 | 0,864 |
| 10/5 | 2 | 10 | 0,854 | 0,862 | 0,830 |

Katların diğer ölçütleri: [metrics_folds.csv](../results/stage5_6/metrics_folds.csv).
