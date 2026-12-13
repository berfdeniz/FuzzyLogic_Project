# Aşama 5.3 ek kontrolü: K19 hatasının etkisi

**Tarih:** 13 Aralık 2026
**Durum:** Ek kontrol tamamlandı, iş durduruldu. **K19, 6 FAIL ile başarısız kalıyor.** Bu rapor ANFIS'i kabul edilebilir ilan etmez; kabul sınırı, 9 ondalık kuralı ve MATLAB eğitimi değişmedi.

Yalnızca sentetik veri kullanıldı. Buradaki AUC'ler gerçek sonuçlar hakkında bilgi vermez.

## 1. Özet

| Soru | Yanıt (sentetik veri) |
|---|---|
| AUC etkisi | 50 blok ortalamasında en çok 0,002. Tek bir blokta en çok 0,049 |
| Eşik etkisi | Ortanca 0,0003 puan. Blokların çoğunda önemsiz, tek bir blokta en çok 26 puan |
| Aynı eşikte sınıfı değişen kayıt | 60.600 test tahmininin 19'u (%0,03) |
| Epoch ve eşik seçimi dahil uçtan uca | Olağan veride 15.150 tahminin 149'u (%0,98), K19 tipi veride 1'i (%0,01) |
| Başlangıç hassasiyeti | Çözücü hatasından bağımsız ve daha büyük: eşik 63,0–73,8 arasında oynuyor, 303 kaydın 28'ine kadarının sınıfı değişiyor |
| Hatanın kaynağı | Sabitleri sıfıra çeken formül, 6000 modelin hepsinde MATLAB skorunu en çok 5,1e-7 puan farkla veriyor |

**Ana sonuç:** K19 sapması ortalama AUC'yi az etkiliyor. ANFIS'te asıl sorun, az veriyle belirlenen tekil tahminlerin güvenilmez olması.

## 2. Yöntem
- **MATLAB skoru:** `tunefis(Method="anfis")` ile eğitilen modelin çıktısı × 100, olduğu gibi.
- **Beklenen skor:** MATLAB'ın eğittiği üyelik fonksiyonlarıyla hesaplanan tam en küçük kareler tahmini. Yalnızca karşılaştırma için kullanıldı, hiçbir modele yazılmadı. K19'daki bilinen 0 ve 100 değerlerini 3,8e-11 farkla veriyor.
- **Benzetim:** 10 sentetik veri kümesi (5 olağan, 5 K19 tipi), kayıtlı fold planı, 10 ve 50 epoch: 6000 model, 1000 dış blok. K19 tipinde, göğüs ağrısı asemptomatik olmayan ve egzersiz anjinası olan bütün kayıtlarda y = 1.
- Eşik, projedeki kuralla (Youden, eşitlikte en düşük) iç doğrulama skorlarından seçildi. Skorlar 9 ondalığa yuvarlandı.
- MATLAB'ın AUC, eşik ve sınıf sayıları projedeki Python koduyla yeniden hesaplandı: sayımlar ve eşikler aynı, AUC farkı en çok 7e-16.

## 3. AUC, eşik ve sınıf etkisi

### İç içe CV benzetimi (epoch sabit, blok sayısı 250)

| | Olağan, 10 epoch | Olağan, 50 epoch | K19 tipi, 10 epoch | K19 tipi, 50 epoch |
|---|---|---|---|---|
| Ortalama AUC, MATLAB / beklenen | 0,7612 / 0,7605 | 0,7621 / 0,7616 | 0,8049 / 0,8049 | 0,8056 / 0,8056 |
| Blok AUC farkı, %95 / en büyük | 0,006 / 0,043 | 0,003 / 0,049 | 0,000 / 0,001 | 0,000 / 0,001 |
| AUC'si birebir aynı blok | 186 | 210 | 211 | 198 |
| Eşik farkı, %95 / en büyük (puan) | 1,5 / 26,1 | 3,2 / 17,0 | 0,01 / 0,6 | 0,02 / 21,4 |
| Aynı eşikte sınıfı değişen (15.150 tahmin) | 15 | 4 | 0 | 0 |
| Her sürüm kendi eşiğiyle | 70 | 59 | 0 | 17 |

**Seçim etkisi:** Olağan veride 250 bloğun 23'ünde farklı epoch sayısı seçildi. Bu dahil edilince sınıfı değişen tahmin 149'a çıkıyor; bir blokta en çok 12.

**K19'un kendi veri kümeleri:** zero ve one kümelerinde sınıf değişmedi, AUC farkı en çok 0,0008. En zor küme olan mix303'te AUC 0,722 (MATLAB) ve 0,735 (beklenen); 303 kaydın 6'sının sınıfı değişti.

### Tekil skorlar
- Olağan veride test tahminlerinin %1,9'u beklenenden 1 puandan, %0,8'i 10 puandan fazla sapıyor. En büyük sapma yaklaşık 4200 puan.
- Bu aşırı durumlarda **iki sürüm de anlamsız.** 0–100 ölçeğinde MATLAB skorları −1193 ile 2117, beklenen skorlar −2950 ile 4680 arasında.
- Beklenen skor daha doğru tahmin demek değil. Az kayıtla belirlenen kurallarda tam çözüm daha da kararsız.

## 4. Başlangıç hassasiyeti
K12'deki 20 başlangıç değişikliği (±%10) aynı rastgele sayılarla tekrarlandı ve aynı sonucu verdi. 303 eğitim, 303 test kaydı, 10 epoch:

| | 20 başlangıç | Aynı modellerde çözücü sapması |
|---|---|---|
| AUC | 0,7215–0,7253 (temel 0,7239) | Dört ondalıkta aynı aralık |
| Eşik | 63,0–73,8 (temel 66,3) | En çok 0,001 düzeyinde |
| Sınıfı değişen kayıt, temel eşikle | 0–10 | — |
| Sınıfı değişen kayıt, her modelin kendi eşiğiyle | 0–28 (%9,2'ye kadar) | — |
| Tekil skor farkı, en büyük | 73,7 puan | 0,15 puan |

- **AUC sabit görünürken eşik ve sınıflar oynuyor.** Yalnız AUC'ye bakmak bu sorunu gizler.
- 303 test kaydının 33'ünde skor, 20 başlangıç arasında 10 puandan fazla oynadı; 9'unda 20 puandan fazla. Ortanca 4,0 puan.
- En kararsız kayıt 31 yaşında, HR% 109, oldpeak 3,1 ve aynı ikili grupta yalnızca 25 eğitim kaydı var. Skoru bütün başlangıçlarda sıfırın altında, yani sınıfı değişmiyor.
- Tam çözümle de aynı oynama görülüyor (fark en çok 0,13 puan). Demek ki hassasiyet **modelin yapısından** geliyor, çözücüden değil.
- Adım büyüklüğü 0,005 ya da 0,02 olunca en çok 1 kaydın sınıfı değişti. Kayıt sırası hiçbir sınıfı değiştirmedi.

## 5. Hata örüntüsü: sabitleri sıfıra çekme
Sınanan formül: hata kareleri toplamı + λ × sabitlerin kareleri toplamı. Özyinelemeli en küçük karelerin 1e6 ile başlatılması λ = 1e-6 demektir.

| Test | Sonuç |
|---|---|
| λ serbest aranınca (1e-9–1e-3) | 16 eğitimin 16'sında en iyi değer 1e-6 |
| λ = 1e-6 formülü, 6000 model | MATLAB skorundan en çok 5,1e-7 puan farklı |
| Sabitlerin büyüklüğü | 6000 modelin 6000'inde tam çözümden küçük |
| Etiketler ters çevrilince iki skorun toplamı 100 olmalı | Toplam 1,13 puana kadar sapıyor ve sapma formülün verdiğine eşit |
| Başlangıç sabitleri 0 yerine 0,5 | Sonuç değişmiyor; çekim başlangıca değil, sıfıra doğru |

**Yorum:** Kanıt güçlü: MATLAB'ın sonuçları sayısal olarak bu formülle aynı. Yine de MATLAB'ın iç kodunu görmedim ve belgede yöntem yazmıyor. Makalede "λ = 1e-6 ile sıfıra çekilmiş en küçük karelerle sayısal olarak uyumlu" denebilir; "MATLAB şu algoritmayı kullanıyor" denmemeli.

## 6. Sınırlar
- Sentetik kayıtların dağılımı gerçek veriden farklı olabilir. Oranlar gerçek veriye taşınamaz.
- Başlangıç hassasiyeti yalnızca 303 eğitim kaydıyla ölçüldü. İç içe CV'deki 194–242 kayıtlık eğitimlerde daha büyük olabilir; ölçülmedi.
- 116 iç eğitimde (6000 içinde) sistem tam ranklı değildi. Orada beklenen skor tek değil; en küçük normlu çözüm kullanıldı. Dış modellerin hepsi tam ranklıydı.
- Yuvarlama denetimi (1e-8) MATLAB skorlarında hiç durmadı.

## 7. Karar bekleyen konular

**Not (13 Aralık 2026):** Üç konu da karara bağlandı; bkz. `reports/stage5_4_freeze_tr.md`.
1. **ANFIS çalışmada nasıl yer alacak?** Değerlendirmem: çözücü sapması tek başına ANFIS'i dışlamak için güçlü bir neden değil. Ama tekil ANFIS skorları kişi düzeyinde risk olarak sunulmamalı.
2. **Başlangıç hassasiyeti** gerçek veride önceden tanımlı bir duyarlılık analizi olsun mu? Öneri: evet; AUC ile birlikte eşik ve sınıf değişimi de raporlansın.
3. **Ortak yuvarlama kuralı:** Bu kontrolde 9 ondalığı değiştirmeyi gerektiren bir bulgu yok. Kesinleştirme kararı sizin.

Bu rapor yazıldığında 5.4'e ve gerçek veriye geçilmemişti.

## 8. Dosyalar
- `matlab/k19_impact.m`: analiz. `matlab/results/k19_impact_*.csv`: sonuç tabloları.
- `validation/stage5_3_k19_impact_fixture_synthetic.py`: sentetik veri. `validation/stage5_3_k19_impact_check_synthetic.py`: Python kontrolü ve çıktısı.
- Yuvarlanmamış 303.000 skor geçici klasörde; analiz yeniden çalıştırılınca aynı veriyle yeniden üretilir.
