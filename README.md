# Yüke-Koşullu Sapma Tespiti — Çift-Ölçümlü Akım İzleme

## Problem

Aynı fiziksel akımı iki bağımsız cihaz ölçüyor: sayaç (ölçüm-A) ve bağımsız bir akım izleme cihazı (ölçüm-B). İkisi arasındaki fark; ölçüm gürültüsü, zamanlama kayması ve — varsa — gerçek bir tutarsızlıktan (cihazın az göstermesi, müdahale şüphesi) oluşur. Sapmaya sabit bir mutlak eşik koymak (ör. |Δ| > 5 A) yapısal olarak hatalıdır, çünkü ölçüm gürültüsü yükle ölçeklenir: 100 A yükte 5 A sapma doğal tolerans iken, 8 A yükte 5 A sapma devasadır. Sabit eşik yüksek yükte yanlış alarm yağdırır, düşük yükteki gerçek müdahaleyi kaçırır.

## Yöntem

1. **Hizalama:** İki cihazın okumaları sayaç bazında `merge_asof` (en yakın komşu, ±120 s tolerans) ile eşlenir; sapma = `i_a − i_b`.
2. **Kalibrasyon:** Yalnız gün 1-2 verisiyle, yük (`i_b`) decile'larından 10 kova kurulur; kova başına sapmanın medyanı ve MAD'ı öğrenilir.
3. **Koşullu robust-z:** Gün 3-7 satırları kalibrasyon kenarlarıyla kovalanır (kenar dışı uç kovaya kırpılır); `z = (sapma − med) / (1.4826·MAD)`; nokta-alarm = `|z| > 4`.
4. **Süreklilik:** Son 12 hizalı okumanın en az 8'i nokta-alarm ise satır "kalıcı-alarm" olur; sayaç skoru, değerlendirme dönemindeki kalıcı-alarm satır sayısıdır.

**Adil kıyas:** Karşılaştırılan sabit-eşik yöntemi (nokta-alarm = `|sapma| > 5 A`) aynı hizalanmış veri üzerinde, aynı gün 3-7 değerlendirme penceresinde koşar ve **süreklilik kuralı iki yönteme de aynen uygulanır** — fark alarm sonrası işlemden değil, eşiğin biçiminden gelir.

## Nasıl çalıştırılır

```bash
pip install -r requirements.txt
python run_all.py     # üret → tespit → değerlendir → grafikler (outputs/)
pytest                # 5 çekirdek test
```

## Sonuçlar

| Yöntem | P@6 | P@10 | R@10 | Medyan gecikme (sa) | Yanlış-alarmlı temiz sayaç |
|---|---|---|---|---|---|
| sabit-eşik | 0.83 | 0.50 | 0.83 | 7.9 | 0 |
| koşullu-z | **1.00** | **0.60** | **1.00** | **0.2** | 0 |

Koşullu yöntem 6 müdahaleli sayacın 6'sını da sıralamanın ilk 6'sına koyuyor (P@10 = 0.60 bu kurguda ulaşılabilir en yüksek değer) ve medyan 13 dakikada alarm üretiyor; sabit eşik en düşük yüklü müdahaleyi hiç yakalayamıyor (5/6) ve yakaladıklarında medyan ~8 saat gecikiyor. Teşhis metriği tezi doğrudan sayıya bağlıyor: sabit eşiğin temiz sayaçlardaki 2.730 nokta-alarmının **%99,9'u** yük dağılımının üst yarısında gerçekleşiyor — "sabit eşik yüksek yükte tetikler" cümlesinin kanıtı.

![Sabit eşik](outputs/fig1_fixed_threshold.png)
*Sabit ±5 A çizgisi yüke aldırmaz: sağda (yüksek yük) temiz gri bulut çizgiyi taşar, solda müdahaleli kırmızı noktalar çizginin içinde saklanır.*

![Yüke-koşullu eşik](outputs/fig2_conditional_threshold.png)
*Koşullu bant yükle genişler: yüksek yükteki doğal gürültüyü içeri alırken düşük yükteki müdahaleyi bandın dışında bırakır.*

![precision@k](outputs/fig3_precision_at_k.png)
*Koşullu yöntem k=6'ya kadar kusursuz precision ve k=6'da tam recall'a ulaşır; sabit eşik bir müdahaleyi hiç bulamaz.*

![Örnek sayaç](outputs/fig4_example_meter.png)
*Müdahale anında (t0) ölçüm-A yarıya düşer; robust-z eşiği aşar ve süreklilik kuralı ~2 saat içinde kalıcı alarma bağlar.*

## Sınırlar ve yanılabileceğim yerler

- Sentetik veri ≠ gerçek veri; tüm sonuçlar üretecin varsayımlarının içinde geçerlidir.
- Gürültü modeli `sigma(I) = a + b·I` bir varsayımdır; gerçek cihazlarda bileşenler farklı olabilir.
- Kalibrasyon penceresinin (gün 1-2) temizliği kurgu gereğidir (t0 ≥ gün 3); gerçekte garanti edilemez.
- Tek müdahale tipi modellendi: çarpansal (beta) ve yalnız A-tarafında; kademeli/aralıklı müdahaleler yok.
- Zaman damgaları yarı-düzenli (nominal periyot + jitter); gerçek iletişim boşlukları/yoğun kayıplar modellenmedi.
- Ölçüm-B'nin gerçek cihaz semantiği (tam olarak neyi, hangi ortalamayla ölçtüğü) bilinmiyor; burada "aynı akımın gürültülü örneği" varsayıldı.
- Kova istatistikleri (medyan/MAD) az veride kırılgandır; 2 günlük kalibrasyon bu ölçekte yeterli ama sınırda.
- Ek basit-seçenek kararları: başlangıç tarihi sabit bir Pazartesi (2025-01-06) alındı, gün 6-7 hafta sonudur; AR(1) süreci `eps_0 ~ N(0, σ)` ile başlatıldı (durağan dağılım yerine); süreklilik penceresi ilk okumalarda kısmi çalışır (`min_periods=1`, ilk 7 okumada alarm zaten imkânsız); ölçüm değerleri alttan 0'a kırpılır; kök dizindeki boş `conftest.py` yalnız pytest'in import yolu içindir.
- Bu koşuda süreklilik kuralı, sabit eşiğin nokta-düzeyindeki 2.730 yanlış alarmını sayaç düzeyinde tamamen bastırdı (iki yöntemde de yanlış-alarmlı temiz sayaç 0); yöntem farkı bu kurguda precision@k, recall ve gecikmede görünür.

## Gerçek veride sıradaki adımlar

- Kalibrasyonu kirli veriye dayanıklı kurmak: pencere içinde müdahale olabileceğini varsayıp robust/kırpılmış istatistiklerle veya yinelemeli dışlamayla öğrenmek.
- Sayaç-başına sistematik ofset/oran farkını ayrı bir "kalibrasyon raporu"na ayırmak; robust-z'yi bu düzeltmenin artığı üzerinde koşmak.
- Süreklilik parametrelerini (pencere, k) operasyonun yanlış-alarm bütçesine göre ayarlamak; alarm başına inceleme maliyetiyle birlikte optimize etmek.
- Koşullamayı zenginleştirmek: mevsim, sıcaklık, gün tipi (tatil) gibi değişkenleri kova yapısına eklemek.
- Cihaz iletişim boşluklarını ve veri kalitesi bayraklarını birinci sınıf girdi yapmak (boşluk dönemlerinde skor üretmemek).
