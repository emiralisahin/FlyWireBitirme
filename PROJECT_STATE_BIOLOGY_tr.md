# Proje Durumu: Simülasyonun Biyolojisi

*12 Ara 2026 itibarıyla. Yalnızca simülasyonu (FlyGym / MuJoCo) kapsar. Sayılar, betikler ve çıktı dosyaları `PROJECT_STATE_tr.md` §16'da (madde 1–36).*

## 1. Yönetici Özeti

Konektom gerçek. Ağırlık matrisi W, FlyWire'dan (yetişkin dişi beyin: 139.255 nöron, 3,73 milyon kenar, her biri en az 5 sinaps) veya isteğe bağlı olarak MaleCNS'ten (erkek beyin + optik loblar + VNC) geliyor. Her kenar işaretli bir sinaps sayısı taşıyor; işaret tahmin edilen nörotransmiterden geliyor.

**Nokta-nöron LIF modeli kararı taşıyamıyor.** Her nöron sızıntılı topla-ve-ateşle nokta nöronu olduğunda görsel sinyaller erken görsel nöronlara ulaşıyor, ama inen nöronlara (DN) kullanılabilir bir karar sinyali olarak hiç ulaşmıyor. Bu, iki konektomda da, akım tabanlı ve iletkenlik tabanlı sinapslarda, iki bölmeli karar nöronlarında ve yirmiden fazla hedefli düzeltmede geçerli oldu (bölüm 5).

**Biyolojik yaklaşma (looming) yalnızca kademeli hız (graded rate) modeliyle elde edildi**; bu model fruit-fly-brain'in MaleCNS üzerinde uydurulmuş parametrelerini kullanıyor. Orada DNp01 (dev lif), hiç akım enjekte edilmeden kendi tarafındaki yaklaşmalara seçici hâle geliyor. Bu sonucun üç koşulu var: ek optik kenarlar ve kaldırılmış geri besleme gerekiyor (bellekte değiştirilmiş topoloji), tam karşıdan gelen yaklaşmalarda başarısız oluyor ve ancak DNp01'in girdilerine elle ayarlanmış iki ölçek çarpanı uygulandıktan sonra yeterince hızlı oluyor.

Biyolojik fototaksi hiçbir modelde elde edilmedi. Çalışan simülasyon bir hibrit.

## 2. Biyolojik ve Elle Tasarlanmış Bileşenler

### 2.1 Biyolojik

| bileşen | kaynak | simülasyonda ne yapıyor |
|---|---|---|
| W matrisi | FlyWire (varsayılan) veya MaleCNS (`FLYSIM_DATA=malecns`) | her modelin bağlantıları; diskte hiç değiştirilmedi |
| Fotoreseptörler, lamina, medulla | W | spiking LIF'te: ateşliyorlar ama neredeyse hiç hareket sinyali taşımıyorlar |
| T4 / T5 (yön seçici hücreler) | W; kademeli model fruit-fly-brain'in uydurulmuş parametrelerini ekliyor | spiking LIF: enjekte akım olmadan yön seçici **değil** (indeks 0,00). Kademeli model: yön seçici (katmanlı ağda ortalama indeks +0,46, fruit-fly-brain'in kendi grafında +0,67) |
| LPLC2, LC4 (yaklaşma projeksiyon nöronları) | W; kademeli model uydurulmuş parametreleri ekliyor | spiking LIF: yaklaşmaya seçici değil (yaklaşma/uzaklaşma 0,7–1,1). Kademeli model: yaklaşmaya seçici (+0,84 ile +0,99) |
| **Kademeli DNp01** (dev lif) | MaleCNS W + kademeli model; kendi girdileri uydurulmamış | yalnızca kendi tarafındaki yaklaşmada ateşliyor (12/12 varyant); uzaklaşma, öteleme, ızgara, gri ve ışıkta 0. **Yalnızca yan yaklaşmalar**: tam karşıdan gelen yaklaşma yaklaşık 360 ms'ye kadar eşiğin altında kalıyor |
| AOTU019, DNa01, DNa02 (dönüş yolu) | W | hiçbir modelde ışığın tarafını izlemiyorlar (bölüm 3) |
| 1.305 DN'nin tamamı | W | fototaksi dekoderinin okuduğu şey onların ortak ateşlemesi |

### 2.2 Elle tasarlanmış

| bileşen | ne yapıyor |
|---|---|
| Kamera / ışık yönü | simülasyon: FlyGym'in çizdiği gözler → kalibrasyon tablosuyla yön. Canlı kamera: en parlak bölge dedektörü. Ağa ham görüntü değil, bir yön veriliyor |
| Retinotopi (`flysim/retinotopy.py`) | yönü, o açıdaki R7/R8 hücrelerine giriş akımına çeviriyor (kazanç 20) |
| 72 sütunlu eşleme | radyal ön ucun kenar sürücüsünün kullandığı azimut sütunları |
| Ridge dekoder (`flysim/decoder.py`) | 1.305 DN hızından dönüş komutuna eğitilmiş doğrusal eşleme |
| Radyal ön uç (`flysim/looming.py`) | 72 sütunda kenar sürücüsü → dışa yönelik 7 karşıt Reichardt dedektörü → sızıntılı ortalama → kalibre edilmiş eşik → kaçış tetikleyicisi. W'nin hiçbir nöronu işin içinde değil. (Sobel filtresi yok: kenar sürücüsü simülasyonda analitik, kamera tekrarında ommatidyum başına parlaklıktan geliyor) |
| Python Reichardt korelatörü (`flysim/looming_brain.py`) | yalnızca tanı için: T4/T5'e akım olarak hareket sinyali enjekte ediyor |
| HC-SR04 sensörü (`flysim/hcsr04.py`, donanım seçeneği) | mesafe → yaklaşma skoru → LPLC2/LC4'e akım → DNp01 bunu aktarıyor. Kararı sensör skoru veriyor. Yalnızca simüle sensör verisiyle test edildi |
| Kademeli DNp01 ayarı | DNp01'in inhibitör girdileri × 0,15 ve LPLC2/LC4 girdileri × 2; gecikme için elle ayarlandı (uydurulmadı) |
| Donma + Sıçrama kaçışı (`flysim/sim_hybrid.py`) | 100 ms donma, ardından gövdeye 100 ms boyunca tehditten uzağa 0,15 m/s hız veriliyor. Bir fizik kısayolu, motor devresi değil |

### 2.3 Hibrit

**Hibrit tetikleyici** (`trigger="graded_hybrid"`, isteğe bağlı): tehdit başın ±15° içindeyse radyal ön uç karar veriyor; değilse kademeli DNp01 karar veriyor. Kapalı döngüde 0/24 çarpışma ve 0/8 yanlış tetikleme verdi; DNp01, 16 yan yaklaşmanın 10'una ve 8 merkezdeki yaklaşmanın 4'üne karar verdi. Tehdidin azimutu simülasyonun geometrisinden geliyor ve kademeli model kamera kareleriyle değil, simüle edilmiş parlaklıkla besleniyor.

**Fototaksi** de hibrit: gerçek fotoreseptörler ve gerçek bağlantılar, eğitilmiş bir dekoderle okunuyor (bölüm 3).

## 3. Fototaksi Akışı (Nihai Durum)

**Biyolojik yol:** kamera → yön → retinotopi (R7/R8) → medulla → AOTU019 → DNa01/DNa02.

**Kırılma:**
- **AOTU019 inhibe ediliyor ve ışığın tarafını izlemiyor**; ne FlyWire'da ne MaleCNS'te.
  - FlyWire, eski akım tabanlı model: sol − sağ farkı yönü yalnızca zayıf izliyor (+20°'de işaret yanlış) ve onunla yönlendirme 8 başlangıç yönünün 3'ünden ışığa ulaştı.
  - FlyWire, varsayılan araştırma ön ayarı: her yönde solda daha çok ateşliyor.
  - MaleCNS: 0 Hz; LT52, LT51, LAL046 ve diğerleri tarafından bastırılıyor. Bu inhibitörler küçültülünce ateşliyor, ama sol − sağ farkı ışık yokken de dahil her yönde negatif.
  - Kademeli MaleCNS modeli: 30 koşulun hepsinde 0.
- **DNa01/DNa02 yönlendirmiyor.** DNa01 sessiz. DNa02 ya yönden bağımsız olarak yalnızca bir tarafta ateşliyor ya da sabit bir yanlılık gösteriyor.

**Hibrit köprü:** ridge dekoder 1.305 DN'nin hepsini okuyup dönüş komutunu veriyor: R² 0,741, işaret doğruluğu 0,95, 8/8 başlangıç yönü ışığa ulaşıyor (varsayılan araştırma ön ayarı). Yalnızca dönüş DN'leriyle sınırlı bir dekoder sadece R² 0,244'e ulaşıyor ve kapalı döngüde başarısız oluyor. Dekoder bilinen bir devrenin modeli değil, istatistiksel bir okuma.

**Hüküm:** fototaksi hibrit olarak kalıyor. Biyolojik giriş yolu ışığın tarafını bir karar nöronuna taşıyamıyor; kararı elle tasarlanmış dekoder veriyor.

## 4. Yaklaşma Akışı (Nihai Durum)

**Biyolojik yol:** sahne → lamina sütunları → T4/T5 → LPLC2/LC4 → kademeli DNp01. Kademeli modelde sahne, kamera kareleri değil, simüle edilmiş parlaklık (gri arka plan, koyu disk); kamera karelerini onun sütun girdisine çevirme kurulmadı.

**Başarı:** fruit-fly-brain'in uydurulmuş optik lob parametreleriyle kademeli modelde DNp01, enjekte akım olmadan yan yaklaşmalara seçici. Koşullar:
- **Topoloji bellekte değiştirildi:** 1,13 M zayıf (2–4 sinapslı) optik kenar eklendi ve optik loba giden 423.406 merkezi beyin geri besleme kenarı kaldırıldı. Değiştirilmemiş W'mizde başarısız oluyor.
- **Uydurulduğu hâliyle fazla yavaş:** açık döngüde ilk tetikleme 500–525 ms, kapalı döngüde 11/16 çarpışma. DNp01'in girdilerine elle ayarlanmış ölçekler (inhibisyon × 0,15, LPLC2/LC4 × 2) yan yaklaşmaları 190–250 ms'ye, kapalı döngüyü 0/8 yanlış tetiklemeyle 3/16 çarpışmaya getiriyor.
- **Başlangıç yanıtı:** aniden beliren büyük bir koyu disk (60° veya daha fazla) DNp01'i kısa süre ateşletiyor. İlk kareye 600 ms uyumla uzaklaşma hiçbir şey tetiklemiyor.
- **Dar uyaran kümesi:** yalnızca gri üzerinde koyu disklerle test edildi.

**Sınır:** tam karşıdan gelen yaklaşmalar başarısız. Her göz diskin yarısını görüyor, bu yüzden iki DNp01 de yeterince sürülmüyor. Yaklaşık 300 ms'den önce toplam membranları yalnızca grinin ürettiği aralığın içinde kalıyor (gri için −96 ile −65'e karşı −79 ile −65), dolayısıyla hiçbir eşik merkezdeki yaklaşmayı arka plandan zamanında ayıramıyor. İki DNp01 arasında çapraz uyarım ve toplam okuma test edildi; ikisi de işe yaramadı. Bu, bu ölçeklerle bu model için geçerli; her model için geçerli olduğu gösterilmedi.

**Hibrit köprü:** merkezdeki yaklaşmaları radyal ön uç, yan yaklaşmaları kademeli DNp01 üstleniyor.

| tetikleyici (kapalı döngü, standart kaçış) | çarpışma | yanlış tetikleme | ilk tetikleme (ort.) | en yakın geçiş |
|---|---|---|---|---|
| kademeli DNp01, uydurulduğu hâliyle | 11/16 | — | 423 ms | — |
| kademeli DNp01, ayarlı | 3/16 | 0/8 | 273 ms | — |
| **hibrit tetikleyici** | **0/24** | **0/8** | 212 ms (yanlar 220) | 0,16 |
| radyal ön uç (varsayılan) | 0/16 | — | 183 ms | 0,85 |

**Hüküm:** yaklaşma bir hibrit: biyolojik yan yaklaşmalar artı elle tasarlanmış merkezdeki yaklaşmalar. Radyal ön uç tek başına hâlâ daha hızlı ve tehditten daha geniş bir payla geçiyor.

## 5. Nihai Hüküm

"Proje, kademeli hız modeli ve gerçek konektom ağırlıklarıyla biyolojik yaklaşma algısının mümkün olduğunu başarıyla kanıtladı. Ancak bölünmüş göz sınırlaması nedeniyle radyal ön uç en sağlam mühendislik çözümü olarak kalıyor. Biyolojik fototaksi kapandı. Hibrit mimari nihai ve dürüst durumdur."

**Bu iddianın kapsamı:**
- "Gerçek konektom ağırlıkları", fruit-fly-brain'in göreve uydurulmuş parametreleriyle MaleCNS bağlantıları, artı onların zayıf optik kenarları ve kaldırılmış merkezi beyin geri beslemesi demek. Ham sinaps sayıları demek değil.
- Kullanılabilir gecikme, DNp01'in girdilerine elle ayarlanmış iki ölçek gerektiriyor.
- Simülasyonda, simüle edilmiş koyu disklerle, tek bir deterministik modelde gösterildi.

**Enjekte akım olmadan başarısız olanlar (spiking LIF, iki konektom):**

| denenen | sonuç |
|---|---|
| yavaş sinapslar Mi9 → T4, Tm9 → T5; geçici veya ters retina sürüşü | T4/T5 yön indeksi ≤ 0,15; LPC1 sessiz |
| medulla inhibisyonu (L1 → Mi1, CT1 → T5) 0,01–0,0001'e ölçeklendi | T5 ateşliyor ama ayarsız; DNp01 seçici değil |
| spiking optik lobda flyvis eğitilmiş ağırlıkları | T4 ayarsız, T5 sessiz; LPLC2/LC4/LPC1 sessiz |
| kademeli optik lob olarak flyvis, LIF'e spike'larla köprülendi | spiking LPLC2 ve DNp01 uzaklaşmayı yaklaşmaya tercih ediyor |
| spiking LIF'te fruit-fly-brain uydurulmuş parametreleri | yön indeksi ≤ 0,22; LPLC2 uzaklaşmayı tercih ediyor |
| iletkenlik sinapsları, iki bölmeli DN'ler, DNp01 eşiği / direnci / dinlenme potansiyeli | DNp01 ve DNa seçici değil |
| MaleCNS VNC eklendi (Seçenek A), tüm hat MaleCNS'te (Seçenek B) | DNp01 ve DNa seçici değil |
| AOTU019 disinhibisyonu (MaleCNS) | ateşliyor ama ışığın tarafını izlemiyor |
| 139.255 nöronun tüm ağ taraması; l-LNv, C3, LPC1 | tekrarlanabilir yaklaşma hücre tipi yok |

Spiking LIF'teki her yaklaşma sonucu, T4/T5'e veya LC4/LPLC2'ye enjekte edilen akımı içeriyordu. Bu sonuçlar ağın kendisine verilen bir sinyali aktarabildiğini gösteriyor, onu hesapladığını değil.

**Bunun göstermediği:** gerçek sineğin devresinin yanlış olduğu. Sinaps başına tek tip ağırlık, nokta nöronlar, sinaptik gecikme yokluğu, nöromodülasyon yokluğu ve VNC dinamiği yokluğu bilinen basitleştirmeler. EM morfolojisinden çok bölmeli bir model veya göreve eğitilmiş bir merkezi beyin modeli denenmedi.

**Nihai mimari:**
- **Fototaksi:** spiking FlyWire LIF + ridge dekoder (R² 0,741, 8/8 yön).
- **Yaklaşma:** varsayılan radyal ön uç. Hibrit tetikleyici (yan yaklaşmalar için kademeli DNp01, merkezdekiler için radyal ön uç) bilimsel gösterim için isteğe bağlı. Donanım seçeneği HC-SR04.
