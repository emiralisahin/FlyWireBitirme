# flysim: Final state as of 2026-12-10

Bu dosya oturum-devam (session-resume) belgesidir: ne yapıldı, ne bulundu, ne bırakıldı, nasıl çalıştırılır, sırada ne var.
Ayrıntılar ve tablolar `README.md` içinde; ham sayılar `outputs/` altında (her sayı bir dosyaya bağlı). Eski uzun notlar: `docs/README_latest_experiments_before_restore.md`. İngilizce sürüm: `PROJECT_STATE.md`.

## 1. Proje özeti (README ile aynı)

flysim connects a leaky-integrate-and-fire (LIF) model of the FlyWire connectome (139,255 neurons) to a FlyGym/MuJoCo walking fly.
The brain steers the fly toward a light (phototaxis).
Looming (an object expanding toward the fly) is handled by an explicit front-end, because the connectome itself only passes the looming signal through with a delay and cannot separate it from noise.
The front-end uses radial opponency, so that sideways motion is not mistaken for approach, and a hybrid trigger that detects on a cumulative channel and releases on a rate channel.
In the simulator the fly avoids every collision of a verified looming test (0/10, against 9/10 without the reflex), at the cost of a 217 ms detection latency.
On real phone footage the front-end separates an approach from sideways motion by about 5.8x; this is preliminary support (one phone, one session, three takes), not a full validation.
There is no real robot yet.
Phototaxis also runs on a live camera (10 Dec): a brightest-region light detector gives the bearing, the connectome gives the turn when its output is decided, and a bearing rule takes over otherwise; in the Demo 5 recording the turn has the right sign on every frame and the connectome decides 62.6% of them.

**Varsayılan looming yanıtı: Freeze (100 ms irkilme), ardından Jump (100 ms uzağa atılma), sonra normal hakemlik.** `run_hybrid` aksi söylenmedikçe `escape="jump"` kullanır (`flysim/sim_hybrid.py`); sadece-freeze davranışı karşılaştırma için `escape="freeze"` (veya `None`) ile mevcuttur ama varsayılan değildir. Aşağıdaki sadece-freeze sayıları (hibrit B 0/10, +0.61, 217 ms) karşılaştırma grubudur; varsayılan Freeze + Jump 0/10 ve ort. clearance +1.63 verir (atılma FlyGym'de bir fizik kestirmesidir, bölüm 11).

(TR: FlyWire konnektom LIF beyni FlyGym sineğini ışığa yönlendirir; looming (üstüne gelen nesne) için konnektom yalnızca gecikmeli iletim yaptığından açık (explicit) bir front-end kullanılır. 10 Ara'dan beri fototaksi canlı kamerada da çalışır: en parlak bölge algılayıcısı yönü verir, konnektom çıkışı kararlıysa dönüşü o verir, değilse bir yön kuralı devralır; Demo 5 kaydında her karede dönüş işareti doğru ve karelerin %62.6'sına konnektom karar veriyor.)

## 2. Durum tablosu (README ile aynı)

| bölüm | durum | kanıt |
|---|---|---|
| Fototaksi (W matrisi + LIF + ridge decoder) | tamam | kapalı döngü, 8 başlangıç yönünün hepsi durdu |
| Hibrit looming refleksi (radial front-end + hibrit-B tetikleyici) | tamam, bölüm kapandı | simülatör 0/10, gerçek video B/H 5.84x (ön kanıt) |
| Radial opponency | tamam | sentetik oran ortalama 4.88 (eski 1.66); gerçek telefon: destekleniyor, ön kanıt |
| Simülatör çarpışma testi | tamam | hibrit B 0/10, kontrol 9/10, ilk freeze 217 ms |
| Brain visualizer + demo paketi | tamam | `scripts/brain_viz.py`, `outputs/demo_for_advisor/` |
| Canlı kamerada fototaksi (`scripts/webcam_phototaxis.py`, en parlak bölge algılayıcısı + beyin / yön-kuralı hakemliği) | tamam (10 Ara), bölüm kapandı | algılayıcı: 4/4 canlı test; Demo 5: 302 karenin 0'ında yanlış işaret, kontrol %62.6 beyinde (bölüm 14) |
| Kaçış refleksi (freeze 100 ms + kararlı atılma 0.15 m/s, varsayılan; geri yürüme duruyor) | tamam (atılma = fizik kestirmesi) | 0/10, clearance +1.63 (geri yürüme +0.88); BANC: DNp01 -> MDN yok (bölüm 11) |
| Canlı webcam looming refleksi (`scripts/realtime_webcam.py`, gerçek iPhone görüntüsü üzerine sentetik disk, `--synthetic --cam 1`) | tamam (1 Ara), bölüm kapandı | iPhone Aşama 1: yaklaşma 5/5, yanal 0/5, statik 0; demo: 1 tetik (bölüm 12) |
| Gerçek robot (mecanum araba) | başlamadı | sıradaki adım |

## 3. Ne yapıldı (kronolojik, her deney bir satır)

- 22 Kas: paket modüler hale getirildi (`flysim/`: config, brain, retinotopy, decoder, control, policies, vision, world, sim).
- 22 Kas: ridge decoder + retinotopy gain / snapshot-uzunluğu taraması, bloklu held-out R2 (`outputs/decoder_sweep.csv`).
- 22-23 Kas: vision modu (bearing + görünür boyuttan mesafe), hız yasası, PD terimi, kaçış manevrası, 8 başlangıç yönünden değerlendirme (`outputs/eval_v_head_*.txt`).
- 29 Kas: descending neuron'lar hücre tipine eşlendi; 10-DN "turning-only" alt kümesi kapalı döngüde başarısız (oturum notu, `outputs/` içinde dosyası yok).
- 29 Kas: looming'i konnektomda test (Reichardt front-end -> LC4/LPLC2 -> DNp01), NMDA 16 ayar, gürültü; sonuç: pass-through (`outputs/ablation`, `freeze`, `hybrid`).
- 29 Kas: hibrit mimari (beyin fototaksi, front-end looming) ve temiz/kirli senaryo çarpışma testleri (`outputs/hybrid`).
- 29 Kas: sentetik kamera replay + motion-inclusive eşik (`outputs/camera`, `outputs/calibration`); adaptive eşik denendi.
- 29 Kas: webcam testleri: el/flashlight yaklaşması, siyah kağıt, H_clean (dirsek yayı), floor sweep, saturation mask, contrast normalization (`outputs/camera_real`).
- 29 Kas: Exp 1 (disk geometri/kontrast) ve Exp 1b (genişleme/öteleme seçiciliği): eski front-end seçici değil.
- 29 Kas: radial opponency tasarımı ve testi (`flysim/looming_radial.py`).
- 29 Kas: iPhone 17 kurulumu (sabit kağıt, hareketli kamera): `H_clean_v2` temiz baseline, C, B_med x3 (`outputs/camera_real/raw_paper_phone`).
- 29 Kas: FOV duyarlılığı ve çapraz kontrol (`hfov_sensitivity.csv`, `exp_fov_*.txt`).
- 29 Kas: Fly Rig Anatomy karşılaştırması: MDN girdileri (PVLP141 yolu), LC4/LPLC2 ayrımı, median/coherence/120 ms, kombinasyon testi (`outputs/related_work`).
- 29 Kas: hibrit-B tetikleyici (`HybridFreezeTrigger`) ve `sim_hybrid.run_hybrid(trigger=...)`.
- 29-30 Kas: simülatör çarpışma testi (50 deneme, `outputs/hybrid_b`), gecikme analizi (`latency_analysis.txt`).
- 29-30 Kas: brain visualizer (`scripts/brain_viz.py`) ve danışman demo paketi (3 demo, `outputs/demo_for_advisor`).
- 30 Kas: README ve bu dosya yeniden yazıldı; sayılar CSV/log dosyalarıyla çapraz kontrol edildi.
- 30 Kas: kaçış refleksi (freeze + kararlı atılma, varsayılan), BANC kontrolü, fizik alternatifleri (`outputs/escape*`, `outputs/banc`; bölüm 11).
- 1 Ara: canlı webcam looming refleksi (`scripts/realtime_webcam.py`, iPhone görüntüsü üzerine sentetik disk; bölüm 12) ve dört demonun hepsinde 2.5B beyin haritası (`flysim/brain_map.py`; bölüm 13).
- 10 Ara: en parlak bölge ışık algılayıcısı (çevrimdışı `exp_bright_region`, canlı `scripts/live_light.py`), beyin / yön-kuralı hakemliğiyle fototaksiye bağlandı; Demo 5 (bölüm 14).

## 4. Ne bulundu (anahtar sonuçlar)

- Konnektom looming için gecikmeli pass-through: DNp01 ~61 ms vs doğrudan 10 ms; gürültüde 24/24 yanlış pozitif; NMDA 16 ayar işe yaramadı (AUC 0.52-0.62).
- Strategy B (saf T4/T5): 6,243 T4 + 6,002 T5 matriste var, ama tekdüze LIF'te yön seçici gecikme yok; denenmedi.
- loom -> MDN: DNp01/02/04/11 -> MDN yok; LC4/LPLC2 -> PVLP141 -> MDN anatomik olarak var (özet yol ağırlığı ~66.9k, sinaps sayısı DEĞİL), LIF'te sessiz (PVLP141 MDN'nin eksitatör girdisinin %1.6'sı, MDN 0-38 Hz). Neden: nokta-nöron sadeleştirmesi mi gerçek bağlantı mı, bilinmiyor. Biyolojik yokluk kanıtı DEĞİL; dendritik hesaplama gelecek hipotezi, sonuç değil.
- Eski front-end seçici değil: genişleme/öteleme 0.82-2.53 (ortalama 1.66). Radial: 2.95-7.91 (ortalama 4.88); öteleme sinyali 1.8-6.6x (medyan 2.9x) düşer, genişleme aynı (0.89-1.07x).
- Gerçek veride kontrast belirleyici: soluk disk (+0.05) gerçek elin zayıf yanıtını yeniden üretir; siyah kağıt 6-10x daha güçlü.
- Telefon (ön kanıt): B_med / H_clean_v2 = 0.77x eski, 3.18x radial rate, 5.84x kümülatif kanal (en kötü take 3.12x); webcam B/A 4.88x.
- Hibrit B: kümülatif ayrım + hız kanalı serbest bırakma + hız teyidiyle yeniden tetikleme: korumasız genişleme <= 0.03 s, en uzun freeze 2.0 s.
- Simülatör: hibrit B 0/10 çarpışma (kontrol 9/10), clearance +0.61 (eski freeze +1.52), ilk freeze 217 ms (eski 27 ms).
- Gecikme nedeni: radial kanallar küçük/uzak diske zayıf yanıt verir. 10 yörünge ortalaması: t=0.1 s'de eski sinyal rate kanalının 13 katı, tepe noktasında 2.7 katı; eşik geçişleri 28 / 104 / 206 ms (eski / rate / kümülatif).
- Eski fototaksi ışık algılayıcısı (arka plandan >= 0.05 parlak kolon) gerçek duvarda yanlış tetikleniyor: ışıksız 5 telefon klibinde karelerin %39-100'ü. 10 Ara'da değiştirildi (bölüm 14).
- 0.9 tabanlı en parlak bölge algılayıcısı: ışıksız karelerin %0'ı kabul (webcam ve telefon klipleri), el feneri görüş alanındaki her karede kabul; canlı iPhone: 4/4 test.
- Konnektomun gerçek bir ışık için dönüşü her koşuda gürültülü bir çekiliştir (standart sapma yaklaşık 0.18) ve yaklaşık 20° içinde güvenilmez (orada tek koşu %56-76 işaret doğru, 20°'nin ötesinde %96); ortalaması alınmış, kapılı koşular ve bir yön yedek kuralı Demo 5'te 0 yanlış işaretli kare verir, karelerin %62.6'sında kontrol beyindedir.
- Fototaksi kapalı döngü: 8 başlangıç yönünün hepsi durdu (son mesafe 1.12-1.25); decoder gain 12 / 200 adım: R2 0.84, işaret %94.
- hfov 65-70 derece: telefon B/H radial 3.57x -> 2.57x; en kötü take 70 derecede 1.69x (2x altı).

## 5. Ne bırakıldı (nedenleriyle)

- median pooling: webcam B/A 4.55x -> 2.72x düştü.
- coherence gate (>%70): B/H 1.48x, 2/3 take; 1-D kolonlarda ~3 aktif kolon, oran kuantize, statik sahne gerçek yaklaşmayla aynı (0.63 vs 0.67).
- saturation mask: gerçek hareketli ışık sinyalini büyüttü (A 7.2e-3 -> 1.59e-2).
- adaptive eşik: soğuk başlangıçta yanlış freeze, asla azalmaz, olaydan sonra 2.9e-2'de kalır.
- contrast normalization: siyah kağıtta yardımcı, soluk el kliplerinde zararlı; opsiyonel bayrak, son tetikleyicide yok; floor 0.03 kaldı.
- saf kümülatif tetikleyici: freeze çok uzun (en uzun 3.8 s; simülatörde koşu sonunda hâlâ donuk).
- hibrit A (birebir): korumasız genişleme (B_med_3: 0.5 s freeze, 1.8 s korumasız).
- rate-crossing ile tespit: eklenmedi (gecikme/ayrım takası), robotta gecikme sorunsa yeniden bakılacak.
- Strategy B ve "10-DN turning" modeli: denenmedi / başarısız.
- Sabit 0.05 kolon-kontrast ışık kapısı: duvar gradyanında tetikleniyor (en parlak bölge algılayıcısıyla değiştirildi).
- 0.6 mutlak ışık tabanı: iki ışıksız telefon klibinin karelerinin %100'ünü kabul etti (telefonun ton eşlemesi parlak duvar noktalarını 0.67-0.82'ye çıkarıyor); 0.9 kullanılıyor.
- 1 - güven ağırlıklı konum yumuşatma ve güvenliyken-kilitle tutması: parlak ışıkta yaklaşık 9 kare gecikme ve ışık hareket ederken donan daire; max(güven, 0.3) ağırlığı ve kayıpta-tut ile değiştirildi.
- Yalnızca abs(yumuşatılmış dönüş) ile dönüş güveni: kaç koşunun ortalandığını hesaba katmaz; standart hata testiyle değiştirildi.
- 3.0 beyin-güven eşiği (beyin payı %45 -> %27) ve 10°'lik merkez kapısı (geçiş gecikmesini gidermek yerine gizler): kullanılmadı; 5°'lik kapı + aynı-taraf filtresi kullanılıyor.

## 6. Dosyalar ve klasörler

- `flysim/`: brain, retinotopy, decoder, control, policies, world, vision, sim, sim_hybrid, looming (eski front-end, DONDURULDU), looming_radial (radial + hibrit trigger), camera_replay, calibration, config, brain_map (2.5B beyin haritası), light_detector (gerçek video ışık algılayıcısı).
- `scripts/`: brain_viz, collision_test, make_demo_video, make_flygym_demo, convert_phone, record_clips / record_bh / record_paper, camera_replay, sweep_decoder, realtime_webcam + expansion (+ test_expansion, test_foe, eval_centroid_clips), banc_analysis, live_light, webcam_phototaxis, test_light_phototaxis, probe_* (eski).
- `outputs/`: ablation, freeze, hybrid, hybrid_b, camera, camera_real (raw, raw_paper, raw_paper_phone, exp_*.py/.txt/.csv), calibration, related_work, brain_viz, escape / escape2 / escape3 / escape4, banc, realtime_webcam_*.csv, live_light_*.csv, webcam_phototaxis_*.csv, demo_for_advisor (01_synthetic, 02_real_video, 03_flygym, 04_webcam_looming, 05_webcam_phototaxis, README_DEMO.md, demo_results.txt).
- `data/` (W.npz, annotation dosyaları), `models/` (decoder pkl), `docs/` (eski README sürümleri), `README.md`, bu dosya.
- Donmuş kod: `sim.py`, `flysim/looming.py` (hiç değiştirilmedi); `sim_hybrid.py`, `looming_radial.py`, `brain_viz.py` danışman sunumu için donduruldu. `flysim/camera_replay.py` 10 Ara'da tek bir ek metot aldı (`Phototaxis.turn_at_bearing`); var olan hiçbir şey değişmedi.

## 7. Nasıl çalıştırılır

- `python -m flysim.looming_radial` — self-check.
- `python scripts/collision_test.py --trials 5 --cases control,freeze,hybrid_b` — çarpışma testi (~35 sn/deneme).
- `python scripts/brain_viz.py` — canlı görselleştirici (`--record` GIF/MP4).
- `python scripts/make_demo_video.py` / `python scripts/make_flygym_demo.py --clips loom,phototaxis,control` — demo 2 / demo 3.
- `python scripts/convert_phone.py` — iPhone .MOV -> analiz mp4 (HLG tone-map, 30 fps, 640x360).
- `python -m flysim.calibration --synth` / `--real <klasör> --hfov 60` — eşik kalibrasyonu.
- `sim_hybrid.run_hybrid(mode, ..., trigger='hybrid_b'|'cumulative'|'rate'|'freeze')`.
- `python scripts/realtime_webcam.py --cam 1 --synthetic --refractory 1.5` — Demo 4, sentetik diskle canlı looming.
- `python -m flysim.light_detector` — algılayıcı self-check; `python scripts/test_light_phototaxis.py` — sentetik algılayıcı -> beyin kontrolü.
- `python scripts/live_light.py --cam 1` — yalnızca canlı algılayıcı (`--cam <video>` de olur); `python scripts/webcam_phototaxis.py --cam 1 [--record <mp4>]` — Demo 5.

## 8. Bilinen sınırlamalar

- Gecikme: hibrit B 217 ms, eski tetikleyici 27 ms; sadece-freeze clearance +0.61, eski tetikleyici +1.52 (kabul edildi); varsayılan freeze + atılma +1.63 verir (bölüm 11).
- Gerçek-dünya kanıtı ön kanıt: tek telefon, tek seans, 3 yaklaşma (yavaş-orta hız, kenar hızı 1-5 deg/s), telefonda hareketli ışık yok, baseline farklı seans.
- Eşikler kamera/ışık/gürültü başına; FOV tahmini (webcam 60 varsayım, iPhone 67 spesifikasyon; 68.2 çapraz kontrol).
- Gerçek videoda fototaksi: bkz. bölüm 14 (açık döngü; konnektom tek başına yaklaşık 20° içinde güvenilmez, Demo 5 karelerinin %37'sine bir yön yedek kuralı karar verir; 0.9 tabanı tek bir el fenerinden). Demo 2 (donmuş) hâlâ eski kapıyı kullanır ve dönüşü 0 gösterir.
- 1-D temsil: yükseklik ezilir, kamera 72 kolonun 12-24'ünü kapsar; kısmen görüş dışı nesne bir kenarı kaybeder.
- LIF nokta-nöron modeli: looming'i konnektom hesaplamıyor, loom -> MDN sessiz.
- Çarpışma testi: temiz sahne, tek senaryo, clearance toraks merkezinden, R tarafı kontrolü zayıf (4/5 çarpışma, ortalama -0.05); disk sanal.
- Gerçek zaman: snapshot ~64 ms (GPU), görselleştirici 12-18 fps.
- Canlı webcam looming: bkz. bölüm 12 (sentetik disk; gerçek nesnelerde kol, ince yatay nesne ve kenardan yaklaşma tetiklemedi; kilitli ayarlara sonradan `--sector-confirm 2`, `--fps 30`, `--disc-fade 0.15` eklendi).

## 9. Sıradaki adımlar

1. Mecanum araba entegrasyonu: canlı kamera -> radial front-end + hibrit-B tetikleyici; gecikme ve eşik kalibrasyonu robotta ölçülecek.
2. Fototaksi ışık algılayıcısı: 10 Ara'da TAMAM (bölüm 14). İsteğe bağlı devamı: 0.9 tabanını soluk, uzak veya renkli bir ışıkla test et; döngüyü robotta kapat (dönüş arabayı sürer); merkeze yakın gürültü veya sağdaki 17-23°'lik zayıf nokta önemliyse decoder'ı yön başına birkaç gürültü çekilişiyle yeniden eğit.
3. (Opsiyonel) Gecikme sorunsa rate-crossing ile tespit veya eşik taraması; ayrımdan ödün verir.
4. (Opsiyonel) Telefonda hareketli ışık (A) ve yavaş/hızlı yaklaşma (B_slow, B_fast, hızlı yanal baseline) klipleri.

## 10. Açık sorular

- A (hareketli ışık) ayrımı telefonda da geçerli mi? (Şu an yalnızca webcam: B_avg/A 4.55-4.88x.)
- Hız bağımlılığı: yavaş ve hızlı yaklaşmada kümülatif kanal ne yapar? Hızlı yanal baseline lazım.
- Gecikme azaltma: ayrımdan ne kadar ödün vererek 217 ms nereye iner?
- Robotta eşikler kamera ve ışıkla ne kadar değişir; otomatik kalibrasyon mümkün mü? (adaptive eşik tek başına çözmedi.)
- PVLP141 yolunun LIF'te sessizliği model sadeleştirmesinden mi, bağlantıdan mı?
- H_clean_v2 kayıt mesafesi doğrulanmadı (FOV çapraz kontrolü bunu bekliyor).
- Konnektomun merkeze yakın güvenilmezliği bir decoder özelliği mi (birkaç gürültü çekilişiyle yeniden eğitilerek düzelir), yoksa LIF gürültüsünün kendi sınırı mı?

## 11. Kaçış refleksi, BANC kontrolü, fizik alternatifleri (30 Kas)

### Kaçış refleksi: irkilme -> kararlı atılma (30 Kas'tan beri VARSAYILAN; `backward` ve `freeze` karşılaştırma için duruyor)

`run_hybrid(..., escape="jump")` (`flysim/sim_hybrid.py`) artık varsayılan ("kararlı atılma"). İlk hibrit-B tetiklemesi sabit bir dizi başlatır: 100 ms freeze (irkilme), sonra 100 ms boyunca sinek gövdesine tehditten uzağa, yataydan 15° yukarı, 0.15 m/s hız verilir ve açısal hızı sıfırlanır (bacaklar boşta), sonra normal arbitrasyon. Seçenekler: `escape="backward"` (100 ms freeze + 500 ms geri yürüme, -0.5), `escape="freeze"` veya `None` (eski sadece-freeze hibrit B), `"jump_fast"` (2.0 m/s), `"swerve"`, `"swerve90"`, `"swerve90_fast"`.

ÖNEMLİ: atılma bir fizik kestirmesidir, kas modeli değil; FlyGym'de uçuş yoktur: derlenmiş modelde 48 aktüatör var, hepsi bacak eklemi, kanat eklemi yok (kanat mesh'leri kozmetik, contype 0). Serbest eklemin gövde hızı 100 ms boyunca üzerine yazılır; kalkış/iniş dinamiği yoktur. Geçmiş: ilk sürüm (0.3 m/s, 45°) sineği yaklaşık 40 mm uzağa fırlatıp kaydırdı; 15°'de yapılan tarama 0.3 m/s'nin toraksı hâlâ 36-40° yatırdığını (30-41 mm), 0.2 m/s'de 19-26°, 0.15 m/s'de 13-15° (8-9 mm), 0.1 m/s'de 8° (2-5 mm) olduğunu gösterdi; bu yüzden 0.15 m/s seçildi (tek denemeler; `tilt_deg` artık hibrit logunun sütunu). Kararlı atılma testi (`outputs/escape4/`, 5+5 deneme): toraks eğimi ortalama maksimum 15.5° (en kötü 18.4°), son eğim <= 6.5°, başlangıçtan en büyük sapma 17 mm, fizik hatası yok. Simülatör tehdidin yerini bilir; robotun yönü tahmin etmesi gerekir. Demo 3 `03a_loom_jump.mp4` aynı atılmayı sinekle birlikte hareket eden kamerayla gösterir (tek koşu: min. clearance +2.21, çarpışma yok, sinek ışığa 0.69 kala durur).

### BANC kontrolü (`scripts/banc_analysis.py`, `outputs/banc/banc_report.txt`; data/banc: beyin + VNC, 158,262 nöron)

Sayılar tüm nöropiller üzerinden sinaps toplamıdır (kenar listesinde kenar başına en az 3 sinaps); DNp01 = 2 nöron (her tarafta bir), MDN = 4, motor = 805.

| soru | BANC |
|---|---|
| DNp01 -> MDN doğrudan | **0 sinaps**; 2 sıçramalı DNp01 -> X -> MDN de **0** |
| DNp01 en büyük hedefler (sinaps) | GFC3 43, GFC4 40, IN18B034 21, GFC2 21, IN06B008 21, AN18B053 18, PSI 15, TTMn 13; DNp11 var ama zayıf (7) |
| DNp01 -> motor doğrudan | **28 sinaps**: PSI 15, TTMn 13 |
| MDN -> motor doğrudan | **0 sinaps**; 181 ara nöron üzerinden 2 sıçramada 427 motor nörona ulaşır (çoğu bacak) |
| LC4 / LPLC2 -> DNp01 | 71 / 403 sinaps; -> MDN doğrudan: 0 / 0 |
| PVLP141 -> MDN | 34 sinaps; PVLP141 -> DNp01: 0 |

Sonuç: **BANC v888 (beyin + VNC) FAFB'yi doğrular.** İki veri setinde de DNp01 -> MDN sinapsı yoktur (doğrudan ve iki sıçramalı 0); LIF modelinin MDN'e sessizliği konnektom düzeyinde bir yokluktur, beyin-only veri seti sınırlaması değildir. DNp01 bunun yerine GFC3/GFC4'ü ve doğrudan TTMn'yi (13 sinaps; sıçrama kası motor nöronu) ve PSI'yi (15; BANC'ta 'motor' diye etiketli, klasik olarak dev-lif yolunun interneuronu) sürer; yani geri yürümeyi değil kalkış yolunu. Dikkat: bunlar bağlantı sayılarıdır, işlev değil.

### Fizik alternatifleri (taraf başına 5 deneme, doğrulanmış senaryo; `outputs/escape/`, `escape2/`, `escape3/`)

| grup | çarpışma | ort. min clearance | en kötü | not |
|---|---|---|---|---|
| sadece freeze (hibrit B) | 0/10 | +0.61 | +0.33 | |
| freeze + geri yürüme | 0/10 | +0.88 | +0.33 | yürüyen sinekle en iyi sonuç |
| 90° kaçış | 9/10 | -0.74 | -1.90 | |
| 180° kaçış | 9/10 | -1.11 | -2.07 | 0.5 s'de yalnızca 75° döner |
| 90° kaçış, hız 1.5 | 8/10 | -0.68 | -2.71 | hız 1.5 kararlı ama çözmüyor |
| sıçrama 2.0 m/s, freeze YOK (`jump_fast`) | 0/10 | +2.05 | +1.73 | 4/10 koşuda fizik çöktü (mjWARN_BADQACC) |
| sıçrama 0.3 m/s, freeze YOK | 0/10 | +2.32 | +1.37 | tarihsel |
| freeze 100 ms + sıçrama 0.3 m/s, 45° (önceki varsayılan) | 0/10 | +1.77 | +1.24 | `outputs/escape3/`; sinek ~40 mm fırladı ve kaydı |
| **freeze 100 ms + kararlı atılma 0.15 m/s, 15°, dönüşsüz (varsayılan `jump`)** | 0/10 | **+1.63** | +0.67 | `outputs/escape4/`; eğim <= 18°, fizik hatası yok |

Yorum: yürüyen sinekle elde edilen en iyi sonuç geri yürümedir; sıçrama satırları onunla kıyaslanamaz (yukarıdaki uyarı). Kaçışlar başarısız, çünkü yürüyen sinek olduğu yerde dönemez (min dönüş yarıçapı 3.4) ve önündeki tehdide doğru gitmeye devam eder. Sınırlar: tek senaryo, disk 0.55 s'de kaybolur (clearance yalnızca o ana kadar ölçülür), anlamlılık testi yok.

## 12. Canlı webcam looming bölümü: KAPANDI (1 Ara)

Durum: webcam looming refleksi TAMAM. Betik: `scripts/realtime_webcam.py` (radial front-end + hibrit-B tetikleyici + `scripts/expansion.py` içindeki optik akış genişleme kapısı; testler `scripts/test_expansion.py`, `test_foe.py`, `eval_centroid_clips.py`). Fototaksi yok.

- Yöntem (son): gerçek iPhone kamera görüntüsünün üzerine, boru hattına girmeden önce sentetik dokulu siyah disk bindirilir (`--synthetic --cam 1 --refractory 1.5`; tuşlar: 1 yaklaşma, 2 uzaklaşma, 3 yanal, 4 çapraz, 5 statik, boşluk tekrar, d ham/bindirilmiş, v ağır çekim, q; `--auto-stage1` betiği kendi kendine çalıştırır). Her karenin gerçek etiketi CSV'de (`synthetic_motion`, `disc_radius`, `disc_cx`, `disc_cy`).
- Aşama 1 (iPhone, `outputs/realtime_webcam_20261201_190441.csv`): yaklaşma 5/5, yanal 0/5, statik 0. Sektör skoru yaklaşmada medyan +0.98 (karelerin %96'sı 0.35 üstü), yanalda 0.00 (%3), statikte 0.00 (%0). Tetik hareket başlangıcından yaklaşık 550 ms sonra (disk yarıçapı 200 pikselin yaklaşık 120'si). Aşama 3 demosu: t=16.85 s'de 1 tetik (sektör +0.89, cum/th 1.01, rate/th 1.56); klip `outputs/demo_for_advisor/04_webcam_looming/wave_slowmo_191352_trimmed.mp4` (15 s, tek yeşil, sarı, kırmızı, mavi, yeşil dizisi).
- Taban değerler şart: `--min-cum 3e-5`, `--min-rate 1.2e-4` (varsayılan). iPhone'un sabit sahnesi cum/rate = 0 olarak kalibre oluyor; taban olmadan hibrit mandal basılı kalıyor (`outputs/realtime_webcam_20261201_185615.csv` içinde 884 karenin 712'si) ve yeniden tetikleme hiç olmuyor. Demo cum eşiğinin yalnızca 1.01 katında tetiklendi; marj ince.
- Bilinen sınırlamalar: (1) gerçek nesneler: uzanmış kol, ince yatay dikdörtgen ve kenardan yaklaşma elle yapılan testlerde tetiklemedi; ortadan yaklaşan dikey kompakt nesne tetikledi; yanal sessiz kaldı; nedenleri doğrulanmadı (bölüm 8). Sentetik bindirme bunu aşar ve kontrollü bir uyarandır, gerçek nesneler için kanıt değildir. (2) Düz disk: `--disc-texture 0` yanal harekette 5/5 yanlış tetik verdi (disk belirme anındaki tek geçici kare 5 karelik sektör tutmasını açıyor); doku (30 gri seviye, varsayılan) vermedi. (3) Dizüstü webcam (`--cam 0`) aynı Aşama 1 testinde tutarsızdı (5 yaklaşma tetiği ama 3'ü disk kaybolduktan sonra, cum/th en çok 1.2, sektör +0.37 ile 1 yanlış yanal tetik); demo `--cam 1` kullanıyor, bu araştırılmadı. (4) FOE varyantı (`--center foe`): uzun sentetik kapsülü çözüyor (+1.00, merkez noktası ile +0.07), kliplerde yaklaşma skorlarını artırıyor, ama 0.35 üstü yanal kareler %0-2'den %9-12'ye çıktı ve canlıda kararsızdı; seçenek olarak duruyor, varsayılan değil. (5) Bu uyaranda tespit hareket başlangıcından yaklaşık 550 ms sonra (1 s'lik yaklaşma); simülatördeki 217 ms ile karşılaştırılamaz. (6) Freeze, jump, normal dizisi yalnızca ekrandaki bir durum makinesidir.
- Demo klasörü notu: `04_webcam_looming/` içinde `wave_slowmo_185213.mp4` (tek yaklaşma için 3 tetik) ve `wave_slowmo_185640.mp4` (59 s, başarısız yeniden tetikleme) de duruyor; önceki gerçek nesne klipleri, tarihçe olarak saklanıyor.
- Kalan işler: (1) gerçek robot / mecanum araba (sıradaki adım, başlamadı); (2) gerçek videoda fototaksi ışık algılayıcısı (10 Ara'da tamam, bölüm 14); (3) danışman için dokümantasyonun tamamlanması.

## 13. Tüm demolarda 2.5B beyin haritası (1 Ara)

`flysim/brain_map.py` önceki telemetri panellerinin yerini aldı (`flysim/telemetry.py` silindi). İçinde `BrainMap` (çizim), `EscapeState` (hibrit hakemlik), `BrainReadout` (DNp01 LIF okuması) ve `glow()` (etkinlikten parlamaya) var.
- Harita: FlyWire hücre gövdesi nokta bulutu (`data/coordinates.csv.gz`, nöron başına tek nokta, büyük olasılıkla hücre gövdesi, dendrit/akson değil), önden görünüm, dorsal yukarıda, sineğin solu görüntünün solunda, yavaş yaw salınımı ve derinlik gölgesi (2.5B). Siluet 40.000 nörondan, 5.000 nokta, 104 LC4'ün hepsi (mor halkalar, büyük parlama), 210 LPLC2'nin hepsi (magenta dolu noktalar, küçük parlama), iki DNp01 (kırmızı); sol LC4 / LPLC2 kümesini büyüten bir yakınlaştırma kutusu var.
- Durumlar: SAFE, FREEZE (100 ms), JUMP (100 ms, kaçış niyeti: DNp01 -> TTMn / PSI), RECOVER (atılmadan sonra hiçbir şey donmuyorken 1 sn). Süreler `flysim/sim_hybrid.py` içindeki `ESC_FREEZE_S` ve `JUMP_S` değerlerinden okunur. Demo 3'te döngünün gerçek `frozen` / `jumping` bayrakları kullanılır, yani harita fizikle eşzamanlıdır; atılmadan sonra tetikleyici genellikle hâlâ basılı olduğu için durum yeniden FREEZE olur (simülatör de iki kez donar).
- Bağlantılar: Demo 1 `scripts/brain_viz.py` (üçüncü sütun, DNa01/02 tamamen kaldırıldı), Demo 2 `scripts/make_demo_video.py` (4. sütun), Demo 3 `scripts/make_flygym_demo.py` ([üst | yan | harita]), Demo 4 `scripts/realtime_webcam.py` (ikinci pencere "Brain Map"; `--no-brain` kapatır, `--auto-demo` gözetimsiz tek yaklaşma kaydeder).
- Dürüst etiketleme: LC4 / LPLC2 parlaması Python ön-ucunun hız / kümülatif kanallarıdır (LC4-benzeri, LPLC2-benzeri), konnektom çıkışı değil; freeze ve jump kararını ön-uç tetikleyicisi verir; DNp01, LC4 + LPLC2'ye akım veren bir LIF okumasıdır ve 1000 Hz simülasyon tavanında doyar; atılmanın kendisi FlyGym'de fizik kestirmesidir (harita niyeti gösterir); aynı tipteki tüm nöronlar birlikte parlar. DNa01 / DNa02 her yerden kaldırıldı: bu LIF modelinde -90..+90° arasındaki her ışık yönü için sessizler (0.00 Hz).
- Demo 3 sayıları (güncel render, 1 Ara): loom atılma min clearance +0.96, ilk freeze 250 ms, çarpışma yok, ışığa 0.69 kala biter; fototaksi ışığa 0.68 kala biter; kontrol çarpışır (-0.97). Renderlar arasında fizik tam tekrarlanabilir olmadığı için biraz değişir (önceki renderlar +2.21, +1.93, +1.71).
- Bilinen sınırlama: webcam beyin haritasında (Demo 4) DNp01 çubuğu atılmada düşük kalır, çünkü webcam sinyali yaklaşma tetiğinde eşiğinin yalnızca 1.2-1.9 katına ulaşır; sentetik klipler yaklaşık 20.000 katına çıkar ve DNp01'i 1000 Hz tavanında doyurur. Yeniden ölçeklenmedi.
- Webcam Aşama 1 varsayılanları (`--fps 30`, `--sector-confirm 2`, `--disc-fade 0.15`): Aşama 1 sabit bir sahne ister; sahne hareket ederse yanlış tetikler çıkar (disksiz karelerin %12-28'inde sektör > 0.35). Bkz. README bölüm 9, madde 9.

## 14. Canlı kamerada fototaksi (Demo 5): KAPANDI (10 Ara)

Durum: tamam. Kod: `flysim/light_detector.py` (algılayıcı; self-check `python -m flysim.light_detector`), `scripts/live_light.py` (yalnızca algılayıcı, canlı), `scripts/webcam_phototaxis.py` (Demo 5), `scripts/test_light_phototaxis.py` (sentetik uçtan uca kontrol), `outputs/camera_real/exp_bright_region.py` / `.txt` (çevrimdışı algılayıcı testi). Açık döngü: kamera bir sineğin üzerinde değil, dönüş bir komut (ok) olarak gösterilir.

**Algılayıcı.** Parlaklık = max(R, G, B), kare 320 piksel genişliğe ölçeklenir. Işık, karedeki en parlak pikselin 0.1 içindeki en büyük 8-bağlantılı bölgedir; yalnızca ortalama parlaklığı >= 0.9 ise (mutlak taban) kabul edilir. Güven = (ortalama - 0.9) / 0.1; konum max(güven, 0.3) ağırlığıyla yumuşatılır (parlak tespit hızlı izlenir); ışık kaybolursa son konum 10 kare tutulur (HOLD), sonra NONE. Yön (bearing) = yumuşatılmış ağırlık merkezinin pinhole azimutu (+ = sol; iPhone için hfov 67).
- Neden 0.9: çevrimdışı, ışıksız kliplerde seçilen bölge webcam'de en çok 0.48'e, telefonda ise 0.82'ye kadar çıkar (duvarda 27 piksellik bir nokta, lamba yansıması); 0.6 tabanı telefon C ve H_clean_v2 karelerinin %100'ünü kabul etti. El feneri 0.98 (webcam klipleri A ve B_old_flashlight: görüş alanındaki her karede kabul). Canlı iPhone: duvar yaklaşık 0.70, el feneri 0.95-0.99.
- Canlı algılayıcı testi (`outputs/live_light_20261210_104513.csv`, iPhone, 1.628 kare, yaklaşık 41 fps): sabit, yavaş, hızlı ve elle örtme testlerinin hepsi geçti (örtme: 719-720. kareler HOLD, 721'de yeniden TRACK); aydınlık odada daire el fenerinde kalır. Çevrimdışı ağırlık merkezi titreşimi 320 pikselde yaklaşık 1 piksel.

**Beyin.** Yön `Phototaxis.turn_at_bearing` (`flysim/camera_replay.py`; decoder'ın eğitim girdisi olan `Retinotopy.current`) -> LIF -> tüm DN'ler üzerinde ridge decoder yolundan geçer. Her beyin koşusu gürültülü bir çekilistir: GPU kayan nokta yuvarlaması hangi nöronların ateşlediğini değiştirir, bu yüzden sabit bir yönde dönüşün standart sapması yaklaşık 0.18'dir (bir süreç içinde deterministik, süreçler arasında farklı). Yalnızca beyin, -33..33° arasında her 1°'de 8 çekiliş:

| abs(yön) | 1-10° | 10-15 | 15-20 | 20-33 |
|---|---|---|---|---|
| tek koşu, işaret doğru | %76 | %56 | %75 | %96 |
| 8 koşu ortalaması, işaret doğru | %89 | %70 | %90 | %100 |

Sabit zayıf nokta: sağda 17-23° olan ışık yaklaşık +0.3 yerine yaklaşık -0.05 ortalama dönüş verir (her taramada görüldü). Eski kolon yolu (`Phototaxis.turn`, bulanıklaştırılmış 5°'lik kolonlar) bu gürültü içinde aynı performansı gösterir.

**Demo 5'te gösterilen dönüş (hakemlik).** Girdi yönü ışığın şu anki tarafında olan son 5 beyin koşusunun ortalaması (yaklaşık 11 Hz'de yaklaşık 0.5 s). Bu ortalama 0'dan en az 2 standart hata uzaktaysa (abs(ortalama) >= 2 x 0.18 / sqrt(n)) ve abs(yön) >= 5° ise beynin dönüşü kullanılır; aksi halde dönüş, yedek kural -sin(yön)'dür (decoder'ın kendi eğitim hedefi; algılayıcının yönünden hesaplanır, konnektomdan DEĞİL). Ok turuncu = beyin, mavi = yedek kural; CSV sütunları `source`, `brain_conf`, `runs_used` (karenin arkasındaki her koşunun girdi_yönü:dönüş değeri).
- Her kuralın nedeni (canlı CSV'ler): `webcam_phototaxis_20261210_111255.csv` (yalnızca güven testi): beynin emin olduğu ama işaretinin yanlış olduğu 11 kare, hepsi abs(yön) < 5° ve ışık merkezden geçerken (5° içinde hedef en çok 0.087, 5 koşu ortalamasının bir standart hatasının altında) -> merkez kapısı. `..._111833.csv` (+ merkez kapısı): -7.4 / -9.2°'de 2 yanlış kare, çünkü pencerede hâlâ geçişten önceki koşular vardı -> aynı-taraf filtresi. İki CSV yeniden puanlandığında: 0 yanlış kare, beyin payı %45 -> %44 (10°'lik kapı da orada 0 verdi ama gecikmeyi gidermek yerine gizler; 3.0 güven eşiği beyin payını %27'ye düşürdü).

**Son Demo 5** (`outputs/demo_for_advisor/05_webcam_phototaxis/demo.mp4`; log `demo_log.csv` = `outputs/webcam_phototaxis_20261210_112204.csv`; iPhone, 15 s, 334 kare, 302'sinde yön var, -21.7..+26.5°):

| abs(yön) | 0-5° | 5-10 | 10-15 | 15-20 | 20+ | hepsi |
|---|---|---|---|---|---|---|
| kare | 44 | 34 | 44 | 77 | 103 | 302 |
| gösterilen dönüş, işaret doğru | %100 | %100 | %100 | %100 | %100 | %100 |
| kontrol beyinde | %0 (kapı) | %32 | %68 | %81 | %83 | %62.6 |

İşaret değişimi: 5, ışığın 5 merkez geçişine eşit. Aynı kayıtta tek beyin koşuları (yalnızca beyin, ortalamasız): 10°'nin altında %83, 10-20°'de %78, 20°'nin ötesinde %97 işaret doğru. HOLD ve NONE klibin sonunda çalışıyor (10 HOLD kare, sonra 32 NONE).

**Sentetik kontrol:** `scripts/test_light_phototaxis.py`: -33..33° arasında her 1°'de bir nokta; algılayıcı yönü tam bulur; 3 beyin koşusunun ortalaması 25-33°'lik her abs(azimut) için doğru işareti verir.

**Sınırlamalar.** (1) Açık döngü: hiçbir şey dönmez; kapalı döngü robot içindir. (2) Konnektom tek başına yaklaşık 20° içinde güvenilmez; yedek kural konnektom değil bir kuraldır ve Demo 5 karelerinin %37'sine karar verir; Demo 5 her gösterildiğinde bu söylenmelidir. (3) Ortalama alma dönüşe yaklaşık 0.5 s gecikme ekler. (4) 0.18 gürültü düzeyi bu GPU'da ölçüldü. (5) 0.9 tabanı tek tür ışıktan geliyor (kamerayı doyuran bir el feneri); soluk, uzak veya renkli bir ışık altında kalabilir. (6) iPhone için hfov 67 varsayılıyor. (7) Demo 1 (`brain_viz.py`, donmuş) eski kolon yolunu ortalamasız kullanır, bu yüzden aynı merkeze yakın gürültüye sahiptir; Demo 2 (donmuş) hâlâ eski 0.05 kapısını kullanır ve dönüşü 0 gösterir (kliplerinde ışık yok). (8) FlyGym 8/8 fototaksi sonucu bu algılayıcıyı değil, render edilen sinek gözlerini kullanır ve yeniden çalıştırılmadı.

## 15. DNa aktivasyon tanısı (10 Ara): 1. Aşamadan sonra DURDURULDU
Betik `scripts/dna_diagnostic.py` (yalnızca okur), rapor `outputs/dna_diagnostic.txt`. Işık +20 ve -20°'de, 30 ısınma + 200 LIF adımı.

**Sonuç: DNa01 / DNa02 zayıf uyarım yüzünden değil, net inhibisyon yüzünden susuyor.**
- Model birimleri: nöron dinlenmenin 7 mV üstünde ateşler; her girdi spike'ı 0.1 x sinaps sayısı (mV) ekler; ateşlemek için ortalama girdi en az 0.35 mV/adım olmalı. "Eşik 1.0" diye bir şey yok.
- Tüm uyarıcı girdiler ateşlese DNa 389-933 mV/adım alırdı, gerekenin 55-130 katı. Gerçekte gelen girdi +20..+67 mV/adım uyarıma karşı -33..-92 inhibisyon (inhibisyon uyarımın 1.5-3 katı), net **-10..-36 mV/adım**.
- Voltajın alt sınırı olmadığı için ortalama v -240..-760 mV'a iniyor. Dört DNa da iki yönde 0 Hz.
- Başlıca aktif inhibitörler: LT51, CB0283 (100-600 Hz), PS059 (yaklaşık 990 Hz, her adımda spike), LAL046 ve AOTU019.
- AOTU019 ateşliyor ve ışığın tarafına ayarlı (440'a karşı 295 Hz), ama DNa02'ye sinapsı inhibitör ve karşı taraflı.
- Uyarıcı girdilerin çoğu sessiz: DNa03, DNae005, LAL018, AOTU025 (0 Hz). DNp09 sessiz; P9 FlyWire etiketlerinde yok.
- Yukarı akış canlı (AOTU019, TuBu 38-42 Hz, PFN 60-73 Hz, R7/R8 570-620 Hz), yani optik lob hatası değil. 500-1000 Hz'lik hızlar ağın doyuma yakın çalıştığını gösteriyor; bu modelin ikinci bir sınırı.

**2. Aşama (tümseği genişletme, DNp09/P9 akımı) neden denenmedi:**
- Girdi tümseği zaten sigma 45° Gauss, tepe değerin %10'unda yaklaşık 193° genişlikte (R7/R8 girdilerinin %56'sı). Planlanan 72 kolonun 10-20'si daha dar olurdu. (`bearing_profile` kamera yolunun yardımcısıydı, beyne hiç ulaşmadı.)
- P9 etiketli değil. DNp09 -> DNa02 31 ve 42 sinaps: 10-36 mV/adım açığa karşı en fazla 4.2 mV/adım.
- 29 Kasım'da zaten denendi: Test B dönüş DN'lerine doğrudan 10'a kadar akım verdi; DNa01-R 0'da kaldı, diğerleri en fazla 0.09 spike/adım. Test C (v_floor -70 mV artı W yeniden ölçekleme, hile olarak elendi) DNa'yı ateşletti ama 10 dönüş DN'i üzerindeki dekoder yine başarısız oldu (R2 < 0) ve kapalı döngüde dönüş DN'leri tek başına 5 başlangıç açısının 2'sinden yöneltti.
- 3. Aşama (T4/T5 Reichardt) 2. Aşamaya bağlıydı ve denenmedi. Hiçbir demo değiştirilmedi.

**Ridge dekoder neden yine çalışıyor:** 10 dönüş DN'ini (DNa01, DNa02, DNb01, DNb02) çıkarmak 1.305-DN dekoderin R2'sini değiştirmiyor (0.853'e karşı 0.852). Bu modelde yön sinyali diğer inen nöronlara dağılmış.

**Yorum.** Devre kısmen bağlandığı gibi davranıyor: AOTU019 ışığın tarafına tepki veriyor ve karşı DNa02'yi inhibe ediyor. Akım tabanlı LIF'te inhibisyonun ters dönme potansiyeli yok, bu yüzden voltajı sınırsız düşürüp uyarımı bastırıyor. En olası neden bu sinaps modeli. Bölüm 4.4'teki (MDN) gibi, verimiz gerçek bağlantıların da burada inhibisyonu kayırdığı ihtimalini dışlamıyor ve AOTU019 -> DNa02'nin gerçek sineklerde nasıl çalıştığını kontrol etmedik.

**Gelecek çalışma.** İnhibitör ters dönme potansiyelli iletkenlik tabanlı sinapslar (örneğin E_Cl yaklaşık -70 mV): voltaj E_Cl'ye yaklaştıkça inhibisyon zayıflar, böylece uyarım kazanabilir. Basit bir voltaj tabanı yetmez (net girdi negatif kalır). Bu, LIF entegrasyonunu yeniden yazmak ve dekoder, fototaksi ve looming hatlarını yeniden çalıştırmak demek; hızlı bir düzeltme değil.

**Sunum için tek cümle:** "Modelimizde DNa01/02 bol uyarım alıyor ama inhibisyon 1.5-3 kat daha güçlü; sinapslar akım tabanlı olduğu için inhibisyonun tabanı yok ve onları eşiğin yüzlerce mV altına itiyor. Yön sinyali dekoderin okuduğu diğer inen nöronlara dağılmış. Sıradaki adım iletkenlik tabanlı sinapslar."
