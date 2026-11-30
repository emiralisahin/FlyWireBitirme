# FlyWire Connectome + FlyGym Projesi — Durum Özeti

## Proje Amacı
FlyWire connectome + LIF beynini FlyGym sineğine bağlayarak otonom davranış 
geliştirmek: fototaksi (ışığa gitme) + looming (üzerine gelen nesneden kaçma).

## Mevcut Durum (Özet)
- Fototaksi: ✅ Çalışıyor (beyin + W matrisi, sim.py dokunulmamış)
- Looming (hibrit): ✅ TAMAMLANDI, BÖLÜM KAPANDI (radial-opponency front-end + hibrit-B tetikleyici → freeze; beyin fototaksi için).
  Eski front-end (50 ms) trigger='freeze' ile karşılaştırma için duruyor.
- Radial opponency (sentetik): ✅ ratio 2.95-7.91 (ortalama 4.88; eski front-end 1.66)
- Radial opponency (gerçek, iPhone 17, temiz baseline): ✅ Destekleniyor, ön kanıt (B_med/H: radial 3.18×, kümülatif kanal 5.84×; eski front-end 0.77×)
- Simülatör çarpışma testi: hibrit B 0/10 çarpışma (kontrol 9/10), clearance +0.61, ilk freeze 217 ms
- Bilinen sınırlama (kabul edildi): gecikme. Hibrit B tespiti eski tetikleyiciden ~190 ms geç (217 ms vs 27 ms), clearance +0.61 vs +1.52
- README.md: tam doküman olarak yeniden yazıldı (eski sürüm docs/README_latest_experiments_before_restore.md)
- Gerçek robot: ❌ Henüz yok (SIRADAKİ: mecanum araba entegrasyonu)

## Dosya Yapısı
- sim.py: Fototaksi (dokunulmamış, korunuyor)
- flysim/looming.py: Front-end + 50ms avg + threshold + kalibrasyon
- flysim/sim_hybrid.py: run_hybrid() — arbitration (freeze > phototaxis)
- flysim/looming_radial.py: RadialLoomingFrontEnd (radial opponency; kanallar: rate/cum; opsiyonlar: median, coherence, tau override)
- scripts/brain_viz.py: fizik-siz 4 panelli beyin görselleştirici (canlı pencere + GIF/MP4 kayıt, outputs/brain_viz/)
- flysim/camera_replay.py: Kamera replay testi (offline video)
- scripts/record_paper.py: Kağıt kayıt script'i (H_clean, B_slow/med/fast)
- scripts/record_bh.py: B/H kayıt script'i
- scripts/record_clips.py: Genel klip kayıt script'i
- README.md: Bilimsel bulgular + sınırlamalar + real-world validation
- outputs/camera_real/: Tüm deneysel çıktılar (CSV, plot, video)

## Bilimsel Bulgular (README'de detaylı)

### 1. Pass-Through Bulgusu (Kesin)
- LIF connectome looming için gecikmeli pass-through
- Clean senaryo: DNp01 = Timer 65ms (p=0.71), 0/10 çarpışma
- Dirty senaryo: DNp01 daha kötü (noise amplify, 270 Hz no-disc)
- NMDA 16 setting: hepsi başarısız (saturation, 269-360 Hz)
- Literatürle uyumlu: Lappalainen et al. 2024, Shiu et al. 2024
  (ama alıntılar doğrulanmadı, README'de yok)

### 2. T4/T5 W Matrisinde Var Ama...
- 6243 T4, 6002 T5 nöron
- R1-6 → T4/T5 (3 hop), T4/T5 → LPLC2 (14k-22k sinaps)
- Ama uniform LIF'te direction-selective delay yok
- Strategy B (saf connectome) anatomik olarak mümkün ama başarısız beklenir

### 3. MDN (Geri Yürüme): DNp01'den bağlantı yok, ama looming yolu PVLP141 üzerinden var
- DNp01 → MDN: 0 (1-hop ve 2-hop). DNp02, DNp04, DNp11 → MDN de 0 (doğrudan).
- AMA LC4/LPLC2 → PVLP141 → MDN anatomik olarak var (yol ağırlığı 66.9k = iki sinaps sayısının çarpımlarının toplamı,
  sinaps sayısı değil; LC4 60.6k + LPLC2 6.3k; hepsi eksitatör; 314 LC nöronunun 101'i PVLP141'e bağlı).
- LIF modelinde fonksiyonel DEĞİL: LC4/LPLC2 sürülünce PVLP141 605-985 Hz ateşlerken MDN 0-38 Hz'de kalıyor.
  Neden (ölçüldü): PVLP141, MDN'nin eksitatör girdisinin yalnızca %1.6'sı (7447 / 183 nöron), 105 nöron -4777 inhibisyon
  veriyor; PVLP141 doğrudan 510-1000 Hz'e sürülse bile MDN yalnızca 1-85 Hz (monoton değil).
- Sonuç: loom→MDN yolu anatomik olarak mevcut ama modelimizde fonksiyonel olarak sessiz. Önceki "biyolojik doğru" ifadesi
  geri alındı (alıntı da doğrulanmadı).
- Doğru ifade: DNp01→MDN yok; ama loom→MDN yolu PVLP141 üzerinden anatomik olarak var. İkisi de LIF modelinde fonksiyonel değil.
  Sessizliğin nedeni (nokta-nöron LIF sadeleştirmesi mi, gerçek bağlantı gücü mü) bu verilerle ayrılamıyor.
- UYARI: eski satır "MDN tonik ateşleme 84-156 Hz (uyaran yokken)" bu oturumda yeniden üretilemedi: yalnızca tonik görsel
  girdiyle MDN 0 Hz. Hangi koşulda ölçüldüğü belirsiz; kullanmadan önce kontrol et.
- Freeze kararı modele özgü: LIF'te geri yürüme sürücüsü yok (MDN sessiz); gerçek sinekte yol anatomik olarak var.
- Kaynak: outputs/related_work/exp_mdn*.py, .txt

### 4. Radial Opponency (Sentetik)
- Ratio 4.85-7.91 (10-40°/s, dark ve faint contrast)
- Algoritma: her iki tarafta dışa akış (min(max(L,0), max(R,0)))
- Daha ince merkez aralığı (10°)

### 5. Radial Opponency (Gerçek, iPhone 17)
- Setup: siyah kağıt duvara bantlı, telefon kitap üzerinde kameraya doğru it
- H_clean_v2: temiz baseline (14% dark-area, 1.13× height, 0 edge contact)
- B_med: 3.18× (radial), 3.25× (radial+norm) H'ye göre
- C: 0 false freeze
- Old front-end: 0.77× (ayırt edemiyor)
- Sınırlama: 3 take, 1 seans, slow-to-medium hız, A kaydedilmedi

### 6. LC4/LPLC2 ayrımı ve 120 ms (outputs/related_work/)
- Kümülatif kanal (LPLC2-benzeri, sızdıran integral tau 500 ms): B_med/H = 5.84× (en kötü take 3.12×); hız kanalı (LC4-benzeri) 3.18× (2.15×);
  birleşik 0.2·size + 0.35·velocity: 4.02× (2.44×). Webcam B_avg/A: kümülatif 4.88×, hız 4.55×.
- 120 ms ortalama (yalnızca hız kanalını etkiler; kümülatif ham ifade üzerinden entegre eder): hız kanalı 4.38× (webcam B/A 3.86×).
  Kümülatifi 120 ms ortalamadan beslemek: telefonda 6.16×, webcam'de 4.45× → net fark yok (n=3 gürültüsü içinde).
- Median ve coherence gate (>%70): reddedildi (1-D kolonlarda ~3 aktif kolon, kuantizasyon; statik sahne gerçek yaklaşımla aynı oran 0.63 vs 0.67).
- Çarpışma testi (sim, doğrulanmış senaryo, scripts/collision_test.py, outputs/hybrid_b/, 5 deneme/taraf): kontrol 9/10 çarpışma (R tarafı sınırda);
  eski freeze 0/10, clearance +1.52, ilk freeze 27 ms; hibrit B 0/10, clearance +0.61 (en kötü +0.37), ilk freeze 217 ms, freeze 0.68 s, 0.90 s'de bırakır;
  rate 0/10 (+1.15, 114 ms); kümülatif 0/10 (+0.58, 0.98 s ve koşu sonunda hâlâ donuk). Hibrit B eski freeze'den DAHA İYİ clearance vermiyor
  (radial kanallar küçük/uzak diske zayıf yanıt verir). Eşikler: eşit yanlış-pozitif marjı (rate 0.028, cum 0.0113). Yalnızca temiz sahne.
- Dikkat: kümülatif kanalla freeze daha uzun sürer (sentetik diskte 2.7 s, hız kanalı 1.6 s; gerçek take'te en uzun 3.8 s, hız 2.0 s).
- Hibrit tetikleyici (flysim/looming_radial.py: HybridFreezeTrigger; outputs/related_work/exp_hybrid.py): tespit kümülatif kanalla, bırakma hız kanalıyla.
  A (birebir): freeze'i kısaltır ama korumasız genişleme bırakır (B_med_3'te toplam 0.5 s freeze, 1.8 s korumasız).
  B (bırakmadan sonra hız kanalı onaylarsa yeniden tetikle): korumasız genişleme 0.0 s, en uzun freeze 2.0 s (hız kanalı gibi),
  ilk tespit kümülatif gibi erken (B_med_2: 4.8 s, hız 6.0 s), ayrım değişmez (5.84× / 4.88×). KABUL EDİLDİ: B. sim_hybrid.py (trigger='hybrid_b', varsayılan) ve brain_viz.py (--trigger hybrid_b, varsayılan) içine bağlandı.
- Webcam/telefon notu: A yalnızca webcam'de var; telefonda A kaydedilmedi.

## Kamera Replay Sonuçları
- Sentetik: statik 0 FP, looming 0/1, fototaksi %81
- Gerçek webcam: C ve A temiz, B (flashlight yaklaşımı) başarısız
- Gerçek telefon: C, H_clean_v2, B_med ×3 temiz (yukarıda)

## Hibrit Model (Ana Pipeline)
- Looming: Direct front-end M_L + M_R, 50ms leaky avg, threshold → freeze
- Freeze: speed=0, phototaxis iptal
- Phototaxis: beyin (W matrisi + ridge decoder)
- Threshold: per-condition kalibrasyon gerekli (bilinen sınırlama)
- Motion-inclusive eşik (8.78e-4): hareketli ışık false positive çözüldü
- scripts/brain_viz.py varsayılanı: radial front-end + kümülatif kanal ile freeze + 120 ms hız kanalı (--frontend old veya --trigger rate ile eski davranış);
  sim_hybrid.run_hybrid(trigger=...): 'hybrid_b' (varsayılan), 'cumulative', 'rate', 'freeze' (eski davranış, aynen korunur); brain_viz --trigger hybrid_b|cum|rate

## Önemli Kararlar
- Pass-through bulgusu kabul edildi, hibrit model uygulandı
- Strategy B (saf T4/T5) future work olarak belgelendi
- Alıntılar README'ye eklenmedi (doğrulanmadı)
- Threshold per-condition kalibrasyon bilinen sınırlama
- Motion-inclusive eşik adopt edildi (statik + hareket baseline)
- Hibrit B varsayılan tetikleyici (sim_hybrid.run_hybrid ve brain_viz); rate-crossing tespiti ŞİMDİLİK eklenmedi (gecikme/ayrım takası), robot entegrasyonunda gecikme sorun olursa tekrar bakılacak
- Takas: hibrit B yaklaşmayı yanal hareketten ayırır (gerçek veride B/H 5.84×) ama geç tespit eder; eski freeze hızlı ama ayıramaz (0.77×)
- Gecikmenin nedeni (ölçüldü): radial kanallar küçük/uzak diske zayıf yanıt verir (t=0.1 s'de rate 0.019 vs eski sinyal 0.36 → o anda ~19× zayıf; tepe noktasında 0.54 vs 1.49 → ~2.8×)
- Looming bölümü kapatıldı

## Sıradaki Adımlar (Yol Haritası)
0. Looming bölümü: TAMAMLANDI (hibrit B, çarpışma testi 0/10; gecikme sınırlaması belgelendi). README tam doküman olarak yeniden yazıldı.
1. SIRADAKİ: Robot entegrasyonu (mecanum araba): canlı kamera → radial front-end + hibrit-B tetikleyici; gecikme (217 ms) ve eşik kalibrasyonu (kamera/ışık başına) gerçek robotta ölçülecek
2. (Gerekirse) gecikme sorunsa: rate-crossing ile tespit (ayrımdan ödün verir), eşik/ayar taraması
3. (Opsiyonel) A ayrımı + hız testi (telefonda)
4. (Gelecek) Direction-selective delays (saf connectome)

## Teknik Detaylar
- Seed yok (FlyGym reset random), doğal spread 11,100-16,900 step
- iPhone 17: 1× lens, 1080p, HDR (tone-mapped), 60fps → 30fps convert
- ffmpeg: venv_flygym/Lib/site-packages/imageio_ffmpeg/binaries/
- H_clean_v2: 1920×1080 landscape, 89px paper width (H), 117px (C at 60cm)
- Freeze: ~600ms, onset 25ms (clean) / 105ms (dirty)
- Beyin: GPU (CUDA), snapshot başına ~65-70 ms (230 LIF adımı); CPU-only DEĞİL
- Görselleştirici: matplotlib çizimi ~14-18 fps (blit ile); sınır beyin değil çizim (beyin her 3. karede +70 ms)
- Dış kaynak: boat.horse/fly ("Fly Rig Anatomy"): hobi projesi, büyük kısmı AI yazımı, hakem denetimsiz → zayıf destek, atıf değil
- Clean: 0/10 çarpışma, dirty σ=0.2: 1/10 çarpışma, 0 FP