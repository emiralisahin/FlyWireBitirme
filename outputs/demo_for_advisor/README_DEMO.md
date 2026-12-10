# Demo package: connectome-driven fly with a looming (freeze) reflex  /  Demo paketi

**English** first, **Türkçe** below. Project overview: `../../README.md` (status, findings, limitations); status notes: `../../PROJECT_STATE.md` (English), `../../PROJECT_STATE_tr.md` (Turkish).

---

## English

**The system in one paragraph.** A FlyWire connectome LIF brain steers a fly toward a light (phototaxis). A separate front-end watches the photoreceptor image for *looming* (an object expanding toward the fly) and freezes the fly when it detects it. The front-end uses *radial opponency* (both flanks of an object must move outward, so a sideways-moving object does not count) and a *hybrid-B trigger*: it detects on a cumulative (LPLC2-like) channel, releases on a rate (LC4-like) channel, and re-triggers if the expansion continues. The connectome itself only passes looming through with a delay (see the README), which is why the reflex is explicit.

| demo | folder | what it shows | what to look for |
|---|---|---|---|
| 1. Synthetic brain visualizer | `01_synthetic/` | the brain's activity on synthetic scenes (the fly does not move); 4 panels: camera, retinotopic activity, brain output (turn, cumulative and rate looming channels, freeze, DNp01), decision (turn arrows, speed, FREEZE/GO) | **01a looming:** the cumulative (solid orange) and rate (dashed) lines rise, **FREEZE** appears, DNp01 fires, the turn is suppressed. **01b phototaxis:** the turn command follows the light's side (left light = left arrows); the looming lines stay below the threshold line; no freeze. **01c static:** nothing happens (cruise). |
| 2. Real video replay | `02_real_video/` | iPhone clips (fixed black paper, moving camera) through the same front-end: input frame, retinotopic activity (azimuth x last 3 s: an approaching object draws a "V" of two expanding edges), response (freeze state, both channels against their threshold ticks, history) | **02a looming (B_med_1):** FREEZE starts at about 2.0 s, 0.7 s after the approach begins (4 freeze episodes, 3.2 s in total). **02b lateral (H_clean_v2) and 02c static (C):** no freeze, the channels stay below the ticks. |
| 3. FlyGym physics | `03_flygym/` | the real simulated fly (FlyGym/MuJoCo), top and side view, with a virtual looming disc drawn as a red cylinder; the first 1.5 s are in x0.33 slow motion | **03a (`03a_loom_jump.mp4`, primary):** the fly freezes for 100 ms at about 0.25 s (it varies slightly between renders), then dashes away from the disc (stable dash: 0.15 m/s, 15 deg, no rotation; a physics shortcut, not a muscle model; FlyGym has no flight) with a tracking camera; min clearance +2.21, no collision; phototaxis then resumes and the fly stops 0.69 from the light. The earlier freeze-only clip is `03a_loom_freeze_only.mp4` (min clearance +0.37, fly then resumes). **03b:** the fly turns toward the yellow light, walks, stops 0.67 from it, never freezes. **03c control (no freeze):** **COLLISION** at about 0.47 s (min clearance -0.93). |
| 4. Live webcam looming | `04_webcam_looming/` (`wave_slowmo_191352_trimmed.mp4`) | a synthetic textured black disc composited on the live iPhone feed; the brain map opens as a second window | one approach gives one FREEZE -> JUMP -> normal -> SAFE sequence; the disc is synthetic, not a real object (README section 9, item 9) |
| 5. Live camera phototaxis | `05_webcam_phototaxis/` (`demo.mp4`, 15 s; log `demo_log.csv`) | the iPhone feed with a flashlight swept left and right: green circle = detected light, line from the bottom centre = its bearing; right panel: the turn command arrow, its source (orange = connectome, blue = bearing-rule fallback), the brain's own average and confidence | the arrow points toward the light's side on every frame and flips only when the light crosses the centre (5 crossings, 5 flips); orange on 62.6% of frames, blue near the centre and when the brain is undecided. Open loop: the arrow is a command, nothing turns |

Numbers in the clips: 03c reproduces the control of the 10-trial collision test (`scripts/collision_test.py`: control 9/10 collisions; freeze-only hybrid B 0/10, freeze + stable dash 0/10, mean clearance +1.63, README section on the escape reflex); 03a is one single run of the dash escape.

### Brain map (all demos)

All demos now show a 2.5D brain map (rightmost column / panel; demo 4 opens it as a second window "Brain Map"). LC4 = purple rings, LPLC2 = magenta dots, DNp01 = red. The map shows the escape state (FREEZE -> JUMP -> RECOVER -> SAFE). One dot = one neuron (cell-body position from FlyWire). The glow of LC4 / LPLC2 is the front-end's rate / cumulative signal, DNp01 is a LIF readout; the jump itself is shown as an intent. In demo 4 the DNp01 bar stays low because the webcam signal is only 1.2-1.9x its threshold (the synthetic clips reach about 20,000x).

### Known limitations (please read)
- **Latency.** The hybrid-B trigger detects about 190 ms later than the original trigger (217 ms against 27 ms in the collision test), so the clearance is smaller (+0.61 against +1.52 on average). The trade-off is that it separates an approach from sideways motion on real footage (5.84x on the cumulative channel against 0.77x for the original front-end), which the original cannot. Accepted for now; to be revisited on the robot.
- **Real-world evidence is preliminary:** one phone, one session, three approach takes of slow-to-medium speed, no moving-light clip on the phone, no slow or fast approaches; thresholds are per camera and lighting.
- **Demo 2 thresholds** are calibrated on the clips C and H_clean_v2, so those two are clean *by construction*; B_med_1 is the actual test.
- **Demo 2 phototaxis is idle** (the turn shows 0): these clips contain no light source, and demo 2 is frozen with the old light detector (a column 0.05 brighter than the background), which fires on the wall's own brightness gradient (0.07-0.08 in 96-100% of the frames of C and H_clean_v2). Demo 5 uses the new detector.
- **Demo 5:** the connectome alone is unreliable within about 20 deg of the light (each brain run is noisy), so the arrow shows the averaged brain output only when it is decided and the light is at least 5 deg off-centre; otherwise it shows a bearing rule (-sin(bearing), blue), which is not the connectome. The averaging adds about 0.5 s of lag. The floor (0.9) was set with a flashlight; a dim light may not be detected.
- **Demo 3:** the looming disc is *virtual* (drawn, not a physical object); "collision" means a negative clearance from the thorax centre (the body is not modelled beyond it) and the fly is not physically blocked. The scenario is the verified one (fly at rest, disc at (5.5, +1.5)), clean scene only.
- **Demo 1:** DNp01 reads out the front-end's signal through the connectome (gain chosen so it starts firing at the freeze threshold); it saturates at the LIF maximum (1000 Hz = one spike per 1 ms step). The freeze itself comes from the front-end.
- DNp01 -> MDN (backward walking) is absent, and the loom -> MDN path via PVLP141 is silent in the LIF model (README, section 3.3).

### Reproduce
```
python scripts/brain_viz.py --record --seconds 8 --modes BLS --names B=01a_looming,L=01b_phototaxis,S=01c_static --card-seconds 1.5 --out outputs/demo_for_advisor/01_synthetic   # about 2 min
python scripts/make_demo_video.py                                                  # demo 2, about 1 min (needs outputs/camera_real/raw_paper_phone/*.mp4, see scripts/convert_phone.py)
python scripts/make_flygym_demo.py --clips loom,phototaxis,control --seconds 10    # demo 3, about 5-11 min per clip (physics + brain); rendering itself is about 2 ms per frame
python scripts/collision_test.py --trials 5 --cases control,freeze,hybrid_b        # the 10-trial test behind demo 3
```
Demo 5: `PYTHONPATH=. python scripts/webcam_phototaxis.py --cam 1 --record outputs/demo_for_advisor/05_webcam_phototaxis/demo.mp4` (needs a camera and a flashlight; detector only: `scripts/live_light.py --cam 1`).
Interactive version of demo 1: `python scripts/brain_viz.py` (keys L light, B looming, S static, Space pause, Q quit).

---

## Türkçe

**Sistem kısaca.** FlyWire konnektom LIF beyni sineği ışığa doğru yönlendirir (fototaksi). Ayrı bir ön-uç (front-end) fotoreseptör görüntüsünde *looming*'i (sineğe doğru genişleyen nesne) izler ve algılarsa sineği dondurur. Ön-uç *radial opponency* kullanır (bir nesnenin iki kenarı da dışa doğru hareket etmeli; yana kayan nesne sayılmaz) ve *hibrit-B tetikleyici*: kümülatif (LPLC2-benzeri) kanalla tespit eder, hız (LC4-benzeri) kanalıyla bırakır, genişleme sürerse yeniden tetikler. Konnektomun kendisi looming'i yalnızca gecikmeyle iletiyor (ana README), bu yüzden refleks açıkça (explicit) uygulanıyor.

| demo | klasör | ne gösteriyor | nelere bakılmalı |
|---|---|---|---|
| 1. Sentetik beyin görselleştirici | `01_synthetic/` | sentetik sahnelerde beynin etkinliği (sinek hareket etmez); 4 panel: kamera, retinotopik etkinlik, beyin çıkışı (dönüş, kümülatif ve hız looming kanalları, freeze, DNp01), karar (dönüş okları, hız, FREEZE/GO) | **01a looming:** kümülatif (düz turuncu) ve hız (kesikli) çizgileri yükselir, **FREEZE** belirir, DNp01 ateşler, dönüş bastırılır. **01b fototaksi:** dönüş komutu ışığın tarafını izler (sol ışık = sol oklar); looming çizgileri eşiğin altında kalır; freeze yok. **01c statik:** hiçbir şey olmaz. |
| 2. Gerçek video | `02_real_video/` | iPhone klipleri (sabit siyah kağıt, hareketli kamera) aynı ön-uçtan geçer: girdi karesi, retinotopik etkinlik (azimut x son 3 sn: yaklaşan nesne iki genişleyen kenardan "V" çizer), yanıt (freeze durumu, iki kanal ve eşik çentikleri, geçmiş) | **02a looming (B_med_1):** FREEZE yaklaşma başladıktan 0.7 sn sonra, yaklaşık 2.0 sn'de başlar (4 freeze, toplam 3.2 sn). **02b yanal (H_clean_v2) ve 02c statik (C):** freeze yok, kanallar çentiklerin altında. |
| 3. FlyGym fizik | `03_flygym/` | gerçek simüle sinek (FlyGym/MuJoCo), üstten ve yandan görünüm; sanal looming diski kırmızı silindir olarak çizilir; ilk 1.5 sn x0.33 yavaş çekim | **03a (`03a_loom_jump.mp4`, ana klip):** sinek yaklaşık 0.25 sn'de (renderlar arasında biraz değişir) 100 ms donar, sonra diskten uzağa atılır (kararlı atılma: 0.15 m/s, 15°, dönüşsüz; fizik kestirmesi, kas modeli değil; FlyGym'de uçuş yok), kamera sineği izler; min. mesafe +2.21, çarpışma yok; sonra fototaksi devam eder ve sinek ışığa 0.69 kala durur. Önceki sadece-freeze klip `03a_loom_freeze_only.mp4` (min. mesafe +0.37, sinek sonra devam eder). **03b:** sinek sarı ışığa döner, yürür, ışığa 0.67 kala durur, hiç donmaz. **03c kontrol (freeze yok):** yaklaşık 0.47 sn'de **COLLISION** (min. mesafe -0.93). |
| 4. Canlı webcam looming | `04_webcam_looming/` (`wave_slowmo_191352_trimmed.mp4`) | canlı iPhone görüntüsü üzerine bindirilmiş sentetik dokulu siyah disk; beyin haritası ikinci pencerede açılır | tek yaklaşma tek bir FREEZE -> JUMP -> normal -> SAFE dizisi verir; disk sentetiktir, gerçek nesne değil (README bölüm 9, madde 9) |
| 5. Canlı kamerada fototaksi | `05_webcam_phototaxis/` (`demo.mp4`, 15 s; log `demo_log.csv`) | sağa sola gezdirilen el feneriyle iPhone görüntüsü: yeşil daire = algılanan ışık, alt ortadan çizgi = yönü; sağ panel: dönüş komutu oku, kaynağı (turuncu = konnektom, mavi = yön-kuralı yedeği), beynin kendi ortalaması ve güveni | ok her karede ışığın tarafını gösterir ve yalnızca ışık merkezden geçtiğinde yön değiştirir (5 geçiş, 5 değişim); karelerin %62.6'sında turuncu, merkeze yakın ve beyin kararsızken mavi. Açık döngü: ok bir komuttur, hiçbir şey dönmez |

03c, 10 denemelik çarpışma testinin kontrolünü yeniden üretir (`scripts/collision_test.py`: kontrol 9/10 çarpışma; sadece-freeze hibrit B 0/10, freeze + kararlı atılma 0/10, ort. clearance +1.63); 03a atılma kaçışının tek bir koşusudur.

### Beyin haritası (tüm demolar)

Tüm demolar artık 2.5B bir beyin haritası gösterir (en sağdaki sütun / panel; demo 4 onu ikinci pencere "Brain Map" olarak açar). LC4 = mor halkalar, LPLC2 = magenta noktalar, DNp01 = kırmızı. Harita kaçış durumunu gösterir (FREEZE -> JUMP -> RECOVER -> SAFE). Bir nokta = bir nöron (FlyWire hücre gövdesi konumu). LC4 / LPLC2 parlaması ön-ucun hız / kümülatif sinyalidir, DNp01 bir LIF okumasıdır; atılmanın kendisi bir niyet olarak gösterilir. Demo 4'te DNp01 çubuğu düşük kalır, çünkü webcam sinyali eşiğinin yalnızca 1.2-1.9 katıdır (sentetik klipler yaklaşık 20.000 katına çıkar).

### Bilinen sınırlamalar
- **Gecikme.** Hibrit-B, eski tetikleyiciden yaklaşık 190 ms geç tespit eder (çarpışma testinde 217 ms, eskisi 27 ms); bu yüzden ortalama mesafe daha küçük (+0.61, eskisi +1.52). Karşılığında gerçek videoda yaklaşmayı yanal hareketten ayırır (kümülatif kanal 5.84x, eski ön-uç 0.77x). Şimdilik kabul edildi; robotta yeniden bakılacak.
- **Gerçek-dünya kanıtı ön kanıttır:** tek telefon, tek seans, yavaş-orta hızda üç yaklaşma, telefonda hareketli ışık klibi yok, yavaş/hızlı yaklaşma yok; eşikler kamera ve ışığa göre ayarlanır.
- **Demo 2 eşikleri** C ve H_clean_v2 kliplerinde kalibre edildi; bu ikisi *tasarım gereği* temizdir, asıl test B_med_1'dir.
- **Demo 2'de fototaksi pasif** (dönüş 0): bu kliplerde ışık kaynağı yok ve beynin ışık algılayıcısı (arka plandan 0.05 parlak bir kolon) duvarın kendi parlaklık gradyanında tetikleniyor (C ve H_clean_v2 karelerinin %96-100'ünde 0.07-0.08). Demo 2 eski algılayıcıyla dondurulmuştur; Demo 5 yeni algılayıcıyı kullanır.
- **Demo 5:** konnektom tek başına ışığa yaklaşık 20° içinde güvenilmez (her beyin koşusu gürültülü); bu yüzden ok, ortalaması alınmış beyin çıkışını yalnızca kararlıysa ve ışık merkezden en az 5° uzaktaysa gösterir; aksi halde konnektom olmayan bir yön kuralını (-sin(yön), mavi) gösterir. Ortalama alma yaklaşık 0.5 s gecikme ekler. Taban (0.9) el feneriyle ayarlandı; soluk bir ışık algılanmayabilir.
- **Demo 3:** looming diski *sanaldır* (çizilir, fiziksel nesne değil); "collision" toraks merkezinden negatif mesafe demektir ve sinek fiziksel olarak engellenmez. Senaryo doğrulanmış olandır (sinek duruyor, disk (5.5, +1.5)), yalnızca temiz sahne.
- **Demo 1:** DNp01, ön-ucun sinyalini konnektom üzerinden okur (kazanç, freeze eşiğinde ateşlemeye başlayacak şekilde seçildi); LIF maksimumunda doyar (1000 Hz). Freeze'in kendisi ön-uçtan gelir.
- DNp01 -> MDN (geri yürüme) yok; PVLP141 üzerinden loom -> MDN yolu LIF modelinde sessiz (README, bölüm 3.3).

### Yeniden üretme
Yukarıdaki İngilizce "Reproduce" bölümündeki komutlar aynen geçerlidir.
