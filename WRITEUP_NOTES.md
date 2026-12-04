# Datavidia 11.0 Task-4 ("Foto-foto Aufar") — Hipotesis Kelas & Desain Pipeline

## 1. Hipotesis Identitas 4 Kelas Anonim (Hasil EDA Visual & Statistik)

Berdasarkan inspeksi overlay mask pada `train/annotation.csv` (302 gambar, 14.639 segmen) dan statistik luas/jumlah segmen per gambar:

| ID | Nama | Jenis | Kemunculan di Train | Segmen/Img (Med / Max) | Median Luas (% Img) | **Hipotesis Identitas Kelas** |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **Alfa** | Stuff | `299/302` (`99.0%`) | `1` / `1` | `37.97%` | **Permukaan Struktur Ruangan (Dinding, Lantai/Karpet, Plafon/Langit-langit)** — selalu digabung menjadi 1 segmen *stuff* latar ruangan. |
| **2** | **Beta** | Thing | `297/302` (`98.3%`) | `20` / `388` | `0.15%` | **Furnitur / Perabotan Ruang** (kursi, meja belajar, meja komputer, sofa, bangku, stool) — kelas *thing* paling padat hingga 388 objek dalam satu ruang kuliah/auditorium. |
| **3** | **Gama** | Thing | `230/302` (`76.2%`) | `2` / `31` | `0.52%` | **Bukaan & Akses Ruangan** (jendela/panel kaca dan pintu) — paling jarang muncul (absen di `23.8%` gambar). |
| **4** | **Delta** | Thing | `277/302` (`91.7%`) | `11` / `127` | `0.07%` | **Peralatan Elektronik, Pencahayaan & Pengajaran** (lampu plafon, proyektor, monitor/TV, papan tulis/layar) — ukuran objek paling kecil (`median 0.07%` luas gambar). |

---

## 2. Temuan Kritis EDA: Domain Shift Ekstrem pada Data Test

Inspeksi visual terhadap `dataset/test/images/*.png` mengungkap penyebab utama mengapa model segmentasi standar anjlok di Leaderboard (**Public 30% / Private 70%**):
1. **Rotasi 180° / Terbalik vertikal** (*upside-down classrooms*, contoh: `test_03e25d...`).
2. **Grid 2x2 Mosaic** (4 ruangan berbeda digabung dalam 1 gambar `1024x1024`, contoh: `test_051008...`).
3. **Heavy Motion Blur & Defocus** (kamera goyang kuat, contoh: `test_0489b4...`, `test_08ce95...`).
4. **Heavy RGB Gaussian / Salt-and-Pepper Noise + Color Cast ekstrem** (tint hijau/biru/cyan dan pencahayaan sangat gelap, contoh: `test_0251b3...`, `test_04602e...`).
5. **Grayscale** (foto hitam-putih buram, contoh: `test_08ce95...`).
6. **Duplikasi Ruangan di Train**: Beberapa foto latih diambil dari ruangan yang sama dengan sudut berbeda (mis. lab komputer yang sama), berpotensi menimbulkan *CV leakage* jika memakai split acak biasa.

---

## 3. Implikasi ke Desain Model & Strategi Anti-Overfitting (100% Pure-Vision)

1. **Pemilihan Model Pretrained Pure-Vision (Tanpa CLIP/SAM/Prompt/VLM)**:
   * **Family A**: `facebook/mask2former-swin-large-ade-panoptic` (Swin-Large pretrained di **ADE20K-Panoptic** — domain ruang indoor dengan kelas `wall, floor, ceiling, chair, desk, table, sofa, window, door, light, lamp, monitor, screen, board` yang cocok 1:1 dengan 4 super-kelas kompetisi).
   * **Family B**: `facebook/mask2former-swin-large-coco-panoptic` (pretraining COCO untuk keragaman batas *instance* pada objek padat).
   * **Ekspansi Query `100 → 200`**: Karena `8.9%` gambar memiliki `>100` segmen (hingga `408` segmen), jumlah query decoder Mask2Former diperluas ke `200` dengan inisialisasi terstruktur dari query pretrained.
2. **Augmentasi Spesifik Korupsi Test (Anti-Overfitting)**:
   * **2x2 Mosaic (p=0.22)** + **VerticalFlip / Rotasi 180° (p=0.26)** + **Large-Scale Jittering (`0.65–1.45x`)**.
   * **Motion Blur (kernel 7–27)** + **Heavy RGB/Salt-Pepper Noise (σ 18–68)** + **Color Cast / Low-Light Gamma / Grayscale** (tetap menjaga `20%` gambar bersih).
   * **Backbone LR `0.1x`** + **AdamW `wd=0.05`** + **EMA (`decay=0.995`)** agar Swin-Large tidak overfit pada 302 gambar latih.
3. **Leak-Free 5-Fold Room-Clustered CV + Dual-CV PQ**:
   * Clustering *dHash + HSV Histogram* memastikan foto dari ruangan yang sama selalu berada di fold yang sama.
   * Pemilihan checkpoint & tuning threshold menggunakan **Dual-CV**: `0.75 * Val-Corrupted PQ + 0.25 * Val-Clean PQ`.
4. **Weighted Panoptic Mask Fusion + OOF Per-Class Thresholding**:
   * Untuk *Stuff* (`Alfa`): rata-rata peta probabilitas piksel lintas model & TTA.
   * Untuk *Things* (`Beta, Gama, Delta`): klasterisasi IoU ≥ 0.50 & rata-rata mask berbobot skor (otomatis menekan *false positive* yang merusak PQ per-gambar, terutama pada kelas jarang `Gama`).
5. **Stage-2 High-Confidence Pseudo-Labeling (Diizinkan di Aturan Task 4)**:
   * Menggunakan ensemble 5-fold Stage-1 untuk memberi pseudo-label berkeyakinan tinggi pada 401 gambar test terkorupsi → melatih ulang pada `302 train + 401 test pseudo-labeled` (`703` gambar) agar model beradaptasi langsung ke distribusi korup data test tanpa menambah data eksternal.
