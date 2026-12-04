# Datavidia 2026 — Task 4: Panoptic Segmentation "Foto-foto Aufar"

Kompetisi: `task-4-datavidia` (Kaggle, invite-only/private, slug: task-4-datavidia)

## 1. Cerita / Abstrak
Aufar disuruh mensegmentasi ratusan foto aneh (gambar kampus) satu per satu secara manual — kelamaan dan melelahkan. Tugas ini didelegasikan ke peserta: bangun model Computer Vision yang bisa belajar pola dari dataset + anotasi, lalu memprediksi segmentasi pada foto-foto baru.

## 2. Task
- **Jenis:** Panoptic Segmentation (gabungan instance + semantic segmentation) pada gambar.
- **4 ID kelas anonim** (nama aslinya SENGAJA disembunyikan — peserta diminta berhipotesis sendiri kelas apa ini dari visual):

| ID | Nama | Jenis |
|----|------|-------|
| 1 | Alfa | Stuff (area, tidak dipisah per-objek; bagian terpisah dgn ID sama digabung jadi 1 segmen) |
| 2 | Beta | Thing (objek individual; tiap instance = segmen sendiri) |
| 3 | Gama | Thing |
| 4 | Delta | Thing |

- Data: **302 gambar training** + anotasi (`train/annotation.csv`, mask per segmen + `category_id`), **401 gambar test** tanpa anotasi.
- Gambar bervariasi ukuran, pencahayaan, keterlihatan (ada yang samar/buram/tertutup objek lain).
- Aturan tambahan khusus task ini: peserta BOLEH membuat hipotesis soal makna kelas sebenarnya, dan diharapkan menuliskan hipotesis akhir + implikasinya ke desain model di Write-Up.

## 3. Data (lokasi file di Kaggle dataset)
```
dataset/sample_submission.csv
dataset/train/images/*.png        (302 gambar)
dataset/train/annotation.csv       (ground-truth segmen: image_id, category_id, mask RLE, dst — cek kolom asli saat download)
dataset/test/images/*.png          (401 gambar, nama file test_<hash>.png)
```
Ukuran file gambar bervariasi, ada yang s/d 40MB+ (resolusi tinggi) — siapkan resize/tiling kalau VRAM/CPU terbatas.

## 4. Evaluation Metric — Panoptic Quality (PQ)
Per kelas `c`:

```
PQ_c = Σ_{(p,g)∈TP_c} IoU(p,g)  /  ( |TP_c| + 0.5·|FP_c| + 0.5·|FN_c| )
```

- Segmen prediksi `p` dipasangkan ke segmen ground-truth `g` **hanya** jika IoU > 0.5, dan satu segmen hanya boleh dipakai di satu pasangan (matching one-to-one).
- TP = pasangan valid, FP = prediksi tak berpasangan, FN = ground-truth yang tak terdeteksi.
- Skor final = rata-rata `PQ_c` di semua ID kelas yang muncul (baik di ground-truth maupun prediksi). ID yang hanya muncul di prediksi → tetap dihitung FP.
- Kalau ground-truth & prediksi sama-sama kosong untuk 1 gambar → skor 1 untuk gambar itu.
- **Public LB = 30% data test, Private LB (penentu akhir) = 70% data test.** Final score = 0.3×Public + 0.7×Private.

## 5. Format Submission
CSV dengan kolom `image_id, segments`, urutan baris HARUS sama dengan `sample_submission.csv`, dan harus mencakup **semua 401 image_id** test.

- `segments` = JSON array string, tiap elemen: `{"category_id": int, "segmentation": {"size":[h,w], "counts":[...]}}`
- Mask di-encode sebagai **COCO RLE tanpa kompresi**, `counts` dihitung kolom-demi-kolom (column-major / Fortran order), run-length mulai dari piksel LUAR mask (0). Fungsi referensi (encode mask biner → counts):
```python
import numpy as np
def encode_rle(mask: np.ndarray) -> list[int]:
    pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
    counts = []
    previous = 0
    run_length = 0
    for pixel in pixels:
        if pixel == previous:
            run_length += 1
        else:
            counts.append(run_length)
            run_length = 1
            previous = int(pixel)
    counts.append(run_length)
    return counts
```
- Mask dalam satu gambar **tidak boleh tumpang-tindih**, harus seukuran gambar, dan tidak boleh kosong (mask kosong → jangan dimasukkan, cukup exclude dari list). Kalau tidak ada prediksi sama sekali untuk 1 gambar → `segments = []`.

## 6. Aturan Tim & Submission
- 1 tim = 3 peserta, semua dari kampus yang sama, 1 peserta hanya 1 tim.
- **Maks 2 submission/hari**. Dari semua submission, **2 submission terbaik (dipilih tim)** dipakai untuk skor private — skor private = yang TERTINGGI dari dua pilihan itu.
- Quota harian (akun kita saat ini): 3 tersisa hari ini (cek ulang sebelum submit beneran — ini mungkin akun API berbeda dari akun tim lomba resmi).

## 7. Batasan Metode/Model — WAJIB DIPATUHI (non-negotiable)
- Prediksi **wajib dihasilkan model**. Tidak boleh mask manual, hardcode, atau hasil tanpa model.
- **DILARANG TOTAL** di seluruh pipeline (bukan cuma di output akhir):
  - LLM, AutoML, AI generatif dalam bentuk apapun.
  - Model segmentasi berbasis prompt (termasuk SAM, CLIP, atau turunannya lewat distillation).
  - VLM (termasuk GPT-4o, Gemma, dst).
- **Image Foundation Model BOLEH dipakai HANYA jika pure-vision** (input gambar saja, tanpa prompt teks/titik/kotak/mask).
- Data eksternal berlabel DILARANG ditambah ke training. **Pseudolabeling pada data test/unlabeled DIPERBOLEHKAN** untuk task ini (pengecualian khusus task 4), asalkan tidak menambah dataset eksternal.
- Pretrained weights boleh dipakai HANYA jika publicly available — sumber, versi, modifikasi wajib dicantumkan di notebook.
- Tim wajib submit notebook yang: (a) jelasin preprocessing, pengembangan model, training, cara generate prediksi; (b) bisa dijalankan untuk inferensi TANPA re-training; (c) menyertakan bobot/checkpoint (.pt/.pth/.h5/.keras/dst); (d) semua output harus berasal dari kode yang tersimpan di notebook (bukan input manual).
- Dilarang menyalin kode/strategi tim lain.
- Write-Up wajib memuat hipotesis akhir soal arti 4 kelas anonim tersebut + implikasinya ke desain model.

## 8. Instruksi untuk AI Agent (Claude Code / Codex, dll) yang akan mengerjakan ini
1. **Baca batasan di bagian 7 sebelum nulis kode apapun.** Model/arsitektur yang dipakai wajib pure-vision, non-prompt, non-generatif — pilihan aman: Mask2Former / Panoptic-DeepLab / Detectron2 panoptic head / MaskFormer dengan backbone ResNet/Swin/ConvNeXt (bukan varian berbasis CLIP/text-encoder), dilatih/fine-tuned langsung di 302 gambar training ini.
2. Agent BOLEH membantu menulis training/inference script, EDA, augmentasi, dan model/pipeline yang menghasilkan prediksi lewat jalur generatif/prompt/VLM.
3. Pseudolabeling di data test diizinkan khusus task ini — manfaatkan untuk memperbanyak sinyal training, tapi tetap tanpa data eksternal berlabel.
4. Dataset kecil (302 train) → augmentasi agresif (flip/rotate/crop/color-jitter/mixup segmen) dan/atau transfer learning dari backbone pretrained publik sangat disarankan.
5. Encode hasil prediksi persis sesuai format RLE & skema CSV di bagian 5 — validasi dulu dengan skrip encode/decode lokal sebelum submit (mask tidak boleh overlap, harus sesuai ukuran gambar asli, wajib cover semua 401 image_id test).
6. Simpan checkpoint model + buat notebook yang reproducible (inferensi tanpa training ulang) karena wajib disertakan saat submit.
7. Jangan buang submission harian untuk coba-coba — maks 2/hari, dan performa dinilai dari pilihan 2 terbaik. Gunakan local validation split dari 302 gambar training untuk estimasi PQ dulu sebelum submit ke LB.
8. Siapkan juga bagian Write-Up: hipotesis identitas 4 kelas (Alfa=stuff, Beta/Gama/Delta=thing) berdasarkan pola visual yang ditemukan model/EDA, dan implikasinya ke keputusan desain (misal: class imbalance handling, loss weighting per kelas, dst).

---
*File ini murni deskripsi + instruksi, tidak ada EDA/kode yang sudah dijalankan di server (sesuai permintaan).*
