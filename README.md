# Klasifikasi Ganjil-Genap Kendaraan dari Plat Nomor

Final project mata kuliah Pengolahan Citra Digital, Kelompok 7.

Anggota:
Naura Alifa Damayanti, Andi Nabil Safaraz, Muhammad Iqbal Hilmi, Dania Hafiza, Jundan Saiful Haq

Sistem ini menerima foto jalan raya, mendeteksi lokasi setiap plat nomor, lalu menentukan label ganjil atau genap dari digit terakhir setiap plat (`digit % 2`). Semua tahap memakai pengolahan citra dan machine learning klasik, tanpa deep learning.

## Alur sistem

1. **Deteksi ROI plat.** Fitur HOG (jendela 48×16, 1.188 fitur) dan SVM linear dengan *hard negative mining* membedakan plat dari latar. Jendela digeser pada beberapa skala dan tiga rasio aspek (1,9; 2,6; 3,3), lalu *non-maximum suppression* (IoU 0,32) menggabungkan kotak yang tumpang tindih. Ambang skor dipilih pada split `val`.
2. **Segmentasi karakter.** Crop plat diluruskan (*deskew* dengan Canny dan Hough), disamakan tingginya menjadi 80 piksel, lalu diperjelas dengan CLAHE dan median filter. Binarisasi adaptif Gaussian, morfologi, dan *connected component labeling* (8-tetangga) menghasilkan kandidat karakter. Komponen yang terlalu lebar (angka menempel) dipisahkan dengan *vertical projection profile*. Digit terakhir dipilih dengan heuristik celah antarkarakter, lalu dipotong menjadi patch 32×32.
3. **Fitur.** HOG 324 dimensi untuk patch digit. LBP uniform (334 dimensi bersama HOG) dipakai sebagai ablasi.
4. **Klasifikasi digit.** KNN, SVM RBF, dan XGBoost memprediksi digit 0–9 dengan `GridSearchCV` 3-fold. Label ganjil-genap diambil dari `digit % 2`.

## Dataset

Dataset **tidak disimpan di repo ini**. Unduh dari Kaggle: [juanthomaswijaya/indonesian-license-plate-dataset](https://www.kaggle.com/datasets/juanthomaswijaya/indonesian-license-plate-dataset). Dataset ini berisi dua folder:

- `Indonesian License Plate Dataset`: foto jalan raya dengan label bbox dan teks per plat. Dipakai untuk melatih dan mengevaluasi deteksi ROI serta evaluasi end-to-end.
- `Indonesian License Plate Recognition Dataset`: crop plat dengan bbox per karakter. Dipakai untuk melatih classifier digit.

Pembagian data mengikuti split bawaan dataset:

| Split | Foto | Plat |
|-------|-----:|-----:|
| train | 800 | 1.530 |
| val | 100 | 179 |
| test | 100 | 197 |

## Cara menjalankan

1. Buka `notebooks/pcd-kelompok7-ganjil-genap.ipynb` di Kaggle (*File → Import Notebook*).
2. *Add Input* → cari dataset di atas.
3. *Run All*. Path dataset dicari otomatis, dan hasil CSV tersimpan di `/kaggle/working`.

Di Google Colab, ekstrak dataset ke `/content/` sebelum menjalankan notebook.

Library utama: OpenCV, NumPy, pandas, scikit-image, scikit-learn, XGBoost, matplotlib, seaborn.

## Hasil

Semua angka berikut dihitung pada split `test` (100 foto, 197 plat) dan tersimpan di folder `results/`.

| Tahap | Metrik | Nilai |
|-------|--------|------:|
| Deteksi ROI (IoU ≥ 0,30) | Precision | 86,8% |
| | Recall | 67,0% |
| | F1 | 75,6% |
| Segmentasi (lokalisasi ideal) | Digit terakhir terpilih benar | 46,7% |
| Klasifikasi SVM (patch bersih) | Akurasi digit | 92,7% |
| | Akurasi ganjil-genap | 96,5% |
| Lokalisasi ideal + segmentasi + klasifikasi | Akurasi ganjil-genap | 70,6% |
| End-to-end (SVM) | Plat terbaca | 59,9% |
| | Akurasi ganjil-genap (plat terbaca) | 68,6% |
| | Akurasi end-to-end | 41,1% |

Sebagai pembanding, detektor berbasis tepi (Sobel/Canny + morfologi) pada 100 foto uji yang sama hanya menemukan 19 dari 197 plat (precision 63,3%, recall 9,6%, F1 16,7%). Angka ini berasal dari run terpisah.

Perbandingan tiga classifier pada patch bersih:

| Model | Akurasi digit | Akurasi ganjil-genap |
|-------|--------------:|---------------------:|
| SVM RBF | 92,7% | 96,5% |
| XGBoost | 91,6% | 95,7% |
| KNN | 90,9% | 95,4% |

Sebagai pembanding, tebakan acak menghasilkan akurasi ganjil-genap 50,0% dan memilih selalu "Genap" menghasilkan 63,6%.

Temuan utama:

- Classifier digit bekerja baik pada patch yang bersih (akurasi ganjil-genap 96,5%). Hambatan utama ada pada **segmentasi dan pemilihan digit terakhir**, yang hanya benar pada 46,7% plat. Akurasi end-to-end (41,1%) ikut turun karena 40,1% plat ground truth tidak berhasil dibaca (tidak terdeteksi atau gagal disegmentasi).
- Ablasi segmentasi di split `val` memilih konfigurasi adaptive threshold + erosi horizontal + pemisahan angka menempel + *deskew* (49,2% digit terakhir benar). Pemilih digit berbasis SVM 36 kelas (`0–9`, `A–Z`) justru menurunkan hasil, sehingga tidak dipakai pada konfigurasi akhir.
- Ablasi fitur di split `val`: akurasi digit SVM naik dari 95,8% (HOG, 324 dimensi) menjadi 96,2% (HOG + LBP, 334 dimensi), selisih yang kecil.
- Uji ketahanan (gamma 2,0 dan 0,5, blur 7×7, noise Gaussian σ = 15) menurunkan akurasi end-to-end dari 41,1% (citra asli) ke kisaran 36,0–40,1%.

## Struktur repo

```
notebooks/   notebook utama (tanpa output)
results/     notebook hasil run dan file CSV
laporan/     naskah laporan format IEEE
proposal/    proposal
```
