# Integrasi Confident Learning dan CORN pada IndoBERT untuk Penanganan Label Noise dalam Prediksi Rating Ulasan Berbahasa Indonesia

Repositori ini berisi kode lengkap skripsi S1 Teknik Informatika, Universitas Negeri Surabaya (UNESA).

| | |
| --- | --- |
| Penulis | Ryan Besto Saragih (NIM 23051204205) |
| Program studi | S1 Teknik Informatika, Jurusan Teknik Informatika, Fakultas Teknik, Universitas Negeri Surabaya |
| Dosen pembimbing | Anita Qoiriah, S.Kom., M.Kom. |
| Tahun | 2026 |
| Backbone | indobenchmark/indobert-base-p1 |
| Notebook utama | notebooks/skripsi_final.ipynb |

> **English summary.** This repository contains the code for an undergraduate thesis on rating prediction for
> Indonesian Google Play reviews (Tokopedia, Gojek, SeaBank). Star ratings are treated as noisy ordinal labels.
> The thesis integrates Confident Learning (cleanlab) with CORN ordinal regression on IndoBERT, using a proxy
> classifier with the same ordinal architecture as the final model ("tight integration"), and proposes
> severity-aware pruning that removes only flagged rows whose ordinal distance to the proxy prediction is two
> stars or more. Six scenarios (Cross-Entropy vs CORN, on raw, hard-pruned and severity-pruned data) are compared
> with grouped, stratified outer K-Fold (K = 3, 5, 10), paired Wilcoxon tests with Holm correction, bootstrap
> confidence intervals, human validation, and a gold test subset.

---

## Daftar isi

1. [Ringkasan penelitian](#1-ringkasan-penelitian)
2. [Masalah yang diteliti](#2-masalah-yang-diteliti)
3. [Rumusan masalah](#3-rumusan-masalah)
4. [Kebaruan penelitian](#4-kebaruan-penelitian)
5. [Data](#5-data)
6. [Alur metode](#6-alur-metode)
7. [Enam skenario eksperimen](#7-enam-skenario-eksperimen)
8. [Hipotesis dan pengujian statistik](#8-hipotesis-dan-pengujian-statistik)
9. [Konfigurasi pelatihan](#9-konfigurasi-pelatihan)
10. [Struktur repositori](#10-struktur-repositori)
11. [Cara menjalankan](#11-cara-menjalankan)
12. [Berkas keluaran utama](#12-berkas-keluaran-utama)
13. [Batasan penelitian](#13-batasan-penelitian)
14. [Referensi utama](#14-referensi-utama)
15. [Lisensi](#15-lisensi)

---

## 1. Ringkasan penelitian

Ulasan di Google Play memuat dua hal sekaligus: teks ulasan dan rating 1 sampai 5 bintang. Rating ini sering
dipakai sebagai label untuk melatih model NLP, dengan anggapan bahwa rating selalu sesuai dengan isi teks.
Kenyataannya tidak selalu begitu. Ada ulasan bernada positif yang diberi satu bintang, ada juga teks yang persis
sama tetapi diberi rating berbeda oleh pengguna berbeda. Ketidaksesuaian ini disebut **label noise**.

Penelitian ini menggabungkan dua hal dalam satu pipeline:

- **Confident Learning (CL)** untuk mendeteksi baris yang ratingnya diduga tidak sesuai dengan teks.
- **CORN (Conditional Ordinal Regression for Neural Networks)** di atas IndoBERT untuk memprediksi rating
  dengan memperhatikan urutannya (bintang 4 lebih dekat ke 5 daripada bintang 1).

Proxy classifier untuk CL dibangun dengan arsitektur yang **sama** dengan model final (IndoBERT + CORN).
Selain itu, penelitian ini mengusulkan **severity-aware pruning**: hanya membuang baris ter-flag yang jarak
ordinalnya ke prediksi proxy dua bintang atau lebih. Manfaat semua pendekatan ini diuji dua arah secara
statistik, tidak diasumsikan sejak awal.

## 2. Masalah yang diteliti

1. **Rating tidak selalu mencerminkan teks.** Pada korpus penelitian ini terdapat 151 grup teks identik yang
   diberi rating berbeda (389 baris).
2. **Cross-Entropy mengabaikan urutan rating.** Salah tebak 4 padahal 5 dihukum sama beratnya dengan salah
   tebak 1 padahal 5.
3. **Membuang semua baris ter-flag berisiko.** Pembersihan yang terlalu agresif dapat membuang banyak data yang
   sebenarnya hanya ambigu, bukan salah label.

## 3. Rumusan masalah

1. Bagaimana karakteristik dan sebaran label noise pada ulasan Tokopedia, Gojek, dan SeaBank?
2. Seberapa andal Confident Learning dengan proxy classifier ordinal (CORN) mendeteksi label noise, dan seberapa
   konsisten hasilnya dibandingkan penilaian manusia yang hanya membaca teks?
3. Apakah CORN berbasis IndoBERT menghasilkan performa yang berbeda secara signifikan dibandingkan Cross-Entropy,
   dan apakah perbedaan itu konsisten pada data raw, hard-pruned, dan severity-pruned?
4. Apakah severity-aware pruning berbeda secara signifikan dibandingkan tanpa cleaning dan hard-pruning, serta
   faktor apa yang membatasi efektivitas Confident Learning pada rating yang subjektif?

## 4. Kebaruan penelitian

1. **Integrasi ketat CL dan CORN.** Proxy classifier dan model final memakai arsitektur ordinal yang identik.
   Risiko sirkularitas diuji lewat ablasi proxy P1 sampai P4.
2. **Pemilihan metode filter cleanlab yang eksplisit.** Metode dipilih karena jumlah baris ter-flag-nya paling
   dekat dengan estimasi teoretis `num_label_issues()` (varian `off_diagonal_calibrated`), bukan ditetapkan
   begitu saja.
3. **Severity-aware pruning.** Jembatan antara hasil deteksi noise (kategorikal) dan jarak ordinal. Ambang
   jarak 2 dikunci di `src/config.py` sebelum eksperimen.
4. **Karakterisasi batas Confident Learning** pada label yang subjektif, melalui validasi manusia dua penilai.

## 5. Data

| Keterangan | Nilai |
| --- | --- |
| Sumber | Google Play Store, pustaka google-play-scraper |
| Aplikasi | Tokopedia (com.tokopedia.tkpd), Gojek (com.gojek.app), SeaBank (id.co.bankbkemobile.digitalbank) |
| Pengambilan | Berkuota per rating, urutan ulasan terbaru, filter bahasa Indonesia dengan py3langid |
| Hasil scraping | 16.740 ulasan, dikunci dengan SHA-256 |
| Setelah praproses | 14.182 baris (13.944 teks unik) |
| Label | Rating bintang 1 sampai 5 yang diberikan penulis ulasan (distant supervision) |

Distribusi rating pada korpus akhir:

| Rating | Tokopedia | Gojek | SeaBank | Total | Persen |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.209 | 1.221 | 1.288 | 3.718 | 26,2 |
| 2 | 1.057 | 911 | 892 | 2.860 | 20,2 |
| 3 | 1.011 | 885 | 769 | 2.665 | 18,8 |
| 4 | 878 | 844 | 665 | 2.387 | 16,8 |
| 5 | 922 | 835 | 795 | 2.552 | 18,0 |
| Total | 5.077 | 4.696 | 4.409 | 14.182 | 100,0 |

**Data tidak disertakan di repositori ini.** Korpus mentah, kamus slang, dan berkas anotasi disimpan terpisah.
Susunan folder yang dibutuhkan ada di [docs/02_berkas_drive.md](docs/02_berkas_drive.md).

### Praproses teks

Praproses dijaga minimal karena IndoBERT memanfaatkan konteks kalimat secara utuh:

1. Case folding (model uncased), hapus URL dan username.
2. Hapus seluruh emoji dan simbol (vocabulary IndoBERT tidak memuat emoji).
3. Normalisasi huruf berulang dan tanda baca berlebih (misalnya "baguusss" menjadi "baguuss").
4. Normalisasi slang dengan Colloquial Indonesian Lexicon (Kamus Alay).
5. Tanpa stemming, tanpa stopword removal, dan **tanpa filter jumlah kata minimum**. Ulasan satu kata seperti
   "buruk" tetap dipakai.
6. Hapus teks kosong dan duplikat murni (teks dan rating sama).
7. Teks identik dengan rating berbeda diselesaikan dengan voting mayoritas **setelah** deteksi noise, dan hanya
   pada data latih.

## 6. Alur metode

```
Korpus 14.182 baris
   |
   v
K-Fold luar (K = 3, 5, 10), berkelompok menurut teks, stratified menurut rating
   |
   +-- data uji fold f  (label asli, tidak pernah disentuh proxy, CL, maupun pruning)
   |
   +-- data non-uji --> data latih (90%) + data validasi (10%)
                          |
                          v
        Proxy P4: IndoBERT + CORN, 5 fold dalam berkelompok menurut teks
        + temperature scaling per fold dalam
                          |
                          v
        Konversi rantai CORN ke probabilitas 5 kelas --> Confident Learning (cleanlab)
                          |
                          v
        Resolusi konflik teks identik (hanya data latih)
                          |
                          v
        Tiga varian data latih: raw | hard-pruned | severity-pruned (jarak >= 2)
                          |
                          v
        Enam skenario M1 sampai M6, satu seed bobot (42)
                          |
                          v
        Prediksi data uji fold --> digabung menjadi prediksi out-of-fold per K
                          |
                          v
        Wilcoxon + Holm, CI bootstrap, aturan konsistensi per fold dan lintas K
```

Cabang samping:

- **Ablasi proxy P1 sampai P4** pada fold utama (K = 5, fold 1):

  | Kode | Proxy classifier |
  | --- | --- |
  | P1 | Embedding beku token [CLS] + Logistic Regression terkalibrasi |
  | P2 | Embedding beku mean-pooling + Logistic Regression terkalibrasi |
  | P3 | IndoBERT fine-tuned, Cross-Entropy, temperature scaling |
  | P4 | IndoBERT fine-tuned, CORN, temperature scaling (proxy utama, ditetapkan di muka) |

- **Validasi manusia**: 100 baris ter-flag di fold utama (ukuran dari rumus Cochran), stratified per jarak
  ordinal, penilaian buta, dua penilai (penilai kedua 30 baris), Cohen's kappa.
- **Subset uji emas**: 100 baris dari seluruh korpus yang dilabel ulang secara buta oleh dua penilai, sebagai
  pemeriksaan ketahanan. Kesepakatan antarpenilai diukur dengan quadratic-weighted kappa.

## 7. Enam skenario eksperimen

| Kode | Nama | Varian data | Fungsi loss |
| --- | --- | --- | --- |
| M1 | Baseline_CE | Raw | Cross-Entropy |
| M2 | CleanedHard_CE | Hard-pruning | Cross-Entropy |
| M3 | CleanedSevere_CE | Severity-aware pruning | Cross-Entropy |
| M4 | Baseline_CORN | Raw | CORN |
| M5 | CleanedHard_CORN | Hard-pruning | CORN |
| M6 | CleanedSevere_CORN | Severity-aware pruning | CORN |

M1 dan M4 adalah baseline. Kedua arsitektur memakai backbone IndoBERT yang sama, berbeda hanya di lapisan
keluaran: 5 neuron dengan softmax (CE) atau 4 neuron dengan sigmoid bersyarat (CORN).

## 8. Hipotesis dan pengujian statistik

| Kode | Perbandingan | Pertanyaan |
| --- | --- | --- |
| H1 | M4 vs M1 | Apakah struktur ordinal (CORN) berbeda dari Cross-Entropy tanpa cleaning? |
| H2 | M6 vs M4 | Apakah severity-aware pruning berbeda dari tanpa cleaning (CORN)? |
| H3 | M5 vs M4 | Apakah hard-pruning berbeda dari tanpa cleaning (CORN)? |
| H4 | M6 vs M5 | Strategi cleaning mana yang lebih baik? |
| H5 | M3 vs M1 | Apakah manfaat severity-aware pruning juga berlaku pada Cross-Entropy? |

**Metrik:** MAE, RMSE, Exact Accuracy, Off-by-one Accuracy, dan QWK. **QWK adalah metrik keputusan utama.**

**Pengujian:**

- Uji Wilcoxon Signed-Rank dua arah atas absolute error per baris (zero_method zsplit), koreksi Holm-Bonferroni
  atas lima hipotesis, alpha 0,05. Dihitung per nilai K, tidak digabung antar K.
- Selisih MAE dan selisih QWK dengan interval kepercayaan bootstrap 95 persen (2.000 resampel, seed 42).
- **Aturan keputusan dua tingkat:**
  - Per K: terdukung bila CI tidak melewati nol **dan** arah efek sama pada sekurangnya 80 persen fold
    (K = 3: 3 fold, K = 5: 4 fold, K = 10: 8 fold).
  - Lintas K: konsisten bila terdukung dengan arah yang sama pada sekurangnya 2 dari 3 nilai K.

Semua hipotesis bersifat dua arah. Hasil yang menunjukkan cleaning justru menurunkan performa, atau hasil yang
tidak signifikan, tetap dilaporkan apa adanya.

## 9. Konfigurasi pelatihan

| Komponen | Nilai |
| --- | --- |
| Backbone | indobenchmark/indobert-base-p1 (pooler_output, dropout 0,3) |
| Panjang token maksimum | 128 |
| Ukuran batch | 16 |
| Learning rate | 2 x 10^-5 |
| Optimizer | AdamW, weight decay 0,01, warmup linear 10 persen |
| Epoch maksimum | 10 |
| Early stopping | Patience 3 epoch pada MAE validasi |
| Pemilihan checkpoint | QWK validasi tertinggi (tie-breaker MAE) |
| Presisi | Mixed precision (FP16) |
| Random seed | 42 |
| Proxy fine-tuned (P3, P4) | 3 epoch, tanpa scheduler, tanpa early stopping |
| Confident Learning | cleanlab, min_examples_per_class = 20 |
| Ambang severity | Jarak ordinal 2 atau lebih |

Semua nilai di atas tertulis di [src/config.py](src/config.py).

## 10. Struktur repositori

```
cl-corn-indobert-label-noise/
  notebooks/
    skripsi_final.ipynb       Notebook utama, dijalankan dari atas ke bawah
  src/
    config.py                 Seluruh konfigurasi, hiperparameter, skenario, hipotesis
    corpus.py                 Verifikasi SHA-256 korpus
    quality_report.py         Laporan kualitas data dan EDA
    preprocess.py             Praproses teks dan Kamus Alay
    data_split.py             K-Fold luar dan fold dalam berkelompok menurut teks
    textgroups.py             Kelompok panjang teks dan penanda baris konflik
    data.py, models.py        Dataset PyTorch, model IndoBERT CE dan CORN
    proxy.py                  Proxy P1 sampai P4 dan temperature scaling
    calibration.py            ECE, monotonisitas, konversi rantai CORN
    clean.py                  Confident Learning, pemilihan filter, tiga varian data
    ablation.py               Evaluasi proxy dan tabel ablasi
    diagnostics.py            Jarak ordinal baris noise per kelas
    sampling.py               Rumus Cochran dan alokasi sampel
    annotation.py             Berkas anotasi dan sidecar hash
    human_validation.py       Validasi manusia dan Cohen's kappa
    gold.py                   Subset uji emas
    train.py                  Pelatihan enam skenario
    metrics.py                Lima metrik evaluasi
    significance.py           Wilcoxon, Holm, bootstrap, analisis sensitivitas
    consistency.py            Aturan keputusan per K dan lintas K
    pipeline.py               Orkestrasi per fold dan per K
    selfcheck.py              Pemeriksaan mandiri tiap bagian notebook (termasuk jumlah model di Drive)
    summary.py                Peta keluaran dan manifest hasil
    drive_io.py, env_log.py   Penulisan berkas sekali tulis dan pencatatan lingkungan
  scripts/
    build_notebook.py         Membangun ulang notebook dari definisi sel
    scrape_google_play.py     Dokumentasi proses scraping (tidak dijalankan ulang)
    check_style.py            Pemeriksaan gaya penulisan
  tests/
    test_pure.py              Uji sintetis tanpa GPU
    test_model_saving.py      Uji penyimpanan model dan log ulang dengan model mini (butuh torch, tanpa GPU)
  docs/
    02_berkas_drive.md        Daftar dan susunan berkas data
    03_panduan_anotasi.md     Panduan anotasi untuk penilai
    04_perubahan_revisi.md    Catatan perubahan sesuai proposal revisi
  requirements.txt
  requirements-scraping.txt
```

## 11. Cara menjalankan

### Lingkungan acuan

Google Colab dengan GPU (T4 atau lebih baik), Python 3.13, torch 2.11, transformers 5.17,
scikit-learn 1.6.1, cleanlab 2.9.0, coral-pytorch 1.4.0. Versi paket yang benar-benar dipakai saat run
dicatat otomatis di `logs/environment__{RUN_TAG}.json`.

### Di Google Colab

1. Siapkan folder `SKRIPSI_CORN_CL_FINAL` di Google Drive sesuai
   [docs/02_berkas_drive.md](docs/02_berkas_drive.md):
   ```
   SKRIPSI_CORN_CL_FINAL/
     data/raw/all_reviews_master.csv
     lexicon/slang_base.csv
     preserved/scraping_summary.csv
     preserved/dataset_manifest_original.json
     annotations/
   ```
2. Buka `notebooks/skripsi_final.ipynb` di Colab, pilih runtime GPU.
3. Jalankan sel dari atas ke bawah. Sel 1.1 otomatis meng-clone repositori ini dan memasang paket.
4. Bila runtime terputus, jalankan ulang sel 1.1 dan 1.2 dengan `LANJUTKAN_EKSEKUSI = True`, lalu lanjutkan dari
   sel yang terhenti. Pekerjaan yang sudah selesai akan dilewati otomatis.

### Di komputer sendiri (GPU lokal)

```bash
git clone https://github.com/bestoism/cl-corn-indobert-label-noise.git
cd cl-corn-indobert-label-noise
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# pasang torch dengan CUDA yang sesuai dari https://pytorch.org
pip install -r requirements.txt
```

Letakkan data di folder `local_data/` di dalam repositori dengan susunan yang sama seperti di atas, lalu buka
notebook.

### Uji tanpa GPU

```bash
python tests/test_pure.py
python tests/test_model_saving.py      # butuh torch, transformers, coral-pytorch
python scripts/check_style.py .
```

### Perkiraan waktu (GPU T4)

| Bagian | Perkiraan |
| --- | --- |
| Ablasi proxy fold utama (P1 sampai P4) | sekitar 2 jam |
| K = 5 (5 fold) | sekitar 8,5 jam |
| K = 3 (3 fold) | sekitar 4 jam |
| K = 10 (10 fold) | sekitar 18,5 jam |

Total sekitar 198 sesi pelatihan IndoBERT (18 fold luar x 11 sesi), di luar ablasi.

### Ruang penyimpanan

Seluruh model disimpan ke Drive: 108 model akhir (M1 sampai M6 di 18 fold luar) dan 95 model proxy, masing-masing
sekitar 500 MB, total sekitar 105 GB. Bila ruang tidak cukup, ubah `SALIN_CHECKPOINT_KE_DRIVE` dan
`SALIN_MODEL_PROXY_KE_DRIVE` di sel 1.2 menjadi False; analisis tetap berjalan karena hanya memakai berkas prediksi.

### Prinsip reproduksibilitas

- Korpus mentah diverifikasi dengan SHA-256 yang tertulis di kode. Bila tidak cocok, eksekusi berhenti.
- Setiap berkas hasil ditulis sekali dan tidak pernah ditimpa.
- Berkas anotasi manusia hanya dipakai setelah hash dasar sampelnya cocok dengan run saat ini.
- Seed tetap 42 untuk pembagian data, proxy, pelatihan, sampling, dan bootstrap.
- Bila runtime putus, unit yang sudah selesai tidak dilatih ulang; log-nya ditampilkan ulang dari Drive.

## 12. Berkas keluaran utama

| Berkas | Isi |
| --- | --- |
| `shared/results/quality/*.csv` | Karakteristik data: rating, tanggal, panjang teks, duplikat, konflik |
| `runs/K5/fold1/ablation/proxy_ablation_table.csv` | Ablasi proxy P1 sampai P4 |
| `runs/K{K}/fold{f}/noise/variant_summary.csv` | Jumlah baris per varian data |
| `runs/K5/fold1/validation/human_validation_*.csv` | Hasil validasi manusia dan kappa |
| `runs/K{K}/significance/hasil_gabungan_enam_skenario.csv` | Metrik enam skenario per K |
| `runs/K{K}/significance/significance_test.csv` | Wilcoxon dan Holm untuk H1 sampai H5 |
| `runs/K{K}/significance/qwk_effect.csv` | Selisih QWK dan CI bootstrap |
| `shared/results/ringkasan_kfold/ringkasan_konsistensi.csv` | Putusan akhir tiap hipotesis lintas K |
| `shared/results/uji_emas/*.csv` | Evaluasi subset uji emas |
| `shared/results/results_manifest.csv` | SHA-256 seluruh berkas hasil (model tidak di-hash ulang; SHA-256 model ada di berkas json dan npz) |
| `runs/K{K}/fold{f}/models/*_best.pt` | Model akhir M1 sampai M6 per fold |
| `runs/K{K}/fold{f}/models/proxy/` | Model proxy tiap fold dalam (P4; P1 sampai P3 di fold utama) |

## 13. Batasan penelitian

- Data terbatas pada tiga aplikasi berbahasa Indonesia. Generalisasi ke aplikasi atau domain lain di luar
  cakupan.
- Data diambil berkuota per rating, bukan sampel acak Play Store. Angka performa menggambarkan dataset ini.
- Data uji belum seluruhnya divalidasi manual, sehingga masih mungkin mengandung label noise. Hal ini diperiksa
  lewat subset uji emas dan analisis tanpa baris konflik.
- Satu seed bobot per fold. Ketiga nilai K memakai korpus yang sama sehingga bukan replikasi independen.
- Hanya teks ulasan yang dipakai sebagai fitur. Metadata seperti tanggal dan versi aplikasi tidak dipakai.
- Kata informal yang tidak ada di Kamus Alay dibiarkan apa adanya.

## 14. Referensi utama

Daftar pustaka lengkap ada di naskah skripsi. Berikut rujukan yang paling langsung mendasari kode ini.

**Metode inti**

1. C. G. Northcutt, L. Jiang, and I. L. Chuang, "Confident Learning: Estimating Uncertainty in Dataset Labels,"
   *Journal of Artificial Intelligence Research*, vol. 70, pp. 1373-1411, 2021.
   doi: [10.1613/JAIR.1.12125](https://doi.org/10.1613/JAIR.1.12125)
2. X. Shi, W. Cao, and S. Raschka, "Deep neural networks for rank-consistent ordinal regression based on
   conditional probabilities," *Pattern Analysis and Applications*, vol. 26, no. 3, pp. 941-955, 2023.
   doi: [10.1007/S10044-023-01181-9](https://doi.org/10.1007/S10044-023-01181-9)
3. B. Wilie et al., "IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language
   Understanding," *AACL-IJCNLP 2020*, pp. 843-857, 2020.
   doi: [10.18653/V1/2020.AACL-MAIN.85](https://doi.org/10.18653/V1/2020.AACL-MAIN.85)
4. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," *ICML*, 2017.
   [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
5. N. Aliyah Salsabila, Y. Ardhito Winatmoko, A. Akbar Septiandri, and A. Jamal, "Colloquial Indonesian
   Lexicon," *IALP 2018*, pp. 226-229, 2018. doi: [10.1109/IALP.2018.8629151](https://doi.org/10.1109/IALP.2018.8629151)

**Label noise dan data ordinal**

6. G. Jiang, F. Wang, and W. Wang, "Noise cleaning for nonuniform ordinal labels based on inter-class
   distance," *Applied Intelligence*, vol. 54, no. 11, pp. 6997-7011, 2024.
   doi: [10.1007/S10489-024-05551-6](https://doi.org/10.1007/S10489-024-05551-6)
7. Y. Yuan, S. Wan, C. Zhang, and C. Gong, "CASSOR: Class-Aware Sample Selection for Ordinal Regression with
   Noisy Labels," *LNCS*, vol. 14326, pp. 117-123, 2024.
   doi: [10.1007/978-981-99-7022-3_11](https://doi.org/10.1007/978-981-99-7022-3_11)
8. D. Al Akhdaan, T. E. Sutanto, and M. Liebenlito, "Confident Learning on IndoBERT: Enhancing Sentiment
   Classification Performance," *The Indonesian Journal of Computer Science*, vol. 13, no. 5, 2024.
   doi: [10.33022/IJCS.V13I5.4401](https://doi.org/10.33022/IJCS.V13I5.4401)
9. D. Chong, J. Hong, and C. D. Manning, "Detecting Label Errors by Using Pre-Trained Language Models,"
   *EMNLP 2022*, pp. 9074-9091, 2022. doi: [10.18653/V1/2022.EMNLP-MAIN.618](https://doi.org/10.18653/V1/2022.EMNLP-MAIN.618)
10. D. Zhu, M. A. Hedderich, F. Zhai, D. I. Adelani, and D. Klakow, "Is BERT Robust to Label Noise? A Study on
    Learning with Noisy Labels in Text Classification," *Insights 2022*, pp. 62-67, 2022.
    doi: [10.18653/V1/2022.INSIGHTS-1.8](https://doi.org/10.18653/V1/2022.INSIGHTS-1.8)
11. H. Song, M. Kim, D. Park, Y. Shin, and J. G. Lee, "Learning from Noisy Labels with Deep Neural Networks:
    A Survey," *IEEE TNNLS*, vol. 34, no. 11, pp. 8135-8153, 2023.
    doi: [10.1109/TNNLS.2022.3152527](https://doi.org/10.1109/TNNLS.2022.3152527)

**Ketidaksesuaian rating dan teks**

12. T. Aljrees et al., "Contradiction in text review and apps rating: prediction using textual features and
    transfer learning," *PeerJ Computer Science*, vol. 10, p. e1722, 2024.
    doi: [10.7717/peerj-cs.1722](https://doi.org/10.7717/peerj-cs.1722)
13. J. A. Munif, A. I. Pradana, and D. Hartanti, "Analisis Diskrepansi antara Rating dan Sentimen Teks pada
    Ulasan Aplikasi SeaBank Menggunakan Model Deep Learning IndoBERT," *JATI*, vol. 10, no. 3, pp. 5159-5165,
    2026. doi: [10.36040/JATI.V10I3.18815](https://doi.org/10.36040/JATI.V10I3.18815)
14. A. Aulia, Z. Fikri, and H. Ridho, "Identification of Inconsistent Reviews and Ratings on Apps Using
    Sentiment Analysis: Case Study on Indonesian Digital Media Platform," *Metris*, vol. 26, no. 01,
    pp. 39-50, 2025. doi: [10.25170/METRIS.V26I01.6779](https://doi.org/10.25170/METRIS.V26I01.6779)

**Evaluasi dan statistik**

15. A. Doewes, N. A. Kurdhi, and A. Saxena, "Evaluating Quadratic Weighted Kappa as the Standard Performance
    Metric for Automated Essay Scoring," *EDM 2023*, pp. 103-113, 2023.
    doi: [10.5281/ZENODO.8115784](https://doi.org/10.5281/ZENODO.8115784)
16. S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science,"
    *Patterns*, vol. 4, no. 9, 2023. doi: [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)
17. F. Wilcoxon, "Individual Comparisons by Ranking Methods," *Biometrics Bulletin*, vol. 1, no. 6, p. 80, 1945.
    doi: [10.2307/3001968](https://doi.org/10.2307/3001968)
18. S. Holm, "A Simple Sequentially Rejective Multiple Test Procedure," *Scandinavian Journal of Statistics*,
    vol. 6, no. 2, pp. 65-70, 1979. doi: [10.2307/4615733](https://doi.org/10.2307/4615733)
19. T. Fornaciari, A. Uma, M. Poesio, and D. Hovy, "Hard and Soft Evaluation of NLP models with BOOtSTrap
    SAmpling - BooStSa," *ACL 2022 System Demonstrations*, pp. 127-134, 2022.
    doi: [10.18653/V1/2022.ACL-DEMO.12](https://doi.org/10.18653/V1/2022.ACL-DEMO.12)
20. W. G. Cochran, *Sampling Techniques*, 3rd ed. New York: Wiley, 1977.

**Pustaka perangkat lunak**

- [cleanlab](https://github.com/cleanlab/cleanlab) untuk Confident Learning
- [coral-pytorch](https://github.com/Raschka-research-group/coral-pytorch) untuk CORN loss
- [Hugging Face Transformers](https://github.com/huggingface/transformers) dan
  [indobenchmark/indobert-base-p1](https://huggingface.co/indobenchmark/indobert-base-p1)
- [google-play-scraper](https://github.com/JoMingyu/google-play-scraper) untuk pengumpulan data
- [Kamus Alay](https://github.com/nasalsabila/kamus-alay) untuk normalisasi slang

## 15. Lisensi

Kode di repositori ini dirilis di bawah [MIT License](LICENSE). Lisensi ini hanya berlaku untuk kode.
Data ulasan, Kamus Alay, dan model IndoBERT tidak termasuk di repositori ini dan mengikuti ketentuan
masing-masing sumbernya.

---

Pertanyaan atau masukan dapat disampaikan melalui fitur Issues di repositori ini.
