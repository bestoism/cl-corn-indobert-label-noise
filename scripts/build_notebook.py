"""
build_notebook.py: membangun notebooks/skripsi_final.ipynb dari definisi sel di bawah.
Menjalankan: python scripts/build_notebook.py
Notebook berjalan di Google Colab maupun lokal (Jupyter atau VS Code dengan GPU sendiri).
"""

import os
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

CELLS = []


def md(text):
    CELLS.append(new_markdown_cell(text.strip("\n")))


def code(text):
    CELLS.append(new_code_cell(text.strip("\n")))


def section(nomor, judul, tujuan, rujukan, masukan, keluaran, waktu, baca, peringatan):
    md(f"""
## {nomor}. {judul}

**Tujuan.** {tujuan}

**Rujukan proposal.** {rujukan}

**Masukan.** {masukan}

**Keluaran.** {keluaran}

**Perkiraan waktu.** {waktu} (perkiraan perencanaan, bergantung pada GPU yang tersedia).

**Cara membaca hasil.** {baca}

**Peringatan.** {peringatan}
""")


# ======================================================================
# SEL PERTAMA
# ======================================================================
md("""
# Integrasi Confident Learning dan Conditional Ordinal Regression for Neural Networks (CORN) pada IndoBERT untuk Penanganan Label Noise dalam Prediksi Rating Ulasan Berbahasa Indonesia

**Notebook final (run murni), versi proposal revisi pasca seminar proposal**

| | |
| --- | --- |
| Nama | Ryan Besto Saragih |
| NIM | 23051204205 |
| Pembimbing | Anita Qoiriah, S.Kom., M.Kom. |
| Repositori | https://github.com/bestoism/cl-corn-indobert-label-noise |
| Folder data | Colab: /content/drive/MyDrive/SKRIPSI_CORN_CL_FINAL; lokal: folder local_data di dalam repositori |

### Definisi run murni

Run murni berarti seluruh artefak komputasi (partisi data, probabilitas proxy, varian data bersih, model,
prediksi, tabel hasil, dan uji statistik) dibangun ulang dari data raw dan lexicon dalam eksekusi ini.
Notebook tidak bergantung pada cache, checkpoint, atau hasil eksekusi sebelumnya. Berkas unik yang dipakai
untuk melanjutkan setelah runtime terputus di dalam eksekusi yang sama tetap diperbolehkan. Input manusia
(anotasi) hanya dipakai setelah verifikasi hash terhadap hasil run ini berhasil.

Berkas yang dipertahankan: data raw (all_reviews_master.csv), lexicon, scraping_summary.csv dan manifest
korpus asli (folder preserved), serta berkas anotasi beserta sidecar hash-nya (folder annotations).

### Perubahan terhadap run awal (sesuai proposal revisi)

1. Fold dalam proxy dan validasi internal untuk temperature scaling kini berkelompok menurut teks bersih
   dan stratified menurut rating (Subbab 3.4 dan 3.6), termasuk untuk P1 dan P2.
2. Rating mayoritas grup yang seri memakai rating terkecil (Subbab 3.4), sehingga penempatan stratum deterministik.
3. Ablasi proxy lengkap P1 sampai P4 pada fold utama (Subbab 3.5, Tabel 3.3).
4. Validasi manusia dengan dua penilai: penilai kedua menilai 30 baris, kesepakatan diukur dengan Cohen's kappa (Subbab 3.7).
5. Subset uji emas 100 baris dengan dua penilai dan quadratic-weighted kappa (Subbab 3.10).
6. Analisis sensitivitas tanpa baris konflik (Subbab 3.11) dan pelaporan per kelompok panjang teks (Subbab 3.3 butir 9).
7. Praproses tidak berubah: tidak ada filter jumlah kata minimum, ulasan satu kata seperti "buruk" dipertahankan.
8. Seluruh model disimpan ke Drive (folder models/ di tiap fold): model akhir M1 sampai M6 dan model proxy
   tiap fold dalam (P3 dan P4 sebagai .pt, P1 dan P2 sebagai .joblib). SHA-256 tiap model dicatat.
9. Saat sel dijalankan ulang, unit yang sudah selesai tidak dilatih ulang, tetapi log-nya (loss per epoch,
   metrik validasi, hasil uji, status model) ditampilkan ulang dari Drive, sehingga output tetap utuh.

Karena butir 1 dan 2 mengubah pembagian data dan probabilitas proxy, seluruh hasil run awal harus
dibuang dan dijalankan ulang (lihat bagian 1.4).

### Daftar isi

1. Persiapan lingkungan dan audit keadaan folder
2. Verifikasi korpus (hash terkunci)
3. Laporan kualitas data dan EDA (Subbab 3.2)
4. Praproses teks (Subbab 3.3)
5. Pembagian K-Fold luar K = 3, 5, 10 dan bukti nol overlap (Subbab 3.4)
6. Fold utama (K = 5, fold 1): P4, diagnostik, dan ablasi proxy P1 sampai P4 (Subbab 3.5, 3.6, 3.8)
7. Pembuatan berkas anotasi: validasi manusia dan subset uji emas (Subbab 3.7, 3.10)
8. Seluruh fold: P4, Confident learning, tiga varian data, enam skenario (Subbab 3.6, 3.8, 3.9)
9. Analisis gabungan per K: Wilcoxon, effect size, arah per fold, sensitivitas (Subbab 3.3, 3.11, 3.12)
10. Konsistensi lintas K dan putusan hipotesis (Subbab 3.12)
11. Hasil anotasi: validasi manusia, kappa antarpenilai, evaluasi uji emas (Subbab 3.7, 3.10)
12. Ringkasan akhir
13. Manifest hasil dan unduhan cadangan

### Petunjuk menjalankan

- Jalankan sel dari atas ke bawah. Setiap bagian diakhiri pemeriksaan mandiri yang mencetak [OK] atau
  [BERHENTI]. Bila [BERHENTI], baca alasannya dan perbaiki dahulu, jangan dilewati.
- Bila runtime putus: jalankan ulang sel 1.1 dan 1.2 dengan LANJUTKAN_EKSEKUSI = True, lalu 1.4, 1.5, sel
  bagian 4, sel bagian 5, dan sel yang terhenti. Unit kerja yang sudah selesai tidak dilatih ulang; log-nya
  ditampilkan ulang dengan penanda [LANJUT].
- Penyimpanan model memerlukan ruang Drive sekitar 105 GB (sekitar 200 model berukuran sekitar 500 MB).
  Pastikan ruang Drive cukup sebelum mulai.
- Berkas tidak pernah ditimpa. Bila sebuah berkas sudah ada dengan isi berbeda, eksekusi berhenti.
- Anotasi (bagian 7) dikerjakan paralel dengan pelatihan (bagian 8). Bagian 11 dijalankan setelah keempat
  berkas anotasi terisi lengkap. Bila belum lengkap, sel bagian 11 hanya mencetak [MENUNGGU ANOTASI].
- Bagian 13 (manifest) dijalankan paling akhir, setelah bagian 11 selesai.
""")

# ======================================================================
# 1. LINGKUNGAN
# ======================================================================
section(
    1, "Persiapan lingkungan dan audit keadaan folder",
    "Memasang Drive (bila Colab), menyiapkan repositori dan paket, memeriksa versi coral-pytorch, mencatat "
    "lingkungan, membuat seluruh folder sekali, dan memastikan folder data berada pada keadaan bersih.",
    "Subbab 3.13 (alat dan lingkungan).",
    "Folder data berisi data/raw, lexicon, preserved, dan annotations.",
    "logs/environment__{RUN_TAG}.json; seluruh folder keluaran (runs, shared, logs) dibuat sekali.",
    "kurang dari 5 menit",
    "Audit membandingkan isi folder dengan daftar yang diizinkan. Pada mode awal, hanya raw, lexicon, preserved, "
    "dan annotations yang boleh ada.",
    "Hasil run awal (folder runs, shared, logs) tidak kompatibel dengan versi ini. Bersihkan lebih dahulu "
    "melalui sel 1.4 sebelum sel 1.3, atau pindahkan ke arsip di luar folder data."
)

md("### 1.1 Repositori dan paket (Colab atau lokal)")
code("""
import os, sys, subprocess

try:
    from google.colab import drive          # jalur Colab
    drive.mount('/content/drive')
    REPO_URL = "https://github.com/bestoism/cl-corn-indobert-label-noise"
    REPO_DIR = "/content/cl-corn-indobert-label-noise"
    if os.path.exists(REPO_DIR):
        subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)
    else:
        subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    os.path.join(REPO_DIR, "requirements.txt")], check=True)
except ImportError:                         # jalur lokal
    REPO_DIR = os.path.abspath(os.getcwd())
    while not os.path.exists(os.path.join(REPO_DIR, "src", "config.py")):
        parent = os.path.dirname(REPO_DIR)
        if parent == REPO_DIR:
            raise RuntimeError("[BERHENTI] Folder repositori (berisi src/config.py) tidak ditemukan.")
        REPO_DIR = parent
    print("Mode lokal. Paket dipasang manual lewat venv (lihat README).")

sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)
print("[OK] Repositori siap:", REPO_DIR)
""")

md("### 1.2 Konfigurasi eksekusi dan impor")
code("""
import json
import numpy as np
import pandas as pd
from IPython.display import display

# ---- Pengaturan yang boleh diubah peneliti ----
LANJUTKAN_EKSEKUSI = False        # True hanya untuk melanjutkan eksekusi yang sama setelah runtime putus
ALUR_ANOTASI = "B"                # "A": pakai kembali anotasi setelah verifikasi hash; "B": buat sampel baru
SALIN_CHECKPOINT_KE_DRIVE = True  # simpan model akhir M1 sampai M6 ke Drive (108 model, sekitar 54 GB)
SALIN_MODEL_PROXY_KE_DRIVE = True # simpan model proxy tiap fold dalam ke Drive (P4: 90, P3: 5, sekitar 48 GB)

from src import (config, drive_io, env_log, corpus, quality_report, preprocess, data_split, ablation, clean,
                 proxy, pipeline, human_validation, gold, significance, consistency, summary, selfcheck, train)

config.SALIN_MODEL_PROXY_KE_DRIVE = SALIN_MODEL_PROXY_KE_DRIVE
RUN_TAG = pipeline.new_run_tag()
ctx_main = pipeline.main_ctx()          # fold utama: K = 5, fold 1
SEEDS = config.WEIGHT_SEEDS             # satu seed bobot per fold (42)
print("RUN_TAG:", RUN_TAG)
print("Fold utama:", ctx_main.tag, "| seed bobot:", SEEDS)
print("Folder data:", config.DRIVE_ROOT)
print("Simpan model akhir ke Drive:", SALIN_CHECKPOINT_KE_DRIVE, "| simpan model proxy ke Drive:",
      SALIN_MODEL_PROXY_KE_DRIVE)
""")

md("""
### 1.3 Pembersihan hasil run awal (jalankan SEBELUM audit bila folder runs, shared, logs masih ada)

Sel ini sebagai bawaan hanya menampilkan daftar yang akan dihapus (dry run). Berkas yang dipertahankan (raw,
lexicon, preserved, annotations) tidak pernah dihapus. Untuk menghapus sungguhan, ubah HAPUS_SUNGGUHAN menjadi
True. Sel ini dilewati saat melanjutkan eksekusi (LANJUTKAN_EKSEKUSI = True).
""")
code("""
HAPUS_SUNGGUHAN = False
if LANJUTKAN_EKSEKUSI:
    print("Melanjutkan eksekusi: pembersihan dilewati.")
elif HAPUS_SUNGGUHAN:
    drive_io.bersihkan_artefak(dry_run=False, konfirmasi="HAPUS SEKARANG")
else:
    akan_dihapus = drive_io.bersihkan_artefak(dry_run=True)
""")

md("### 1.4 Pemeriksaan versi, audit folder, pembuatan folder, dan pencatatan lingkungan")
code("""
coral_version = env_log.check_coral_version()
print("coral-pytorch:", coral_version)

audit_mode = "berjalan" if LANJUTKAN_EKSEKUSI else "awal"
df_audit, duplicates = drive_io.audit_drive_state(mode=audit_mode)

config.ensure_all_dirs()
env_info, _ = env_log.write_environment_log(RUN_TAG)
display(pd.Series({"python": env_info["python"][:40], "gpu": env_info["gpu"], **env_info["paket"]}))
""")

md("### 1.5 Pemeriksaan mandiri bagian 1")
code("""
selfcheck.check_environment()
""")

# ======================================================================
# 2. KORPUS
# ======================================================================
section(
    2, "Verifikasi korpus (hash terkunci)",
    "Memastikan korpus mentah identik dengan korpus yang dikunci dengan membandingkan SHA-256 dan jumlah baris "
    "terhadap nilai yang tertulis di kode (src/config.py).",
    "Subbab 3.2 dan Batasan Masalah (penguncian berkas melalui hash SHA-256).",
    "data/raw/all_reviews_master.csv.",
    "shared/results/corpus_verification.json.",
    "kurang dari 1 menit",
    "Kedua status cocok (SHA-256 dan jumlah baris) harus bernilai True.",
    "Scraping tidak boleh dijalankan ulang. Bila hash tidak cocok, eksekusi berhenti."
)
code("""
verif = corpus.verify_master()
display(pd.Series(verif))
corpus.write_verification(verif)
""")
code("""
selfcheck.check_corpus()
""")

# ======================================================================
# 3. KUALITAS DATA
# ======================================================================
section(
    3, "Laporan kualitas data dan EDA",
    "Karakterisasi korpus berkuota: distribusi rating, distribusi tanggal per aplikasi dan rating (confound "
    "temporal), panjang teks, duplikat persis, teks identik dengan rating berbeda, dan simulasi risiko kebocoran "
    "pada split acak biasa.",
    "Subbab 3.2 (kontrol kualitas data, butir 1 sampai 4).",
    "all_reviews_master.csv.",
    "shared/results/quality/*.csv dan tiga gambar (fig01 sampai fig03).",
    "tanpa GPU, kurang dari 2 menit",
    "Tabel tanggal menunjukkan apakah kelas rating jarang ditelusuri lebih jauh ke belakang. Tabel panjang teks "
    "dan duplikat dipakai untuk memeriksa dugaan penetapan kuota.",
    "Jumlah ulasan yang diperiksa dan digugurkan filter bahasa (Tabel 3.1) hanya ada pada "
    "preserved/scraping_summary.csv."
)
code("""
qr = quality_report.run_quality_report()
display(qr["rating"]); display(qr["per_app"]); display(qr["severity"])
display(qr["length_per_rating"]); display(pd.Series(qr["summary"]))
""")
code("""
selfcheck.check_quality_report()
""")

# ======================================================================
# 4. PRAPROSES
# ======================================================================
section(
    4, "Praproses teks",
    "Case folding, penghapusan URL dan username, penghapusan seluruh emoji dan simbol, normalisasi elongasi, "
    "normalisasi slang dengan Kamus Alay, penghapusan teks kosong dan duplikat murni, serta penanda teks sangat "
    "pendek. Tidak ada filter jumlah kata minimum. Resolusi teks identik dengan rating berbeda ditunda sampai "
    "setelah deteksi noise dan hanya pada data latih (bagian 8).",
    "Subbab 3.3 (butir 1 sampai 9) dan Gambar 3.2.",
    "all_reviews_master.csv dan lexicon/slang_base.csv (serta lexicon/slang_domain.csv bila ada).",
    "shared/processed/reviews_clean_noemoji.csv dan shared/results/preprocessing_summary_noemoji.csv.",
    "tanpa GPU, beberapa menit (termasuk tingkat pemotongan token)",
    "Korpus akhir harus 14.182 baris. Perhatikan persentase teks sangat pendek dan persentase ulasan yang "
    "terpotong pada 128 token.",
    "Kata informal di luar Kamus Alay dibiarkan apa adanya dan diproses tokenizer sebagai potongan subword "
    "(keterbatasan penelitian). Ulasan pendek seperti 'buruk' tetap dipakai; ambiguitas teks dan rating "
    "ditangani pada tahap deteksi noise, bukan praproses."
)
code("""
if drive_io.is_verified(config.CLEAN_TEXT_FILE):
    df_clean = pd.read_csv(config.CLEAN_TEXT_FILE)
    print(f"[OK] reviews_clean_noemoji.csv sudah ada: {len(df_clean)} baris.")
else:
    df_clean, prep_summary = preprocess.run_preprocessing()
    display(pd.Series(prep_summary))
""")
code("""
from src.textgroups import length_group, length_group_order
kelompok = pd.Series(length_group(df_clean["cleaned_text"].values)).value_counts()
display(kelompok.reindex(length_group_order()).rename("n_baris").to_frame()
        .assign(persen=lambda t: (t["n_baris"] / len(df_clean) * 100).round(2)))
selfcheck.check_preprocessing()
""")

# ======================================================================
# 5. K-FOLD LUAR
# ======================================================================
section(
    5, "Pembagian K-Fold luar (K = 3, 5, 10) dan bukti nol overlap",
    "Untuk tiap K, korpus dibagi berkelompok menurut teks bersih dan stratified menurut rating mayoritas grup "
    "(seri memakai rating terkecil; shuffle, seed 42). Pada fold f, fold ke-f menjadi data uji, sisanya dipecah "
    "berkelompok menjadi data latih (90 persen) dan validasi (10 persen). Setiap baris menjadi data uji tepat "
    "satu kali pada tiap K.",
    "Subbab 3.4 dan Gambar 3.3.",
    "shared/processed/reviews_clean_noemoji.csv.",
    "runs/K{K}/fold{f}/data/split_{train,val,test}.csv, runs/K{K}/fold_assignment.csv, runs/K{K}/fold_summary.csv.",
    "tanpa GPU, kurang dari 1 menit",
    "Kolom overlap_* harus 0 pada semua fold. Jumlah data uji seluruh fold harus sama dengan jumlah korpus.",
    "Data uji tidak pernah disentuh proxy, Confident learning, maupun pruning."
)
code("""
df_trains = {}
for K in config.K_FOLD_VALUES:
    df_trains[K] = data_split.create_folds(K)
    display(pd.read_csv(config.KPaths(K).summary_file)[["K", "fold", "n_train", "n_val", "n_test"]])
    selfcheck.check_folds(K)
df_train_main = df_trains[config.MAIN_K][config.MAIN_FOLD - 1]
""")

# ======================================================================
# 6. FOLD UTAMA
# ======================================================================
section(
    6, "Fold utama: P4, diagnostik, dan ablasi proxy P1 sampai P4",
    "Pada data latih fold utama (K = 5, fold 1): (a) P4 (IndoBERT fine-tuned, CORN, temperature scaling) dengan "
    "K dalam = 5 berkelompok menurut teks menghasilkan probabilitas out-of-sample; (b) Confident learning dan "
    "pemilihan metode filter; (c) tiga varian data latih; (d) diagnostik jarak ordinal per kelas rating dan "
    "proporsi ter-flag per kelompok panjang teks; (e) ablasi P1 (embedding beku [CLS] + Logistic Regression "
    "terkalibrasi), P2 (embedding beku mean-pooling + Logistic Regression terkalibrasi), dan P3 (IndoBERT "
    "fine-tuned, Cross-Entropy) dengan skema fold dalam yang identik.",
    "Subbab 3.5 (Tabel 3.3 dan aturan keputusan P4), 3.6, 3.8 (jalur pertama), 2.1.8 (kalibrasi).",
    "runs/K5/fold1/data/split_train.csv.",
    "runs/K5/fold1/{proxy, diagnostics, noise, cleaned, ablation}/ dan model proxy di runs/K5/fold1/models/proxy/.",
    "P4 dan P3 masing-masing sekitar 50 menit; P1 dan P2 beberapa menit",
    "Tabel ablasi memuat P1 sampai P4. Bila P1 dan P2 tidak jauh berbeda dari P4, hal itu dinyatakan sebagai "
    "bukti yang melemahkan argumen penyelarasan arsitektural. P4 tetap dipakai kecuali didominasi P3 secara "
    "konsisten pada QWK dan MAE dengan selisih meyakinkan.",
    "P1, P2, dan P3 tidak menghasilkan varian data maupun sampel validasi manusia. P4 fold utama dipakai ulang "
    "pada bagian 8 (tidak dilatih dua kali)."
)
md("### 6.1 P4, Confident learning, varian data, dan diagnostik (fold utama)")
code("""
out_p4_main = pipeline.step_p4(ctx_main, df_train_main)
ev_p4 = out_p4_main["eval"]
display(ev_p4["per_class"])
display(out_p4_main["noise_by_class"])
display(out_p4_main["flag_by_length"])
display(pd.Series(out_p4_main["variant_stats"]))
""")
md("### 6.2 Ablasi proxy P1, P2, P3 dibandingkan P4")
code("""
ablation_table = pipeline.step_ablation(ctx_main, df_train_main, ev_p4)
display(ablation_table)
""")
code("""
selfcheck.check_p4(ctx_main, expect_models=SALIN_MODEL_PROXY_KE_DRIVE)
selfcheck.check_ablation(ctx_main, expect_models=SALIN_MODEL_PROXY_KE_DRIVE)
""")

# ======================================================================
# 7. BERKAS ANOTASI
# ======================================================================
section(
    7, "Pembuatan berkas anotasi: validasi manusia dan subset uji emas",
    "Membuat empat berkas buta: validasi manusia penilai 1 (100 baris ter-flag P4 fold utama, stratified per bin "
    "jarak ordinal) dan penilai 2 (30 baris acak dari sampel yang sama); uji emas penilai 1 (100 baris dari "
    "korpus tanpa teks konflik dan tanpa sampel validasi manusia, stratified menurut rating) dan penilai 2 "
    "(30 baris acak).",
    "Subbab 3.7, 3.10, dan Tabel 3.4 (rubrik).",
    "runs/K5/fold1/noise/flagged_rows_P4_K5.csv dan shared/processed/reviews_clean_noemoji.csv.",
    "annotations/validasi_manusia_K5_fold1_penilai{1,2}.csv, annotations/uji_emas_penilai{1,2}.csv, masing-masing "
    "dengan sidecar hash.",
    "tanpa GPU, kurang dari 1 menit; waktu anotasi bergantung pada penilai",
    "Unduh keempat berkas, isi sesuai rubrik di bawah, lalu letakkan kembali di folder annotations dengan nama "
    "yang sama. Penilai 2 tidak boleh melihat berkas penilai 1.",
    "Berkas anotasi tidak pernah ditimpa. Alur A memakai kembali berkas yang sudah ada setelah verifikasi hash; "
    "alur B membuat berkas baru dan berhenti bila berkas sudah ada."
)
md("""
### Rubrik penilaian (Tabel 3.4)

| Rating | Ciri isi teks |
| --- | --- |
| 1 | Kekecewaan berat atau kemarahan; aplikasi atau layanan dinilai gagal, merugikan, atau tidak dapat dipakai, sering disertai ajakan untuk tidak memakai aplikasi |
| 2 | Dominan negatif dengan keluhan yang jelas, tetapi masih ada pengakuan kecil atas sisi baik atau harapan perbaikan |
| 3 | Netral, atau campuran yang seimbang antara pujian dan keluhan, atau saran tanpa penilaian yang tegas |
| 4 | Dominan positif dengan catatan kecil, saran perbaikan, atau kekurangan minor |
| 5 | Pujian penuh tanpa keluhan berarti, menunjukkan kepuasan tinggi atau rekomendasi |
| Tidak dapat ditentukan | Rating yang wajar bergantung pada informasi di luar teks, misalnya status transaksi yang masih berjalan |

**Validasi manusia** (kolom human_verdict). Penilai melihat teks hasil praproses dan rating asli, lalu menilai
apakah rating itu sesuai isi teks menurut rubrik: noise (rating tidak sesuai), not_noise (rating sesuai), atau
ambiguous (bergantung pada informasi di luar teks, atau tidak dapat diputuskan).

**Uji emas** (kolom gold_rating). Rating asli disembunyikan. Penilai memberi rating 1 sampai 5 menurut rubrik,
atau tidak_dapat_ditentukan.
""")
code("""
df_noise_main = pd.read_csv(os.path.join(ctx_main.noise_dir, "flagged_rows_P4_K5.csv"))
df_clean = pd.read_csv(config.CLEAN_TEXT_FILE)
cochran_hv = human_validation.report_sample_size(df_noise_main)

if ALUR_ANOTASI == "A":
    human_validation.verify_annotation(df_noise_main)
    gold.verify(df_clean, human_validation.sample_ids())
elif ALUR_ANOTASI == "B":
    hv1, hv2 = human_validation.create_sample(ctx_main, df_noise_main)
    em1, em2 = gold.create_sample(df_clean, human_validation.sample_ids())
else:
    raise ValueError("ALUR_ANOTASI harus 'A' atau 'B'")
""")
code("""
selfcheck.check_annotation()
selfcheck.check_gold_annotation()
""")
code("""
# Unduh berkas anotasi (Colab). Pada mode lokal, berkas ada di folder annotations.
for k in ("hv_penilai1", "hv_penilai2", "emas_penilai1", "emas_penilai2"):
    drive_io.download_if_colab(config.ANNOT_FILES[k])
""")

# ======================================================================
# 8. SELURUH FOLD
# ======================================================================
section(
    8, "Seluruh fold: P4 pada data latih, Confident learning, tiga varian data, dan enam skenario",
    "Untuk setiap fold pada setiap K: (a) P4 dengan K dalam = 5 berkelompok menurut teks pada data latih fold itu; "
    "(b) Confident learning (min_examples_per_class = 20), memilih metode filter yang jumlah flag-nya paling dekat "
    "dengan num_label_issues() varian off_diagonal_calibrated; (c) resolusi konflik teks identik pada data latih; "
    "(d) varian raw, hard-pruned, dan severity-pruned (jarak ordinal 2 atau lebih); (e) pelatihan M1 sampai M6 "
    "dengan satu seed bobot (42); (f) prediksi pada data uji fold (label asli).",
    "Subbab 3.6, 3.8 (langkah operasional varian), 3.9 (Tabel 3.5 dan 3.6).",
    "runs/K{K}/fold{f}/data/split_{train,val,test}.csv.",
    "Per fold: cleaned/train_{raw,hard,severe}.csv, noise/, diagnostics/, predictions/{skenario}__seed42.csv, "
    "training/{skenario}__seed42.json, models/{skenario}__seed42_best.pt, dan models/proxy/ (model P4 per fold dalam).",
    "sekitar 1,7 jam per fold pada T4: K = 5 sekitar 8,5 jam, K = 3 sekitar 4 jam, K = 10 sekitar 18,5 jam",
    "Tiap sel menjalankan satu K dan melanjutkan otomatis: unit yang sudah selesai tidak dilatih ulang dan log-nya "
    "ditampilkan ulang dengan penanda [LANJUT]. Penanda [MODEL] menunjukkan lokasi model di Drive. "
    "M1 dan M4 adalah baseline (Subbab 3.9).",
    "Sel panjang. Bila runtime putus, jalankan ulang sel 1.1 dan 1.2 (LANJUTKAN_EKSEKUSI = True), lalu sel 5 "
    "(memuat fold) dan sel yang terhenti."
)
md("### 8.1 K = 5 (fold utama sudah memiliki P4 dari bagian 6)")
code("""
pipeline.run_all_folds(5, df_trains[5], SEEDS, copy_ckpt_to_drive=SALIN_CHECKPOINT_KE_DRIVE)
for fp in config.KPaths(5).folds:
    selfcheck.check_p4(fp, expect_models=SALIN_MODEL_PROXY_KE_DRIVE)
    selfcheck.check_training(fp, expect_models=SALIN_CHECKPOINT_KE_DRIVE)
""")
md("### 8.2 K = 3")
code("""
pipeline.run_all_folds(3, df_trains[3], SEEDS, copy_ckpt_to_drive=SALIN_CHECKPOINT_KE_DRIVE)
for fp in config.KPaths(3).folds:
    selfcheck.check_p4(fp, expect_models=SALIN_MODEL_PROXY_KE_DRIVE)
    selfcheck.check_training(fp, expect_models=SALIN_CHECKPOINT_KE_DRIVE)
""")
md("### 8.3 K = 10")
code("""
pipeline.run_all_folds(10, df_trains[10], SEEDS, copy_ckpt_to_drive=SALIN_CHECKPOINT_KE_DRIVE)
for fp in config.KPaths(10).folds:
    selfcheck.check_p4(fp, expect_models=SALIN_MODEL_PROXY_KE_DRIVE)
    selfcheck.check_training(fp, expect_models=SALIN_CHECKPOINT_KE_DRIVE)
""")
code("""
# Unduhan cadangan (boleh dilewati)
bk = drive_io.export_backup_zip(config.DRIVE_ROOT, f"cadangan_bagian8_{RUN_TAG}.zip")
print(bk)
drive_io.download_if_colab(bk["zip_path"])
""")

# ======================================================================
# 9. ANALISIS GABUNGAN PER K
# ======================================================================
section(
    9, "Analisis gabungan per K: Wilcoxon, effect size, arah per fold, dan sensitivitas",
    "Untuk tiap K, prediksi seluruh fold digabung (tiap baris diuji tepat sekali). Dihitung: hasil enam skenario "
    "(gabungan dan per fold); uji Wilcoxon Signed-Rank dua arah atas absolute error per baris (zero_method zsplit) "
    "dengan koreksi Holm-Bonferroni atas lima hipotesis; effect size MAE dan selisih QWK dengan CI bootstrap 95 "
    "persen (2.000 resampel, seed 42); jumlah fold yang arah efeknya sama dengan arah gabungan; jumlah baris "
    "konflik per fold; metrik tanpa baris konflik; dan metrik per kelompok panjang teks.",
    "Subbab 3.3 butir 9, 3.11, 3.12 (Tabel 3.7, 3.8, 3.9).",
    "Berkas prediksi tersimpan (tanpa memuat ulang checkpoint).",
    "runs/K{K}/significance/{hasil_gabungan_enam_skenario, hasil_per_fold, efek_per_fold, significance_test, "
    "effect_sizes_mae, qwk_effect, tabel_panjang_efek, jumlah_baris_konflik_per_fold, "
    "sensitivitas_tanpa_baris_konflik, metrik_per_kelompok_panjang}.csv.",
    "tanpa GPU, beberapa menit per K",
    "H0 tiap hipotesis: median selisih absolute error = 0 dan selisih QWK = 0. H0 absolute error ditolak bila "
    "p-value terkoreksi Holm < 0,05; H0 QWK ditolak bila CI bootstrap 95 persen tidak memuat nol. Untuk MAE, "
    "selisih (A minus B) negatif berarti A lebih baik; untuk QWK, selisih positif berarti A lebih baik.",
    "QWK tidak dapat didekomposisi per baris sehingga tidak diuji dengan Wilcoxon. Analisis tanpa baris konflik "
    "dan per kelompok panjang bersifat deskriptif dan tidak menggantikan pengujian utama."
)
for K in (3, 5, 10):
    md(f"### 9.{(3, 5, 10).index(K) + 1} K = {K}")
    code(f"""
out_sig_{K} = pipeline.step_analysis({K})
display(out_sig_{K}["final"]); display(out_sig_{K}["sig"]); display(out_sig_{K}["eff"]); display(out_sig_{K}["qwk"])
display(out_sig_{K}["n_conflict"])
display(out_sig_{K}["sensitivity"].pivot(index="Model", columns="data_uji", values=["MAE", "QWK"]))
display(out_sig_{K}["by_length"].pivot(index="Model", columns="kelompok_panjang", values="MAE"))
selfcheck.check_significance({K})
""")

# ======================================================================
# 10. KONSISTENSI
# ======================================================================
section(
    10, "Konsistensi lintas K dan putusan hipotesis",
    "Menerapkan aturan keputusan dua tingkat yang ditetapkan sebelum melihat hasil (di bawah) pada ketiga nilai K.",
    "Subbab 3.4 dan 3.12 (prinsip keempat dan Tabel 3.9).",
    "runs/K{3,5,10}/significance/tabel_panjang_efek.csv.",
    "shared/results/ringkasan_kfold/{tabel_panjang_semua_K, putusan_per_K, ringkasan_konsistensi, "
    "wilcoxon_berdampingan_per_K}.csv.",
    "kurang dari 1 menit",
    "putusan_per_K menunjukkan apakah tiap K mendukung temuan. ringkasan_konsistensi memberi putusan akhir per "
    "hipotesis dan metrik. Hasil Wilcoxon per K dilaporkan berdampingan dan tidak digabung.",
    "Ketiga K memakai korpus yang sama sehingga bukan replikasi independen."
)
md("""
### Aturan keputusan (ditetapkan SEBELUM menjalankan sel di bawah)

**Tingkat 1, per nilai K.** Temuan TERDUKUNG bila (a) CI 95 persen bootstrap atas sampel gabungan tidak melewati
nol, dan (b) arah efek per fold sama dengan arah gabungan pada sekurangnya ceil(0,8 K) fold (K = 3: 3 fold,
K = 5: 4 fold, K = 10: 8 fold).

**Tingkat 2, lintas K.** Temuan KONSISTEN bila TERDUKUNG dengan arah yang sama pada sekurangnya 2 dari 3 nilai K.
Selain itu TIDAK KONSISTEN.

**Arah.** Untuk MAE, selisih (A minus B) negatif berarti model A lebih baik. Untuk QWK, selisih positif berarti
model A lebih baik.

**Larangan.** Semua K dan semua fold dilaporkan, tidak ada pemilihan K atau fold berdasarkan hasil, dan p-value
tidak digabung antar K.
""")
code("""
long_all, consistency_table, putusan_per_k, wilcoxon_wide = pipeline.consistency_summary()
display(consistency_table)
display(putusan_per_k)
display(wilcoxon_wide)
""")
code("""
selfcheck.check_consistency()
""")
code("""
bk = drive_io.export_backup_zip(config.DRIVE_ROOT, f"cadangan_bagian10_{RUN_TAG}.zip")
print(bk)
drive_io.download_if_colab(bk["zip_path"])
""")

# ======================================================================
# 11. HASIL ANOTASI
# ======================================================================
section(
    11, "Hasil anotasi: validasi manusia, kappa antarpenilai, dan evaluasi subset uji emas",
    "Validasi manusia: kesepakatan Confident learning dan penilai 1 (keseluruhan dan per bin jarak ordinal), serta "
    "Cohen's kappa antarpenilai pada 30 baris overlap dengan CI bootstrap. Uji emas: proporsi tidak dapat "
    "ditentukan, quadratic-weighted kappa antarpenilai, metrik enam skenario terhadap label emas dan label asli "
    "pada baris yang sama per K, selisih H1 sampai H5 dengan CI bootstrap, dan perbandingan arah dengan seluruh "
    "data uji.",
    "Subbab 3.7, 3.8 (jalur kedua), 3.10, 3.11 (tahap ketiga dan keempat).",
    "Keempat berkas anotasi yang sudah terisi, dan prediksi out-of-fold seluruh K.",
    "runs/K5/fold1/validation/*.csv dan shared/results/uji_emas/*.csv.",
    "tanpa GPU, beberapa menit",
    "Kesepakatan dibahas deskriptif-komparatif tanpa ambang lulus atau gagal. Kappa pada 30 baris ditafsirkan "
    "sebagai indikasi. Uji emas tanpa uji Wilcoxon formal kedua: arah yang sama dengan seluruh data uji menguatkan "
    "kesimpulan H1 sampai H5, arah berbeda dilaporkan sebagai temuan yang membatasi generalisasi.",
    "Bila berkas anotasi belum lengkap, sel mencetak [MENUNGGU ANOTASI] dan tidak menulis apa pun. Jalankan ulang "
    "setelah anotasi selesai."
)
md("### 11.1 Validasi manusia (Subbab 3.7)")
code("""
df_noise_main = pd.read_csv(os.path.join(ctx_main.noise_dir, "flagged_rows_P4_K5.csv"))
try:
    summary_hv, breakdown_hv = human_validation.compute_agreement(ctx_main, df_noise_main)
    display(summary_hv); display(breakdown_hv)
    kappa_hv, silang_hv = human_validation.compute_interrater_kappa(ctx_main, df_noise_main)
    display(kappa_hv); display(silang_hv)
except ValueError as e:
    if "BELUM LENGKAP" in str(e):
        print("[MENUNGGU ANOTASI]", e)
    else:
        raise
""")
md("### 11.2 Subset uji emas (Subbab 3.10)")
code("""
df_clean = pd.read_csv(config.CLEAN_TEXT_FILE)
try:
    prop_und, kappa_emas = gold.compute_rater_agreement(df_clean, human_validation.sample_ids())
    display(prop_und); display(kappa_emas)
    for K in config.K_FOLD_VALUES:
        metr_emas, eff_emas = gold.evaluate_K(K)
        print(f"\\nK = {K}")
        display(metr_emas.pivot(index="Model", columns="label", values=["MAE", "QWK", "peringkat_QWK"]))
        display(eff_emas[eff_emas["label"] == "emas"])
    arah_emas = gold.direction_check()
    display(arah_emas)
    selfcheck.check_gold_results()
except ValueError as e:
    if "BELUM LENGKAP" in str(e):
        print("[MENUNGGU ANOTASI]", e)
    else:
        raise
""")

# ======================================================================
# 12. RINGKASAN AKHIR
# ======================================================================
section(
    12, "Ringkasan akhir",
    "Memetakan setiap berkas keluaran ke subbab proposal dan bagian Bab IV yang akan memakainya, serta menampilkan "
    "tabel kunci dari berkas (bukan dari variabel sesi).",
    "Seluruh Bab III.",
    "Seluruh berkas keluaran.",
    "Tabel peta keluaran (ditampilkan).",
    "kurang dari 1 menit",
    "Kolom 'ada' harus bernilai ya untuk seluruh berkas yang relevan.",
    "preserved/scraping_summary.csv dan berkas anotasi berasal dari luar komputasi run ini."
)
code("""
output_map = summary.build_output_map()
display(output_map)
""")
code("""
for nama, path in [
    ("Ablasi proxy P1 sampai P4 (fold utama)", os.path.join(ctx_main.ablation_dir, "proxy_ablation_table.csv")),
    ("Hasil gabungan enam skenario K=5", os.path.join(config.KPaths(5).significance_dir, "hasil_gabungan_enam_skenario.csv")),
    ("Uji signifikansi H1 sampai H5 K=5", os.path.join(config.KPaths(5).significance_dir, "significance_test.csv")),
    ("Konsistensi lintas K", os.path.join(config.SUMMARY_DIR, "ringkasan_konsistensi.csv")),
    ("Kesepakatan validasi manusia", os.path.join(ctx_main.validation_dir, "human_validation_summary.csv")),
    ("Arah uji emas vs seluruh data uji", os.path.join(config.GOLD_DIR, "perbandingan_arah_uji_emas.csv")),
]:
    print("\\n" + nama)
    if drive_io.is_verified(path):
        display(pd.read_csv(path))
    else:
        print("[PERINGATAN] belum ada:", path)
""")
md("""
### 12.1 Tampilkan ulang seluruh log pelatihan dari Drive

Sel ini hanya membaca: menampilkan log P4 per fold dalam dan log epoch M1 sampai M6 di setiap fold luar,
beserta lokasi model di Drive. Dapat dijalankan kapan saja, termasuk pada runtime CPU. Untuk menampilkan
sebagian, ubah TAMPIL_K (misalnya [5]) dan TAMPIL_FOLD (misalnya [1]). Tabel df_epoch dapat dipakai untuk
kurva pelatihan di Bab IV.
""")
code("""
TAMPIL_K = [5, 3, 10]
TAMPIL_FOLD = None          # None = semua fold
df_epoch = summary.print_training_logs(ks=TAMPIL_K, folds=TAMPIL_FOLD, show_proxy=True)
# Simpan tabel epoch ke disk Colab (bukan ke folder data) lalu unduh bila diperlukan:
# df_epoch.to_csv("/content/jejak_epoch_semua.csv", index=False)
""")

# ======================================================================
# 13. MANIFEST
# ======================================================================
section(
    13, "Manifest hasil dan unduhan cadangan",
    "Mencatat SHA-256 seluruh berkas hasil sebagai bukti integritas run, lalu mengunduh cadangan zip.",
    "Subbab 3.2 (prinsip penguncian) dan 3.13.",
    "Seluruh berkas di runs, shared, logs, annotations, dan preserved.",
    "shared/results/results_manifest.csv; berkas zip lokal.",
    "kurang dari 2 menit",
    "Manifest memuat jalur, ukuran, dan SHA-256 tiap berkas. Berkas manifest sendiri tidak ikut di dalamnya. "
    "Berkas model (.pt, .joblib) tidak di-hash ulang karena SHA-256-nya sudah tercatat di berkas json dan npz "
    "yang ikut masuk manifest.",
    "Jalankan hanya setelah seluruh bagian, termasuk bagian 11, selesai. Sel ini menolak berjalan bila hasil "
    "anotasi belum ada. Manifest tidak pernah ditimpa."
)
code("""
syarat_anotasi = [os.path.join(ctx_main.validation_dir, "human_validation_summary.csv"),
                  os.path.join(config.GOLD_DIR, "perbandingan_arah_uji_emas.csv")]
belum = [p for p in syarat_anotasi if not drive_io.is_verified(p)]
if belum:
    print("[DILEWATI] Manifest belum dibuat karena hasil anotasi (bagian 11) belum ada:")
    for p in belum:
        print("  -", os.path.relpath(p, config.DRIVE_ROOT))
    print("Jalankan bagian 11 setelah anotasi lengkap, lalu jalankan sel ini.")
else:
    manifest_df, manifest_res = summary.build_results_manifest()
    print(manifest_res)
    display(manifest_df.head(30))
""")
code("""
bk = drive_io.export_backup_zip(config.DRIVE_ROOT, f"cadangan_final_{RUN_TAG}.zip")
print(bk)
drive_io.download_if_colab(bk["zip_path"])
print("[OK] Notebook selesai. Simpan berkas zip cadangan di luar folder data.")
""")


def main():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "skripsi_final.ipynb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    nb = new_notebook(cells=CELLS)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
        "accelerator": "GPU",
    }
    nbformat.validate(nb)
    nbformat.write(nb, out)
    print(f"[OK] Notebook ditulis: {out} ({len(CELLS)} sel)")


if __name__ == "__main__":
    sys.exit(main())
