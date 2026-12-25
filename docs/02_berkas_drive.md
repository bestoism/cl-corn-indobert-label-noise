# Daftar Berkas Drive (desain K-Fold)

Analisis dilakukan terhadap kode. Berkas disebut DIPERTAHANKAN hanya bila tidak dapat dibuat ulang dari
data raw dan lexicon oleh notebook.

## DIPERTAHANKAN

| Berkas | Alasan |
| --- | --- |
| data/raw/all_reviews_master.csv (dan berkas per aplikasi bila ada) | Instruksi dosen. Scraping tidak boleh diulang (hasil berbeda, penguncian rusak) |
| lexicon/slang_base.csv | Instruksi dosen. Notebook tidak mengunduh kamus. JANGAN menaruh slang_domain.csv: bila ada, kode ikut memakainya dan korpus akhir tidak lagi 14.182 baris |
| preserved/scraping_summary.csv | Jumlah ulasan diperiksa dan dibuang oleh filter bahasa per (aplikasi, rating) hanya tercatat saat scraping. Wajib dilaporkan di Bab III |
| preserved/dataset_manifest_original.json | Catatan waktu penguncian korpus asli (locked_at). Hash dan jumlah baris sudah ada di kode, tetapi waktu penguncian tidak dapat direkonstruksi |
| annotations/validasi_manusia_K5_fold1_penilai{1,2}.csv, annotations/uji_emas_penilai{1,2}.csv, beserta .sidecar.json | Input manusia (dua penilai). Dipakai kembali hanya bila hash dasar sampel cocok dengan run ini (alur A) |

Berkas anotasi lama (human_validation_sample*.csv, gold_test_sample*.csv, dan human_validation_kfold_K5_fold1.csv) berasal dari desain split tunggal dan korpus
dengan terjemahan emoji. Berkas itu tidak dipakai dan tidak bertabrakan karena nama berkas baru berbeda. Boleh dibiarkan atau
dipindahkan sebagai arsip.

Opsional (bukan keharusan teknis): scrape_state dan data/raw/_checkpoints. Dipertahankan hanya bila peneliti ingin
dokumentasi proses scraping. Notebook tidak memakainya dan audit mengklasifikasikan scrape_state sebagai DIPERBOLEHKAN.

## DAPAT DIBUAT ULANG (aman dihapus sebelum run murni)

| Berkas lama | Mengapa dapat dibuat ulang |
| --- | --- |
| date_distribution_per_app_rating.csv, text_length_summary.csv, duplicate_review_texts.csv | Dihitung dari master (src/quality_report.py) |
| Seluruh results/eda (tabel dan gambar) | Dihitung dari master |
| dataset_manifest.json hasil run lama | Hash dan jumlah baris kini diverifikasi terhadap konstanta di kode. Manifest hasil run diganti shared/results/corpus_verification.json |
| Penanda bahasa terlalu pendek (n_too_short_for_detect) | Dapat dihitung dari kolom detected_lang pada master (06_penanda_bahasa_terlalu_pendek_dari_master.csv). Yang TIDAK dapat dibuat ulang hanyalah n_checked dan n_lang_dropped |
| shared/processed/reviews_clean_noemoji.csv, runs/K*/fold*/data, preprocessing_summary_noemoji.csv | Deterministik dari raw dan lexicon |
| proxy_cache (embedding, OOF) | Dihitung ulang oleh run |
| cleaned (varian data per proxy) | Dibuat ulang; hanya P4 yang menghasilkan varian |
| models_ckpt (desain lama) | Checkpoint desain lama. Pada desain ini model disimpan di runs/K*/fold*/models/ oleh run itu sendiri |
| results (ablasi, hasil gabungan per K, significance_test, effect size, putusan konsistensi) | Dibangun ulang dari berkas unik per unit |
| logs/experiment_progress.json | Diganti berkas unik per unit |
| human_validation_result, human_validation_per_bin, human_validation_summary, kappa_antarpenilai, shared/results/uji_emas | Diturunkan dari anotasi dan run |

## DIHAPUS

Semua berkas pada daftar "dapat dibuat ulang" di atas, ditambah:
- Folder skenario ganda dengan nama seperti "M4_Baseline_CORN (1)" dan salinan berakhiran " (1)" atau berawalan "Salinan".
- Berkas progress JSON bersalinan banyak.
- Folder lama SKRIPSI_CORN bila tidak dipakai lagi (pindahkan dahulu berkas pada daftar DIPERTAHANKAN ke folder baru).

Gunakan sel pembersihan pada notebook bagian 1.3. Sel itu dry run sebagai bawaan dan tidak pernah menghapus
raw, lexicon, preserved, dan annotations.

## Penataan di folder SKRIPSI_CORN_CL_FINAL sebelum run

```
SKRIPSI_CORN_CL_FINAL/
  data/raw/all_reviews_master.csv
  lexicon/slang_base.csv
  preserved/scraping_summary.csv
  preserved/dataset_manifest_original.json
  annotations/                    (kosong untuk run baru dengan alur B)
```

Setelah run, setiap fold luar memiliki folder models/:

```
runs/K{K}/fold{f}/models/
  M1_Baseline_CE__seed42_best.pt  sampai  M6_CleanedSevere_CORN__seed42_best.pt
  proxy/finetuned_corn__K5__fold{1..5}.pt          (model P4 tiap fold dalam)
runs/K5/fold1/models/proxy/
  finetuned_ce__K5__fold{1..5}.pt                  (P3, fold utama saja)
  frozen_cls_lr__K5__fold{1..5}.joblib             (P1)
  frozen_meanpool_lr__K5__fold{1..5}.joblib        (P2)
```

Ruang Drive yang dibutuhkan sekitar 105 GB (108 model akhir dan 95 model proxy, masing-masing sekitar 500 MB).
SHA-256 tiap model dicatat di training/*.json (model akhir) dan proxy/*.npz (model proxy).

Catatan penting untuk run K-Fold:
- Folder runs/split_seed*, shared/processed/reviews_clean.csv, dan shared/results/* hasil run lama TIDAK kompatibel dengan desain ini.
  Audit mode awal akan menghentikan eksekusi bila folder runs, shared, dan logs lama masih ada. Pindahkan ke arsip di luar folder
  proyek, atau gunakan sel pembersihan (bagian 1.4, dry run dahulu).
- Korpus berubah (emoji dihapus, ulasan yang hanya berisi emoji digugurkan), sehingga anotasi lama tidak dapat diverifikasi hash-nya.
  Validasi manusia dan uji emas dibuat ulang (alur B) dengan dua penilai.
- Versi pasca seminar proposal mengubah pembagian fold (aturan seri rating terkecil) dan fold dalam proxy
  (berkelompok menurut teks). Seluruh hasil run awal harus dibersihkan (sel 1.3 notebook). Pindahkan dahulu zip
  cadangan run awal (folder local_data/_local_work) ke luar folder data bila ingin disimpan.

## Paragraf untuk dosen

"Yang dimaksud run murni dalam penelitian ini adalah bahwa seluruh hasil komputasi, yaitu praproses, pembagian data,
probabilitas proxy classifier, deteksi label noise, varian data bersih, model, prediksi, dan uji statistik, dibangun
ulang dari awal pada satu eksekusi dari data raw dan kamus slang. Notebook tidak memuat cache, checkpoint, atau hasil
dari eksekusi sebelumnya. Berkas yang dipertahankan bukan cache karena tidak dihasilkan oleh komputasi pipeline. Data
raw dan kamus adalah masukan penelitian. Ringkasan penyaringan bahasa hanya dapat berasal dari proses scraping yang
tidak boleh diulang karena hasilnya akan berbeda. Berkas anotasi adalah penilaian manusia yang tidak dapat direproduksi
oleh komputasi, dan hanya dipakai kembali setelah hash daftar review_id pada berkas tersebut terbukti identik dengan
hasil eksekusi ini."
