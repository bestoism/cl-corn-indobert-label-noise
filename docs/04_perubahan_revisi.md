# Perubahan Kode terhadap Run Awal (Proposal Revisi)

| No | Subbab proposal | Perubahan | Berkas | Dampak pada hasil |
| --- | --- | --- | --- | --- |
| 1 | 3.4, 3.6 | Fold dalam proxy (K dalam = 5) memakai StratifiedGroupKFold berkelompok menurut teks bersih | src/data_split.py, src/proxy.py | Probabilitas proxy berubah, run ulang |
| 2 | 3.6 | Validasi internal untuk temperature scaling dipisah berkelompok menurut teks | src/data_split.py, src/proxy.py | Nilai T berubah |
| 3 | 3.4 | Rating mayoritas grup seri memakai rating terkecil (sebelumnya bergantung urutan pandas) | src/data_split.py | Penempatan fold berubah |
| 4 | 3.5, Tabel 3.3 | Ablasi P1 dan P2 dijalankan bersama P3 pada fold utama; tabel ablasi memuat P1 sampai P4 | src/pipeline.py, src/proxy.py | Tabel ablasi bertambah dua baris |
| 5 | 3.7 | Dua penilai: penilai 2 menilai 30 baris acak (random state 42); Cohen's kappa dengan CI bootstrap | src/human_validation.py | Keluaran baru kappa_antarpenilai.csv |
| 6 | 3.7 | Berkas anotasi hanya menampilkan teks hasil praproses (teks mentah tidak diperlihatkan) | src/human_validation.py | Protokol buta sesuai proposal |
| 7 | 3.10 | Subset uji emas 100 baris (tanpa teks konflik, tanpa sampel validasi manusia), dua penilai, QWK, evaluasi per K | src/gold.py | Folder baru shared/results/uji_emas |
| 8 | 3.11 | Jumlah baris konflik per fold dan metrik tanpa baris konflik | src/significance.py, src/textgroups.py | Tiga CSV baru per K |
| 9 | 3.3 butir 9 | Proporsi ter-flag dan metrik per kelompok panjang teks (1, 2 sampai 3, 4 sampai 10, lebih dari 10 kata) | src/diagnostics.py, src/significance.py | Deskriptif, tanpa membuang data |
| 10 | 3.3 | Praproses TIDAK berubah (tanpa filter jumlah kata minimum) | src/preprocess.py | Korpus tetap 14.182 baris |
| 11 | lingkungan | Folder kerja lokal dipindah ke local_work/ di luar folder data | src/config.py | Pembersihan tidak menghapus cache dan zip baru |
| 12 | notebook | Urutan: sampel anotasi dibuat setelah fold utama (bagian 7) sehingga anotasi paralel dengan pelatihan | scripts/build_notebook.py | Hasil anotasi dihitung di bagian 11 |

Yang tidak berubah: hash korpus, praproses, hiperparameter (Tabel 3.6), enam skenario (Tabel 3.5), lima
hipotesis dan aturan keputusan (Tabel 3.7 sampai 3.9), Confident learning dan pemilihan metode filter, ambang
severity 2.

## Tambahan: penyimpanan model dan log yang dapat ditampilkan ulang

- Model akhir M1 sampai M6 di setiap fold disimpan ke runs/K{K}/fold{f}/models/ (SALIN_CHECKPOINT_KE_DRIVE = True).
  SHA-256 model dicatat di berkas json unit, lalu salinan lokal Colab dihapus untuk menghemat disk.
- Model proxy tiap fold dalam disimpan ke runs/K{K}/fold{f}/models/proxy/ (SALIN_MODEL_PROXY_KE_DRIVE = True):
  P4 di semua fold, P3 dan P1, P2 di fold utama. SHA-256 dicatat di berkas npz fold.
- Loss per epoch proxy kini ikut disimpan di berkas npz fold.
- Saat sel dijalankan ulang, unit yang sudah selesai tidak dilatih ulang; log epoch, hasil uji, dan lokasi model
  ditampilkan ulang dari Drive dengan penanda [LANJUT]. Sel 12.1 menampilkan seluruh log kapan saja.
- Seed 42 ditetapkan ulang di awal setiap fold dalam proxy, sehingga fold yang dihitung ulang setelah runtime
  putus memakai keadaan RNG yang sama dengan eksekusi tanpa putus.
- Manifest (bagian 13) tidak meng-hash ulang berkas model (sekitar 105 GB); SHA-256 model sudah tercatat di
  berkas json dan npz yang masuk manifest. Sel manifest menolak berjalan sebelum hasil anotasi (bagian 11) ada.
- Metode, data, hiperparameter, dan analisis tidak berubah.

