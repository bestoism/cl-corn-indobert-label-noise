# Panduan Anotasi (Subbab 3.7 dan 3.10)

Ada empat berkas di folder annotations. Isi dengan Excel, LibreOffice, atau Google Sheets, lalu simpan
kembali sebagai CSV dengan NAMA YANG SAMA. Jangan menambah, menghapus, atau mengurutkan ulang baris, dan jangan
mengubah kolom review_id. Berkas sidecar (.sidecar.json) jangan diubah.

| Berkas | Penilai | Baris | Kolom yang diisi |
| --- | --- | --- | --- |
| validasi_manusia_K5_fold1_penilai1.csv | penilai 1 | 100 | human_verdict |
| validasi_manusia_K5_fold1_penilai2.csv | penilai 2 | 30 | human_verdict |
| uji_emas_penilai1.csv | penilai 1 | 100 | gold_rating |
| uji_emas_penilai2.csv | penilai 2 | 30 | gold_rating |

Penilai 2 mengisi secara independen dan tidak boleh melihat berkas penilai 1. Kolom catatan boleh diisi bebas.

## Rubrik (Tabel 3.4)

| Rating | Ciri isi teks |
| --- | --- |
| 1 | Kekecewaan berat atau kemarahan; aplikasi atau layanan dinilai gagal, merugikan, atau tidak dapat dipakai, sering disertai ajakan untuk tidak memakai aplikasi |
| 2 | Dominan negatif dengan keluhan yang jelas, tetapi masih ada pengakuan kecil atas sisi baik atau harapan perbaikan |
| 3 | Netral, atau campuran yang seimbang antara pujian dan keluhan, atau saran tanpa penilaian yang tegas |
| 4 | Dominan positif dengan catatan kecil, saran perbaikan, atau kekurangan minor |
| 5 | Pujian penuh tanpa keluhan berarti, menunjukkan kepuasan tinggi atau rekomendasi |
| Tidak dapat ditentukan | Rating yang wajar bergantung pada informasi di luar teks, misalnya status transaksi yang masih berjalan |

Rubrik adalah acuan konsistensi, bukan aturan pemetaan kata ke rating. Nilai isi ulasan secara utuh.

## Validasi manusia (kolom human_verdict)

Baca cleaned_text dan rating. Tentukan apakah rating itu sesuai isi teks menurut rubrik.

- `noise`: rating jelas tidak sesuai isi teks.
- `not_noise`: rating sesuai, atau masih wajar, untuk isi teks.
- `ambiguous`: rating yang wajar bergantung pada informasi di luar teks, atau teks tidak cukup untuk memutuskan.

## Uji emas (kolom gold_rating)

Rating asli disembunyikan. Baca cleaned_text, lalu isi `1`, `2`, `3`, `4`, `5`, atau `tidak_dapat_ditentukan`.

Setelah keempat berkas lengkap, jalankan bagian 11 notebook. Bila masih ada sel kosong, notebook mencetak
[MENUNGGU ANOTASI] beserta jumlah baris yang belum terisi.
