"""summary.py: peta keluaran ke subbab proposal dan Bab IV, manifest hasil, dan cadangan."""

import os

import pandas as pd

from src import config, drive_io

# (pola relatif terhadap DRIVE_ROOT, subbab proposal, tabel atau bagian, pemakaian pada Bab IV)
OUTPUT_MAP = [
    ("shared/results/corpus_verification.json", "3.2", "Penguncian korpus", "Bab III: bukti SHA-256 dan jumlah baris"),
    ("preserved/scraping_summary.csv", "3.2", "Filter bahasa per aplikasi dan rating (DIPERTAHANKAN)", "Bab III: Tabel 3.1"),
    ("shared/results/quality/02_distribusi_tanggal_per_app_rating.csv", "3.2", "Confound temporal", "Bab IV: karakteristik dan limitasi data"),
    ("shared/results/quality/03_panjang_teks_per_rating.csv", "3.2", "Panjang teks per rating", "Bab IV: validasi dugaan penetapan kuota"),
    ("shared/results/quality/04_teks_duplikat_persis_top200.csv", "3.2", "Duplikat persis", "Bab IV: indikasi template atau spam"),
    ("shared/results/quality/05_konflik_sebaran_selisih_rating.csv", "3.2, 3.3", "Teks identik rating berbeda", "Bab IV: ambiguitas alami (RQ1)"),
    ("shared/results/preprocessing_summary_noemoji.csv", "3.3", "Ringkasan praproses (emoji dihapus) dan truncation", "Bab III: Tabel 3.1 dan 3.2"),
    ("runs/K3/fold_summary.csv", "3.4", "Ringkasan fold K=3 dan bukti nol overlap", "Bab III: pembagian data"),
    ("runs/K5/fold_summary.csv", "3.4", "Ringkasan fold K=5 dan bukti nol overlap", "Bab III: pembagian data"),
    ("runs/K10/fold_summary.csv", "3.4", "Ringkasan fold K=10 dan bukti nol overlap", "Bab III: pembagian data"),
    ("runs/K5/fold1/ablation/proxy_ablation_table.csv", "3.5, 3.6", "Ablasi proxy P1 sampai P4 (fold utama, Tabel 3.3)", "Bab IV: risiko sirkularitas (RQ2)"),
    ("runs/K5/fold1/diagnostics/P4__finetuned_corn__K5__kualitas_per_kelas.csv", "3.6", "Kualitas proxy per kelas rating asli", "Bab IV: rujukan kualitas proxy"),
    ("runs/K5/fold1/diagnostics/P4__finetuned_corn__K5__temperature_per_fold.csv", "2.1.8, 3.6", "Temperature per fold dalam", "Bab IV: kalibrasi"),
    ("runs/K5/fold1/diagnostics/P4__jarak_ordinal_noise_per_kelas.csv", "3.8", "Jarak ordinal baris noise per kelas", "Bab IV: validasi ambang severity (jalur pertama)"),
    ("runs/K5/fold1/diagnostics/P4__flag_per_kelompok_panjang.csv", "3.3", "Proporsi ter-flag per kelompok panjang teks", "Bab IV: pengaruh teks pendek (RQ1)"),
    ("runs/K5/fold1/noise/variant_summary.csv", "3.6, 3.8", "Jumlah baris per varian data (fold utama)", "Bab IV: susut data per strategi pruning"),
    ("runs/K5/fold1/validation/human_validation_summary.csv", "3.7", "Kesepakatan manusia vs Confident learning", "Bab IV: RQ2"),
    ("runs/K5/fold1/validation/human_validation_per_bin.csv", "3.7, 3.8", "Kesepakatan per bin jarak ordinal", "Bab IV: validasi ambang severity (jalur kedua)"),
    ("runs/K5/fold1/validation/kappa_antarpenilai.csv", "3.7", "Cohen's kappa antarpenilai (30 baris)", "Bab IV: reliabilitas penilaian"),
    ("runs/K3/significance/hasil_gabungan_enam_skenario.csv", "3.11", "Hasil gabungan enam skenario (K=3)", "Bab IV: RQ3 dan RQ4"),
    ("runs/K3/significance/hasil_per_fold.csv", "3.11", "Hasil per fold (K=3)", "Bab IV: variasi antar fold"),
    ("runs/K3/significance/significance_test.csv", "3.12", "H1 sampai H5, Wilcoxon + Holm (K=3, Tabel 3.8)", "Bab IV: pengujian hipotesis"),
    ("runs/K3/significance/effect_sizes_mae.csv", "3.12", "Effect size MAE dan CI bootstrap (K=3)", "Bab IV: besaran efek"),
    ("runs/K3/significance/qwk_effect.csv", "3.12", "Selisih QWK dan CI bootstrap (K=3)", "Bab IV: metrik keputusan"),
    ("runs/K3/significance/sensitivitas_tanpa_baris_konflik.csv", "3.11", "Metrik dengan dan tanpa baris konflik (K=3)", "Bab IV: analisis sensitivitas"),
    ("runs/K3/significance/metrik_per_kelompok_panjang.csv", "3.3", "Metrik per kelompok panjang teks (K=3)", "Bab IV: pengaruh teks pendek"),
    ("runs/K5/significance/hasil_gabungan_enam_skenario.csv", "3.11", "Hasil gabungan enam skenario (K=5)", "Bab IV: RQ3 dan RQ4"),
    ("runs/K5/significance/hasil_per_fold.csv", "3.11", "Hasil per fold (K=5)", "Bab IV: variasi antar fold"),
    ("runs/K5/significance/significance_test.csv", "3.12", "H1 sampai H5, Wilcoxon + Holm (K=5, Tabel 3.8)", "Bab IV: pengujian hipotesis"),
    ("runs/K5/significance/effect_sizes_mae.csv", "3.12", "Effect size MAE dan CI bootstrap (K=5)", "Bab IV: besaran efek"),
    ("runs/K5/significance/qwk_effect.csv", "3.12", "Selisih QWK dan CI bootstrap (K=5)", "Bab IV: metrik keputusan"),
    ("runs/K5/significance/sensitivitas_tanpa_baris_konflik.csv", "3.11", "Metrik dengan dan tanpa baris konflik (K=5)", "Bab IV: analisis sensitivitas"),
    ("runs/K5/significance/metrik_per_kelompok_panjang.csv", "3.3", "Metrik per kelompok panjang teks (K=5)", "Bab IV: pengaruh teks pendek"),
    ("runs/K10/significance/hasil_gabungan_enam_skenario.csv", "3.11", "Hasil gabungan enam skenario (K=10)", "Bab IV: RQ3 dan RQ4"),
    ("runs/K10/significance/hasil_per_fold.csv", "3.11", "Hasil per fold (K=10)", "Bab IV: variasi antar fold"),
    ("runs/K10/significance/significance_test.csv", "3.12", "H1 sampai H5, Wilcoxon + Holm (K=10, Tabel 3.8)", "Bab IV: pengujian hipotesis"),
    ("runs/K10/significance/effect_sizes_mae.csv", "3.12", "Effect size MAE dan CI bootstrap (K=10)", "Bab IV: besaran efek"),
    ("runs/K10/significance/qwk_effect.csv", "3.12", "Selisih QWK dan CI bootstrap (K=10)", "Bab IV: metrik keputusan"),
    ("runs/K10/significance/sensitivitas_tanpa_baris_konflik.csv", "3.11", "Metrik dengan dan tanpa baris konflik (K=10)", "Bab IV: analisis sensitivitas"),
    ("runs/K10/significance/metrik_per_kelompok_panjang.csv", "3.3", "Metrik per kelompok panjang teks (K=10)", "Bab IV: pengaruh teks pendek"),
    ("shared/results/ringkasan_kfold/putusan_per_K.csv", "3.12", "Putusan per K (CI dan konsistensi arah per fold)", "Bab IV: stabilitas antar fold"),
    ("shared/results/ringkasan_kfold/ringkasan_konsistensi.csv", "3.12", "Konsistensi lintas K = 3, 5, 10", "Bab IV: kesimpulan akhir hipotesis"),
    ("shared/results/ringkasan_kfold/wilcoxon_berdampingan_per_K.csv", "3.12", "Wilcoxon per K (tidak digabung)", "Bab IV: pengujian hipotesis"),
    ("shared/results/uji_emas/proporsi_tidak_dapat_ditentukan.csv", "3.10", "Proporsi tidak dapat ditentukan dari teks", "Bab IV: batas prediksi berbasis teks"),
    ("shared/results/uji_emas/kappa_antarpenilai_uji_emas.csv", "3.10", "QWK antarpenilai uji emas", "Bab IV: reliabilitas label emas"),
    ("shared/results/uji_emas/perbandingan_arah_uji_emas.csv", "3.10", "Arah H1 sampai H5: label emas vs seluruh data uji", "Bab IV: pemeriksaan ketahanan"),
    ("logs/environment__*.json", "3.13", "Pencatatan lingkungan", "Bab III: alat dan lingkungan"),
]


def build_output_map():
    rows = []
    for rel, sub, tabel, bab4 in OUTPUT_MAP:
        full = os.path.join(config.DRIVE_ROOT, rel)
        if "*" in rel:
            import glob
            ada = len(glob.glob(full)) > 0
        else:
            ada = os.path.isfile(full) and os.path.getsize(full) > 0
        rows.append({"berkas": rel, "subbab_proposal": sub, "tabel_atau_bagian": tabel,
                     "pemakaian_bab_empat": bab4, "ada": "ya" if ada else "TIDAK"})
    return pd.DataFrame(rows)


def build_results_manifest(roots=None):
    """SHA-256 seluruh berkas hasil di bawah runs, shared, logs, annotations, dan preserved."""
    roots = roots or [config.RUNS_DIR, config.SHARED_DIR, config.LOGS_DIR, config.ANNOT_DIR, config.PRESERVED_DIR]
    manifest_path = os.path.join(config.SHARED_RESULTS_DIR, "results_manifest.csv")
    rows = []
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                if full == manifest_path:
                    continue
                rows.append({"berkas": os.path.relpath(full, config.DRIVE_ROOT),
                             "bytes": os.path.getsize(full), "sha256": drive_io.sha256_file(full)})
    df = pd.DataFrame(rows).sort_values("berkas").reset_index(drop=True)
    res = drive_io.write_once_csv(df, manifest_path)
    return df, res
