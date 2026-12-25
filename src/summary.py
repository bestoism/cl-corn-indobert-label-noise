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
    ("runs/K*/fold*/models/*_best.pt", "3.9", "Model akhir M1 sampai M6 per fold (SHA-256 di training/*.json)", "Lampiran: bukti model dan demo"),
    ("runs/K*/fold*/models/proxy/finetuned_corn__K5__fold*.pt", "3.6", "Model proxy P4 per fold dalam", "Lampiran: bukti model proxy"),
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


MODEL_EXTENSIONS = (".pt", ".joblib", ".tmp")


def build_results_manifest(roots=None):
    """
    SHA-256 seluruh berkas hasil di bawah runs, shared, logs, annotations, dan preserved.
    Berkas model (.pt, .joblib) tidak di-hash ulang di sini karena ukurannya ratusan GB bila
    dibaca dari Drive; SHA-256 tiap model sudah dicatat saat disimpan (berkas json unit untuk
    M1 sampai M6, berkas npz fold untuk proxy), dan berkas json/npz itu masuk ke manifest ini.
    """
    roots = roots or [config.RUNS_DIR, config.SHARED_DIR, config.LOGS_DIR, config.ANNOT_DIR, config.PRESERVED_DIR]
    manifest_path = os.path.join(config.SHARED_RESULTS_DIR, "results_manifest.csv")
    rows = []
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                if full == manifest_path or name.endswith(MODEL_EXTENSIONS):
                    continue
                rows.append({"berkas": os.path.relpath(full, config.DRIVE_ROOT),
                             "bytes": os.path.getsize(full), "sha256": drive_io.sha256_file(full)})
    df = pd.DataFrame(rows).sort_values("berkas").reset_index(drop=True)
    res = drive_io.write_once_csv(df, manifest_path)
    return df, res


def print_training_logs(ks=None, folds=None, show_proxy=True):
    """
    Menampilkan ulang seluruh log pelatihan dari Drive (hanya membaca): log proxy P4 per fold dalam
    dan log epoch M1 sampai M6 per fold luar, beserta status model di Drive. Mengembalikan tabel
    seluruh baris epoch (DataFrame) untuk kurva pelatihan di Bab IV.
    """
    import numpy as np
    from src import proxy, train
    ks = ks or config.K_FOLD_VALUES
    rows = []
    for K in ks:
        for fp in config.KPaths(K).folds:
            if folds and fp.fold not in folds:
                continue
            print(f"\n########## {fp.tag} ##########")
            if show_proxy:
                name = config.PROXY_REGISTRY[config.FINAL_PROXY_ID]["name"]
                for i in range(1, config.PROXY_CV_FOLDS + 1):
                    p = os.path.join(fp.proxy_dir, f"{name}__K{config.PROXY_CV_FOLDS}__fold{i}.npz")
                    if drive_io.is_verified(p):
                        proxy.print_saved_fold_log(fp, name, config.PROXY_CV_FOLDS, i,
                                                   np.load(p, allow_pickle=False))
            for sc in config.SCENARIOS:
                for seed in config.WEIGHT_SEEDS:
                    if not train.unit_done(fp, sc["name"], seed):
                        print(f"\n[BELUM] {sc['name']} | {fp.tag} | seed bobot {seed}: belum dilatih.")
                        continue
                    rec = train.print_saved_log(fp, sc["name"], seed)
                    for e in rec.get("jejak_epoch", []):
                        rows.append({"K": K, "fold": fp.fold, "skenario": sc["name"], "seed": seed, **e})
    df = pd.DataFrame(rows)
    if len(df):
        n_unit = df[["K", "fold", "skenario", "seed"]].drop_duplicates().shape[0]
        print(f"\nTotal: {n_unit} sesi pelatihan, {len(df)} baris epoch.")
    return df
