"""
selfcheck.py: pemeriksaan mandiri pada akhir tiap bagian notebook.

Hanya pemeriksaan umum (keberadaan dan ukuran berkas, jumlah baris, overlap nol, kesesuaian
hash, kelengkapan sesi pelatihan). Tidak ada angka hasil dari run sebelumnya yang dipakai
sebagai nilai harapan.
"""

import json
import os

import numpy as np
import pandas as pd

from src import config, drive_io


class SelfCheckFailed(RuntimeError):
    pass


def _report(title, checks, warnings=None):
    gagal = [m for ok, m in checks if not ok]
    print(f"Pemeriksaan mandiri: {title}")
    for ok, m in checks:
        print(f"  [{'OK' if ok else 'BERHENTI'}] {m}")
    for w in (warnings or []):
        print(f"  [PERINGATAN] {w}")
    if gagal:
        raise SelfCheckFailed(f"[BERHENTI] {title}: " + "; ".join(gagal))
    print(f"[OK] {title}: seluruh pemeriksaan umum lulus.")
    return True


def _file_ok(path, min_bytes=1):
    return os.path.isfile(path) and os.path.getsize(path) >= min_bytes


def check_environment():
    from src import env_log
    checks = []
    try:
        v = env_log.check_coral_version()
        checks.append((True, f"coral-pytorch {v} memenuhi syarat minimal {config.MIN_CORAL_PYTORCH_VERSION}"))
    except RuntimeError as e:
        checks.append((False, str(e)))
    try:
        import torch
        checks.append((torch.cuda.is_available(), "GPU CUDA tersedia"))
    except Exception as e:
        checks.append((False, f"torch tidak dapat diimpor: {e}"))
    for d in config.all_shared_dirs():
        checks.append((os.path.isdir(d), f"folder ada: {os.path.relpath(d, config.DRIVE_ROOT)}"))
    return _report("1. Lingkungan dan Drive", checks)


def check_corpus():
    p = os.path.join(config.SHARED_RESULTS_DIR, "corpus_verification.json")
    checks = [(_file_ok(p), "berkas corpus_verification.json ada")]
    if _file_ok(p):
        with open(p, "r", encoding="utf-8") as f:
            r = json.load(f)
        checks.append((r["sha256_dihitung"] == config.EXPECTED_MASTER_SHA256, "SHA-256 sama dengan nilai di kode"))
        checks.append((r["n_baris_dihitung"] == config.EXPECTED_MASTER_ROWS, "jumlah baris sama dengan nilai di kode"))
    return _report("2. Verifikasi korpus", checks)


def check_quality_report():
    names = ["00_ringkasan_kualitas_data.csv", "01_distribusi_rating_keseluruhan.csv",
             "01_distribusi_rating_per_aplikasi.csv", "02_distribusi_tanggal_per_app_rating.csv",
             "03_ringkasan_panjang_teks.csv", "03_panjang_teks_per_rating.csv",
             "04_teks_duplikat_persis_top200.csv", "07_simulasi_overlap_split_acak_biasa.csv"]
    checks = [(_file_ok(os.path.join(config.QUALITY_DIR, n)), f"ada dan tidak kosong: {n}") for n in names]
    pres = os.path.join(config.PRESERVED_DIR, "scraping_summary.csv")
    warn = [] if _file_ok(pres) else [
        "preserved/scraping_summary.csv tidak ditemukan. Angka filter bahasa wajib dilaporkan di Bab III "
        "dan hanya berasal dari berkas ini."]
    return _report("3. Laporan kualitas data", checks, warn)


def check_preprocessing():
    checks = [(_file_ok(config.CLEAN_TEXT_FILE), "reviews_clean_noemoji.csv ada")]
    if _file_ok(config.CLEAN_TEXT_FILE):
        df = pd.read_csv(config.CLEAN_TEXT_FILE)
        checks.append((len(df) > 0, f"jumlah baris {len(df)}"))
        checks.append(({"review_id", "cleaned_text", "rating"}.issubset(df.columns), "kolom wajib ada"))
        checks.append((not df["cleaned_text"].astype(str).str.strip().eq("").any(), "tidak ada teks kosong"))
        checks.append((not df.duplicated(subset=["cleaned_text", "rating"]).any(), "tidak ada duplikat murni"))
        checks.append((df["review_id"].is_unique, "review_id unik"))
        from src.preprocess import contains_emoji
        checks.append((not df["cleaned_text"].astype(str).apply(contains_emoji).any(),
                       "tidak ada emoji atau simbol tersisa pada teks bersih"))
    return _report("4. Praproses", checks)


def check_folds(K):
    kp = config.KPaths(K)
    checks = [(_file_ok(kp.summary_file), f"fold_summary.csv ada (K={K})"),
              (_file_ok(kp.assignment_file), "fold_assignment.csv ada")]
    if _file_ok(kp.summary_file):
        t = pd.read_csv(kp.summary_file)
        checks.append((len(t) == K, f"jumlah fold pada ringkasan = {len(t)}"))
        checks.append((int(t["n_test"].sum()) == int(t["n_total"].iloc[0]),
                       "jumlah data uji seluruh fold sama dengan total (tiap baris diuji sekali)"))
        for c in [c for c in t.columns if c.startswith("overlap_")]:
            checks.append((int(t[c].sum()) == 0, f"{c} total = {int(t[c].sum())} (harus 0)"))
    for fp in kp.folds:
        for n in ("train", "val", "test"):
            checks.append((drive_io.is_verified(fp.split_file(n)), f"{fp.tag}: berkas {n} terverifikasi"))
    return _report(f"5. Pembagian K-Fold luar (K={K})", checks)


def check_p4(ctx, expect_models=False):
    checks = []
    if expect_models:
        n_model = sum(os.path.isfile(ctx.proxy_model("finetuned_corn", config.PROXY_CV_FOLDS, i))
                      for i in range(1, config.PROXY_CV_FOLDS + 1))
        checks.append((n_model == config.PROXY_CV_FOLDS,
                       f"model P4 per fold dalam tersimpan di Drive {n_model}/{config.PROXY_CV_FOLDS}"))
    n_train = len(pd.read_csv(ctx.split_file("train")))
    oof = os.path.join(ctx.proxy_dir, f"oof__finetuned_corn__K{config.PROXY_CV_FOLDS}.npz")
    checks.append((drive_io.is_verified(oof), "OOF P4 K=5 tersimpan"))
    if drive_io.is_verified(oof):
        z = np.load(oof, allow_pickle=False)
        cp = z["class_probs"]
        checks.append((cp.shape == (n_train, config.NUM_CLASSES), f"bentuk OOF {cp.shape}"))
        checks.append((np.allclose(cp.sum(axis=1), 1.0, atol=1e-4), "probabilitas kelas berjumlah satu"))
        checks.append(("q_chain" in z.files and z["q_chain"].shape == (n_train, config.NUM_CLASSES - 1),
                       "kumulatif rantai CORN tersimpan"))
        checks.append((len(z["temperatures"]) == config.PROXY_CV_FOLDS, "satu temperature per fold"))
    for n in ("P4__jarak_ordinal_noise_per_kelas.csv", "P4__flag_per_kelompok_panjang.csv"):
        checks.append((drive_io.is_verified(os.path.join(ctx.diagnostics_dir, n)), f"diagnostik {n} ada"))
    for v in ("raw", "hard", "severe"):
        checks.append((drive_io.is_verified(ctx.variant_file(v)), f"varian data latih '{v}' ada"))
    if all(drive_io.is_verified(ctx.variant_file(v)) for v in ("raw", "hard", "severe")):
        n = {v: len(pd.read_csv(ctx.variant_file(v))) for v in ("raw", "hard", "severe")}
        checks.append((n["hard"] <= n["severe"] <= n["raw"], f"urutan ukuran hard <= severe <= raw ({n})"))
    return _report(f"8. P4, deteksi noise, dan varian ({ctx.tag})", checks)


def check_ablation(ctx, expect_models=False):
    checks = []
    if expect_models:
        for pid, ext in ((0, ".joblib"), (1, ".joblib"), (2, ".pt")):
            i = config.PROXY_REGISTRY[pid]
            n = sum(os.path.isfile(ctx.proxy_model(i["name"], config.PROXY_CV_FOLDS, f, ext=ext))
                    for f in range(1, config.PROXY_CV_FOLDS + 1))
            checks.append((n == config.PROXY_CV_FOLDS,
                           f"model {i['label']} per fold dalam tersimpan di Drive {n}/{config.PROXY_CV_FOLDS}"))
    for pid in (0, 1, 2):
        i = config.PROXY_REGISTRY[pid]
        p = os.path.join(ctx.ablation_dir, f"{i['label']}__{i['name']}__K{config.PROXY_CV_FOLDS}__hasil.json")
        checks.append((drive_io.is_verified(p), f"hasil {i['label']} ada"))
    p = os.path.join(ctx.diagnostics_dir, f"P4__finetuned_corn__K{config.PROXY_CV_FOLDS}__hasil.json")
    checks.append((drive_io.is_verified(p), "hasil P4 ada"))
    tab = os.path.join(ctx.ablation_dir, "proxy_ablation_table.csv")
    checks.append((drive_io.is_verified(tab), "tabel ablasi ada"))
    if drive_io.is_verified(tab):
        labels = list(pd.read_csv(tab)["label"])
        checks.append((labels == ["P1", "P2", "P3", "P4"], f"tabel ablasi memuat P1 sampai P4 ({labels})"))
    extra = [f for f in os.listdir(ctx.cleaned_dir) if f.startswith("train_")]
    checks.append((sorted(extra) in ([], ["train_hard.csv", "train_raw.csv", "train_severe.csv"]),
                   "varian data bersih hanya berasal dari P4"))
    return _report("6. Ablasi proxy P1 sampai P4 (fold utama)", checks)


def _check_annot_pair(keys, column, label, checks, warn):
    from src import annotation
    for k in keys:
        p = config.ANNOT_FILES[k]
        if not os.path.exists(p):
            warn.append(f"{label} ({k}): berkas belum dibuat.")
            continue
        checks.append((os.path.exists(annotation.sidecar_path(p)), f"{label} ({k}): sidecar hash ada"))
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        n_empty = int(df[column].str.strip().eq("").sum())
        if n_empty:
            warn.append(f"{label} ({k}): {n_empty} dari {len(df)} baris belum terisi.")


def check_annotation():
    checks, warn = [], []
    _check_annot_pair(["hv_penilai1", "hv_penilai2"], "human_verdict", "validasi manusia", checks, warn)
    return _report("7. Berkas anotasi validasi manusia (dua penilai)", checks, warn)


def check_gold_annotation():
    checks, warn = [], []
    _check_annot_pair(["emas_penilai1", "emas_penilai2"], "gold_rating", "uji emas", checks, warn)
    p1, p2 = config.ANNOT_FILES["emas_penilai1"], config.ANNOT_FILES["hv_penilai1"]
    if os.path.exists(p1) and os.path.exists(p2):
        a = set(pd.read_csv(p1, dtype=str)["review_id"])
        b = set(pd.read_csv(p2, dtype=str)["review_id"])
        checks.append((not (a & b), f"sampel uji emas dan validasi manusia saling lepas (irisan {len(a & b)})"))
    return _report("7. Berkas anotasi subset uji emas (dua penilai)", checks, warn)


def check_gold_results(ks=None):
    ks = ks or config.K_FOLD_VALUES
    names = ["proporsi_tidak_dapat_ditentukan.csv", "kappa_antarpenilai_uji_emas.csv",
             "perbandingan_arah_uji_emas.csv"]
    names += [f"metrik_uji_emas_K{k}.csv" for k in ks] + [f"efek_hipotesis_uji_emas_K{k}.csv" for k in ks]
    checks = [(drive_io.is_verified(os.path.join(config.GOLD_DIR, n)), f"ada: {n}") for n in names]
    return _report("11. Evaluasi subset uji emas", checks)


def check_training(ctx, seeds=None, expect_models=False):
    seeds = seeds or config.WEIGHT_SEEDS
    expected = len(config.SCENARIOS) * len(seeds)
    done = 0
    models = 0
    for s in config.SCENARIOS:
        for sd in seeds:
            done += int(drive_io.is_verified(ctx.scenario_pred_file(s["name"], sd))
                        and drive_io.is_verified(ctx.scenario_metrics_file(s["name"], sd)))
            models += int(os.path.isfile(ctx.drive_model(s["name"], sd))
                          and os.path.getsize(ctx.drive_model(s["name"], sd)) > 0)
    checks = [(done == expected, f"sesi pelatihan lengkap {done}/{expected}")]
    if expect_models:
        checks.append((models == expected, f"model M1 sampai M6 tersimpan di Drive {models}/{expected}"))
    return _report(f"8. Pelatihan ({ctx.tag})", checks)


def check_significance(K):
    d = config.KPaths(K).significance_dir
    names = ["hasil_gabungan_enam_skenario.csv", "hasil_per_fold.csv", "efek_per_fold.csv",
             "significance_test.csv", "effect_sizes_mae.csv", "qwk_effect.csv", "tabel_panjang_efek.csv",
             "jumlah_baris_konflik_per_fold.csv", "sensitivitas_tanpa_baris_konflik.csv",
             "metrik_per_kelompok_panjang.csv"]
    checks = [(drive_io.is_verified(os.path.join(d, n)), f"ada: {n}") for n in names]
    if drive_io.is_verified(os.path.join(d, "significance_test.csv")):
        n = len(pd.read_csv(os.path.join(d, "significance_test.csv")))
        checks.append((n == len(config.HYPOTHESES), f"jumlah hipotesis pada tabel = {n}"))
    return _report(f"9. Analisis gabungan dan sensitivitas (K={K})", checks)


def check_consistency():
    names = ["tabel_panjang_semua_K.csv", "putusan_per_K.csv", "ringkasan_konsistensi.csv",
             "wilcoxon_berdampingan_per_K.csv"]
    checks = [(drive_io.is_verified(os.path.join(config.SUMMARY_DIR, n)), f"ada: {n}") for n in names]
    for k in config.K_FOLD_VALUES:
        for fp in config.KPaths(k).folds:
            n = sum(int(drive_io.is_verified(fp.scenario_pred_file(sc["name"], sd)))
                    for sc in config.SCENARIOS for sd in config.WEIGHT_SEEDS)
            checks.append((n == len(config.SCENARIOS) * len(config.WEIGHT_SEEDS), f"{fp.tag}: prediksi lengkap ({n})"))
    return _report("10. Konsistensi lintas K", checks)
