"""
human_validation.py: validasi manusia atas baris ter-flag P4 (Subbab 3.7). Hanya fold utama (K=5, fold 1).

Alur:
  1. Ukuran sampel dari rumus Cochran, dibulatkan ke n perencanaan 100.
  2. Sampel stratified per bin jarak ordinal (minimal 15 baris untuk bin 2, 3, 4; sisanya bin 1).
  3. Dua berkas buta dibuat sekaligus:
       - penilai 1: seluruh 100 baris
       - penilai 2: 30 baris (30 persen) dipilih acak dengan random state tetap, urutan diacak ulang
     Penilai membaca teks hasil praproses (cleaned_text) dan rating asli. Prediksi proxy, jarak
     ordinal, dan status ter-flag tidak diperlihatkan. Verdict: noise, not_noise, ambiguous.
  4. Kesepakatan Confident learning dan manusia dihitung dari penilai 1 (label akhir), keseluruhan dan
     per bin jarak ordinal.
  5. Kesepakatan antarpenilai pada 30 baris overlap diukur dengan Cohen's kappa biasa (tanpa bobot,
     karena ketiga kategori tidak berjenjang) beserta CI bootstrap 95 persen. Kappa per bin tidak
     dihitung.
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import annotation, config, drive_io, sampling

VALID = list(config.HUMAN_VERDICTS)
VERDICT_COL = "human_verdict"
ANNOTATOR_COLS = ["review_id", "source_app", "cleaned_text", "rating"]
BASIS_NAME = "baris ter-flag P4 pada data latih fold utama (K=5, fold 1)"


def _paths():
    return config.ANNOT_FILES["hv_penilai1"], config.ANNOT_FILES["hv_penilai2"]


def report_sample_size(df_noise):
    """Subbab 3.7: n Cochran dari N baris ter-flag P4, dibulatkan ke n perencanaan."""
    c = sampling.cochran_n(len(df_noise))
    print(f"N baris ter-flag P4 (data latih)       : {c['N']}")
    print(f"n0 = Z^2 p (1 - p) / e^2               : {c['n0']:.2f}")
    print(f"n setelah koreksi populasi terbatas    : {c['n_cochran']}")
    print(f"n perencanaan yang dipakai (Subbab 3.7): {config.HUMAN_VALIDATION_N}")
    return c


def second_rater_ids(ids, n=None, seed=None):
    """Memilih baris untuk penilai kedua secara acak dengan random state tetap."""
    n = config.SECOND_RATER_N if n is None else n
    seed = config.SECOND_RATER_SEED if seed is None else seed
    ids = pd.Series(list(ids)).astype(str)
    return ids.sample(n=min(n, len(ids)), random_state=seed).tolist()


def create_sample(ctx, df_noise):
    """Alur B: membuat dua berkas buta kosong (penilai 1 dan 2) beserta sidecar. Menolak bila sudah ada."""
    ctx.require_main("validasi manusia")
    p1, p2 = _paths()
    annotation.assert_can_create(p1, VERDICT_COL)
    annotation.assert_can_create(p2, VERDICT_COL)

    cochran = report_sample_size(df_noise)
    sample, plan = sampling.stratified_human_sample(df_noise, n=config.HUMAN_VALIDATION_N, seed=42)
    print(f"Alokasi per bin jarak ordinal: {plan['take']} (total {plan['total']})")
    if plan["shortfall"]:
        print(f"[PERINGATAN] Kolam bin kurang dari target: {plan['shortfall']} (dilaporkan apa adanya).")

    blind1 = sample[ANNOTATOR_COLS].copy()
    blind1["review_id"] = blind1["review_id"].astype(str)
    blind1[VERDICT_COL] = ""
    blind1["catatan"] = ""

    ids2 = second_rater_ids(blind1["review_id"])
    blind2 = blind1[blind1["review_id"].isin(ids2)].sample(frac=1, random_state=config.SECOND_RATER_SEED + 1)
    blind2 = blind2.reset_index(drop=True)

    basis = df_noise["review_id"].astype(str).tolist()
    drive_io.write_once_csv(blind1, p1)
    annotation.write_sidecar(p1, basis, BASIS_NAME, extra={
        "penilai": 1, "n_cochran": cochran["n_cochran"], "n_sampel": len(blind1),
        "alokasi": {str(k): int(v) for k, v in plan["take"].items()}})
    drive_io.write_once_csv(blind2, p2)
    annotation.write_sidecar(p2, basis, BASIS_NAME, extra={
        "penilai": 2, "n_sampel": len(blind2), "random_state": config.SECOND_RATER_SEED,
        "sha256_review_id_sampel": drive_io.ids_hash(blind2["review_id"].tolist())})

    print(f"[OK] Berkas penilai 1 ({len(blind1)} baris): {p1}")
    print(f"[OK] Berkas penilai 2 ({len(blind2)} baris): {p2}")
    print("Isi kolom 'human_verdict' dengan: noise / not_noise / ambiguous (rubrik Tabel 3.4). "
          "Penilai 2 mengisi tanpa melihat berkas penilai 1.")
    return blind1, blind2


def verify_annotation(df_noise):
    """Alur A: verifikasi hash sidecar kedua berkas terhadap baris ter-flag P4 pada run saat ini."""
    basis = df_noise["review_id"].astype(str).tolist()
    info = None
    for p in _paths():
        info = annotation.verify_sidecar(p, basis, "validasi manusia")
    print(f"[OK] Hash sidecar validasi manusia (penilai 1 dan 2) cocok (n dasar = {info['n_review_id_dasar']}).")
    return info


def _load_rater(path, df_noise):
    df = annotation.load_complete(path, VERDICT_COL, VALID)
    ref = df_noise[["review_id", "rating_diff"]].copy()
    ref["review_id"] = ref["review_id"].astype(str)
    df = df.merge(ref, on="review_id", how="left")
    if df["rating_diff"].isna().any():
        raise ValueError(f"Ada review_id pada {path} yang tidak ditemukan pada baris ter-flag run ini.")
    return df


def compute_agreement(ctx, df_noise):
    """Kesepakatan Confident learning dan penilai 1 (label akhir), keseluruhan dan per bin jarak."""
    ctx.require_main("validasi manusia")
    verify_annotation(df_noise)
    df = _load_rater(_paths()[0], df_noise)
    n = len(df)
    vc = df[VERDICT_COL].value_counts()
    agree, amb, dis = int(vc.get("noise", 0)), int(vc.get("ambiguous", 0)), int(vc.get("not_noise", 0))
    print(f"Total sampel: {n} | setuju (noise): {agree} ({agree / n * 100:.1f}%) | "
          f"ambigu: {amb} ({amb / n * 100:.1f}%) | tidak setuju (not_noise): {dis} ({dis / n * 100:.1f}%)")

    df["bin_jarak"] = df["rating_diff"].clip(upper=4).astype(int)
    rows = []
    for b, g in df.groupby("bin_jarak"):
        m = len(g)
        c = g[VERDICT_COL].value_counts()
        rows.append({"bin_jarak_ordinal": int(b), "n_sampel": m,
                     "pct_noise": round(c.get("noise", 0) / m * 100, 1),
                     "pct_not_noise": round(c.get("not_noise", 0) / m * 100, 1),
                     "pct_ambiguous": round(c.get("ambiguous", 0) / m * 100, 1)})
    breakdown = pd.DataFrame(rows).sort_values("bin_jarak_ordinal")
    print(breakdown.to_string(index=False))
    print("Dibahas deskriptif-komparatif terhadap acuan literatur, tanpa ambang lulus atau gagal.")

    summary = pd.DataFrame([{"n": n, "noise": agree, "ambiguous": amb, "not_noise": dis,
                             "agreement_rate": round(agree / n, 4)}])
    d = ctx.validation_dir
    drive_io.write_once_csv(df, os.path.join(d, "human_validation_result.csv"))
    drive_io.write_once_csv(breakdown, os.path.join(d, "human_validation_per_bin.csv"))
    drive_io.write_once_csv(summary, os.path.join(d, "human_validation_summary.csv"))
    return summary, breakdown


def kappa_with_ci(a, b, weights=None, labels=None, n_boot=None, seed=None):
    """Cohen's kappa (weights=None) atau QWK (weights='quadratic') dengan CI bootstrap 95 persen."""
    n_boot = n_boot or config.N_BOOT
    seed = config.BOOT_SEED if seed is None else seed
    a, b = np.asarray(a), np.asarray(b)
    k = cohen_kappa_score(a, b, weights=weights, labels=labels)
    rng = np.random.default_rng(seed)
    boot = []
    n = len(a)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(set(a[idx]) | set(b[idx])) < 2:
            continue
        with np.errstate(all="ignore"):
            v = cohen_kappa_score(a[idx], b[idx], weights=weights, labels=labels)
        if np.isfinite(v):
            boot.append(v)
    lo, hi = (np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan))
    return {"kappa": float(k), "ci_95_low": float(lo), "ci_95_high": float(hi),
            "n_overlap": int(n), "n_boot_valid": len(boot)}


def compute_interrater_kappa(ctx, df_noise):
    """Cohen's kappa biasa antara penilai 1 dan 2 pada 30 baris overlap (Subbab 3.7)."""
    ctx.require_main("validasi manusia")
    verify_annotation(df_noise)
    p1, p2 = _paths()
    d1 = _load_rater(p1, df_noise)[["review_id", VERDICT_COL]]
    d2 = _load_rater(p2, df_noise)[["review_id", VERDICT_COL]]
    m = d2.merge(d1, on="review_id", suffixes=("_penilai2", "_penilai1"))
    if len(m) != len(d2):
        raise ValueError("Ada baris penilai 2 yang tidak terdapat pada berkas penilai 1.")
    res = kappa_with_ci(m[f"{VERDICT_COL}_penilai1"], m[f"{VERDICT_COL}_penilai2"], labels=VALID)
    res["persen_setuju_mentah"] = round(100.0 * float((m[f"{VERDICT_COL}_penilai1"]
                                                       == m[f"{VERDICT_COL}_penilai2"]).mean()), 1)
    print(f"Cohen's kappa antarpenilai (n overlap = {res['n_overlap']}): {res['kappa']:.3f} "
          f"(CI 95%: {res['ci_95_low']:.3f} sampai {res['ci_95_high']:.3f}); "
          f"setuju mentah {res['persen_setuju_mentah']}%. Ditafsirkan sebagai indikasi.")
    cross = pd.crosstab(m[f"{VERDICT_COL}_penilai1"], m[f"{VERDICT_COL}_penilai2"])
    d = ctx.validation_dir
    drive_io.write_once_csv(pd.DataFrame([res]), os.path.join(d, "kappa_antarpenilai.csv"))
    drive_io.write_once_csv(cross.reset_index(), os.path.join(d, "tabulasi_silang_penilai.csv"))
    return pd.DataFrame([res]), cross


def sample_ids():
    """review_id sampel validasi manusia (penilai 1), dipakai untuk mengecualikan dari uji emas."""
    p1 = _paths()[0]
    if not os.path.exists(p1):
        raise FileNotFoundError(f"[BERHENTI] Sampel validasi manusia belum dibuat: {p1}")
    return pd.read_csv(p1, dtype={"review_id": str})["review_id"].tolist()
