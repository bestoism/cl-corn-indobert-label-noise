"""
gold.py: subset uji emas sebagai pemeriksaan ketahanan sekunder (Subbab 3.10).

Alur:
  1. Kerangka sampel: baris korpus dari teks yang tidak berkonflik (satu teks, satu rating), dikurangi
     baris sampel validasi manusia agar kedua sampel saling lepas.
  2. Sampel 100 baris, stratified menurut rating asli (alokasi proporsional), random state 42.
     Diambil sekali dari seluruh korpus, bukan per fold.
  3. Dua berkas buta: penilai 1 (100 baris) dan penilai 2 (30 baris acak, random state tetap).
     Rating asli, prediksi model, dan status ter-flag disembunyikan. Penilai membaca teks hasil
     praproses dan mengisi kolom gold_rating dengan 1, 2, 3, 4, 5, atau tidak_dapat_ditentukan.
  4. Kesepakatan antarpenilai: quadratic-weighted kappa pada baris overlap, setelah membuang baris
     yang diberi tidak_dapat_ditentukan oleh salah satu penilai. CI bootstrap 95 persen.
  5. Label emas mengikuti penilai 1. Baris tidak_dapat_ditentukan dikeluarkan dari metrik dan
     proporsinya dilaporkan terpisah.
  6. Setiap baris subset sudah memiliki prediksi out-of-fold enam skenario pada K = 3, 5, 10. Metrik
     dihitung terhadap label emas dan terhadap label asli pada baris yang sama (pergeseran peringkat),
     serta selisih H1 sampai H5 dengan CI bootstrap. Tanpa uji Wilcoxon formal kedua.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import annotation, config, drive_io
from src.human_validation import kappa_with_ci, second_rater_ids
from src.metrics import compute_metrics, qwk_fast
from src.textgroups import conflict_flag

LABEL_COL = "gold_rating"
ANNOTATOR_COLS = ["review_id", "source_app", "cleaned_text"]
BASIS_NAME = "korpus tanpa teks konflik dan tanpa sampel validasi manusia"


def _paths():
    return config.ANNOT_FILES["emas_penilai1"], config.ANNOT_FILES["emas_penilai2"]


def sampling_frame(df_clean, hv_ids):
    df = df_clean.copy()
    df["review_id"] = df["review_id"].astype(str)
    conflict = conflict_flag(df["cleaned_text"].values, df["rating"].values)
    hv = set(map(str, hv_ids))
    frame = df[~conflict & ~df["review_id"].isin(hv)]
    return frame, int(conflict.sum())


def draw_sample(frame, n=None, seed=None):
    n = config.GOLD_N if n is None else n
    seed = config.GOLD_SEED if seed is None else seed
    sample, _ = train_test_split(frame, train_size=n, stratify=frame["rating"], random_state=seed)
    return sample


def create_sample(df_clean, hv_ids):
    """Alur B: membuat dua berkas buta uji emas (penilai 1 dan 2) dan sidecar. Menolak bila sudah ada."""
    p1, p2 = _paths()
    annotation.assert_can_create(p1, LABEL_COL)
    annotation.assert_can_create(p2, LABEL_COL)
    frame, n_conflict_rows = sampling_frame(df_clean, hv_ids)
    sample = draw_sample(frame)
    print(f"Kerangka sampel: {len(frame)} baris (korpus {len(df_clean)}, dikurangi {n_conflict_rows} baris "
          f"teks konflik dan {len(set(map(str, hv_ids)))} baris sampel validasi manusia).")
    print("Distribusi rating asli pada sampel (tidak diperlihatkan ke penilai):")
    print(sample["rating"].value_counts().sort_index().to_string())

    blind1 = sample[ANNOTATOR_COLS].copy().reset_index(drop=True)
    blind1[LABEL_COL] = ""
    blind1["catatan"] = ""
    ids2 = second_rater_ids(blind1["review_id"])
    blind2 = blind1[blind1["review_id"].isin(ids2)].sample(frac=1, random_state=config.SECOND_RATER_SEED + 1)
    blind2 = blind2.reset_index(drop=True)

    basis = frame["review_id"].tolist()
    drive_io.write_once_csv(blind1, p1)
    annotation.write_sidecar(p1, basis, BASIS_NAME, extra={
        "penilai": 1, "n_sampel": len(blind1), "random_state": config.GOLD_SEED,
        "sha256_review_id_sampel": drive_io.ids_hash(blind1["review_id"].tolist())})
    drive_io.write_once_csv(blind2, p2)
    annotation.write_sidecar(p2, basis, BASIS_NAME, extra={
        "penilai": 2, "n_sampel": len(blind2), "random_state": config.SECOND_RATER_SEED,
        "sha256_review_id_sampel": drive_io.ids_hash(blind2["review_id"].tolist())})
    print(f"[OK] Berkas uji emas penilai 1 ({len(blind1)} baris): {p1}")
    print(f"[OK] Berkas uji emas penilai 2 ({len(blind2)} baris): {p2}")
    print(f"Isi kolom '{LABEL_COL}' dengan 1, 2, 3, 4, 5, atau {config.GOLD_UNDETERMINED} (rubrik Tabel 3.4).")
    return blind1, blind2


def verify(df_clean, hv_ids):
    frame, _ = sampling_frame(df_clean, hv_ids)
    info = None
    for p in _paths():
        info = annotation.verify_sidecar(p, frame["review_id"].tolist(), "uji emas")
    print(f"[OK] Hash sidecar uji emas (penilai 1 dan 2) cocok (n kerangka = {info['n_review_id_dasar']}).")
    return info


def _load(path):
    return annotation.load_complete(path, LABEL_COL, config.GOLD_VALID)


def compute_rater_agreement(df_clean, hv_ids):
    """Proporsi tidak_dapat_ditentukan dan QWK antarpenilai pada baris overlap."""
    verify(df_clean, hv_ids)
    p1, p2 = _paths()
    d1, d2 = _load(p1), _load(p2)
    und = config.GOLD_UNDETERMINED
    prop = pd.DataFrame([
        {"penilai": 1, "n": len(d1), "n_tidak_dapat_ditentukan": int((d1[LABEL_COL] == und).sum()),
         "pct_tidak_dapat_ditentukan": round(100.0 * float((d1[LABEL_COL] == und).mean()), 1)},
        {"penilai": 2, "n": len(d2), "n_tidak_dapat_ditentukan": int((d2[LABEL_COL] == und).sum()),
         "pct_tidak_dapat_ditentukan": round(100.0 * float((d2[LABEL_COL] == und).mean()), 1)}])
    m = d2[["review_id", LABEL_COL]].merge(d1[["review_id", LABEL_COL]], on="review_id",
                                          suffixes=("_penilai2", "_penilai1"))
    keep = (m[f"{LABEL_COL}_penilai1"] != und) & (m[f"{LABEL_COL}_penilai2"] != und)
    mm = m[keep]
    res = kappa_with_ci(mm[f"{LABEL_COL}_penilai1"].astype(int), mm[f"{LABEL_COL}_penilai2"].astype(int),
                        weights="quadratic", labels=[1, 2, 3, 4, 5])
    res["n_overlap_awal"] = len(m)
    res["n_dikeluarkan_tidak_dapat_ditentukan"] = int((~keep).sum())
    print(prop.to_string(index=False))
    print(f"QWK antarpenilai uji emas (n = {res['n_overlap']}): {res['kappa']:.3f} "
          f"(CI 95%: {res['ci_95_low']:.3f} sampai {res['ci_95_high']:.3f}).")
    drive_io.write_once_csv(prop, os.path.join(config.GOLD_DIR, "proporsi_tidak_dapat_ditentukan.csv"))
    drive_io.write_once_csv(pd.DataFrame([res]), os.path.join(config.GOLD_DIR, "kappa_antarpenilai_uji_emas.csv"))
    return prop, pd.DataFrame([res])


def gold_labels():
    """Label emas penilai 1 tanpa baris tidak_dapat_ditentukan (review_id, gold)."""
    d1 = _load(_paths()[0])
    d1 = d1[d1[LABEL_COL] != config.GOLD_UNDETERMINED]
    return pd.DataFrame({"review_id": d1["review_id"].astype(str), "gold": d1[LABEL_COL].astype(int)})


def _boot_diff(y, pa, pb, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    mae_b, qwk_b = np.empty(n_boot), np.empty(n_boot)
    ea, eb = np.abs(y - pa), np.abs(y - pb)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mae_b[i] = ea[idx].mean() - eb[idx].mean()
        qwk_b[i] = qwk_fast(y[idx], pa[idx]) - qwk_fast(y[idx], pb[idx])
    return np.nanpercentile(mae_b, [2.5, 97.5]), np.nanpercentile(qwk_b, [2.5, 97.5])


def evaluate_K(K, seed=None, gold=None):
    """Metrik enam skenario terhadap label emas dan label asli pada baris yang sama, serta efek H1 sampai H5."""
    from src.significance import load_pooled
    gold = gold_labels() if gold is None else gold
    pooled = load_pooled(K, seed)
    pos = pd.Series(np.arange(len(pooled["ids"])), index=pooled["ids"])
    missing = set(gold["review_id"]) - set(pos.index)
    if missing:
        raise RuntimeError(f"[BERHENTI] {len(missing)} baris uji emas tidak memiliki prediksi out-of-fold pada K={K}.")
    idx = pos.loc[gold["review_id"]].values
    y_gold = gold["gold"].values.astype(int)
    y_orig = pooled["true"][idx].astype(int)
    preds = {n: p[idx].astype(int) for n, p in pooled["preds"].items()}

    rows = []
    for label_name, y in (("emas", y_gold), ("asli", y_orig)):
        for s in config.SCENARIOS:
            m = compute_metrics(y, preds[s["name"]])
            rows.append({"K": K, "label": label_name, "Model": s["name"], "n": len(y), "MAE": m["mae"],
                         "RMSE": m["rmse"], "Acc": m["accuracy"], "Off-by-1": m["off_by_one"], "QWK": m["qwk"]})
    metr = pd.DataFrame(rows)
    for col, asc in (("QWK", False), ("MAE", True)):
        metr[f"peringkat_{col}"] = metr.groupby("label")[col].rank(ascending=asc, method="min").astype(int)

    eff = []
    for hyp, a, b in config.HYPOTHESES:
        for label_name, y in (("emas", y_gold), ("asli", y_orig)):
            (mlo, mhi), (qlo, qhi) = _boot_diff(y, preds[a], preds[b], config.N_BOOT, config.BOOT_SEED)
            mae_d = float(np.abs(y - preds[a]).mean() - np.abs(y - preds[b]).mean())
            qwk_d = float(qwk_fast(y, preds[a]) - qwk_fast(y, preds[b]))
            eff.append({"K": K, "hypothesis": hyp, "model_a": a, "model_b": b, "label": label_name,
                        "mae_diff": mae_d, "mae_ci_low": float(mlo), "mae_ci_high": float(mhi),
                        "arah_mae": "A lebih baik" if mae_d < 0 else ("B lebih baik" if mae_d > 0 else "seri"),
                        "qwk_diff": qwk_d, "qwk_ci_low": float(qlo), "qwk_ci_high": float(qhi),
                        "arah_qwk": "A lebih baik" if qwk_d > 0 else ("B lebih baik" if qwk_d < 0 else "seri")})
    eff = pd.DataFrame(eff)
    drive_io.write_once_csv(metr, os.path.join(config.GOLD_DIR, f"metrik_uji_emas_K{K}.csv"))
    drive_io.write_once_csv(eff, os.path.join(config.GOLD_DIR, f"efek_hipotesis_uji_emas_K{K}.csv"))
    return metr, eff


def direction_check(ks=None):
    """
    Membandingkan arah efek H1 sampai H5 pada label emas dengan arah pada seluruh data uji (tabel
    panjang per K). Deskriptif: arah sama menguatkan kesimpulan, arah berbeda membatasi generalisasi.
    """
    ks = ks or config.K_FOLD_VALUES
    rows = []
    for K in ks:
        eff = pd.read_csv(os.path.join(config.GOLD_DIR, f"efek_hipotesis_uji_emas_K{K}.csv"))
        eff = eff[eff["label"] == "emas"].set_index("hypothesis")
        long = drive_io.read_csv_verified(os.path.join(config.KPaths(K).significance_dir, "tabel_panjang_efek.csv"))
        for _, r in long.iterrows():
            e = eff.loc[r["hypothesis"]]
            if r["metric"] == "MAE":
                full = "A lebih baik" if r["diff"] < 0 else ("B lebih baik" if r["diff"] > 0 else "seri")
                g = e["arah_mae"]
            else:
                full = "A lebih baik" if r["diff"] > 0 else ("B lebih baik" if r["diff"] < 0 else "seri")
                g = e["arah_qwk"]
            rows.append({"K": K, "hypothesis": r["hypothesis"], "metric": r["metric"],
                         "arah_seluruh_data_uji": full, "arah_uji_emas": g, "arah_sama": full == g})
    out = pd.DataFrame(rows)
    drive_io.write_once_csv(out, os.path.join(config.GOLD_DIR, "perbandingan_arah_uji_emas.csv"))
    return out
