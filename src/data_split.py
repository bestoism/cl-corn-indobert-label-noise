"""
data_split.py: pembagian K-Fold luar (pengganti split tunggal 70:10:20).

Untuk setiap K dalam config.K_FOLD_VALUES (3, 5, 10):
  - Data dikelompokkan menurut teks bersih (cleaned_text). Satu grup teks tidak pernah terpecah
    antar fold, sehingga tidak ada kebocoran teks identik antara data latih dan data uji.
  - Grup dibagi ke K fold dengan StratifiedKFold pada rating mayoritas grup (shuffle, seed 42).
  - Pada fold f: fold ke-f menjadi DATA UJI (label asli, tidak disentuh Confident learning).
    Sisanya (data non-uji) dipecah berkelompok dan stratified menjadi data latih dan data validasi
    (config.VAL_FRACTION_OF_DEV dari data non-uji).
  - Setiap baris korpus menjadi data uji tepat satu kali pada tiap K.

Proxy P4 dan Confident learning kemudian dijalankan HANYA pada data latih fold tersebut, sehingga
data uji tidak ikut menentukan label mana yang dibuang.

Rating mayoritas grup: rating dengan frekuensi terbanyak. Bila seri (grup teks identik dengan
rating berbeda), dipakai rating TERKECIL di antara rating yang seri, sehingga penempatan stratum
deterministik dan tidak bergantung pada urutan baris (Subbab 3.4).

Fungsi inner_group_folds() dan inner_group_calib_split() dipakai proxy (Subbab 3.5, 3.6): fold dalam
dan pemisahan validasi internal kalibrasi juga berkelompok menurut teks bersih dan stratified
menurut rating, selaras dengan pembagian luar.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from src import config, drive_io

TEXT_COL = "cleaned_text"
RATING_COL = "rating"


def majority_rating(ratings):
    """Rating terbanyak; bila seri, rating terkecil di antara yang seri (deterministik)."""
    vc = pd.Series(ratings).value_counts()
    top = vc.max()
    return int(min(vc[vc == top].index))


def _group_table(df):
    g = df.groupby(TEXT_COL)[RATING_COL].agg(majority_rating)
    return g.reset_index().rename(columns={RATING_COL: "majority_rating"})


def inner_group_folds(texts, labels, n_splits, seed):
    """
    Fold dalam proxy: berkelompok menurut teks dan stratified menurut rating (StratifiedGroupKFold,
    shuffle, random_state=seed). Mengembalikan list (train_idx, val_idx) berurutan fold 1..n_splits.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    labels = np.asarray(labels)
    return [(tr, va) for tr, va in sgkf.split(np.zeros(len(labels)), labels, groups=np.asarray(texts))]


def inner_group_calib_split(idx, texts, labels, fraction, seed):
    """
    Memisahkan validasi internal kalibrasi (sekitar 'fraction') dari bagian latih fold dalam secara
    berkelompok menurut teks dan stratified. Mengembalikan (inner_train_idx, inner_calib_idx) dalam
    indeks global.
    """
    idx = np.asarray(idx)
    n_splits = max(2, int(round(1.0 / fraction)))
    sub_texts = np.asarray(texts)[idx]
    sub_labels = np.asarray(labels)[idx]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, ca = next(iter(sgkf.split(np.zeros(len(idx)), sub_labels, groups=sub_texts)))
    return idx[tr], idx[ca]


def make_folds(df, K, seed=None):
    """
    Murni (tanpa penulisan). Mengembalikan:
      folds: list panjang K berisi dict {train, val, test} (DataFrame), urut fold 1..K
      assignment: DataFrame (review_id, fold) satu baris per baris korpus
      n_groups: jumlah teks unik
    """
    seed = config.OUTER_SEED if seed is None else seed
    group_tab = _group_table(df).sort_values(TEXT_COL).reset_index(drop=True)

    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
    group_fold = np.zeros(len(group_tab), dtype=int)
    for f, (_, test_idx) in enumerate(skf.split(group_tab[TEXT_COL], group_tab["majority_rating"]), start=1):
        group_fold[test_idx] = f
    group_tab["fold"] = group_fold

    text_to_fold = dict(zip(group_tab[TEXT_COL], group_tab["fold"]))
    row_fold = df[TEXT_COL].map(text_to_fold).astype(int)
    assignment = pd.DataFrame({"review_id": df["review_id"].values, "fold": row_fold.values})

    folds = []
    for f in range(1, K + 1):
        test_texts = set(group_tab.loc[group_tab["fold"] == f, TEXT_COL])
        dev_groups = group_tab[group_tab["fold"] != f]
        train_groups, val_groups = train_test_split(
            dev_groups, test_size=config.VAL_FRACTION_OF_DEV, random_state=seed,
            stratify=dev_groups["majority_rating"])
        train_texts, val_texts = set(train_groups[TEXT_COL]), set(val_groups[TEXT_COL])
        folds.append({
            "train": df[df[TEXT_COL].isin(train_texts)].copy(),
            "val": df[df[TEXT_COL].isin(val_texts)].copy(),
            "test": df[df[TEXT_COL].isin(test_texts)].copy(),
        })
    return folds, assignment, len(group_tab)


def overlap_evidence(df_train, df_val, df_test):
    """Bukti nol overlap teks dan review_id lintas partisi dalam satu fold."""
    def inter(a, b, col):
        return len(set(a[col]) & set(b[col]))

    return {
        "overlap_teks_train_val": inter(df_train, df_val, TEXT_COL),
        "overlap_teks_train_test": inter(df_train, df_test, TEXT_COL),
        "overlap_teks_val_test": inter(df_val, df_test, TEXT_COL),
        "overlap_review_id_train_val": inter(df_train, df_val, "review_id"),
        "overlap_review_id_train_test": inter(df_train, df_test, "review_id"),
        "overlap_review_id_val_test": inter(df_val, df_test, "review_id"),
    }


def coverage_evidence(folds, n_total):
    """Setiap baris korpus menjadi data uji tepat satu kali pada satu nilai K."""
    ids = np.concatenate([f["test"]["review_id"].astype(str).values for f in folds])
    return {"n_baris_uji_total": int(len(ids)), "n_review_id_uji_unik": int(len(set(ids))),
            "n_total_korpus": int(n_total),
            "tiap_baris_diuji_sekali": bool(len(ids) == n_total and len(set(ids)) == n_total)}


def create_folds(K, df_clean=None):
    """
    Membuat seluruh fold untuk satu nilai K, menulis tiga berkas per fold, penetapan fold, dan
    ringkasan beserta bukti nol overlap. Bila seluruh berkas sudah terverifikasi, dimuat saja.
    Mengembalikan list DataFrame train per fold (urut fold 1..K).
    """
    kp = config.KPaths(K)
    paths = [{n: fp.split_file(n) for n in ("train", "val", "test")} for fp in kp.folds]
    all_ok = (all(drive_io.is_verified(p) for d in paths for p in d.values())
              and drive_io.is_verified(kp.summary_file) and drive_io.is_verified(kp.assignment_file))
    if all_ok:
        print(f"[OK] Fold K={K} sudah ada, dimuat dari berkas.")
        return [pd.read_csv(d["train"]) for d in paths]

    if df_clean is None:
        df_clean = drive_io.read_csv_verified(config.CLEAN_TEXT_FILE)
    folds, assignment, n_groups = make_folds(df_clean, K)

    cov = coverage_evidence(folds, len(df_clean))
    if not cov["tiap_baris_diuji_sekali"]:
        raise RuntimeError(f"[BERHENTI] Cakupan data uji tidak lengkap atau ganda: {cov}")

    rows = []
    total = len(df_clean)
    for f, (fd, fp) in enumerate(zip(folds, kp.folds), start=1):
        ev = overlap_evidence(fd["train"], fd["val"], fd["test"])
        if any(v != 0 for v in ev.values()):
            raise RuntimeError(f"[BERHENTI] Overlap lintas partisi pada K={K} fold {f}: {ev}")
        row = {"K": K, "fold": f, "n_total": total, "n_teks_unik": n_groups,
               "n_train": len(fd["train"]), "n_val": len(fd["val"]), "n_test": len(fd["test"]),
               "pct_test": round(len(fd["test"]) / total * 100, 2), **ev}
        for name in ("train", "val", "test"):
            dist = fd[name][RATING_COL].value_counts(normalize=True).sort_index()
            for r in range(1, 6):
                row[f"prop_rating{r}_{name}"] = round(float(dist.get(r, 0.0)), 4)
        rows.append(row)

    print(f"K={K}: {total} baris, {n_groups} teks unik. Ukuran uji per fold: "
          f"{[r['n_test'] for r in rows]}. Tiap baris diuji sekali: {cov['tiap_baris_diuji_sekali']}")

    for fd, d in zip(folds, paths):
        for name in ("train", "val", "test"):
            drive_io.write_once_csv(fd[name], d[name])
    drive_io.write_once_csv(assignment, kp.assignment_file)
    drive_io.write_once_csv(pd.DataFrame(rows), kp.summary_file)
    return [fd["train"] for fd in folds]
