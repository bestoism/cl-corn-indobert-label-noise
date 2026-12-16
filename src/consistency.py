"""
consistency.py: aturan keputusan untuk desain K-Fold luar (Subbab 3.4, 3.12).

Arah dinormalisasi agar nilai positif berarti model A lebih baik. Untuk MAE, selisih (A minus B)
negatif berarti A lebih baik. Untuk QWK, selisih positif berarti A lebih baik.

Tingkat 1, per nilai K (satu baris gabungan seluruh fold):
  TERDUKUNG bila (a) CI 95 persen bootstrap atas sampel gabungan tidak melewati nol, dan
  (b) arah efek per fold sama dengan arah gabungan pada sekurangnya ceil(0.8 K) fold
  (K=3: 3 fold, K=5: 4 fold, K=10: 8 fold).
  Selain itu TIDAK TERDUKUNG.

Tingkat 2, lintas K (K = 3, 5, 10):
  KONSISTEN bila terdukung dengan arah yang sama pada sekurangnya 2 dari 3 nilai K.
  Selain itu TIDAK KONSISTEN.

P-value Wilcoxon dilaporkan per K berdampingan dan tidak digabung antar K. Ketiga nilai K memakai
korpus yang sama sehingga bukan replikasi independen.
"""

import numpy as np
import pandas as pd

from src import config

METRIC_BETTER_IF_NEGATIVE = {"MAE": True, "QWK": False}


def normalize_effect(metric, diff, ci_low, ci_high):
    """Mengembalikan (efek, low, high) sehingga efek > 0 berarti model A lebih baik."""
    if METRIC_BETTER_IF_NEGATIVE[metric]:
        return -diff, -ci_high, -ci_low
    return diff, ci_low, ci_high


def direction_label(metric, diff):
    eff, _, _ = normalize_effect(metric, diff, diff, diff)
    if eff > 0:
        return "A lebih baik"
    if eff < 0:
        return "B lebih baik"
    return "seri"


def evaluate_per_k(long_df):
    """Tingkat 1. Satu baris per (K, hypothesis, metric)."""
    rows = []
    for _, r in long_df.iterrows():
        eff, lo, hi = normalize_effect(r["metric"], r["diff"], r["ci_low"], r["ci_high"])
        arah = "A" if eff > 0 else ("B" if eff < 0 else "seri")
        ci_ok = bool(lo > 0 or hi < 0)
        fold_ok = bool(r["n_fold_arah_sama"] >= r["n_fold_syarat"])
        rows.append({"K": int(r["K"]), "hypothesis": r["hypothesis"], "metric": r["metric"],
                     "arah": arah, "ci_tidak_melewati_nol": ci_ok,
                     "n_fold_arah_sama": int(r["n_fold_arah_sama"]), "n_fold_syarat": int(r["n_fold_syarat"]),
                     "n_fold": int(r["n_fold"]),
                     "putusan_K": "TERDUKUNG" if (ci_ok and fold_ok and arah != "seri") else "TIDAK TERDUKUNG"})
    return pd.DataFrame(rows)


def evaluate_consistency(long_df, expected_ks=None):
    """
    Tingkat 2. long_df kolom wajib: K, hypothesis, metric, diff, ci_low, ci_high,
    n_fold, n_fold_arah_sama, n_fold_syarat. Keluaran: satu baris per (hypothesis, metric).
    """
    expected_ks = expected_ks or config.K_FOLD_VALUES
    per_k = evaluate_per_k(long_df)
    rows = []
    for (hyp, metric), g in per_k.groupby(["hypothesis", "metric"], sort=False):
        g = g.sort_values("K")
        n_k = len(g)
        sup = g[g["putusan_K"] == "TERDUKUNG"]
        n_a = int((sup["arah"] == "A").sum())
        n_b = int((sup["arah"] == "B").sum())
        n_sup_max = max(n_a, n_b)
        arah_dominan = ("A lebih baik" if n_a > n_b else "B lebih baik") if n_sup_max > 0 else "tidak ada"
        if n_k < len(expected_ks):
            putusan = "TIDAK DAPAT DINILAI (nilai K kurang)"
        elif n_sup_max >= config.MIN_K_CONSISTENT:
            putusan = "KONSISTEN"
        else:
            putusan = "TIDAK KONSISTEN"
        row = {"hypothesis": hyp, "metric": metric, "n_K": n_k, "n_K_terdukung": int(len(sup)),
               "n_K_terdukung_arah_sama": n_sup_max, "arah_dominan": arah_dominan, "putusan": putusan}
        for _, e in g.iterrows():
            row[f"arah_K{e['K']}"] = e["arah"]
            row[f"putusan_K{e['K']}"] = e["putusan_K"]
        rows.append(row)
    return pd.DataFrame(rows), per_k
