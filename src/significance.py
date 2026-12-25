"""
significance.py: uji signifikansi dan effect size untuk lima hipotesis pre-registered (Subbab 3.12),
untuk desain K-Fold luar.

Untuk satu nilai K, prediksi seluruh fold digabung (pooled). Karena tiap baris korpus menjadi data
uji tepat satu kali, hasil gabungan adalah prediksi out-of-fold untuk seluruh korpus. Seluruh
perhitungan bekerja dari berkas prediksi per sampel (predictions/{skenario}__seed{seed}.csv),
bukan dari checkpoint.

Jalur pelaporan per K:
  1. Wilcoxon Signed-Rank atas absolute error per sampel (gabungan fold), dua arah,
     zero_method='zsplit', koreksi Holm-Bonferroni atas lima hipotesis. Statistik uji W dicatat
     bersama p-value (Tabel 3.9). Effect size MAE dengan CI
     bootstrap 95 persen (bootstrap atas sampel gabungan).
  2. Selisih QWK gabungan dengan CI bootstrap 95 persen (indeks resampling sama untuk A dan B).
  3. Konsistensi arah per fold: berapa fold yang arah selisihnya sama dengan arah gabungan.
  4. Analisis sensitivitas (Subbab 3.11): jumlah baris konflik (teks identik dengan rating berbeda)
     per fold, dan metrik enam skenario pada seluruh data uji vs data uji tanpa baris konflik.
  5. Metrik per kelompok panjang teks (Subbab 3.3 butir 9): 1 kata, 2 sampai 3, 4 sampai 10, lebih
     dari 10 kata. Butir 4 dan 5 bersifat deskriptif dan tidak menggantikan pengujian utama.
"""

import math
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from src import config, drive_io
from src.metrics import compute_metrics, qwk_fast
from src.textgroups import conflict_flag, length_group, length_group_order


# ----------------------------------------------------------------------
# Memuat dan menggabungkan prediksi seluruh fold
# ----------------------------------------------------------------------
def load_fold_predictions(ctx, seed, scenarios=None):
    scenarios = scenarios or config.SCENARIOS
    df_test = drive_io.read_csv_verified(ctx.split_file("test"))
    ref_ids = df_test["review_id"].astype(str).values
    true_labels = df_test["rating"].values.astype(int)
    texts = df_test["cleaned_text"].astype(str).values
    preds = {}
    for s in scenarios:
        path = ctx.scenario_pred_file(s["name"], seed)
        df = drive_io.read_csv_verified(path)
        if not np.array_equal(df["review_id"].astype(str).values, ref_ids):
            raise RuntimeError(f"[BERHENTI] review_id pada {path} tidak selaras dengan data uji.")
        if not np.array_equal(df["y_true"].values.astype(int), true_labels):
            raise RuntimeError(f"[BERHENTI] y_true pada {path} berbeda dari data uji.")
        preds[s["name"]] = df["y_pred"].values.astype(int)
    return {"ids": ref_ids, "true": true_labels, "preds": preds, "texts": texts,
            "conflict": conflict_flag(texts, true_labels), "len_group": length_group(texts)}


def load_pooled(K, seed=None, scenarios=None):
    """Menggabungkan prediksi seluruh fold pada satu nilai K."""
    seed = config.WEIGHT_SEEDS[0] if seed is None else seed
    scenarios = scenarios or config.SCENARIOS
    kp = config.KPaths(K)
    ids, true, fold, conflict, len_group = [], [], [], [], []
    preds = {s["name"]: [] for s in scenarios}
    for fp in kp.folds:
        d = load_fold_predictions(fp, seed, scenarios)
        ids.append(d["ids"])
        true.append(d["true"])
        conflict.append(d["conflict"])
        len_group.append(d["len_group"])
        fold.append(np.full(len(d["ids"]), fp.fold, dtype=int))
        for name in preds:
            preds[name].append(d["preds"][name])
    ids = np.concatenate(ids)
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"[BERHENTI] Ada review_id uji ganda antar fold pada K={K}.")
    return {"K": K, "seed": seed, "ids": ids, "true": np.concatenate(true), "fold": np.concatenate(fold),
            "conflict": np.concatenate(conflict), "len_group": np.concatenate(len_group),
            "preds": {n: np.concatenate(v) for n, v in preds.items()}}


def abs_errors(pooled):
    return {n: np.abs(pooled["true"] - p).astype(float) for n, p in pooled["preds"].items()}


# ----------------------------------------------------------------------
# Wilcoxon + Holm-Bonferroni
# ----------------------------------------------------------------------
def run_significance_test(errors, alpha=None):
    alpha = config.ALPHA if alpha is None else alpha
    raw_p, rows = [], []
    for hyp, a, b in config.HYPOTHESES:
        ea, eb = errors[a], errors[b]
        try:
            w_stat, p = wilcoxon(ea, eb, zero_method="zsplit")
        except ValueError:
            w_stat, p = float("nan"), 1.0  # seluruh selisih nol
        raw_p.append(p)
        rows.append({"hypothesis": hyp, "model_a": a, "model_b": b,
                     "mean_error_a": float(ea.mean()), "mean_error_b": float(eb.mean()),
                     "W_statistic": float(w_stat), "p_value_raw": float(p)})
    reject, corrected, _, _ = multipletests(raw_p, alpha=alpha, method="holm")
    for i, r in enumerate(rows):
        r["p_value_corrected"] = float(corrected[i])
        r["signifikan"] = "Ya" if reject[i] else "Tidak"
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Effect size MAE
# ----------------------------------------------------------------------
def bootstrap_effect_size(errors, model_a, model_b, n_boot=None, seed=None):
    n_boot = n_boot or config.N_BOOT
    seed = config.BOOT_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    diffs = errors[model_a] - errors[model_b]
    n = len(diffs)
    boot = np.array([rng.choice(diffs, size=n, replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"model_a": model_a, "model_b": model_b, "mean_diff": float(diffs.mean()),
            "ci_95_low": float(lo), "ci_95_high": float(hi)}


def run_all_effect_sizes(errors):
    rows = []
    for hyp, a, b in config.HYPOTHESES:
        rows.append({"hypothesis": hyp, **bootstrap_effect_size(errors, a, b)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# QWK gabungan
# ----------------------------------------------------------------------
def bootstrap_qwk(true_labels, preds, model_a, model_b, n_boot=None, seed=None):
    n_boot = n_boot or config.N_BOOT
    seed = config.BOOT_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    n = len(true_labels)
    pa, pb = preds[model_a], preds[model_b]
    qa, qb = qwk_fast(true_labels, pa), qwk_fast(true_labels, pb)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = qwk_fast(true_labels[idx], pa[idx]) - qwk_fast(true_labels[idx], pb[idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"model_a": model_a, "model_b": model_b, "qwk_a": qa, "qwk_b": qb,
            "qwk_diff": qa - qb, "ci_95_low": float(lo), "ci_95_high": float(hi)}


def run_all_qwk(true_labels, preds):
    return pd.DataFrame([{"hypothesis": h, **bootstrap_qwk(true_labels, preds, a, b)}
                         for h, a, b in config.HYPOTHESES])


# ----------------------------------------------------------------------
# Tabel hasil: gabungan dan per fold
# ----------------------------------------------------------------------
def pooled_results_table(pooled):
    rows = []
    for s in config.SCENARIOS:
        m = compute_metrics(pooled["true"], pooled["preds"][s["name"]])
        rows.append({"Model": s["name"], "K": pooled["K"], "n": len(pooled["true"]),
                     "MAE": m["mae"], "RMSE": m["rmse"], "Acc": m["accuracy"],
                     "Off-by-1": m["off_by_one"], "QWK": m["qwk"]})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


def per_fold_metrics_table(pooled):
    rows = []
    for f in sorted(set(pooled["fold"])):
        mask = pooled["fold"] == f
        for s in config.SCENARIOS:
            m = compute_metrics(pooled["true"][mask], pooled["preds"][s["name"]][mask])
            rows.append({"K": pooled["K"], "fold": int(f), "Model": s["name"], "n": int(mask.sum()),
                         "MAE": m["mae"], "RMSE": m["rmse"], "Acc": m["accuracy"],
                         "Off-by-1": m["off_by_one"], "QWK": m["qwk"]})
    return pd.DataFrame(rows)


def _metric_rows(pooled, mask, extra):
    rows = []
    for s in config.SCENARIOS:
        yt, yp = pooled["true"][mask], pooled["preds"][s["name"]][mask]
        if len(yt) == 0:
            continue
        with np.errstate(all="ignore"):
            m = compute_metrics(yt, yp) if len(set(yt) | set(yp)) > 1 else {
                **compute_metrics(yt, yp), "qwk": float("nan")}
        rows.append({**extra, "Model": s["name"], "n": int(mask.sum()), "MAE": m["mae"], "RMSE": m["rmse"],
                     "Acc": m["accuracy"], "Off-by-1": m["off_by_one"], "QWK": m["qwk"]})
    return rows


def conflict_count_table(pooled):
    """Jumlah baris konflik (teks identik dengan rating berbeda) pada data uji per fold."""
    rows = []
    for f in sorted(set(pooled["fold"])):
        mask = pooled["fold"] == f
        rows.append({"K": pooled["K"], "fold": int(f), "n_uji": int(mask.sum()),
                     "n_baris_konflik": int(pooled["conflict"][mask].sum())})
    rows.append({"K": pooled["K"], "fold": "gabungan", "n_uji": len(pooled["true"]),
                 "n_baris_konflik": int(pooled["conflict"].sum())})
    return pd.DataFrame(rows)


def conflict_sensitivity_table(pooled):
    """Metrik enam skenario pada seluruh data uji dan pada data uji tanpa baris konflik."""
    all_mask = np.ones(len(pooled["true"]), dtype=bool)
    rows = _metric_rows(pooled, all_mask, {"K": pooled["K"], "data_uji": "seluruh"})
    rows += _metric_rows(pooled, ~pooled["conflict"], {"K": pooled["K"], "data_uji": "tanpa baris konflik"})
    return pd.DataFrame(rows)


def length_group_table(pooled):
    """Metrik enam skenario per kelompok panjang teks (deskriptif)."""
    rows = []
    for g in length_group_order():
        rows += _metric_rows(pooled, pooled["len_group"] == g, {"K": pooled["K"], "kelompok_panjang": g})
    return pd.DataFrame(rows)


def per_fold_effects(pooled):
    """Selisih MAE dan QWK (A minus B) untuk tiap hipotesis pada tiap fold."""
    rows = []
    for f in sorted(set(pooled["fold"])):
        mask = pooled["fold"] == f
        yt = pooled["true"][mask]
        for hyp, a, b in config.HYPOTHESES:
            pa, pb = pooled["preds"][a][mask], pooled["preds"][b][mask]
            mae_d = float(np.abs(yt - pa).mean() - np.abs(yt - pb).mean())
            qwk_d = float(qwk_fast(yt, pa) - qwk_fast(yt, pb))
            rows.append({"K": pooled["K"], "fold": int(f), "hypothesis": hyp,
                         "mae_diff": mae_d, "qwk_diff": qwk_d})
    return pd.DataFrame(rows)


def min_agreeing_folds(K):
    return math.ceil(config.FOLD_AGREE_FRACTION * K)


def _sign_better(metric, diff):
    """+1 bila model A lebih baik, -1 bila B lebih baik, 0 bila seri."""
    eff = -diff if metric == "MAE" else diff
    return int(np.sign(eff))


# ----------------------------------------------------------------------
# Tabel panjang untuk aturan konsistensi
# ----------------------------------------------------------------------
def build_long_table(K, sig_df, eff_df, qwk_df, fold_eff_df):
    sig = sig_df.set_index("hypothesis")
    need = min_agreeing_folds(K)
    rows = []

    def n_agree(hyp, metric, pooled_diff):
        col = "mae_diff" if metric == "MAE" else "qwk_diff"
        d = fold_eff_df[fold_eff_df["hypothesis"] == hyp][col].values
        target = _sign_better(metric, pooled_diff)
        return int(sum(_sign_better(metric, x) == target and target != 0 for x in d)), len(d)

    for _, r in eff_df.iterrows():
        s = sig.loc[r["hypothesis"]]
        na, nf = n_agree(r["hypothesis"], "MAE", r["mean_diff"])
        rows.append({"K": K, "hypothesis": r["hypothesis"], "metric": "MAE",
                     "model_a": r["model_a"], "model_b": r["model_b"], "diff": r["mean_diff"],
                     "ci_low": r["ci_95_low"], "ci_high": r["ci_95_high"],
                     "n_fold": nf, "n_fold_arah_sama": na, "n_fold_syarat": need,
                     "wilcoxon_W": s["W_statistic"],
                     "wilcoxon_p_raw": s["p_value_raw"], "wilcoxon_p_holm": s["p_value_corrected"],
                     "wilcoxon_signifikan": s["signifikan"]})
    for _, r in qwk_df.iterrows():
        na, nf = n_agree(r["hypothesis"], "QWK", r["qwk_diff"])
        rows.append({"K": K, "hypothesis": r["hypothesis"], "metric": "QWK",
                     "model_a": r["model_a"], "model_b": r["model_b"], "diff": r["qwk_diff"],
                     "ci_low": r["ci_95_low"], "ci_high": r["ci_95_high"],
                     "n_fold": nf, "n_fold_arah_sama": na, "n_fold_syarat": need,
                     "wilcoxon_W": np.nan,
                     "wilcoxon_p_raw": np.nan, "wilcoxon_p_holm": np.nan, "wilcoxon_signifikan": ""})
    return pd.DataFrame(rows)


def run_significance_suite(K, seed=None):
    """Seluruh analisis gabungan untuk satu K; menulis tabel unik ke significance_dir."""
    pooled = load_pooled(K, seed)
    errs = abs_errors(pooled)

    final_table = pooled_results_table(pooled)
    fold_table = per_fold_metrics_table(pooled)
    fold_eff = per_fold_effects(pooled)
    sig = run_significance_test(errs)
    eff = run_all_effect_sizes(errs)
    qwk = run_all_qwk(pooled["true"], pooled["preds"])
    long = build_long_table(K, sig, eff, qwk, fold_eff)
    n_conf = conflict_count_table(pooled)
    sens = conflict_sensitivity_table(pooled)
    by_len = length_group_table(pooled)

    d = config.KPaths(K).significance_dir
    drive_io.write_once_csv(final_table, os.path.join(d, "hasil_gabungan_enam_skenario.csv"))
    drive_io.write_once_csv(fold_table, os.path.join(d, "hasil_per_fold.csv"))
    drive_io.write_once_csv(fold_eff, os.path.join(d, "efek_per_fold.csv"))
    drive_io.write_once_csv(sig, os.path.join(d, "significance_test.csv"))
    drive_io.write_once_csv(eff, os.path.join(d, "effect_sizes_mae.csv"))
    drive_io.write_once_csv(qwk, os.path.join(d, "qwk_effect.csv"))
    drive_io.write_once_csv(long, os.path.join(d, "tabel_panjang_efek.csv"))
    drive_io.write_once_csv(n_conf, os.path.join(d, "jumlah_baris_konflik_per_fold.csv"))
    drive_io.write_once_csv(sens, os.path.join(d, "sensitivitas_tanpa_baris_konflik.csv"))
    drive_io.write_once_csv(by_len, os.path.join(d, "metrik_per_kelompok_panjang.csv"))
    return {"final": final_table, "per_fold": fold_table, "fold_eff": fold_eff, "sig": sig,
            "eff": eff, "qwk": qwk, "long": long, "n_conflict": n_conf, "sensitivity": sens,
            "by_length": by_len}
