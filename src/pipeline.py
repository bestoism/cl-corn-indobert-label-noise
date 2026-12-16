"""pipeline.py: orkestrasi langkah per fold dan per K agar sel notebook tetap kecil dan satu tujuan."""

import os
from datetime import datetime

import pandas as pd

from src import ablation, clean, config, consistency, drive_io, significance, train


def new_run_tag():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def main_ctx():
    return config.RunPaths(config.MAIN_K, config.MAIN_FOLD)


def step_p4(ctx, df_train):
    """
    P4 (IndoBERT fine-tuned CORN, 5 fold proxy) pada DATA LATIH fold ini saja: evaluasi proxy,
    diagnostik, deteksi noise, dan tiga varian data latih. Data uji fold tidak dipakai di sini.
    """
    ev = ablation.run_proxy_evaluation(ctx, df_train, config.FINAL_PROXY_ID, config.PROXY_CV_FOLDS,
                                       ctx.diagnostics_dir)
    noise_tab, flag_len = ablation.run_noise_distance_diagnostic(ctx, ev, ctx.diagnostics_dir)
    variants_done = all(drive_io.is_verified(ctx.variant_file(v)) for v in ("raw", "hard", "severe"))
    if variants_done:
        print("[OK] Tiga varian data latih sudah ada.")
        df_noise = pd.read_csv(os.path.join(ctx.noise_dir, "flagged_rows_P4_K5.csv"))
        stats = pd.read_csv(os.path.join(ctx.noise_dir, "variant_summary.csv")).iloc[0].to_dict()
    else:
        df_noise, stats = clean.export_p4_outputs(ctx, ev["detection"], config.FINAL_PROXY_ID,
                                                  config.PROXY_CV_FOLDS)
    return {"eval": ev, "noise_by_class": noise_tab, "flag_by_length": flag_len, "df_noise": df_noise,
            "variant_stats": stats}


def step_ablation(ctx, df_train, p4_eval, proxy_ids=(0, 1, 2)):
    """
    Ablasi proxy P1, P2, P3 dibandingkan P4 (Subbab 3.5), hanya pada data latih fold utama dan sekali
    sepanjang penelitian. P4 tidak dilatih ulang: hasilnya diambil dari p4_eval.
    """
    ctx.require_main("ablasi proxy P1 sampai P4")
    results = []
    for pid in proxy_ids:
        ev = ablation.run_proxy_evaluation(ctx, df_train, pid, config.PROXY_CV_FOLDS, ctx.ablation_dir)
        results.append(ev["result"])
    table = ablation.build_ablation_table(results + [p4_eval["result"]])
    drive_io.write_once_csv(table, os.path.join(ctx.ablation_dir, "proxy_ablation_table.csv"))
    return table


def step_train(ctx, seeds=None, copy_ckpt_to_drive=False):
    seeds = seeds or config.WEIGHT_SEEDS
    return train.run_all(ctx, seeds, copy_ckpt_to_drive=copy_ckpt_to_drive)


def run_fold(ctx, df_train, seeds=None, copy_ckpt_to_drive=False):
    """Satu fold luar: P4 pada data latih, tiga varian, lalu enam skenario. Dapat dilanjutkan."""
    out = step_p4(ctx, df_train)
    step_train(ctx, seeds, copy_ckpt_to_drive=copy_ckpt_to_drive)
    return out


def run_all_folds(K, df_trains, seeds=None, copy_ckpt_to_drive=False, only_folds=None):
    kp = config.KPaths(K)
    for fp, df_train in zip(kp.folds, df_trains):
        if only_folds and fp.fold not in only_folds:
            continue
        print(f"\n########## {fp.tag} ##########")
        run_fold(fp, df_train, seeds, copy_ckpt_to_drive)


def step_analysis(K, seed=None):
    return significance.run_significance_suite(K, seed)


def consistency_summary(ks=None):
    """Menggabungkan tabel panjang tiap K (p-value tidak digabung) dan menilai konsistensi lintas K."""
    ks = ks or config.K_FOLD_VALUES
    frames = []
    for k in ks:
        p = os.path.join(config.KPaths(k).significance_dir, "tabel_panjang_efek.csv")
        frames.append(drive_io.read_csv_verified(p))
    long = pd.concat(frames, ignore_index=True)
    summary, per_k = consistency.evaluate_consistency(long, expected_ks=ks)

    wil = long[long["metric"] == "MAE"][["hypothesis", "K", "wilcoxon_p_raw", "wilcoxon_p_holm",
                                          "wilcoxon_signifikan"]]
    wide = wil.pivot(index="hypothesis", columns="K", values=["wilcoxon_p_holm", "wilcoxon_signifikan"])
    wide.columns = [f"{a}_K{b}" for a, b in wide.columns]
    wide = wide.reset_index()

    d = config.SUMMARY_DIR
    drive_io.write_once_csv(long, os.path.join(d, "tabel_panjang_semua_K.csv"))
    drive_io.write_once_csv(per_k, os.path.join(d, "putusan_per_K.csv"))
    drive_io.write_once_csv(summary, os.path.join(d, "ringkasan_konsistensi.csv"))
    drive_io.write_once_csv(wide, os.path.join(d, "wilcoxon_berdampingan_per_K.csv"))
    return long, summary, per_k, wide
