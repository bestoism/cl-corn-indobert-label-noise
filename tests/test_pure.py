"""
Uji fungsi murni dan alur penyimpanan dengan data SINTETIS (tanpa torch, tanpa GPU, tanpa HF Hub).
Menjalankan: python tests/test_pure.py
Yang TIDAK diuji di sini: fine-tuning IndoBERT, tokenizer, temperature scaling LBFGS, dan embedding beku
(membutuhkan torch, transformers, GPU, dan unduhan model).
"""

import json
import os
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="skripsi_test_")
os.environ["SKRIPSI_DRIVE_ROOT"] = os.path.join(TMP, "drive")
os.environ["SKRIPSI_LOCAL_ROOT"] = os.path.join(TMP, "local")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import (annotation, calibration, clean, config, consistency, data_split, diagnostics,
                 drive_io, gold, human_validation, metrics, pipeline, preprocess,
                 quality_report, sampling, selfcheck, significance, summary, textgroups)

PASS = []


def ok(name):
    PASS.append(name)
    print(f"[LULUS] {name}")


rng = np.random.default_rng(0)
os.makedirs(config.DRIVE_ROOT, exist_ok=True)
config.ensure_all_dirs()


# ---------------------------------------------------------------- drive_io
def test_drive_io():
    p = os.path.join(config.LOGS_DIR, "a.csv")
    df = pd.DataFrame({"x": [1, 2, 3]})
    r = drive_io.write_once_csv(df, p)
    assert r["status"] == "ditulis"
    assert drive_io.write_once_csv(df, p)["status"] == "sudah_ada_identik"
    try:
        drive_io.write_once_csv(pd.DataFrame({"x": [9]}), p)
        raise AssertionError("seharusnya menolak menimpa")
    except drive_io.DriveWriteError:
        pass
    assert drive_io.is_verified(p, expected_rows=3)
    assert not drive_io.is_verified(p, expected_rows=4)
    pz = os.path.join(config.LOGS_DIR, "b.npz")
    drive_io.write_once_npz(pz, a=np.arange(5), s=np.array("abc"))
    assert drive_io.write_once_npz(pz, a=np.arange(5), s=np.array("abc"))["status"] == "sudah_ada_identik"
    try:
        drive_io.write_once_npz(pz, a=np.arange(6), s=np.array("abc"))
        raise AssertionError
    except drive_io.DriveWriteError:
        pass
    # deteksi salinan ganda di samping berkas baru
    folder = config.LOGS_DIR
    open(os.path.join(folder, "c (1).csv"), "w").write("x\n1\n")
    try:
        drive_io.write_once_csv(df, os.path.join(folder, "c.csv"))
        raise AssertionError
    except drive_io.DriveWriteError:
        pass
    os.remove(os.path.join(folder, "c (1).csv"))
    os.remove(os.path.join(folder, "c.csv"))
    assert drive_io.is_duplicate_name("M4_Baseline_CORN (1)")
    assert drive_io.is_duplicate_name("Salinan dari x.csv")
    assert not drive_io.is_duplicate_name("M4_Baseline_CORN__seed42.json")
    ok("drive_io: tulis sekali, tolak timpa, deteksi duplikat")


def test_audit():
    # keadaan awal: logs berisi berkas -> TIDAK DIHARAPKAN pada mode awal, boleh pada mode berjalan
    try:
        drive_io.audit_drive_state(mode="awal", verbose=False)
        raise AssertionError("audit awal seharusnya gagal karena logs berisi berkas")
    except drive_io.DriveAuditError:
        pass
    df, dups = drive_io.audit_drive_state(mode="berjalan", verbose=False)
    assert dups == []
    os.makedirs(os.path.join(config.LEXICON_DIR), exist_ok=True)
    assert drive_io.classify_path("lexicon/slang_base.csv", "awal") == drive_io.DIPERTAHANKAN
    assert drive_io.classify_path("data/raw/all_reviews_master.csv", "awal") == drive_io.DIPERTAHANKAN
    assert drive_io.classify_path("runs/K5/fold1/x.csv", "awal") == drive_io.TIDAK_DIHARAPKAN
    assert drive_io.classify_path("runs/K5/fold1/x.csv", "berjalan") == drive_io.DIPERBOLEHKAN
    # folder skenario ganda
    os.makedirs(os.path.join(config.RUNS_DIR, "M4_Baseline_CORN (1)"), exist_ok=True)
    try:
        drive_io.audit_drive_state(mode="berjalan", verbose=False)
        raise AssertionError
    except drive_io.DriveAuditError:
        pass
    os.rmdir(os.path.join(config.RUNS_DIR, "M4_Baseline_CORN (1)"))
    t = drive_io.bersihkan_artefak(dry_run=True)
    assert len(t) > 0
    ok("audit_drive_state, klasifikasi, dry run pembersihan")


# ---------------------------------------------------------------- metrik dan kalibrasi
def test_qwk_fast():
    y = rng.integers(1, 6, 2000)
    p = np.clip(y + rng.integers(-2, 3, 2000), 1, 5)
    assert abs(metrics.qwk_fast(y, p) - cohen_kappa_score(y, p, weights="quadratic")) < 1e-12
    assert abs(metrics.qwk_fast(y - 1, p - 1, offset=0) - metrics.qwk_fast(y, p)) < 1e-12
    ok("qwk_fast setara sklearn")


def test_calibration():
    n = 5000
    labels0 = rng.integers(0, 5, n)
    # kumulatif sempurna terkalibrasi: q_k = prob nyata 1 atau 0 (ECE nol)
    q_perfect = np.stack([(labels0 > k).astype(float) for k in range(4)], axis=1)
    m, each = calibration.ece_cumulative(q_perfect, labels0)
    assert m < 1e-12
    # ECE tidak sama untuk top-label vs kumulatif: dipanggil berdasarkan nama
    logits = rng.normal(size=(n, 4))
    cum = np.cumprod(1 / (1 + np.exp(-logits)), axis=1)
    cp = np.zeros((n, 5))
    cp[:, 0] = 1 - cum[:, 0]
    for k in range(1, 4):
        cp[:, k] = cum[:, k - 1] - cum[:, k]
    cp[:, 4] = cum[:, 3]
    cp = np.clip(cp, 1e-8, None)
    cp = cp / cp.sum(axis=1, keepdims=True)
    rep = calibration.calibration_report(cp, labels0, q_chain=cum)
    assert rep["monotonisitas_rantai"]["proporsi_monoton"] == 1.0
    assert rep["monotonisitas_turunan"]["proporsi_monoton"] == 1.0
    assert rep["selisih_rantai_vs_turunan"]["selisih_maks"] < 1e-6
    assert rep["ece_top_label"] != rep["ece_kumulatif_rantai_rata"]
    flat = calibration.flatten_report(rep)
    assert "ece_top_label" in flat and "ece_kumulatif_rantai_rata" in flat
    # q tidak monoton harus terdeteksi
    q_bad = cum.copy()
    q_bad[0, 2] = q_bad[0, 1] + 0.1
    assert calibration.monotonicity_report(q_bad)["n_baris_melanggar"] == 1
    # kumulatif turunan dari distribusi seragam
    uni = np.full((10, 5), 0.2)
    assert np.allclose(calibration.derived_cumulative(uni)[0], [0.8, 0.6, 0.4, 0.2])
    pc = calibration.per_class_quality(labels0, labels0)
    assert (pc["recall"] == 1).all() and (pc["precision"] == 1).all()
    ok("kalibrasi: ECE, monotonisitas, selisih rantai vs turunan, per kelas")


# ---------------------------------------------------------------- sampling
def test_sampling():
    c = sampling.cochran_n(2856, e=0.10)
    assert abs(c["n0"] - 96.04) < 0.01 and c["n_cochran"] == 93, c
    big = sampling.cochran_n(10 ** 6)
    assert big["n_cochran"] == 97
    plan = sampling.allocation_plan({1: 3000, 2: 1000, 3: 300, 4: 100}, n_total=100)
    assert plan["take"] == {2: 15, 3: 15, 4: 15, 1: 55} and plan["total"] == 100
    plan = sampling.allocation_plan({1: 3000, 2: 1000, 3: 300, 4: 7}, n_total=100)
    assert plan["take"][4] == 7 and plan["take"][1] == 63 and 4 in plan["shortfall"]
    df = pd.DataFrame({"review_id": np.arange(5000).astype(str), "rating_diff": rng.choice([1, 2, 3, 4], 5000, p=[.6, .25, .1, .05])})
    s, pl = sampling.stratified_human_sample(df, n=100, seed=42)
    vc = s["rating_diff"].value_counts().to_dict()
    assert len(s) == 100 and vc[2] == 15 and vc[3] == 15 and vc[4] == 15 and vc[1] == 55
    ok("Cochran (93 untuk N=2856, 97 untuk N besar), alokasi 15/15/15/55")


# ---------------------------------------------------------------- konsistensi
def _long(rows):
    """rows: (K, hypothesis, metric, diff, ci_low, ci_high, n_fold_arah_sama)."""
    df = pd.DataFrame(rows, columns=["K", "hypothesis", "metric", "diff", "ci_low", "ci_high", "n_fold_arah_sama"])
    df["n_fold"] = df["K"]
    df["n_fold_syarat"] = [int(np.ceil(config.FOLD_AGREE_FRACTION * k)) for k in df["K"]]
    return df


def test_consistency():
    # MAE: negatif = A lebih baik. Terdukung pada tiga K -> konsisten
    r, per_k = consistency.evaluate_consistency(_long([
        (3, "H1", "MAE", -0.06, -0.08, -0.04, 3), (5, "H1", "MAE", -0.05, -0.07, -0.03, 5),
        (10, "H1", "MAE", -0.04, -0.09, 0.01, 10)]))
    assert r.iloc[0]["putusan"] == "KONSISTEN" and r.iloc[0]["arah_dominan"] == "A lebih baik"
    assert r.iloc[0]["n_K_terdukung"] == 2
    # CI melewati nol pada dua K
    r, _ = consistency.evaluate_consistency(_long([
        (3, "H4", "MAE", -0.001, -0.014, 0.013, 3), (5, "H4", "MAE", -0.002, -0.01, 0.01, 4),
        (10, "H4", "MAE", -0.03, -0.05, -0.01, 9)]))
    assert r.iloc[0]["putusan"] == "TIDAK KONSISTEN"
    # CI tidak melewati nol tetapi arah per fold kurang dari syarat (K=5 butuh 4, K=10 butuh 8)
    r, per_k = consistency.evaluate_consistency(_long([
        (3, "H2", "MAE", 0.02, 0.01, 0.03, 3), (5, "H2", "MAE", 0.02, 0.01, 0.03, 3),
        (10, "H2", "MAE", 0.02, 0.01, 0.03, 7)]))
    assert r.iloc[0]["putusan"] == "TIDAK KONSISTEN" and r.iloc[0]["n_K_terdukung"] == 1
    # arah berbeda antar K walau masing-masing terdukung: tidak ada dua K dengan arah sama
    r, _ = consistency.evaluate_consistency(_long([
        (3, "H2", "MAE", 0.02, 0.01, 0.03, 3), (5, "H2", "MAE", -0.02, -0.03, -0.01, 5),
        (10, "H2", "MAE", 0.0, -0.01, 0.01, 5)]))
    assert r.iloc[0]["putusan"] == "TIDAK KONSISTEN"
    # QWK: positif = A lebih baik. Selisih QWK negatif signifikan -> B lebih baik, tetap konsisten
    r, _ = consistency.evaluate_consistency(_long([
        (3, "H2", "QWK", -0.01, -0.02, -0.001, 3), (5, "H2", "QWK", -0.012, -0.02, -0.003, 5),
        (10, "H2", "QWK", -0.009, -0.02, 0.002, 9)]))
    assert r.iloc[0]["putusan"] == "KONSISTEN" and r.iloc[0]["arah_dominan"] == "B lebih baik"
    assert consistency.direction_label("MAE", -0.1) == "A lebih baik"
    assert consistency.direction_label("QWK", -0.1) == "B lebih baik"
    r, _ = consistency.evaluate_consistency(_long([(3, "H1", "MAE", -0.1, -0.2, -0.1, 3), (5, "H1", "MAE", -0.1, -0.2, -0.1, 5)]))
    assert r.iloc[0]["putusan"].startswith("TIDAK DAPAT DINILAI")
    ok("aturan keputusan: per K (CI + arah per fold) dan konsistensi lintas K")


# ---------------------------------------------------------------- Confident learning
def synthetic_probs(n, noise=0.25):
    labels0 = rng.integers(0, 5, n)
    probs = np.full((n, 5), 0.02)
    pred = labels0.copy()
    flip = rng.random(n) < noise
    pred[flip] = np.clip(labels0[flip] + rng.choice([-2, -1, 1, 2], flip.sum()), 0, 4)
    probs[np.arange(n), pred] = 0.92
    probs = probs / probs.sum(axis=1, keepdims=True)
    return labels0, probs


def test_detect_noise():
    n = 3000
    labels0, probs = synthetic_probs(n)
    df = pd.DataFrame({"review_id": np.arange(n).astype(str), "rating": labels0 + 1,
                       "cleaned_text": [f"t{i}" for i in range(n)]})
    det = clean.detect_noise(df, probs, verbose=False)
    assert det["selected_method"] in config.CLEANLAB_FILTER_METHODS
    assert det["method_info"]["estimated_theoretical"] > 0
    d = det["df"]
    assert (d["is_noise_severe"] <= d["is_noise"]).all()
    assert (d.loc[d["is_noise_severe"], "rating_diff"] >= config.SEVERITY_THRESHOLD).all()
    q = calibration.per_class_quality(det["labels0"], det["preds0"])
    tab = diagnostics.noise_distance_by_class(d, q)
    assert len(tab) == 5 and tab["n_flag"].sum() == int(d["is_noise"].sum())
    assert set(tab["penanda_confound_recall"]) <= {"YA", "tidak"}
    ok("detect_noise (cleanlab 2.9), flag severe, diagnostik jarak per kelas")
    return df, det


# ---------------------------------------------------------------- preprocess
def test_preprocess():
    lex = {"gpp": "tidak apa-apa", "bgt": "banget"}
    t = preprocess.clean_text_for_bert("GPPPP, Bagusss bgt!!! http://x.co @user \U0001F44D", lex)
    assert "bagus" in t and "banget" in t and "http" not in t and "@" not in t and "bagus" in t
    assert preprocess.clean_text_for_bert("gpp,", lex).startswith("tidak apa-apa,")
    assert preprocess.clean_text_for_bert("\U0001F9FF mantap", lex) == "mantap"
    # seluruh emoji dihapus, termasuk yang dulu ada di kamus, ZWJ, skin tone, bendera, keycap
    for emo in ("\U0001F60D", "\u2764\ufe0f", "\U0001F44D\U0001F3FD", "\U0001F468\u200D\U0001F469\u200D\U0001F467",
                "\U0001F1EE\U0001F1E9", "5\u20e3", "\u2B50", "\u2705", "\u2728"):
        t = preprocess.clean_text_for_bert(f"bagus{emo}sekali", lex)
        assert not preprocess.contains_emoji(t) and "bagus" in t and "sekali" in t, (emo, t)
        assert all(ord(c) < 0x2000 or c.isalnum() for c in t), (emo, t)
    assert preprocess.clean_text_for_bert("\U0001F60D\U0001F60D", lex) == ""  # hanya emoji -> kosong
    assert preprocess.clean_text_for_bert("suka \U0001F60D", lex) == "suka"  # tidak diterjemahkan jadi kata
    # setelah duplikat murni dihapus, setiap grup konflik pasti seri dan dibuang seluruhnya
    df = pd.DataFrame({"cleaned_text": ["a", "a", "b", "b", "b", "c"], "rating": [1, 5, 2, 2, 4, 3]})
    df = df.drop_duplicates(subset=["cleaned_text", "rating"])
    out = preprocess.drop_text_rating_conflicts(df, verbose=False)
    assert sorted(out["cleaned_text"]) == ["c"], out
    ok("preprocess: normalisasi, emoji, resolusi konflik (semua seri setelah dedup murni)")


# ---------------------------------------------------------------- split dan kualitas data
def synthetic_clean(n_texts=1500):
    texts = [f"ulasan nomor {i}" for i in range(n_texts)]
    rows = []
    rid = 0
    for i, t in enumerate(texts):
        r = int(rng.integers(1, 6))
        rows.append((rid, t, r)); rid += 1
        if i % 15 == 0:  # teks identik dengan rating berbeda
            rows.append((rid, t, r % 5 + 1)); rid += 1
    df = pd.DataFrame(rows, columns=["review_id", "cleaned_text", "rating"])
    df["review_id"] = df["review_id"].astype(str)
    df["source_app"] = rng.choice(["A", "B", "C"], len(df))
    df["review_text"] = df["cleaned_text"]
    return df


def test_grouped_rules():
    # seri memakai rating terkecil, tidak bergantung urutan
    assert data_split.majority_rating([4, 2]) == 2 and data_split.majority_rating([2, 4]) == 2
    assert data_split.majority_rating([5, 5, 1]) == 5
    # fold dalam dan pemisahan kalibrasi berkelompok menurut teks
    texts = np.array([f"t{i // 3}" if i < 300 else f"u{i}" for i in range(1200)], dtype=object)
    labels = rng.integers(0, 5, 1200)
    folds = data_split.inner_group_folds(texts, labels, 5, 42)
    seen = np.zeros(1200, dtype=int)
    for tr, va in folds:
        assert not (set(texts[tr]) & set(texts[va]))
        seen[va] += 1
        itr, ica = data_split.inner_group_calib_split(tr, texts, labels, 0.1, 42)
        assert not (set(texts[itr]) & set(texts[ica])) and len(itr) + len(ica) == len(tr)
        assert 0.05 < len(ica) / len(tr) < 0.15
    assert (seen == 1).all()
    assert list(textgroups.length_group(["buruk", "ok banget", "a b c d", " ".join(["x"] * 11)])) == \
        ["1 kata", "2 sampai 3 kata", "4 sampai 10 kata", "lebih dari 10 kata"]
    assert list(textgroups.conflict_flag(["a", "a", "b", "c", "c"], [1, 5, 2, 3, 3])) == [True, True, False, False, False]
    ok("aturan seri rating terkecil, fold dalam dan kalibrasi berkelompok, kelompok panjang, penanda konflik")


def test_split():
    df = synthetic_clean()
    for K in config.K_FOLD_VALUES:
        trains = data_split.create_folds(K, df_clean=df)
        kp = config.KPaths(K)
        assert len(trains) == K
        tests = []
        for fp in kp.folds:
            tr = pd.read_csv(fp.split_file("train")); va = pd.read_csv(fp.split_file("val"))
            te = pd.read_csv(fp.split_file("test"))
            assert len(tr) + len(va) + len(te) == len(df)
            assert not (set(tr["cleaned_text"]) & set(te["cleaned_text"]))
            assert not (set(va["cleaned_text"]) & set(te["cleaned_text"]))
            assert not (set(tr["cleaned_text"]) & set(va["cleaned_text"]))
            assert abs(len(te) / len(df) - 1 / K) < 0.04
            tests.append(te)
        # tiap baris diuji tepat satu kali
        all_ids = pd.concat(tests)["review_id"].astype(str)
        assert len(all_ids) == len(df) and all_ids.is_unique
        s_ = pd.read_csv(kp.summary_file)
        assert len(s_) == K and all(int(s_[c].sum()) == 0 for c in s_.columns if c.startswith("overlap_"))
        selfcheck.check_folds(K)
        # dimuat ulang tanpa menulis ulang
        tr2 = data_split.create_folds(K, df_clean=df)
        assert len(tr2[0]) == len(trains[0])
    # fold dan K berbeda menghasilkan data uji berbeda
    te_a = set(pd.read_csv(config.RunPaths(5, 1).split_file("test"))["review_id"])
    te_b = set(pd.read_csv(config.RunPaths(5, 2).split_file("test"))["review_id"])
    assert not (te_a & te_b)
    for bad in ((7, 1), (5, 6), (5, 0)):
        try:
            config.RunPaths(*bad)
            raise AssertionError
        except ValueError:
            pass
    ok("K-Fold luar K=3,5,10: berkelompok, nol overlap, tiap baris diuji sekali, dimuat ulang")
    return df, config.RunPaths(5, 1)


def test_quality_report():
    n = 600
    df = pd.DataFrame({
        "source_app": rng.choice(["Gojek", "SeaBank"], n), "review_text": rng.choice(["bagus", "ok", "jelek sekali aplikasinya", "x y z w v"], n),
        "rating": rng.integers(1, 6, n), "date": pd.to_datetime("2026-01-01") + pd.to_timedelta(rng.integers(0, 200, n), unit="D"),
        "helpful_votes": 0, "review_id": np.arange(n).astype(str), "detected_lang": "id", "scraped_at": "2026-09-08"})
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    p = os.path.join(TMP, "master_sintetis.csv")
    df.to_csv(p, index=False)
    out = quality_report.run_quality_report(p, make_figures=True)
    assert out["summary"]["n_baris"] == n
    assert os.path.exists(os.path.join(config.QUALITY_DIR, "fig02_rentang_tanggal_per_rating.png"))
    ok("laporan kualitas data dari master (sintetis) tanpa scraping")


# ---------------------------------------------------------------- anotasi
def _fill(path, column, values):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d[column] = rng.choice(list(values), len(d))
    d.to_csv(path, index=False)
    return d


def test_annotation_flow(df_clean, det):
    ctx = config.RunPaths(5, 1)
    df_noise = det["df"][det["df"]["is_noise"]].copy()
    df_noise["source_app"] = "A"
    df_noise["review_text"] = df_noise["cleaned_text"]
    # alur B: dua berkas sekaligus
    b1, b2 = human_validation.create_sample(ctx, df_noise)
    assert len(b1) == config.HUMAN_VALIDATION_N and len(b2) == config.SECOND_RATER_N
    assert set(b2["review_id"]) <= set(b1["review_id"])
    assert "review_text" not in b1.columns and "rating_diff" not in b1.columns  # buta, teks praproses
    try:
        human_validation.create_sample(ctx, df_noise)
        raise AssertionError("seharusnya menolak menimpa anotasi")
    except annotation.AnnotationExists:
        pass
    p1, p2 = config.ANNOT_FILES["hv_penilai1"], config.ANNOT_FILES["hv_penilai2"]
    # belum lengkap harus memberi pesan BELUM LENGKAP
    try:
        human_validation.compute_agreement(ctx, df_noise)
        raise AssertionError
    except ValueError as e:
        assert "BELUM LENGKAP" in str(e)
    d1 = _fill(p1, "human_verdict", config.HUMAN_VERDICTS)
    summary_df, breakdown = human_validation.compute_agreement(ctx, df_noise)
    assert summary_df.iloc[0]["n"] == config.HUMAN_VALIDATION_N
    # penilai 2 menyalin penilai 1 kecuali 3 baris: kappa harus tinggi
    d2 = pd.read_csv(p2, dtype=str, keep_default_na=False)
    m = dict(zip(d1["review_id"], d1["human_verdict"]))
    d2["human_verdict"] = [m[i] for i in d2["review_id"]]
    d2.loc[:2, "human_verdict"] = "ambiguous"
    d2.to_csv(p2, index=False)
    kap, cross = human_validation.compute_interrater_kappa(ctx, df_noise)
    assert kap.iloc[0]["n_overlap"] == config.SECOND_RATER_N
    assert kap.iloc[0]["ci_95_low"] <= kap.iloc[0]["kappa"] <= kap.iloc[0]["ci_95_high"]
    # hash tidak cocok harus berhenti
    try:
        human_validation.verify_annotation(df_noise.iloc[:-5])
        raise AssertionError
    except annotation.AnnotationMismatch:
        pass
    for bad in (config.RunPaths(5, 2), config.RunPaths(3, 1)):
        try:
            human_validation.create_sample(bad, df_noise)
            raise AssertionError
        except ValueError as e:
            assert "fold utama" in str(e)
    selfcheck.check_annotation()

    # subset uji emas
    hv_ids = human_validation.sample_ids()
    e1, e2 = gold.create_sample(df_clean, hv_ids)
    assert len(e1) == config.GOLD_N and len(e2) == config.SECOND_RATER_N
    assert "rating" not in e1.columns  # rating asli disembunyikan
    frame, _ = gold.sampling_frame(df_clean, hv_ids)
    assert not set(e1["review_id"]) & set(hv_ids)
    conf = textgroups.conflict_flag(df_clean["cleaned_text"], df_clean["rating"])
    conf_ids = set(df_clean.loc[conf, "review_id"].astype(str))
    assert not set(e1["review_id"]) & conf_ids
    selfcheck.check_gold_annotation()
    ok("anotasi dua penilai: validasi manusia (kappa), uji emas (buta, lepas dari sampel validasi dan konflik)")
    return df_clean, hv_ids


def test_gold_evaluation(df_clean, hv_ids):
    p1, p2 = config.ANNOT_FILES["emas_penilai1"], config.ANNOT_FILES["emas_penilai2"]
    ref = df_clean.assign(review_id=df_clean["review_id"].astype(str)).set_index("review_id")["rating"]
    d1 = pd.read_csv(p1, dtype=str, keep_default_na=False)
    d1["gold_rating"] = [str(ref[i]) for i in d1["review_id"]]
    d1.loc[:4, "gold_rating"] = config.GOLD_UNDETERMINED
    d1.loc[5:20, "gold_rating"] = d1.loc[5:20, "gold_rating"].astype(int).clip(upper=4).add(1).astype(str)
    d1.to_csv(p1, index=False)
    lab = dict(zip(d1["review_id"], d1["gold_rating"]))
    d2 = pd.read_csv(p2, dtype=str, keep_default_na=False)
    d2["gold_rating"] = [lab[i] for i in d2["review_id"]]
    d2.to_csv(p2, index=False)
    prop, kap = gold.compute_rater_agreement(df_clean, hv_ids)
    assert prop.iloc[0]["n_tidak_dapat_ditentukan"] == 5
    assert abs(kap.iloc[0]["kappa"] - 1.0) < 1e-12
    for K in config.K_FOLD_VALUES:
        metr, eff = gold.evaluate_K(K)
        assert set(metr["label"]) == {"emas", "asli"} and (metr["n"] == config.GOLD_N - 5).all()
        assert len(eff) == 2 * len(config.HYPOTHESES)
    arah = gold.direction_check()
    assert len(arah) == 3 * 10 and arah["arah_sama"].dtype == bool
    selfcheck.check_gold_results()
    ok("uji emas: tidak dapat ditentukan dikeluarkan, QWK antarpenilai, metrik emas vs asli, arah per K")


# ---------------------------------------------------------------- pelatihan sintetis -> analisis
def fake_train_outputs(K, effect_shift, tag_seed=0):
    """Membuat berkas prediksi dan metrik seperti keluaran train.run_experiment (sintetis), semua fold pada K."""
    base_noise = {"M1": 0.62, "M2": 0.60, "M3": 0.60, "M4": 0.58, "M5": 0.59, "M6": 0.59}
    for ctx in config.KPaths(K).folds:
        te = pd.read_csv(ctx.split_file("test"))
        y = te["rating"].values
        for sc in config.SCENARIOS:
            for sd in config.WEIGHT_SEEDS:
                prng = np.random.default_rng(1000 * K + 10 * ctx.fold + int(sc["name"][1]) + tag_seed)
                p_wrong = base_noise[sc["name"][:2]] + effect_shift
                wrong = prng.random(len(y)) < p_wrong
                pred = y.copy()
                pred[wrong] = np.clip(y[wrong] + prng.choice([-2, -1, 1, 2], wrong.sum()), 1, 5)
                drive_io.write_once_csv(pd.DataFrame({"review_id": te["review_id"], "y_true": y, "y_pred": pred}),
                                        ctx.scenario_pred_file(sc["name"], sd))
                m = metrics.compute_metrics(y, pred)
                drive_io.write_once_json({"scenario": sc["name"], "weight_seed": sd, "test": m},
                                         ctx.scenario_metrics_file(sc["name"], sd))


def test_significance_pooled():
    K = 5
    fake_train_outputs(K, 0.0)
    out = significance.run_significance_suite(K)
    assert len(out["sig"]) == 5 and len(out["eff"]) == 5 and len(out["qwk"]) == 5
    assert set(out["long"]["metric"]) == {"MAE", "QWK"} and len(out["long"]) == 10
    assert (out["long"]["n_fold"] == K).all() and (out["long"]["n_fold_syarat"] == 4).all()
    assert len(out["per_fold"]) == K * 6 and len(out["fold_eff"]) == K * 5
    # gabungan: tiap baris diuji sekali, QWK sama dengan sklearn
    pooled = significance.load_pooled(K)
    n_total = len(pd.read_csv(config.RunPaths(K, 1).split_file("test"))) + sum(
        len(pd.read_csv(config.RunPaths(K, f).split_file("test"))) for f in range(2, K + 1))
    assert len(pooled["true"]) == n_total and len(set(pooled["ids"])) == n_total
    q = cohen_kappa_score(pooled["true"], pooled["preds"]["M4_Baseline_CORN"], weights="quadratic")
    assert abs(out["qwk"].iloc[0]["qwk_a"] - q) < 1e-12
    # MAE gabungan sama dengan rata-rata tertimbang MAE per fold
    pf = out["per_fold"]
    m4 = pf[pf["Model"] == "M4_Baseline_CORN"]
    assert abs((m4["MAE"] * m4["n"]).sum() / m4["n"].sum()
               - out["final"].set_index("Model").loc["M4_Baseline_CORN", "MAE"]) < 1e-12
    selfcheck.check_training(config.RunPaths(K, 1))
    selfcheck.check_significance(K)
    ok("signifikansi gabungan antar fold (Wilcoxon, MAE, QWK, arah per fold) dari prediksi tersimpan")


def test_consistency_across_k():
    for K, shift in ((3, 0.0), (10, 0.01)):
        fake_train_outputs(K, shift)
        significance.run_significance_suite(K)
    long, summ, per_k, wide = pipeline.consistency_summary()
    assert len(summ) == 10 and set(summ["putusan"]) <= {"KONSISTEN", "TIDAK KONSISTEN"}
    assert len(per_k) == 30 and "wilcoxon_p_holm_K5" in wide.columns
    selfcheck.check_consistency()
    ok("konsistensi lintas K = 3, 5, 10: tabel panjang, putusan per K, ringkasan")


def test_summary_manifest():
    m = summary.build_output_map()
    assert {"berkas", "subbab_proposal", "ada"}.issubset(m.columns)
    df, res = summary.build_results_manifest()
    assert len(df) > 10 and df["sha256"].str.len().eq(64).all()
    z = drive_io.export_backup_zip(config.DRIVE_ROOT, "cadangan_uji.zip")
    assert z["n_files"] > 10
    ok("peta keluaran, manifest SHA-256, zip cadangan")


# ---------------------------------------------------------------- orkestrasi proxy dengan OOF tiruan
def test_orchestration_with_mock_oof():
    from src import proxy as proxy_mod
    ctx = config.RunPaths(5, 1)
    df_train = pd.read_csv(ctx.split_file("train"))
    df_train["source_app"] = "A"
    df_train["review_text"] = df_train["cleaned_text"]
    n = len(df_train)
    labels0 = df_train["rating"].values - 1

    def mock_get_oof(ctx_, df, proxy_id, K=None):
        r = np.random.default_rng(100 + proxy_id + (K or 5))
        pred = np.where(r.random(n) < 0.55, labels0, np.clip(labels0 + r.choice([-2, -1, 1, 2], n), 0, 4))
        cp = np.full((n, 5), 0.03)
        cp[np.arange(n), pred] = 0.88
        cp = cp / cp.sum(axis=1, keepdims=True)
        q = None
        if proxy_id == 3:
            q = np.stack([cp[:, k + 1:].sum(axis=1) for k in range(4)], axis=1)
        temps = np.array([1.2] * 5) if proxy_id >= 2 else None
        return {"class_probs": cp.astype(np.float32), "q_chain": q, "temperatures": temps}

    original = proxy_mod.get_oof
    proxy_mod.get_oof = mock_get_oof
    try:
        out = pipeline.step_p4(ctx, df_train)
        for v in ("raw", "hard", "severe"):
            assert drive_io.is_verified(ctx.variant_file(v))
        n_raw, n_hard, n_sev = [len(pd.read_csv(ctx.variant_file(v))) for v in ("raw", "hard", "severe")]
        assert n_hard <= n_sev <= n_raw
        assert drive_io.is_verified(os.path.join(ctx.diagnostics_dir, "P4__jarak_ordinal_noise_per_kelas.csv"))
        res = out["eval"]["result"]
        assert "ece_kumulatif_rantai_rata" in res and "monotonisitas_rantai__proporsi_monoton" in res
        # idempoten: pemanggilan kedua tidak menulis ulang dan tidak error
        out2 = pipeline.step_p4(ctx, df_train)
        assert out2["variant_stats"]["n_raw"] == n_raw
        # P3 tidak boleh menghasilkan varian data
        table = pipeline.step_ablation(ctx, df_train, out["eval"])
        assert list(table["label"]) == ["P1", "P2", "P3", "P4"]
        assert drive_io.is_verified(os.path.join(ctx.diagnostics_dir, "P4__flag_per_kelompok_panjang.csv"))
        assert sorted(f for f in os.listdir(ctx.cleaned_dir)) == ["train_hard.csv", "train_raw.csv", "train_severe.csv"]
        try:
            clean.export_p4_outputs(ctx, out["eval"]["detection"], 2, 5)
            raise AssertionError
        except ValueError:
            pass
        try:
            clean.export_p4_outputs(ctx, out["eval"]["detection"], 3, 10)
            raise AssertionError
        except ValueError:
            pass
        try:
            pipeline.step_ablation(config.RunPaths(5, 2), df_train, out["eval"])
            raise AssertionError
        except ValueError:
            pass
        # berkas OOF P4 tiruan agar pemeriksaan mandiri dapat dijalankan
        ids = drive_io.ids_hash(df_train["review_id"].astype(str).tolist(), sort=False)
        mk = mock_get_oof(ctx, df_train, 3, 5)
        drive_io.write_once_npz(os.path.join(ctx.proxy_dir, "oof__finetuned_corn__K5.npz"),
                                class_probs=mk["class_probs"], q_chain=mk["q_chain"],
                                temperatures=np.array([1.2] * 5), ids_sha=np.array(ids))
        selfcheck.check_p4(ctx)
        selfcheck.check_ablation(ctx)
    finally:
        proxy_mod.get_oof = original
    ok("orkestrasi P4 dan ablasi P3 vs P4 dengan OOF tiruan; P3 tanpa varian; guard fold non-utama")


if __name__ == "__main__":
    test_drive_io()
    test_audit()
    test_qwk_fast()
    test_calibration()
    test_sampling()
    test_consistency()
    df_syn, det = test_detect_noise()
    test_preprocess()
    test_grouped_rules()
    df_clean, _ = test_split()
    test_quality_report()
    test_orchestration_with_mock_oof()
    df_c, hv_ids = test_annotation_flow(df_clean, det)
    test_significance_pooled()
    test_consistency_across_k()
    test_gold_evaluation(df_c, hv_ids)
    test_summary_manifest()
    print(f"\nRINGKASAN: {len(PASS)} kelompok uji lulus.")
