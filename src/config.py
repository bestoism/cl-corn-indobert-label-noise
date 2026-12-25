"""
config.py: konfigurasi terpusat.

Prinsip penyimpanan:
  - Drive hanya berisi berkas unik yang ditulis sekali (lihat drive_io.py).
  - Tidak ada folder per skenario. Seluruh berkas per skenario dan seed memakai
    nama datar, misalnya M4_Baseline_CORN__seed42.json, pada folder yang dibuat
    sekali di awal.
  - Checkpoint model (sekitar 500 MB) ditulis ke disk lokal Colab (LOCAL_ROOT).

Desain evaluasi: K-Fold luar (K = 3, 5, 10) menggantikan satu split 70:10:20.
Struktur folder keluaran:
  runs/K{K}/fold_assignment.csv, fold_summary.csv
  runs/K{K}/significance/                       (analisis gabungan seluruh fold pada K itu)
  runs/K{K}/fold{f}/{data,proxy,ablation,diagnostics,noise,cleaned,
                     training,predictions,validation}
Folder ablation dan validation hanya terisi pada fold utama (K = 5, fold 1).
Subset uji emas diambil sekali dari seluruh korpus; hasilnya di shared/results/uji_emas.
"""

import os
import sys

IN_COLAB = "google.colab" in sys.modules

_DEFAULT_COLAB_ROOT = "/content/drive/MyDrive/SKRIPSI_CORN_CL_FINAL"
_DEFAULT_LOCAL_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "local_data"
)

DRIVE_ROOT = os.environ.get(
    "SKRIPSI_DRIVE_ROOT", _DEFAULT_COLAB_ROOT if IN_COLAB else _DEFAULT_LOCAL_ROOT
)
# Folder kerja lokal (checkpoint, cache embedding, zip cadangan) berada DI LUAR folder data,
# agar tidak ikut diaudit atau terhapus oleh sel pembersihan.
_REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_ROOT = os.environ.get("SKRIPSI_LOCAL_ROOT",
                            "/content/local_work" if IN_COLAB else os.path.join(_REPO_DIR, "local_work"))

GITHUB_REPO_URL = "https://github.com/bestoism/cl-corn-indobert-label-noise"

# ----------------------------------------------------------------------
# Penguncian korpus (Subbab 3.2 dan Batasan Masalah, butir pengendalian mutu)
# Nilai ini ditulis di kode, bukan dibaca dari manifest hasil run.
# ----------------------------------------------------------------------
EXPECTED_MASTER_SHA256 = "c589b92cbe2fbc34d67e43a0a866a281cb31603a190af4517ef7f157e54589f6"
EXPECTED_MASTER_ROWS = 16740

MIN_CORAL_PYTORCH_VERSION = "1.3.0"

# ----------------------------------------------------------------------
# Folder tingkat atas di Drive
# ----------------------------------------------------------------------
RAW_DIR = os.path.join(DRIVE_ROOT, "data", "raw")
MASTER_FILE = os.path.join(RAW_DIR, "all_reviews_master.csv")
LEXICON_DIR = os.path.join(DRIVE_ROOT, "lexicon")
SLANG_BASE_FILE = os.path.join(LEXICON_DIR, "slang_base.csv")
SLANG_DOMAIN_FILE = os.path.join(LEXICON_DIR, "slang_domain.csv")  # opsional

PRESERVED_DIR = os.path.join(DRIVE_ROOT, "preserved")
ANNOT_DIR = os.path.join(DRIVE_ROOT, "annotations")

SHARED_DIR = os.path.join(DRIVE_ROOT, "shared")
SHARED_PROCESSED_DIR = os.path.join(SHARED_DIR, "processed")
SHARED_RESULTS_DIR = os.path.join(SHARED_DIR, "results")
GOLD_DIR = os.path.join(SHARED_RESULTS_DIR, "uji_emas")
QUALITY_DIR = os.path.join(SHARED_RESULTS_DIR, "quality")
SUMMARY_DIR = os.path.join(SHARED_RESULTS_DIR, "ringkasan_kfold")
LOGS_DIR = os.path.join(DRIVE_ROOT, "logs")
RUNS_DIR = os.path.join(DRIVE_ROOT, "runs")

# Nama berbeda dari versi lama (dengan terjemahan emoji) agar tidak bertabrakan dengan berkas lama di Drive.
CLEAN_TEXT_FILE = os.path.join(SHARED_PROCESSED_DIR, "reviews_clean_noemoji.csv")
PREPROCESS_SUMMARY_FILE = os.path.join(SHARED_RESULTS_DIR, "preprocessing_summary_noemoji.csv")

# Berkas yang dipertahankan (tidak dapat dibuat ulang dari raw dan lexicon)
PRESERVED_FILES = [
    os.path.join(PRESERVED_DIR, "scraping_summary.csv"),
    os.path.join(PRESERVED_DIR, "dataset_manifest_original.json"),
]
# Berkas anotasi (nama baru, tidak bertabrakan dengan berkas desain lama)
ANNOT_FILES = {
    "hv_penilai1": os.path.join(ANNOT_DIR, "validasi_manusia_K5_fold1_penilai1.csv"),
    "hv_penilai2": os.path.join(ANNOT_DIR, "validasi_manusia_K5_fold1_penilai2.csv"),
    "emas_penilai1": os.path.join(ANNOT_DIR, "uji_emas_penilai1.csv"),
    "emas_penilai2": os.path.join(ANNOT_DIR, "uji_emas_penilai2.csv"),
}

# ----------------------------------------------------------------------
# K-Fold luar (pengganti split tunggal)
# ----------------------------------------------------------------------
K_FOLD_VALUES = [3, 5, 10]
MAIN_K = 5
MAIN_FOLD = 1                # fold utama: tempat ablasi P3 vs P4 dan validasi manusia
OUTER_SEED = 42              # seed pembagian fold luar dan pemisahan validasi
VAL_FRACTION_OF_DEV = 0.10   # validasi = 10 persen dari data non-uji pada tiap fold (berkelompok per teks)
FOLD_AGREE_FRACTION = 0.8    # arah efek per fold harus sama dengan arah gabungan pada >= ceil(0.8 K) fold
MIN_K_CONSISTENT = 2         # temuan konsisten bila terdukung pada >= 2 dari 3 nilai K

# ----------------------------------------------------------------------
# Backbone dan hiperparameter (Tabel 3.6)
# ----------------------------------------------------------------------
PRETRAINED_MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.10
NUM_CLASSES = 5
EPOCHS = 10
PATIENCE = 3
DROPOUT = 0.3
WEIGHT_SEEDS = [42]  # satu seed bobot per fold (variasi antar fold lebih besar daripada antar seed)

# Proxy classifier (Subbab 3.5, 3.6, 3.9). Fold dalam dan validasi internal kalibrasi
# berkelompok menurut teks bersih dan stratified menurut rating.
PROXY_CV_FOLDS = 5
PROXY_CV_SEED = 42
PROXY_FINETUNE_EPOCHS = 3
PROXY_FINETUNE_LR = 2e-5
PROXY_INNER_CALIB_FRACTION = 0.1

# Penyimpanan model ke Drive. Nilai bawaan False; notebook mengubahnya di sel 1.2.
# Model akhir M1 sampai M6 disimpan lewat argumen copy_ckpt_to_drive pada pipeline.
# Model proxy (P1, P2, P3, P4 per fold dalam) disimpan bila flag di bawah bernilai True.
SALIN_MODEL_PROXY_KE_DRIVE = False

PROXY_REGISTRY = {
    0: {"name": "frozen_cls_lr", "label": "P1", "loss": None,
        "desc": "Embedding beku token [CLS] + Logistic Regression terkalibrasi"},
    1: {"name": "frozen_meanpool_lr", "label": "P2", "loss": None,
        "desc": "Embedding beku mean-pooling + Logistic Regression terkalibrasi"},
    2: {"name": "finetuned_ce", "label": "P3", "loss": "ce",
        "desc": "IndoBERT fine-tuned K-Fold, Cross-Entropy, temperature scaling"},
    3: {"name": "finetuned_corn", "label": "P4", "loss": "corn",
        "desc": "IndoBERT fine-tuned K-Fold, CORN, temperature scaling (proxy final)"},
}
FINAL_PROXY_ID = 3
ABLATION_PROXY_IDS = [0, 1, 2, 3]   # P1 sampai P4, hanya pada fold utama

# Confident learning (Subbab 3.6, 3.8)
CLEANLAB_FILTER_METHODS = ["confident_learning", "prune_by_noise_rate"]
MIN_EXAMPLES_PER_CLASS = 20
SEVERITY_THRESHOLD = 2

# Kalibrasi (Subbab 2.1.8, 3.6)
ECE_N_BINS = 10
PROB_FLOOR = 1e-8

# Validasi manusia (Subbab 3.7), satu penilai, hanya fold utama
COCHRAN_Z = 1.96
COCHRAN_P = 0.5
COCHRAN_E = 0.10
HUMAN_VALIDATION_N = 100          # angka perencanaan (dibulatkan dari hasil Cochran)
MIN_PER_SEVERE_BIN = 15
SEVERE_BINS = (2, 3, 4)
HUMAN_VERDICTS = ("noise", "not_noise", "ambiguous")
SECOND_RATER_N = 30               # penilai kedua: 30 persen sampel (30 baris)
SECOND_RATER_SEED = 42            # random state tetap untuk memilih baris penilai kedua

# Subset uji emas (Subbab 3.10)
GOLD_N = 100
GOLD_SEED = 42
GOLD_UNDETERMINED = "tidak_dapat_ditentukan"
GOLD_VALID = ("1", "2", "3", "4", "5", GOLD_UNDETERMINED)

# Kelompok panjang teks (Subbab 3.3 butir 9), dihitung dari jumlah kata teks bersih
LENGTH_GROUPS = [("1 kata", 1, 1), ("2 sampai 3 kata", 2, 3), ("4 sampai 10 kata", 4, 10),
                 ("lebih dari 10 kata", 11, 10 ** 9)]

# Bootstrap (Subbab 3.12)
N_BOOT = 2000
BOOT_SEED = 42
ALPHA = 0.05

# ----------------------------------------------------------------------
# Enam skenario (Tabel 3.5) dan lima hipotesis (Tabel 3.7)
# ----------------------------------------------------------------------
SCENARIOS = [
    {"name": "M1_Baseline_CE", "variant": "raw", "loss": "ce"},
    {"name": "M2_CleanedHard_CE", "variant": "hard", "loss": "ce"},
    {"name": "M3_CleanedSevere_CE", "variant": "severe", "loss": "ce"},
    {"name": "M4_Baseline_CORN", "variant": "raw", "loss": "corn"},
    {"name": "M5_CleanedHard_CORN", "variant": "hard", "loss": "corn"},
    {"name": "M6_CleanedSevere_CORN", "variant": "severe", "loss": "corn"},
]
HYPOTHESES = [
    ("H1_CORN_vs_CE_raw", "M4_Baseline_CORN", "M1_Baseline_CE"),
    ("H2_SeverityAware_vs_Base", "M6_CleanedSevere_CORN", "M4_Baseline_CORN"),
    ("H3_HardPrune_vs_Base", "M5_CleanedHard_CORN", "M4_Baseline_CORN"),
    ("H4_SeverityAware_vs_Hard", "M6_CleanedSevere_CORN", "M5_CleanedHard_CORN"),
    ("H5_SeverityAware_vs_Base_CE", "M3_CleanedSevere_CE", "M1_Baseline_CE"),
]


class RunPaths:
    """Kumpulan path untuk satu fold luar (K, fold). Semua folder dibuat sekali di awal."""

    SUBDIRS = ["data", "proxy", "ablation", "diagnostics", "noise", "cleaned",
               "training", "predictions", "validation", "models"]

    def __init__(self, K, fold):
        if K not in K_FOLD_VALUES:
            raise ValueError(f"K harus salah satu dari {K_FOLD_VALUES}, dapat {K}")
        if not (1 <= fold <= K):
            raise ValueError(f"fold harus 1 sampai {K}, dapat {fold}")
        self.K = K
        self.fold = fold
        self.tag = f"K{K}_fold{fold}"
        self.is_main = (K == MAIN_K and fold == MAIN_FOLD)
        self.root = os.path.join(RUNS_DIR, f"K{K}", f"fold{fold}")
        for sub in self.SUBDIRS:
            setattr(self, f"{sub}_dir", os.path.join(self.root, sub))
        self.local_dir = os.path.join(LOCAL_ROOT, f"K{K}_fold{fold}")
        self.local_ckpt_dir = os.path.join(self.local_dir, "ckpt")
        self.local_cache_dir = os.path.join(self.local_dir, "cache")

    def all_dirs(self):
        return [self.root] + [getattr(self, f"{s}_dir") for s in self.SUBDIRS]

    def require_main(self, komponen):
        if not self.is_main:
            raise ValueError(
                f"[BERHENTI] Komponen '{komponen}' hanya boleh dijalankan pada fold utama "
                f"(K={MAIN_K}, fold {MAIN_FOLD}), tetapi fold aktif adalah {self.tag}. "
                f"Ablasi P3 vs P4 dan validasi manusia tidak diulang per fold karena anotasi "
                f"manual tidak dapat diulang."
            )

    # berkas data
    def split_file(self, name):
        return os.path.join(self.data_dir, f"split_{name}.csv")

    def variant_file(self, variant):
        return os.path.join(self.cleaned_dir, f"train_{variant}.csv")

    def scenario_pred_file(self, scenario, seed):
        return os.path.join(self.predictions_dir, f"{scenario}__seed{seed}.csv")

    def scenario_metrics_file(self, scenario, seed):
        return os.path.join(self.training_dir, f"{scenario}__seed{seed}.json")

    def local_ckpt(self, scenario, seed):
        return os.path.join(self.local_ckpt_dir, f"{scenario}__seed{seed}_best.pt")

    # berkas model di Drive (hanya bila penyimpanan model diaktifkan di notebook)
    def drive_model(self, scenario, seed):
        return os.path.join(self.models_dir, f"{scenario}__seed{seed}_best.pt")

    def proxy_model(self, name, K, inner_fold, ext=".pt"):
        return os.path.join(self.models_dir, "proxy", f"{name}__K{K}__fold{inner_fold}{ext}")


class KPaths:
    """Path tingkat K: penetapan fold dan analisis gabungan seluruh fold pada K tersebut."""

    def __init__(self, K):
        if K not in K_FOLD_VALUES:
            raise ValueError(f"K harus salah satu dari {K_FOLD_VALUES}, dapat {K}")
        self.K = K
        self.root = os.path.join(RUNS_DIR, f"K{K}")
        self.significance_dir = os.path.join(self.root, "significance")
        self.assignment_file = os.path.join(self.root, "fold_assignment.csv")
        self.summary_file = os.path.join(self.root, "fold_summary.csv")
        self.folds = [RunPaths(K, f) for f in range(1, K + 1)]

    def all_dirs(self):
        d = [self.root, self.significance_dir]
        for fp in self.folds:
            d += fp.all_dirs()
        return d


def all_shared_dirs():
    return [SHARED_DIR, SHARED_PROCESSED_DIR, SHARED_RESULTS_DIR, QUALITY_DIR, GOLD_DIR,
            SUMMARY_DIR, LOGS_DIR, RUNS_DIR, ANNOT_DIR, PRESERVED_DIR]


def ensure_all_dirs(ks=None):
    """Membuat seluruh folder yang dibutuhkan, sekali di awal eksekusi."""
    ks = ks or K_FOLD_VALUES
    dirs = list(all_shared_dirs())
    for k in ks:
        dirs += KPaths(k).all_dirs()
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    for k in ks:
        for fp in KPaths(k).folds:
            os.makedirs(fp.local_ckpt_dir, exist_ok=True)
            os.makedirs(fp.local_cache_dir, exist_ok=True)
    return dirs


def scenario_by_name(name):
    for s in SCENARIOS:
        if s["name"] == name:
            return s
    raise KeyError(name)


def get_device():
    """Perangkat komputasi. Impor torch ditunda agar modul murni dapat diuji tanpa torch."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
