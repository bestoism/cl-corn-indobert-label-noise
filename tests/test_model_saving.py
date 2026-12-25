"""
Uji penyimpanan model dan penampilan ulang log dengan model MINI pengganti IndoBERT (butuh torch,
transformers, dan coral-pytorch; tidak butuh GPU maupun unduhan model).
Menjalankan: python tests/test_model_saving.py

Yang diuji:
  1. train.run_all: model M1 sampai M6 tersimpan di Drive, SHA-256 tercatat di json, salinan lokal dihapus.
  2. Menjalankan ulang: unit tidak dilatih ulang, log epoch dan status model ditampilkan ulang ([LANJUT]).
  3. Proxy P4: model tiap fold dalam tersimpan, loss per epoch tersimpan di npz, kelanjutan setelah fold
     terputus melatih ulang hanya fold yang hilang, log fold lain ditampilkan ulang.
  4. P1 dan P2: model Logistic Regression tiap fold dalam tersimpan (.joblib).
  5. Manifest tidak meng-hash berkas model; pemeriksaan mandiri menghitung model.
  6. copy_model_to_drive mengganti model lama tanpa meninggalkan berkas .tmp.
"""

import contextlib
import io
import os
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="skripsi_model_test_")
os.environ["SKRIPSI_DRIVE_ROOT"] = os.path.join(TMP, "drive")
os.environ["SKRIPSI_LOCAL_ROOT"] = os.path.join(TMP, "local")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src import config, data, drive_io, models, proxy, selfcheck, summary, train

os.makedirs(config.DRIVE_ROOT, exist_ok=True)
config.ensure_all_dirs()
PASS = []


def ok(name):
    PASS.append(name)
    print(f"[LULUS] {name}")


# ---------------------------------------------------------------- pengganti IndoBERT dan tokenizer
VOCAB = 512


class MiniDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = [str(t) for t in texts]
        self.labels = [int(l) - 1 for l in labels]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        ids = [hash(w) % (VOCAB - 1) + 1 for w in self.texts[i].split()][:8]
        mask = [1] * len(ids) + [0] * (8 - len(ids))
        ids = ids + [0] * (8 - len(ids))
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask),
                "labels": torch.tensor(self.labels[i], dtype=torch.long)}


class MiniModel(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.emb = nn.EmbeddingBag(VOCAB, 16, mode="sum")
        self.out = nn.Linear(16, n_out)

    def forward(self, input_ids, attention_mask):
        m = attention_mask.float()
        pooled = self.emb(input_ids, per_sample_weights=m) / m.sum(dim=1, keepdim=True).clamp(min=1.0)
        return self.out(pooled)


data.ReviewDataset = MiniDataset
models.IndoBERTStandard = lambda: MiniModel(config.NUM_CLASSES)
models.IndoBERTCORN = lambda: MiniModel(config.NUM_CLASSES - 1)
models.build_model = lambda loss_type: MiniModel(config.NUM_CLASSES if loss_type == "ce" else config.NUM_CLASSES - 1)


def capture(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **kw)
    return out, buf.getvalue()


# ---------------------------------------------------------------- data sintetis satu fold
rng = np.random.default_rng(0)
words = {r: [f"kata{r}_{i}" for i in range(6)] for r in range(1, 6)}


def make_df(n, start):
    r = rng.integers(1, 6, n)
    texts = [" ".join(rng.choice(words[x], 4)) + f" unik{start + i}" for i, x in enumerate(r)]
    return pd.DataFrame({"review_id": [f"id{start + i}" for i in range(n)], "cleaned_text": texts, "rating": r})


ctx = config.RunPaths(5, 1)
df_train, df_val, df_test = make_df(300, 0), make_df(60, 1000), make_df(80, 2000)
for name, d in (("train", df_train), ("val", df_val), ("test", df_test)):
    drive_io.write_once_csv(d, ctx.split_file(name))
for v in ("raw", "hard", "severe"):
    drive_io.write_once_csv(df_train, ctx.variant_file(v))
config.EPOCHS = 4


# ---------------------------------------------------------------- 1 dan 2: model akhir dan log ulang
def test_final_models():
    _, log = capture(train.run_all, ctx, [42], copy_ckpt_to_drive=True)
    assert log.count("[MULAI]") == 6 and log.count("[MODEL] disimpan ke Drive") == 6
    for s in config.SCENARIOS:
        mp = ctx.drive_model(s["name"], 42)
        assert os.path.isfile(mp)
        rec = pd.read_json(ctx.scenario_metrics_file(s["name"], 42), typ="series")
        assert rec["checkpoint_sha256"] == drive_io.sha256_file(mp)
        assert rec["disalin_ke_drive"] is True or rec["disalin_ke_drive"] == True
        assert not os.path.exists(ctx.local_ckpt(s["name"], 42)), "salinan lokal seharusnya dihapus"
        assert not os.path.exists(mp + ".tmp")
        sd = torch.load(mp, map_location="cpu")
        assert any(k.startswith("out.") for k in sd)

    _, log2 = capture(train.run_all, ctx, [42], copy_ckpt_to_drive=True)
    assert "[MULAI]" not in log2, "unit selesai tidak boleh dilatih ulang"
    assert log2.count("[LANJUT]") == 6 and log2.count("[MODEL] ada di Drive") == 6
    assert "Epoch 1/4" in log2 and "[SELESAI] Uji" in log2 and "Progres sesi pelatihan: 6/6" in log2
    assert selfcheck.check_training(ctx, expect_models=True)
    ok("model M1 sampai M6 tersimpan (SHA-256 cocok, lokal dihapus); jalankan ulang menampilkan log tanpa melatih")


# ---------------------------------------------------------------- 3: proxy P4 dan kelanjutan
def test_proxy_models_and_resume():
    config.SALIN_MODEL_PROXY_KE_DRIVE = True
    out, log = capture(proxy.get_oof_finetuned, ctx, df_train, "corn")
    assert log.count("[MODEL] disimpan ke Drive") == 5
    for i in range(1, 6):
        assert os.path.isfile(ctx.proxy_model("finetuned_corn", 5, i))
        z = np.load(os.path.join(ctx.proxy_dir, f"finetuned_corn__K5__fold{i}.npz"))
        assert len(z["epoch_losses"]) == config.PROXY_FINETUNE_EPOCHS
        assert str(z["model_sha256"]) == drive_io.sha256_file(ctx.proxy_model("finetuned_corn", 5, i))
    probs_full = out["class_probs"].copy()

    # simulasi runtime putus: OOF akhir dan fold 3 belum tertulis
    os.remove(os.path.join(ctx.proxy_dir, "oof__finetuned_corn__K5.npz"))
    os.remove(os.path.join(ctx.proxy_dir, "finetuned_corn__K5__fold3.npz"))
    out2, log2 = capture(proxy.get_oof_finetuned, ctx, df_train, "corn")
    assert log2.count("[LANJUT]") == 4 and log2.count("[MODEL] disimpan ke Drive") == 1
    assert "K dalam=5 fold 3/5" in log2
    # seed per fold: fold yang dihitung ulang identik dengan eksekusi tanpa putus (pada CPU)
    assert np.allclose(out2["class_probs"], probs_full, atol=1e-5)

    # OOF sudah ada: seluruh log fold ditampilkan ulang
    _, log3 = capture(proxy.get_oof_finetuned, ctx, df_train, "corn")
    assert log3.count("[LANJUT]") == 6 and log3.count("Epoch 1/3") == 5 and "Temperature per fold" in log3
    ok("proxy P4: model tiap fold dalam tersimpan, loss epoch tersimpan, lanjut setelah putus hanya melatih fold hilang")


# ---------------------------------------------------------------- 4: P1 dan P2
def test_lr_models():
    proxy._get_embeddings = lambda ctx_, texts, ids, pooling, bs: rng.normal(size=(len(texts), 16))
    for pid, name in ((0, "frozen_cls_lr"), (1, "frozen_meanpool_lr")):
        _, log = capture(proxy.get_oof, ctx, df_train, pid)
        n = sum(os.path.isfile(ctx.proxy_model(name, 5, i, ext=".joblib")) for i in range(1, 6))
        assert n == 5, (name, n)
        _, log2 = capture(proxy.get_oof, ctx, df_train, pid)
        assert "[LANJUT]" in log2 and log2.count("[MODEL] ada di Drive") == 5
    ok("P1 dan P2: model Logistic Regression tiap fold dalam tersimpan (.joblib) dan dilaporkan saat lanjut")


# ---------------------------------------------------------------- 5 dan 6
def test_manifest_and_replace():
    df_epoch, log = capture(summary.print_training_logs, ks=[5], folds=[1])
    assert len(df_epoch) > 0 and log.count("[LANJUT] M") == 6
    dfm, _ = summary.build_results_manifest()
    assert not dfm["berkas"].str.endswith((".pt", ".joblib", ".tmp")).any()
    assert dfm["berkas"].str.contains("training").any()

    src1 = os.path.join(TMP, "a.bin")
    open(src1, "wb").write(b"lama")
    dest = os.path.join(ctx.models_dir, "uji.pt")
    drive_io.copy_model_to_drive(src1, dest)
    open(src1, "wb").write(b"baru dan lebih panjang")
    r = drive_io.copy_model_to_drive(src1, dest)
    assert open(dest, "rb").read() == b"baru dan lebih panjang" and not os.path.exists(dest + ".tmp")
    assert r["sha256"] == drive_io.sha256_file(dest)
    os.remove(dest)
    ok("print_training_logs, manifest tanpa hash model, penggantian model tanpa sisa .tmp")


if __name__ == "__main__":
    test_final_models()
    test_proxy_models_and_resume()
    test_lr_models()
    test_manifest_and_replace()
    print(f"\nRINGKASAN: {len(PASS)} kelompok uji lulus.")
