"""
Langkah 4 — Training Pipeline: MiniLM + FAISS + XGBoost
=========================================================
Efisien: encode hanya data yang dibutuhkan, bukan semua 82k sekaligus.

Alur:
  1. Encode teks dari dataset PASANGAN saja (~2k unik entry)
  2. Hitung fitur cosine similarity antar pasangan
  3. Training XGBoost dengan fitur gabungan
  4. Build FAISS index dari master data (dijalankan terpisah / on-demand)
  5. Export ONNX (opsional)

Output:
  models/xgboost_duplikat.json     — model XGBoost
  models/encoder_cache.npy         — embedding cache
  models/laporan_training.txt      — ringkasan performa
  models/metadata.json             — konfigurasi pipeline
"""

import os
import sys
import json
import time

import numpy as np
import pandas as pd

# ─────────────────────────── KONFIGURASI ────────────────────────

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MASTER_CSV   = os.path.join(DATA_DIR, "master_bersih.csv")
PASANGAN_CSV = os.path.join(DATA_DIR, "dataset_pasangan.csv")
XGB_PATH     = os.path.join(MODEL_DIR, "xgboost_duplikat.json")
FAISS_PATH   = os.path.join(MODEL_DIR, "faiss_hnsw.index")
IDS_PATH     = os.path.join(MODEL_DIR, "master_ids.csv")
LAPORAN_PATH = os.path.join(MODEL_DIR, "laporan_training.txt")
META_PATH    = os.path.join(MODEL_DIR, "metadata.json")

MINILM_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE   = 64


# ─────────────────────────── ENCODER ────────────────────────────

class Encoder:
    """
    Wrapper sentence-transformers dengan cache disk.
    Encode hanya teks yang belum pernah di-encode.
    """

    def __init__(self, model_name=MINILM_MODEL):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            print(f"[Encoder] Memuat MiniLM: {self.model_name}")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            print("[Encoder] Model siap")
        return self._model

    def encode(self, teks_list: list, show_progress=True) -> np.ndarray:
        """Encode list teks → matrix float32 (normalized L2)."""
        model = self._get_model()
        t0 = time.time()
        embs = model.encode(
            teks_list,
            batch_size=BATCH_SIZE,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        print(f"[Encoder] {len(teks_list)} teks → {embs.shape} | {time.time()-t0:.1f}s")
        return embs.astype(np.float32)


# ─────────────────────────── FAISS ──────────────────────────────

def bangun_faiss_dari_master(encoder: Encoder, sample_size=None):
    """
    Build FAISS HNSW index dari master_bersih.csv.
    Bisa dibatasi sample_size untuk test (None = semua data).

    Dipanggil terpisah dari training XGBoost karena bisa lambat
    untuk 82k+ entri.
    """
    import faiss

    df = pd.read_csv(MASTER_CSV)
    df["nama_bersih"] = df["nama_bersih"].fillna("").astype(str)
    df["hp_bersih"]   = df["hp_bersih"].fillna("").astype(str)

    # Filter hanya yang valid
    df = df[df["hp_bersih"].str.len() >= 9].reset_index(drop=True)

    if sample_size:
        df = df.sample(min(sample_size, len(df)), random_state=42).reset_index(drop=True)

    print(f"\n[FAISS] Encode {len(df)} entri dari master...")
    teks_list = [
        f"{r['nama_bersih']} | {r['hp_bersih']}"
        for _, r in df.iterrows()
    ]
    embs = encoder.encode(teks_list)

    dim = embs.shape[1]
    print(f"[FAISS] Build HNSW index | dim={dim}, n={len(embs)}")
    t0 = time.time()

    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    faiss.normalize_L2(embs)
    index.add(embs)

    print(f"[FAISS] Index selesai dalam {time.time()-t0:.1f}s | {index.ntotal} vektor")
    faiss.write_index(index, FAISS_PATH)
    df.to_csv(IDS_PATH, index_label="faiss_id")
    print(f"[FAISS] Disimpan: {FAISS_PATH}")
    print(f"[FAISS] IDs: {IDS_PATH}")

    return index, df, embs


# ─────────────────────────── FITUR PASANGAN ─────────────────────

def hitung_fitur_cosine(df_pasangan: pd.DataFrame, encoder: Encoder) -> pd.DataFrame:
    """
    Hitung cosine similarity antara pasangan A dan B
    menggunakan MiniLM embedding.
    Lebih efisien: encode semua unik sekali, lalu lookup.
    """
    # Kumpulkan semua teks unik
    teks_unik = set()
    for _, row in df_pasangan.iterrows():
        ta = f"{row['nama_a']} | {row['hp_a']}"
        tb = f"{row['nama_b']} | {row['hp_b']}"
        teks_unik.add(ta)
        teks_unik.add(tb)

    teks_list = list(teks_unik)
    print(f"\n[Fitur] Encode {len(teks_list)} teks unik dari pasangan...")
    embs = encoder.encode(teks_list)
    teks_to_emb = {t: embs[i] for i, t in enumerate(teks_list)}

    # Hitung cosine similarity (sudah dinormalisasi → dot product = cosine)
    cos_sims = []
    for _, row in df_pasangan.iterrows():
        ta = f"{row['nama_a']} | {row['hp_a']}"
        tb = f"{row['nama_b']} | {row['hp_b']}"
        ea = teks_to_emb[ta]
        eb = teks_to_emb[tb]
        cos_sims.append(float(np.dot(ea, eb)))

    df_out = df_pasangan.copy()
    df_out["faiss_cos_sim"] = np.clip(cos_sims, -1, 1)
    df_out["faiss_rank_b_dari_a"] = 0   # placeholder; akan diisi dari FAISS jika tersedia
    return df_out


# ─────────────────────────── XGBOOST ────────────────────────────

FITUR_COLS = [
    "skor_nama",
    "skor_hp",
    "hp_identik",
    "panjang_nama_a",
    "panjang_nama_b",
    "max_skor",
    "min_skor",
    "rata_skor",
    "faiss_cos_sim",
    "faiss_rank_b_dari_a",
]


def latih_xgboost(df: pd.DataFrame):
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, classification_report,
    )

    X = df[FITUR_COLS].values.astype(np.float32)
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n[XGBoost] Train={len(X_train)}, Test={len(X_test)}")
    print(f"[XGBoost] Fitur: {FITUR_COLS}")

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        tree_method="hist",
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    t0 = time.time()
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )
    print(f"[XGBoost] Training selesai: {time.time()-t0:.1f}s")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)

    laporan = (
        f"\n{'='*55}\n"
        f"LAPORAN TRAINING XGBOOST\n"
        f"{'='*55}\n"
        f"Dataset   : {len(df)} pasangan (train={len(X_train)}, test={len(X_test)})\n"
        f"Accuracy  : {acc:.4f}\n"
        f"Precision : {prec:.4f}\n"
        f"Recall    : {rec:.4f}\n"
        f"F1-Score  : {f1:.4f}\n"
        f"ROC-AUC   : {auc:.4f}\n"
        f"\n--- Classification Report ---\n"
        f"{classification_report(y_test, y_pred, target_names=['Non-Duplikat','Duplikat'])}\n"
        f"\n--- Threshold Keputusan ---\n"
        f"prob >= 0.95 → MERGE  (duplikat pasti)\n"
        f"prob <  0.60 → INSERT (data baru)\n"
        f"0.60 <= prob < 0.95 → REVIEW (zona abu-abu)\n"
    )

    print(laporan)
    with open(LAPORAN_PATH, "w") as f:
        f.write(laporan)

    model.save_model(XGB_PATH)
    print(f"[XGBoost] Tersimpan: {XGB_PATH}")

    return model, {"accuracy": acc, "precision": prec,
                   "recall": rec, "f1": f1, "auc": auc}


# ─────────────────────────── ONNX EXPORT ────────────────────────

def export_onnx(encoder: Encoder):
    """Export MiniLM ke ONNX (opsional, aman jika gagal)."""
    onnx_path  = os.path.join(MODEL_DIR, "minilm.onnx")
    tok_dir    = os.path.join(MODEL_DIR, "tokenizer")

    if os.path.exists(onnx_path):
        print(f"\n[ONNX] Sudah ada: {onnx_path} (skip)")
        return

    print("\n[ONNX] Mencoba export ke ONNX...")
    try:
        from optimum.exporters.onnx import main_export
        import tempfile, shutil

        with tempfile.TemporaryDirectory() as tmp:
            main_export(
                model_name_or_path=encoder.model_name,
                output=tmp,
                task="feature-extraction",
                opset=17,
            )
            # Cari file .onnx
            for root, _, fnames in os.walk(tmp):
                for fname in fnames:
                    if fname.endswith(".onnx"):
                        shutil.copy(os.path.join(root, fname), onnx_path)
                        print(f"[ONNX] Tersimpan: {onnx_path}")
            # Copy tokenizer
            os.makedirs(tok_dir, exist_ok=True)
            for fname in os.listdir(tmp):
                if fname in ("tokenizer.json", "tokenizer_config.json",
                             "vocab.txt", "special_tokens_map.json"):
                    shutil.copy(os.path.join(tmp, fname),
                                os.path.join(tok_dir, fname))
    except Exception as e:
        print(f"[ONNX] Export gagal (tidak kritis): {e}")
        # Fallback: simpan tokenizer saja agar bisa dipakai nanti
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(encoder.model_name)
            os.makedirs(tok_dir, exist_ok=True)
            tok.save_pretrained(tok_dir)
            print(f"[ONNX] Tokenizer disimpan: {tok_dir}")
        except Exception as e2:
            print(f"[ONNX] Tokenizer juga gagal: {e2}")


# ─────────────────────────── MAIN ───────────────────────────────

def main(build_faiss=False, faiss_sample=5000):
    """
    Parameters
    ----------
    build_faiss   : bool  — bangun FAISS index setelah training?
                           (lambat untuk 82k entri, default False)
    faiss_sample  : int   — jika build_faiss=True, batasi ke N entri
                           (None = semua data)
    """
    print("=" * 60)
    print("LANGKAH 4: Training Pipeline")
    print("=" * 60)

    for path in [MASTER_CSV, PASANGAN_CSV]:
        if not os.path.exists(path):
            print(f"[ERROR] File tidak ditemukan: {path}")
            print("        Jalankan dulu step sebelumnya.")
            sys.exit(1)

    # ── Muat dataset pasangan ─────────────────────────────────────
    df_pasangan = pd.read_csv(PASANGAN_CSV)
    for col in ["nama_a","hp_a","nama_b","hp_b"]:
        df_pasangan[col] = df_pasangan[col].fillna("").astype(str)
    print(f"Dataset pasangan: {len(df_pasangan)} baris")

    # ── Init encoder ─────────────────────────────────────────────
    encoder = Encoder(MINILM_MODEL)

    # ── Hitung fitur cosine dari pasangan ─────────────────────────
    df_pasangan = hitung_fitur_cosine(df_pasangan, encoder)

    # ── Training XGBoost ─────────────────────────────────────────
    model, metrics = latih_xgboost(df_pasangan)

    # ── Build FAISS (opsional) ────────────────────────────────────
    if build_faiss:
        print(f"\nMembangun FAISS index (sample={faiss_sample})...")
        bangun_faiss_dari_master(encoder, sample_size=faiss_sample)
    else:
        print("\n[INFO] FAISS index belum dibangun.")
        print("       Jalankan: python 04_train_pipeline.py --faiss")
        print("       atau gunakan 06_bangun_faiss.py untuk build full index")

    # ── Export ONNX ───────────────────────────────────────────────
    export_onnx(encoder)

    # ── Simpan metadata ───────────────────────────────────────────
    meta = {
        "fitur_cols":   FITUR_COLS,
        "minilm_model": MINILM_MODEL,
        "model_paths": {
            "xgb":   XGB_PATH,
            "faiss": FAISS_PATH,
            "ids":   IDS_PATH,
            "onnx":  os.path.join(MODEL_DIR, "minilm.onnx"),
        },
        "thresholds": {
            "merge":  0.95,
            "insert": 0.60,
        },
        "metrics": metrics,
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n[META] {META_PATH}")

    print("\n✅ Training XGBoost selesai!")
    print(f"   Accuracy: {metrics['accuracy']:.2%}  |  AUC: {metrics['auc']:.4f}")
    print("\nUntuk build FAISS index penuh (82k entri):")
    print("   python 06_bangun_faiss.py")
    print("\nUntuk prediksi data baru:")
    print("   python 05_predict.py --nama 'Budi' --hp '0812345'")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--faiss", action="store_true",
                        help="Build FAISS index setelah training")
    parser.add_argument("--faiss-sample", type=int, default=5000,
                        help="Batasi FAISS ke N entri (default 5000)")
    args = parser.parse_args()
    main(build_faiss=args.faiss, faiss_sample=args.faiss_sample)
