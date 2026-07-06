"""
Script Terpisah — Build FAISS Index Penuh
==========================================
Encode semua 82k+ entri dari master_bersih.csv ke FAISS.
Jalankan ini setelah training XGBoost selesai, karena prosesnya bisa 5-10 menit.

Cara pakai:
  python 06_bangun_faiss.py                   # build semua (bisa lama)
  python 06_bangun_faiss.py --sample 10000    # batasi ke 10k entri (test)
  python 06_bangun_faiss.py --batch 500       # batch size encoding
"""

import os
import sys
import argparse
import time

import numpy as np
import pandas as pd

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MASTER_CSV   = os.path.join(DATA_DIR, "master_bersih.csv")
FAISS_PATH   = os.path.join(MODEL_DIR, "faiss_hnsw.index")
IDS_PATH     = os.path.join(MODEL_DIR, "master_ids.csv")
EMB_CACHE    = os.path.join(MODEL_DIR, "master_embeddings.npy")

MINILM_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main(sample_size=None, batch_size=128):
    print("=" * 60)
    print("BUILD FAISS INDEX PENUH")
    print("=" * 60)

    if not os.path.exists(MASTER_CSV):
        print(f"[ERROR] {MASTER_CSV} tidak ditemukan.")
        print("        Jalankan dulu: python 02_extract_dan_bersihkan.py")
        sys.exit(1)

    df = pd.read_csv(MASTER_CSV)
    df["nama_bersih"] = df["nama_bersih"].fillna("").astype(str)
    df["hp_bersih"]   = df["hp_bersih"].fillna("").astype(str)

    # Hanya data dengan HP valid
    df = df[df["hp_bersih"].str.len() >= 9].drop_duplicates(
        subset=["hp_bersih"]
    ).reset_index(drop=True)

    if sample_size:
        df = df.sample(min(sample_size, len(df)), random_state=42).reset_index(drop=True)

    print(f"Total entri unik (valid HP): {len(df)}")

    # ── Load/encode embeddings (validasi pakai content hash) ─────
    import hashlib

    def _df_hash(d: pd.DataFrame) -> str:
        """Hash kolom nama_bersih + hp_bersih agar cache tidak stale."""
        content = (d["nama_bersih"] + "|" + d["hp_bersih"]).str.cat(sep="\n")
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    cache_hash_path = EMB_CACHE + ".hash"
    current_hash = _df_hash(df)
    embs = None

    if os.path.exists(EMB_CACHE) and os.path.exists(cache_hash_path):
        with open(cache_hash_path) as f:
            cached_hash = f.read().strip()
        if cached_hash == current_hash:
            cached = np.load(EMB_CACHE)
            if cached.shape[0] == len(df):
                print(f"[Cache] Hash cocok — memuat embedding dari cache: {EMB_CACHE}")
                embs = cached
            else:
                print(f"[Cache] Hash cocok tapi ukuran berbeda, encode ulang...")
        else:
            print(f"[Cache] Hash berubah (data baru) — encode ulang...")
    else:
        embs = None

    if embs is None:
        print(f"\n[MiniLM] Memuat model...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MINILM_MODEL)

        teks_list = [
            f"{row['nama_bersih']} | {row['hp_bersih']}"
            for _, row in df.iterrows()
        ]

        print(f"[MiniLM] Encode {len(teks_list)} teks (batch={batch_size})...")
        t0 = time.time()
        embs = model.encode(
            teks_list,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        print(f"[MiniLM] Selesai: {time.time()-t0:.1f}s | shape: {embs.shape}")

        # Simpan cache + hash
        np.save(EMB_CACHE, embs)
        with open(cache_hash_path, "w") as f:
            f.write(current_hash)
        print(f"[Cache] Tersimpan: {EMB_CACHE} (hash: {current_hash})")

    # ── Build FAISS HNSW ─────────────────────────────────────────
    import faiss

    dim = embs.shape[1]
    print(f"\n[FAISS] Build HNSW | dim={dim}, n={len(embs)}")
    t0 = time.time()

    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200

    faiss.normalize_L2(embs)
    index.add(embs)

    dur = time.time() - t0
    print(f"[FAISS] Index selesai: {dur:.1f}s | {index.ntotal} vektor")

    faiss.write_index(index, FAISS_PATH)
    df.to_csv(IDS_PATH, index_label="faiss_id")

    print(f"[FAISS] Index: {FAISS_PATH}")
    print(f"[FAISS] IDs:   {IDS_PATH}")

    # ── Quick test ───────────────────────────────────────────────
    print("\n[TEST] Uji cepat FAISS search...")
    test_emb = embs[:1].copy()
    faiss.normalize_L2(test_emb)
    dists, idxs = index.search(test_emb, 3)
    print(f"  Query : {df.loc[0, 'nama_bersih']} | {df.loc[0, 'hp_bersih']}")
    for rank, (d, i) in enumerate(zip(dists[0], idxs[0])):
        if i >= 0:
            print(f"  Top {rank+1}: {df.loc[i, 'nama_bersih']:<30} | {df.loc[i, 'hp_bersih']:<15} | cos={d:.4f}")

    print("\n✅ FAISS index siap digunakan!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="Batasi ke N entri (None = semua)")
    parser.add_argument("--batch",  type=int, default=128,
                        help="Batch size encoding (default 128)")
    args = parser.parse_args()
    main(sample_size=args.sample, batch_size=args.batch)
