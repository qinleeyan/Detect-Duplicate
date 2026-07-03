"""
Langkah 5 — Mesin Prediksi: Deteksi Duplikat
=============================================
Pipeline inferensi lengkap untuk data masuk baru:

  Input  : nama_baru, hp_baru  (dari webhook / CSV)
  Proses :
    1. Regex (Tukang Sapu)   — bersihkan data masuk
    2. MiniLM (ONNX/ST)      — encode ke vektor
    3. FAISS HNSW            — cari Top-5 kandidat
    4. XGBoost               — putuskan: MERGE / INSERT / REVIEW
  Output : keputusan + skor probabilitas + kandidat duplikat

Cara pakai:
  python 05_predict.py --nama "Budi Santoso" --hp "08123456789"
  python 05_predict.py --csv data/data_baru.csv
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

# ─────────────────────────── KONFIGURASI ────────────────────────

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR  = os.path.join(BASE_DIR, "data")

ONNX_PATH    = os.path.join(MODEL_DIR, "minilm.onnx")
FAISS_PATH   = os.path.join(MODEL_DIR, "faiss_hnsw.index")
XGB_PATH     = os.path.join(MODEL_DIR, "xgboost_duplikat.json")
IDS_PATH     = os.path.join(MODEL_DIR, "master_ids.csv")
META_PATH    = os.path.join(MODEL_DIR, "metadata.json")

# Threshold keputusan
THRESHOLD_MERGE  = 0.95   # probabilitas > ini → MERGE (duplikat pasti)
THRESHOLD_INSERT = 0.60   # probabilitas < ini → INSERT (baru pasti)
# Di antara keduanya → REVIEW (zona abu-abu)

TOP_K = 5   # kandidat terdekat yang dicari


# ─────────────────────────── MUAT MODEL ─────────────────────────

def _preflight_check():
    """Periksa semua file model wajib tersedia sebelum loading."""
    required = {
        "metadata.json":  META_PATH,
        "FAISS index":    FAISS_PATH,
        "XGBoost model":  XGB_PATH,
        "Master IDs CSV": IDS_PATH,
    }
    missing = [label for label, path in required.items() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            f"File model berikut belum ada: {missing}\n"
            f"Jalankan dulu:\n"
            f"  python 04_train_pipeline.py   (XGBoost)\n"
            f"  python 06_bangun_faiss.py      (FAISS index)"
        )


class DuplikatEngine:
    """
    Mesin deteksi duplikat yang sudah di-load sekali, bisa dipakai berkali-kali.
    Cocok untuk deployment sebagai service (Flask/FastAPI).
    """

    def __init__(self):
        self._loaded = False
        self._sapu_fn = None   # diload sekali di load(), bukan per-row

    def load(self):
        if self._loaded:
            return

        _preflight_check()
        print("[Engine] Memuat model...")

        # ── Muat metadata ────────────────────────────────────────
        with open(META_PATH) as f:
            self.meta = json.load(f)
        self.fitur_cols   = self.meta["fitur_cols"]
        self.minilm_model = self.meta.get("minilm_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

        # ── Muat FAISS index ─────────────────────────────────────
        import faiss
        self.faiss_index = faiss.read_index(FAISS_PATH)
        print(f"[Engine] FAISS: {self.faiss_index.ntotal} vektor dimuat")

        # ── Muat master data (untuk menampilkan nama kandidat) ──
        self.df_master = pd.read_csv(IDS_PATH, index_col="faiss_id")
        self.df_master["nama_bersih"] = self.df_master["nama_bersih"].fillna("").astype(str)
        self.df_master["hp_bersih"]   = self.df_master["hp_bersih"].fillna("").astype(str)

        # ── Muat XGBoost ─────────────────────────────────────────
        import xgboost as xgb
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(XGB_PATH)
        print(f"[Engine] XGBoost dimuat dari {XGB_PATH}")

        # ── Coba muat ONNX, fallback ke sentence-transformers ────
        self._init_encoder()

        # ── Load Tukang Sapu sekali saja ─────────────────────────
        import importlib.util as ilu
        spec = ilu.spec_from_file_location(
            "_sapu", os.path.join(BASE_DIR, "01_tukang_sapu.py")
        )
        _sapu_mod = ilu.module_from_spec(spec)
        spec.loader.exec_module(_sapu_mod)
        self._sapu_fn = _sapu_mod.sapu

        self._loaded = True
        print("[Engine] Semua model siap!\n")

    def _init_encoder(self):
        """Coba ONNX runtime dulu, fallback ke sentence-transformers."""
        tok_dir = os.path.join(MODEL_DIR, "tokenizer")

        if os.path.exists(ONNX_PATH) and os.path.exists(tok_dir):
            try:
                import onnxruntime as ort
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(tok_dir)
                self._ort_session = ort.InferenceSession(
                    ONNX_PATH,
                    providers=["CPUExecutionProvider"],
                )
                self._encoder_mode = "onnx"
                print(f"[Engine] Encoder: ONNX Runtime ({ONNX_PATH})")
                return
            except Exception as e:
                print(f"[Engine] ONNX gagal ({e}), fallback ke sentence-transformers")

        # Fallback: sentence-transformers
        from sentence_transformers import SentenceTransformer
        self._st_model = SentenceTransformer(self.minilm_model)
        self._encoder_mode = "sentence-transformers"
        print(f"[Engine] Encoder: sentence-transformers")

    def _encode(self, teks_list: list) -> np.ndarray:
        """Encode list teks → vektor float32."""
        if self._encoder_mode == "onnx":
            import onnxruntime as ort
            encoded = self._tokenizer(
                teks_list,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="np",
            )
            inputs = {
                k: v for k, v in encoded.items()
                if k in [inp.name for inp in self._ort_session.get_inputs()]
            }
            outputs = self._ort_session.run(None, inputs)
            # Mean pooling atas token embeddings
            token_embs = outputs[0]  # shape: (batch, seq_len, dim)
            mask = encoded["attention_mask"][..., np.newaxis]
            embs = (token_embs * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        else:
            embs = self._st_model.encode(
                teks_list,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

        embs = embs.astype(np.float32)
        # L2 normalize
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs /= norms.clip(min=1e-10)
        return embs

    def _teks_gabung(self, nama: str, hp: str) -> str:
        parts = [p.strip() for p in [nama, hp] if p.strip()]
        return " | ".join(parts) if parts else "kosong"

    def _hitung_fitur_satu(self, nama_a, hp_a, nama_b, hp_b,
                            cos_sim: float, rank_b: int) -> dict:
        from difflib import SequenceMatcher

        def ratio_nama(a, b):
            a, b = a.lower().strip(), b.lower().strip()
            if not a or not b:
                return 0.0
            return SequenceMatcher(None, a, b).ratio()

        def ratio_hp(a, b):
            da = "".join(filter(str.isdigit, a))
            db = "".join(filter(str.isdigit, b))
            if not da or not db:
                return 0.0
            if da == db:
                return 1.0
            t = min(8, min(len(da), len(db)))
            return 1.0 if da[-t:] == db[-t:] else SequenceMatcher(None, da, db).ratio()

        skor_nama = ratio_nama(nama_a, nama_b)
        skor_hp   = ratio_hp(hp_a, hp_b)
        hp_identik = int(
            "".join(filter(str.isdigit, hp_a)) == "".join(filter(str.isdigit, hp_b))
            and len(hp_a) >= 9
        )

        return {
            "skor_nama":            skor_nama,
            "skor_hp":              skor_hp,
            "hp_identik":           hp_identik,
            "panjang_nama_a":       len(nama_a.split()),
            "panjang_nama_b":       len(nama_b.split()),
            "max_skor":             max(skor_nama, skor_hp),
            "min_skor":             min(skor_nama, skor_hp),
            "rata_skor":            (skor_nama + skor_hp) / 2,
            "faiss_cos_sim":        cos_sim,
            "faiss_rank_b_dari_a":  rank_b,
        }

    def prediksi(self, nama_raw: str, hp_raw: str) -> dict:
        """
        Prediksi satu entri baru.

        Returns
        -------
        dict:
            keputusan    : "MERGE" | "INSERT" | "REVIEW"
            probabilitas : float (0–1, semakin tinggi = semakin duplikat)
            nama_bersih  : str
            hp_bersih    : str
            kandidat     : list[dict]  — Top-5 kandidat dari FAISS
        """
        self.load()

        # ── Tukang Sapu (sudah di-load sekali di load()) ─────────
        bersih = self._sapu_fn(nama_raw, hp_raw)
        nama_q = bersih["nama_bersih"]
        hp_q   = bersih["hp_bersih"]

        # ── Encode query ─────────────────────────────────────────
        teks_q = self._teks_gabung(nama_q, hp_q)
        emb_q  = self._encode([teks_q])

        import faiss
        faiss.normalize_L2(emb_q)

        # ── Cari Top-K di FAISS ──────────────────────────────────
        dists, idxs = self.faiss_index.search(emb_q, TOP_K)
        dists = dists[0]
        idxs  = idxs[0]

        # ── Nilai setiap kandidat dengan XGBoost ─────────────────
        kandidat    = []
        maks_prob   = 0.0
        best_kandidat = None

        for rank, (dist, cand_idx) in enumerate(zip(dists, idxs)):
            if cand_idx < 0:
                continue
            try:
                cand_row = self.df_master.loc[cand_idx]
            except KeyError:
                continue

            nama_c = cand_row["nama_bersih"]
            hp_c   = cand_row["hp_bersih"]

            fitur = self._hitung_fitur_satu(
                nama_q, hp_q, nama_c, hp_c,
                cos_sim=float(dist), rank_b=rank,
            )

            fitur_arr = np.array([[fitur[k] for k in self.fitur_cols]])
            prob = float(self.xgb_model.predict_proba(fitur_arr)[0][1])

            info = {
                "rank":          rank + 1,
                "faiss_id":      int(cand_idx),
                "nama_kandidat": nama_c,
                "hp_kandidat":   hp_c,
                "cos_sim":       round(float(dist), 4),
                "probabilitas":  round(prob, 4),
                "sumber":        cand_row.get("sumber", ""),
            }
            kandidat.append(info)

            if prob > maks_prob:
                maks_prob   = prob
                best_kandidat = info

        # ── Keputusan final ──────────────────────────────────────
        if maks_prob >= THRESHOLD_MERGE:
            keputusan = "MERGE"
        elif maks_prob < THRESHOLD_INSERT:
            keputusan = "INSERT"
        else:
            keputusan = "REVIEW"

        return {
            "keputusan":    keputusan,
            "probabilitas": round(maks_prob, 4),
            "nama_bersih":  nama_q,
            "hp_bersih":    hp_q,
            "swap_terjadi": bersih["swap_terjadi"],
            "kandidat":     kandidat,
            "best_match":   best_kandidat,
        }

    def prediksi_batch(self, df: pd.DataFrame,
                        col_nama="nama", col_hp="hp",
                        chunk_size: int = 128) -> pd.DataFrame:
        """
        Prediksi batch dari DataFrame.

        Optimasi vs versi sebelumnya:
        - Sapu() diterapkan ke semua baris sekaligus (loop Python ringan)
        - Encode dilakukan per-chunk (chunk_size baris) bukan per-baris,
          memanfaatkan batching GPU/CPU sentence-transformers / ONNX
        - FAISS search per baris tetap diperlukan karena setiap query
          menghasilkan kandidat yang berbeda

        Parameters
        ----------
        df         : DataFrame dengan kolom nama + hp
        col_nama   : nama kolom nama (default "nama")
        col_hp     : nama kolom HP   (default "hp")
        chunk_size : jumlah baris per batch encoding (default 128)
        """
        self.load()
        import faiss as _faiss

        rows_in = df.to_dict(orient="records")
        n = len(rows_in)

        # ── Langkah 1: Sapu semua baris sekaligus ────────────────
        bersih_list = [
            self._sapu_fn(
                str(r.get(col_nama, "") or ""),
                str(r.get(col_hp,   "") or ""),
            )
            for r in rows_in
        ]

        # ── Langkah 2: Encode per-chunk ──────────────────────────
        teks_list = [
            self._teks_gabung(b["nama_bersih"], b["hp_bersih"])
            for b in bersih_list
        ]

        all_embs = np.zeros((n, 384), dtype=np.float32)
        for start in range(0, n, chunk_size):
            end   = min(start + chunk_size, n)
            chunk = teks_list[start:end]
            embs  = self._encode(chunk)       # shape: (chunk, dim)
            all_embs[start:end] = embs

        # L2-normalize seluruh matriks sekaligus
        _faiss.normalize_L2(all_embs)

        # ── Langkah 3: FAISS search batch (satu call) ────────────
        dists_all, idxs_all = self.faiss_index.search(all_embs, TOP_K)

        # ── Langkah 4: XGBoost per-baris (vectorized fitur) ──────
        hasil = []
        for i, row in enumerate(rows_in):
            b        = bersih_list[i]
            nama_q   = b["nama_bersih"]
            hp_q     = b["hp_bersih"]
            dists    = dists_all[i]
            idxs     = idxs_all[i]

            maks_prob     = 0.0
            best_kandidat = None
            kandidat      = []

            for rank, (dist, cand_idx) in enumerate(zip(dists, idxs)):
                if cand_idx < 0:
                    continue
                try:
                    cand_row = self.df_master.loc[cand_idx]
                except KeyError:
                    continue

                nama_c = cand_row["nama_bersih"]
                hp_c   = cand_row["hp_bersih"]

                fitur = self._hitung_fitur_satu(
                    nama_q, hp_q, nama_c, hp_c,
                    cos_sim=float(dist), rank_b=rank,
                )
                fitur_arr = np.array([[fitur[k] for k in self.fitur_cols]])
                prob = float(self.xgb_model.predict_proba(fitur_arr)[0][1])

                info = {
                    "rank":          rank + 1,
                    "faiss_id":      int(cand_idx),
                    "nama_kandidat": nama_c,
                    "hp_kandidat":   hp_c,
                    "cos_sim":       round(float(dist), 4),
                    "probabilitas":  round(prob, 4),
                    "sumber":        cand_row.get("sumber", ""),
                }
                kandidat.append(info)
                if prob > maks_prob:
                    maks_prob     = prob
                    best_kandidat = info

            if maks_prob >= THRESHOLD_MERGE:
                keputusan = "MERGE"
            elif maks_prob < THRESHOLD_INSERT:
                keputusan = "INSERT"
            else:
                keputusan = "REVIEW"

            hasil.append({
                "nama_input":      str(row.get(col_nama, "")),
                "hp_input":        str(row.get(col_hp,   "")),
                "nama_bersih":     nama_q,
                "hp_bersih":       hp_q,
                "swap_terjadi":    b["swap_terjadi"],
                "keputusan":       keputusan,
                "probabilitas":    round(maks_prob, 4),
                "best_match_nama": best_kandidat["nama_kandidat"] if best_kandidat else "",
                "best_match_hp":   best_kandidat["hp_kandidat"]   if best_kandidat else "",
            })

        return pd.DataFrame(hasil)


# ─────────────────────────── CLI ────────────────────────────────

def cetak_hasil(hasil: dict):
    """Tampilkan hasil prediksi dengan format yang mudah dibaca."""
    emoji = {"MERGE": "🔴", "INSERT": "🟢", "REVIEW": "🟡"}
    e = emoji.get(hasil["keputusan"], "⚪")

    print(f"\n{'='*55}")
    print(f"  {e}  KEPUTUSAN: {hasil['keputusan']}")
    print(f"{'='*55}")
    print(f"  Input bersih : {hasil['nama_bersih']} | {hasil['hp_bersih']}")
    if hasil["swap_terjadi"]:
        print(f"  ⚠️  Swap terjadi (nama/HP ditukar otomatis)")
    print(f"  Probabilitas : {hasil['probabilitas']:.1%}")

    if hasil["kandidat"]:
        print(f"\n  Top Kandidat dari FAISS:")
        for k in hasil["kandidat"]:
            print(
                f"    #{k['rank']} | {k['nama_kandidat']:<30} | {k['hp_kandidat']:<15}"
                f" | cos={k['cos_sim']:.3f} | prob={k['probabilitas']:.1%}"
            )

    if hasil["best_match"] and hasil["keputusan"] in ("MERGE", "REVIEW"):
        bm = hasil["best_match"]
        print(f"\n  Best Match: {bm['nama_kandidat']} ({bm['hp_kandidat']})")
        print(f"  → Aksi     : {'Merge record ini ke best match' if hasil['keputusan']=='MERGE' else 'Review manual'}")

    print()


def mode_interaktif(engine: DuplikatEngine):
    """
    Mode interaktif: model dimuat sekali, lalu terima query berulang dari stdin.
    Ketik 'exit' atau tekan Ctrl+C untuk keluar.
    """
    print()
    print("╔══════════════════════════════════════════════╗")
    print("║   DUPLIKAT ENGINE — MODE INTERAKTIF           ║")
    print("║   Model dimuat sekali. Ketik 'exit' keluar.   ║")
    print("╚══════════════════════════════════════════════╝")
    print()

    import time
    while True:
        try:
            nama = input("Nama  : ").strip()
            if nama.lower() in ("exit", "quit", "q", "keluar"):
                print("Sampai jumpa!")
                break
            hp = input("HP    : ").strip()
            if hp.lower() in ("exit", "quit", "q", "keluar"):
                print("Sampai jumpa!")
                break

            t0 = time.perf_counter()
            hasil = engine.prediksi(nama, hp)
            ms = (time.perf_counter() - t0) * 1000

            cetak_hasil(hasil)
            print(f"  ⏱  Waktu prediksi: {ms:.0f} ms\n")

        except (KeyboardInterrupt, EOFError):
            print("\nKeluar.")
            break


def main():
    parser = argparse.ArgumentParser(
        description="Deteksi duplikat leads — MiniLM + FAISS + XGBoost"
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--nama",        help="Nama pasien untuk dicek (satu query)")
    grp.add_argument("--csv",         help="Path CSV dengan kolom 'nama' dan 'hp'")
    grp.add_argument("-i", "--interactive", action="store_true",
                     help="Mode interaktif: muat model sekali, query berulang")

    parser.add_argument("--hp",  default="", help="Nomor HP (jika --nama digunakan)")
    parser.add_argument("--out", default="",  help="Simpan hasil ke file CSV (jika --csv)")

    args = parser.parse_args()

    engine = DuplikatEngine()

    # ── Mode interaktif ──────────────────────────────────────────
    if args.interactive:
        engine.load()
        mode_interaktif(engine)

    # ── Satu query ───────────────────────────────────────────────
    elif args.nama:
        hasil = engine.prediksi(args.nama, args.hp)
        cetak_hasil(hasil)

    # ── Batch CSV ────────────────────────────────────────────────
    elif args.csv:
        if not os.path.exists(args.csv):
            print(f"[ERROR] File tidak ditemukan: {args.csv}")
            sys.exit(1)

        df_input = pd.read_csv(args.csv)
        print(f"Memproses {len(df_input)} baris dari {args.csv}...")

        df_hasil = engine.prediksi_batch(df_input)

        # Ringkasan
        print(f"\n{'='*55}")
        print(f"RINGKASAN HASIL BATCH")
        print(f"{'='*55}")
        print(f"  🟢 INSERT : {(df_hasil['keputusan']=='INSERT').sum()}")
        print(f"  🔴 MERGE  : {(df_hasil['keputusan']=='MERGE').sum()}")
        print(f"  🟡 REVIEW : {(df_hasil['keputusan']=='REVIEW').sum()}")

        if args.out:
            df_hasil.to_csv(args.out, index=False)
            print(f"\n[SAVED] {args.out}")
        else:
            out_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "output", "hasil_prediksi.csv"
            )
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            df_hasil.to_csv(out_path, index=False)
            print(f"\n[SAVED] {out_path}")

        print(df_hasil.head(10).to_string())


if __name__ == "__main__":
    main()
