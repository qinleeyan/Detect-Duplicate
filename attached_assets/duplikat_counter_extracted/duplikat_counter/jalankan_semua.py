"""
Jalankan Seluruh Pipeline Sekaligus
====================================
Script ini memanggil semua langkah secara berurutan:
  1. Tukang Sapu (test)
  2. Ekstrak + Bersihkan data Excel
  3. Buat dataset pasangan
  4. Training (MiniLM + FAISS + XGBoost)

Cara pakai:
  python jalankan_semua.py
  python jalankan_semua.py --skip-training   (jika model sudah ada)
"""

import os
import sys
import argparse
import importlib.util
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_script(nama_file):
    """Load dan return modul Python dari file di folder ini."""
    path = os.path.join(BASE_DIR, nama_file)
    spec = importlib.util.spec_from_file_location(
        nama_file.replace(".py", "").replace("-", "_"), path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def step(nomor, judul):
    print(f"\n{'#'*60}")
    print(f"# STEP {nomor}: {judul}")
    print(f"{'#'*60}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-training", action="store_true",
                        help="Lewati step training (jika model sudah ada)")
    args = parser.parse_args()

    t_total = time.time()

    # ── Step 1: Test Tukang Sapu ─────────────────────────────────
    step(1, "Test Tukang Sapu (Regex)")
    sapu_mod = load_script("01_tukang_sapu.py")
    # Jalankan __main__ block
    kasus = [
        ("Budi Santoso",      "08123456789"),
        ("08123456789",       ""),
        ("628987654321",      "Siti Rahayu"),
        ("😍😁🤲🏻",           "6281234567890"),
        ("Masyaa Allah 😍😁", "6281368220178"),
    ]
    print(f"{'Nama Raw':<30} {'HP Raw':<20} → {'Nama Bersih':<25} {'HP Bersih':<18} {'Swap'}")
    print("─" * 110)
    for nama_r, hp_r in kasus:
        h = sapu_mod.sapu(nama_r, hp_r)
        print(f"{nama_r:<30} {hp_r:<20} → {h['nama_bersih']:<25} {h['hp_bersih']:<18} {h['swap_terjadi']}")

    # ── Step 2: Ekstrak + Bersihkan ──────────────────────────────
    step(2, "Ekstrak dan Bersihkan Data Excel")
    # Register modul Tukang Sapu agar bisa diimport
    sys.modules["tukang_sapu_01"] = sapu_mod
    ekstrak_mod = load_script("02_extract_dan_bersihkan.py")
    ekstrak_mod.main()

    # ── Step 3: Buat Pasangan ────────────────────────────────────
    step(3, "Buat Dataset Pasangan untuk XGBoost")
    pasangan_mod = load_script("03_buat_pasangan.py")
    pasangan_mod.main()

    # ── Step 4: Training ─────────────────────────────────────────
    if args.skip_training:
        print("\n[SKIP] Training dilewati karena --skip-training")
    else:
        step(4, "Training Pipeline (MiniLM + FAISS + XGBoost)")
        train_mod = load_script("04_train_pipeline.py")
        train_mod.main()

    # ── Selesai ──────────────────────────────────────────────────
    dur = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"✅ PIPELINE SELESAI dalam {dur/60:.1f} menit")
    print(f"{'='*60}")
    print(f"\nFile yang dihasilkan:")
    for root, _, files in os.walk(BASE_DIR):
        # Skip __pycache__
        if "__pycache__" in root:
            continue
        for f in sorted(files):
            full = os.path.join(root, f)
            rel  = os.path.relpath(full, BASE_DIR)
            size = os.path.getsize(full)
            print(f"  {rel:<45} {size:>10,} bytes")

    print(f"\nUntuk prediksi data baru:")
    print(f"  python 05_predict.py --nama 'Budi Santoso' --hp '08123456789'")
    print(f"  python 05_predict.py --csv data/data_baru.csv")


if __name__ == "__main__":
    main()
