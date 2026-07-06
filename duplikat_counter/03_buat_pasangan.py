"""
Langkah 3 — Buat Dataset Pasangan untuk Training XGBoost
=========================================================
Dari master_bersih.csv, buat tabel perbandingan Data A vs Data B
dengan Label:
  1 = Duplikat (pasien yang sama)
  0 = Bukan duplikat (pasien berbeda)

Strategi labeling otomatis:
  Label 1  → hp_bersih identik (nomor sama persis = orang sama)
  Label 0  → hp_bersih berbeda DAN nama tidak mirip sama sekali

Output: duplikat_counter/data/dataset_pasangan.csv
"""

import os
import sys
import random
import itertools

import pandas as pd
import numpy as np
from difflib import SequenceMatcher

# ─────────────────────────── KONFIGURASI ────────────────────────

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Pakai RAW (pre-dedup) agar ada banyak pasangan positif (HP sama, beda sumber)
# Jika raw tidak ada (pipeline lama), fallback ke master_bersih.csv
_RAW_CSV   = os.path.join(DATA_DIR, "master_bersih_raw.csv")
MASTER_CSV = _RAW_CSV if os.path.exists(_RAW_CSV) else os.path.join(DATA_DIR, "master_bersih.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "dataset_pasangan.csv")

TARGET_POSITIF = 1000   # pasangan duplikat (Label 1)
TARGET_NEGATIF = 1000   # pasangan non-duplikat (Label 0)
RANDOM_SEED    = 42


# ─────────────────────────── FITUR NUMERIK ──────────────────────

def rasio_kesamaan_nama(a: str, b: str) -> float:
    """Skor kesamaan nama: 0.0 (beda total) → 1.0 (identik)."""
    a, b = a.strip().lower(), b.strip().lower()
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def rasio_kesamaan_hp(a: str, b: str) -> float:
    """Skor kesamaan nomor HP berdasarkan suffix terpanjang yang cocok."""
    a = "".join(filter(str.isdigit, a))
    b = "".join(filter(str.isdigit, b))
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # Bandingkan 8 digit terakhir (yang paling unik)
    tail_len = min(8, min(len(a), len(b)))
    return 1.0 if a[-tail_len:] == b[-tail_len:] else SequenceMatcher(None, a, b).ratio()


def hitung_fitur(row_a: pd.Series, row_b: pd.Series) -> dict:
    """Hitung semua fitur untuk satu pasangan."""
    skor_nama   = rasio_kesamaan_nama(row_a["nama_bersih"], row_b["nama_bersih"])
    skor_hp     = rasio_kesamaan_hp(row_a["hp_bersih"],  row_b["hp_bersih"])
    hp_identik  = int(
        row_a["hp_bersih"] == row_b["hp_bersih"] and
        len(row_a["hp_bersih"]) >= 9
    )
    panjang_nama_a = len(row_a["nama_bersih"].split())
    panjang_nama_b = len(row_b["nama_bersih"].split())

    return {
        "nama_a":        row_a["nama_bersih"],
        "hp_a":          row_a["hp_bersih"],
        "nama_b":        row_b["nama_bersih"],
        "hp_b":          row_b["hp_bersih"],
        "skor_nama":     round(skor_nama, 4),
        "skor_hp":       round(skor_hp, 4),
        "hp_identik":    hp_identik,
        "panjang_nama_a": panjang_nama_a,
        "panjang_nama_b": panjang_nama_b,
        # Fitur gabungan
        "max_skor":      round(max(skor_nama, skor_hp), 4),
        "min_skor":      round(min(skor_nama, skor_hp), 4),
        "rata_skor":     round((skor_nama + skor_hp) / 2, 4),
    }


# ─────────────────────────── BUAT PASANGAN ──────────────────────

def buat_pasangan_positif(df: pd.DataFrame, target: int) -> list:
    """
    Pasangan DUPLIKAT (Label 1):
    Cari entri dengan hp_bersih yang sama → pasti orang yang sama.
    """
    pairs = []
    # Group by nomor HP yang valid
    df_valid = df[df["hp_bersih"].str.len() >= 9].copy()
    grouped  = df_valid.groupby("hp_bersih")

    for hp, group in grouped:
        if len(group) < 2:
            continue
        idxs = list(group.index)
        for i, j in itertools.combinations(idxs, 2):
            pairs.append((i, j, 1))
            if len(pairs) >= target * 3:  # ambil lebih banyak, nanti subsample
                break
        if len(pairs) >= target * 3:
            break

    # Subsample ke target
    random.seed(RANDOM_SEED)
    random.shuffle(pairs)
    return pairs[:target]


def buat_pasangan_negatif(df: pd.DataFrame, target: int) -> list:
    """
    Pasangan NON-DUPLIKAT (Label 0):
    Pasangkan entri dengan HP berbeda DAN nama tidak mirip.
    """
    pairs   = []
    df_valid = df[df["hp_bersih"].str.len() >= 9].copy()
    idxs    = list(df_valid.index)

    random.seed(RANDOM_SEED + 1)
    attempts = 0
    max_attempts = target * 20

    while len(pairs) < target and attempts < max_attempts:
        i, j = random.sample(idxs, 2)
        row_a = df_valid.loc[i]
        row_b = df_valid.loc[j]

        # Pastikan HP berbeda
        if row_a["hp_bersih"] == row_b["hp_bersih"]:
            attempts += 1
            continue

        # Pastikan nama juga tidak sangat mirip (hindari false negative)
        skor_nama = rasio_kesamaan_nama(row_a["nama_bersih"], row_b["nama_bersih"])
        if skor_nama > 0.8:
            attempts += 1
            continue

        pairs.append((i, j, 0))
        attempts += 1

    return pairs


# ─────────────────────────── MAIN ───────────────────────────────

def main():
    print("=" * 60)
    print("LANGKAH 3: Buat Dataset Pasangan")
    print("=" * 60)

    if not os.path.exists(MASTER_CSV):
        print(f"[ERROR] File tidak ditemukan: {MASTER_CSV}")
        print("        Jalankan dulu: python 02_extract_dan_bersihkan.py")
        sys.exit(1)

    df = pd.read_csv(MASTER_CSV)
    df["nama_bersih"] = df["nama_bersih"].fillna("").astype(str)
    df["hp_bersih"]   = df["hp_bersih"].fillna("").astype(str)

    print(f"Master data dimuat: {len(df)} baris")
    print(f"HP valid: {(df['hp_bersih'].str.len() >= 9).sum()} baris")

    # ── Buat pasangan positif (duplikat) ────────────────────────
    print(f"\nMembuat {TARGET_POSITIF} pasangan DUPLIKAT (Label=1)...")
    positif = buat_pasangan_positif(df, TARGET_POSITIF)
    print(f"  → Berhasil: {len(positif)} pasangan")

    # ── Buat pasangan negatif (bukan duplikat) ──────────────────
    print(f"\nMembuat {TARGET_NEGATIF} pasangan NON-DUPLIKAT (Label=0)...")
    negatif = buat_pasangan_negatif(df, TARGET_NEGATIF)
    print(f"  → Berhasil: {len(negatif)} pasangan")

    # ── Gabung dan hitung fitur ──────────────────────────────────
    print("\nMenghitung fitur untuk setiap pasangan...")
    semua_pairs = positif + negatif
    random.shuffle(semua_pairs)

    records = []
    for idx_a, idx_b, label in semua_pairs:
        fitur = hitung_fitur(df.loc[idx_a], df.loc[idx_b])
        fitur["label"] = label
        records.append(fitur)

    dataset = pd.DataFrame(records)

    # Simpan
    dataset.to_csv(OUTPUT_CSV, index=False)

    print(f"\n[SAVED] {OUTPUT_CSV}")
    print(f"        Total: {len(dataset)} pasangan")
    print(f"        Duplikat   (Label=1): {(dataset['label']==1).sum()}")
    print(f"        Non-duplikat (Label=0): {(dataset['label']==0).sum()}")
    print("\nPreview 5 baris:")
    print(dataset[["nama_a","hp_a","nama_b","hp_b","skor_nama","skor_hp","hp_identik","label"]].head().to_string())


if __name__ == "__main__":
    main()
