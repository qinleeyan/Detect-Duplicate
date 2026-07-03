"""
Langkah 2 — Ekstrak & Bersihkan Data dari 6 File Excel
=======================================================
Tarik semua kolom Nama + Nomor HP dari keenam file,
satukan jadi satu tabel master, lalu terapkan Tukang Sapu (Regex).

Output: duplikat_counter/data/master_bersih.csv

CATATAN: File dicari dengan prefix (bukan nama persis) sehingga perubahan
timestamp pada nama file tidak mempengaruhi jalannya script.
"""

import os
import sys
import glob
import importlib.util

import pandas as pd

# Load 01_tukang_sapu.py secara dinamis (nama file diawali angka)
_spec = importlib.util.spec_from_file_location(
    "tukang_sapu_01",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_tukang_sapu.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
sys.modules["tukang_sapu_01"] = _mod
sapu = _mod.sapu

# ─────────────────────────── KONFIGURASI FILE ───────────────────

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "attached_assets")
OUT_DIR    = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT_DIR, exist_ok=True)


def _cari_file_excel(prefix: str, assets_dir: str) -> str | None:
    """
    Cari file Excel di assets_dir yang namanya berawalan `prefix`.
    Mengembalikan path absolut file pertama yang cocok, atau None.

    Contoh:
      prefix = "Copy_of_MEC_-_Laporan_Kasir_x_Leads"
      → cocok dengan "Copy_of_MEC_-_Laporan_Kasir_x_Leads_1783060734806.xlsx"
    """
    pattern = os.path.join(assets_dir, f"{prefix}*.xlsx")
    matches = sorted(glob.glob(pattern))
    if matches:
        # Pilih yang paling baru (sort alphabetical ≈ sort timestamp)
        return matches[-1]
    return None


# Daftar sumber: (prefix_nama_file, nama_sheet, kolom_nama, kolom_hp, baris_header)
# Prefix dipakai untuk pencarian dinamis → tahan perubahan timestamp.
SUMBER_DATA = [
    # ── Laporan Kasir x Leads ────────────────────────────────────
    (
        "Copy_of_MEC_-_Laporan_Kasir_x_Leads",
        "MEC LEADS DM 2024 - Present",
        "Name", "Phone", 0,
    ),
    (
        "Copy_of_MEC_-_Laporan_Kasir_x_Leads",
        "MEC LEADS EVENT 2025 - Present",
        "Name", "Phone", 0,
    ),
    # ── Master Data Leads Form ───────────────────────────────────
    (
        "Copy_of_MEC_-_Leads_-_New",
        "Master Data (Form)",
        "Name", "Phone", 0,
    ),
    (
        "Copy_of_MEC_-_Leads_-_New",
        "CEKAT (WA)",
        "Name", "Phone", 0,
    ),
    # ── Leads Event ─────────────────────────────────────────────
    (
        "MEC_-_Leads_Event",
        "Master Leads Event",
        "Name", "Phone", 0,
    ),
    # ── VIA Appointment Form ─────────────────────────────────────
    (
        "MEC_-_VIA_-_Appointment_Form",
        None,          # ambil sheet pertama yang punya kolom HP
        "Full Name", "Phone Number", 0,
    ),
]


# ─────────────────────────── FUNGSI EKSTRAK ─────────────────────

def cari_sheet_hp(xl: pd.ExcelFile, kata_kunci=("phone", "hp", "telp", "wa")):
    """Cari sheet yang mengandung kolom HP."""
    for sheet in xl.sheet_names:
        try:
            df_peek = xl.parse(sheet, nrows=3)
            cols_lower = [str(c).lower() for c in df_peek.columns]
            if any(k in " ".join(cols_lower) for k in kata_kunci):
                return sheet
        except Exception:
            continue
    return xl.sheet_names[0]


def _cari_kolom(available: list, target: str) -> str | None:
    """
    Cari kolom yang exact match dulu, fallback ke case-insensitive match.
    Mengembalikan nama kolom asli di DataFrame, atau None jika tidak ketemu.
    """
    # Exact match
    for c in available:
        if str(c).strip() == target:
            return c
    # Case-insensitive fallback
    target_low = target.lower()
    for c in available:
        if str(c).strip().lower() == target_low:
            return c
    return None


def ekstrak_satu_sumber(prefix: str, sheet_name, col_nama: str, col_hp: str, header_row: int):
    """
    Tarik kolom Nama + HP dari satu sheet Excel, return DataFrame.
    File dicari berdasarkan prefix, bukan nama persis.
    """
    file_path = _cari_file_excel(prefix, ASSETS_DIR)
    if file_path is None:
        print(f"  [SKIP] Tidak ada file dengan prefix '{prefix}' di {ASSETS_DIR}")
        return pd.DataFrame()

    file_name = os.path.basename(file_path)
    try:
        xl = pd.ExcelFile(file_path)

        # Tentukan sheet
        target_sheet = sheet_name or cari_sheet_hp(xl)
        if target_sheet not in xl.sheet_names:
            # Coba fallback: cari sheet yang mirip (case-insensitive)
            target_sheet_lower = target_sheet.lower() if target_sheet else ""
            fallback = next(
                (s for s in xl.sheet_names if s.lower() == target_sheet_lower), None
            )
            if fallback:
                print(f"  [INFO] Sheet '{target_sheet}' tidak ditemukan, pakai '{fallback}'")
                target_sheet = fallback
            else:
                print(f"  [SKIP] Sheet '{target_sheet}' tidak ada di {file_name}")
                print(f"         Sheet tersedia: {xl.sheet_names}")
                return pd.DataFrame()

        df = xl.parse(target_sheet, header=header_row)
        available = list(df.columns)

        col_n = _cari_kolom(available, col_nama)
        col_h = _cari_kolom(available, col_hp)

        if col_n is None and col_h is None:
            print(f"  [SKIP] Kolom '{col_nama}'/'{col_hp}' tidak ditemukan di {file_name}>{target_sheet}")
            print(f"         Kolom tersedia: {available[:15]}")
            return pd.DataFrame()

        rows = []
        for _, row in df.iterrows():
            nama_raw = row.get(col_n, "") if col_n else ""
            hp_raw   = row.get(col_h, "") if col_h else ""
            rows.append({
                "nama_raw":  str(nama_raw) if pd.notna(nama_raw) else "",
                "hp_raw":    str(hp_raw)   if pd.notna(hp_raw)   else "",
                "sumber":    f"{file_name}|{target_sheet}",
            })

        result = pd.DataFrame(rows)
        # Buang baris kosong total
        result = result[
            (result["nama_raw"].str.strip() != "") |
            (result["hp_raw"].str.strip()   != "")
        ]
        print(f"  [OK]  {file_name}>{target_sheet}: {len(result)} baris")
        return result

    except Exception as e:
        print(f"  [ERROR] {file_name}>{sheet_name}: {e}")
        return pd.DataFrame()


# ─────────────────────────── TERAPKAN TUKANG SAPU ───────────────

def bersihkan_master(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Terapkan sapu() ke seluruh master DataFrame."""
    records = []
    for _, row in df_raw.iterrows():
        hasil = sapu(row["nama_raw"], row["hp_raw"])
        records.append({
            "nama_raw":     row["nama_raw"],
            "hp_raw":       row["hp_raw"],
            "nama_bersih":  hasil["nama_bersih"],
            "hp_bersih":    hasil["hp_bersih"],
            "swap_terjadi": hasil["swap_terjadi"],
            "valid":        hasil["valid"],
            "sumber":       row["sumber"],
        })
    return pd.DataFrame(records)


# ─────────────────────────── MAIN ───────────────────────────────

def main():
    print("=" * 60)
    print("LANGKAH 2: Ekstrak & Bersihkan Data Excel")
    print("=" * 60)
    print(f"\nMencari file di: {ASSETS_DIR}\n")

    semua = []
    seen_files = set()   # hindari proses file yang sama dua kali (mis. 2 sheet 1 file)

    for (prefix, sheet_name, col_nama, col_hp, hdr) in SUMBER_DATA:
        file_path = _cari_file_excel(prefix, ASSETS_DIR)
        display = f"{prefix}* > {sheet_name or '(auto-detect)'}"
        print(f"Memproses: {display}")

        if file_path:
            seen_files.add(os.path.basename(file_path))

        df_sumber = ekstrak_satu_sumber(prefix, sheet_name, col_nama, col_hp, hdr)
        if not df_sumber.empty:
            semua.append(df_sumber)

    if not semua:
        print("\n[ERROR] Tidak ada data yang berhasil diekstrak.")
        print("        Pastikan file xlsx ada di:", ASSETS_DIR)
        return

    # Gabung semua sumber
    master_raw = pd.concat(semua, ignore_index=True)
    print(f"\nTotal baris gabungan (sebelum bersih): {len(master_raw)}")

    # Terapkan Tukang Sapu
    print("\nMenerapkan Tukang Sapu (Regex)...")
    master_bersih = bersihkan_master(master_raw)

    # Statistik
    n_swap      = master_bersih["swap_terjadi"].sum()
    n_valid     = master_bersih["valid"].sum()
    n_nama_ok   = (master_bersih["nama_bersih"].str.strip() != "").sum()
    n_no_hp     = (master_bersih["hp_bersih"].str.strip() == "").sum()

    print(f"  → Swap terjadi       : {n_swap} baris")
    print(f"  → HP valid (mobile)  : {n_valid} baris")
    print(f"  → HP tidak valid     : {len(master_bersih) - n_valid} baris  (non-mobile / terlalu pendek / noise)")
    print(f"  → Nama terisi        : {n_nama_ok} baris")
    print(f"  → Nama kosong        : {len(master_bersih) - n_nama_ok} baris  (emoji/placeholder/noise)")
    print(f"  → Tanpa HP sama sekali: {n_no_hp} baris")

    # Simpan
    out_path = os.path.join(OUT_DIR, "master_bersih.csv")
    master_bersih.to_csv(out_path, index=False)
    print(f"\n[SAVED] {out_path}")
    print(f"        {len(master_bersih)} baris total\n")

    # Preview
    print("Preview 10 baris pertama:")
    print(master_bersih[["nama_bersih", "hp_bersih", "swap_terjadi", "valid", "sumber"]].head(10).to_string())


if __name__ == "__main__":
    main()
