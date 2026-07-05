"""
Langkah 2 — Ekstrak, Bersihkan, dan Deduplikasi Data dari File Excel
====================================================================
Alur:
  1. Tarik kolom Nama + HP dari semua sheet yang relevan
  2. Terapkan Tukang Sapu (regex bersih)
  3. DEDUPLIKASI: satu pasien (HP unik) → satu baris master
     - Nama dipilih: yang paling panjang / paling informatif
     - Sumber digabung: "DM|Event|Form|CEKAT|VIA"
  4. Laporan duplikat lintas-sumber disimpan ke data/laporan_duplikat.csv

Output:
  data/master_bersih.csv       — master unik (satu baris per pasien)
  data/laporan_duplikat.csv    — pasien yang muncul di >1 sumber
"""

import os
import sys
import glob
import importlib.util

import pandas as pd

# ── Load Tukang Sapu ─────────────────────────────────────────────
_spec = importlib.util.spec_from_file_location(
    "tukang_sapu_01",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_tukang_sapu.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
sys.modules["tukang_sapu_01"] = _mod
sapu = _mod.sapu

# ─────────────────────────── KONFIGURASI ────────────────────────

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "attached_assets")
OUT_DIR    = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT_DIR, exist_ok=True)

# Label singkat per sumber (untuk kolom sumber_gabung)
LABEL_MAP = {
    "MEC LEADS DM":        "DM",
    "MEC LEADS EVENT":     "EVENT",
    "Master Data (Form)":  "FORM",
    "CEKAT":               "CEKAT",
    "Appointment":         "VIA",
    "VIA":                 "VIA",
    "Master Leads Event":  "EVENT",
}

def _label_sumber(sheet_name: str) -> str:
    """Beri label singkat berdasarkan nama sheet."""
    for keyword, label in LABEL_MAP.items():
        if keyword.lower() in sheet_name.lower():
            return label
    return sheet_name[:12]   # fallback: 12 char pertama

# Daftar sumber: (prefix_file, nama_sheet, kolom_nama, kolom_hp, header_row)
SUMBER_DATA = [
    ("Copy_of_MEC_-_Laporan_Kasir_x_Leads", "MEC LEADS DM 2024 - Present",    "Name",        "Phone",        0),
    ("Copy_of_MEC_-_Laporan_Kasir_x_Leads", "MEC LEADS EVENT 2025 - Present",  "Name",        "Phone",        0),
    ("Copy_of_MEC_-_Leads_-_New",           "Master Data (Form)",               "Name",        "Phone",        0),
    ("Copy_of_MEC_-_Leads_-_New",           "CEKAT (WA)",                       "Name",        "Phone",        0),
    ("MEC_-_Leads_Event",                   "Master Leads Event",               "Name",        "Phone",        0),
    ("MEC_-_VIA_-_Appointment_Form",        None,                               "Full Name",   "Phone Number", 0),
]


# ─────────────────────────── HELPERS ────────────────────────────

def _cari_file_excel(prefix: str, assets_dir: str) -> str | None:
    matches = sorted(glob.glob(os.path.join(assets_dir, f"{prefix}*.xlsx")))
    return matches[-1] if matches else None


def _cari_kolom(available: list, target: str) -> str | None:
    for c in available:
        if str(c).strip() == target:
            return c
    target_low = target.lower()
    for c in available:
        if str(c).strip().lower() == target_low:
            return c
    return None


def _cari_sheet_hp(xl: pd.ExcelFile, kata_kunci=("phone", "hp", "telp", "wa")):
    for sheet in xl.sheet_names:
        try:
            df_peek = xl.parse(sheet, nrows=3)
            cols_lower = [str(c).lower() for c in df_peek.columns]
            if any(k in " ".join(cols_lower) for k in kata_kunci):
                return sheet
        except Exception:
            continue
    return xl.sheet_names[0]


# ─────────────────────────── EKSTRAK ────────────────────────────

def ekstrak_satu_sumber(prefix, sheet_name, col_nama, col_hp, header_row):
    file_path = _cari_file_excel(prefix, ASSETS_DIR)
    if file_path is None:
        print(f"  [SKIP] Tidak ada file dengan prefix '{prefix}'")
        return pd.DataFrame()

    file_name = os.path.basename(file_path)
    try:
        xl = pd.ExcelFile(file_path)

        target_sheet = sheet_name or _cari_sheet_hp(xl)
        if target_sheet not in xl.sheet_names:
            target_low = (target_sheet or "").lower()
            fallback = next((s for s in xl.sheet_names if s.lower() == target_low), None)
            if fallback:
                target_sheet = fallback
            else:
                print(f"  [SKIP] Sheet '{target_sheet}' tidak ada di {file_name}")
                return pd.DataFrame()

        df = xl.parse(target_sheet, header=header_row)
        available = list(df.columns)

        col_n = _cari_kolom(available, col_nama)
        col_h = _cari_kolom(available, col_hp)

        if col_n is None and col_h is None:
            print(f"  [SKIP] Kolom '{col_nama}'/'{col_hp}' tidak ada di {file_name}>{target_sheet}")
            return pd.DataFrame()

        rows = []
        for _, row in df.iterrows():
            nama_raw = row.get(col_n, "") if col_n else ""
            hp_raw   = row.get(col_h, "") if col_h else ""
            rows.append({
                "nama_raw": str(nama_raw) if pd.notna(nama_raw) else "",
                "hp_raw":   str(hp_raw)   if pd.notna(hp_raw)   else "",
                "sumber":   f"{file_name}|{target_sheet}",
                "label":    _label_sumber(target_sheet),
            })

        result = pd.DataFrame(rows)
        result = result[
            (result["nama_raw"].str.strip() != "") |
            (result["hp_raw"].str.strip()   != "")
        ]
        print(f"  [OK]  {file_name}>{target_sheet}: {len(result)} baris")
        return result

    except Exception as e:
        print(f"  [ERROR] {file_name}>{sheet_name}: {e}")
        return pd.DataFrame()


# ─────────────────────────── BERSIHKAN ──────────────────────────

def bersihkan_master(df_raw: pd.DataFrame) -> pd.DataFrame:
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
            "label":        row["label"],
        })
    return pd.DataFrame(records)


# ─────────────────────────── DEDUPLIKASI ────────────────────────

def _pilih_nama_terbaik(nama_list: list) -> str:
    """
    Dari daftar nama untuk HP yang sama, pilih yang paling informatif:
    - Bukan kosong
    - Paling panjang (cenderung paling lengkap)
    - Tidak mengandung kata noise
    """
    noise = {"no name", "noname", "test", "tes", "none", "null", "-", "bismillah"}
    kandidat = [n for n in nama_list if n.strip() and n.strip().lower() not in noise]
    if not kandidat:
        return ""
    return max(kandidat, key=lambda n: len(n))


def deduplikasi(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deduplikasi berdasarkan hp_bersih.

    Returns
    -------
    master_unik    : DataFrame — satu baris per HP unik
    laporan_duplikat: DataFrame — pasien yang muncul di >1 sumber (untuk review)
    """
    # Hanya baris dengan HP valid
    df_valid   = df[df["valid"] == True].copy()
    df_invalid = df[df["valid"] == False].copy()

    master_unik_rows    = []
    laporan_duplikat_rows = []

    for hp, group in df_valid.groupby("hp_bersih"):
        nama_list    = list(group["nama_bersih"])
        label_list   = list(group["label"].unique())
        sumber_list  = list(group["sumber"].unique())

        nama_terbaik = _pilih_nama_terbaik(nama_list)
        jumlah_entry = len(group)
        jumlah_sumber = len(label_list)

        master_unik_rows.append({
            "nama_bersih":    nama_terbaik,
            "hp_bersih":      hp,
            "valid":          True,
            "jumlah_sumber":  jumlah_sumber,
            "sumber_gabung":  " | ".join(sorted(set(label_list))),
            "sumber_detail":  " ;; ".join(sumber_list),
            "nama_varian":    " / ".join(sorted(set(n for n in nama_list if n))) if len(set(n for n in nama_list if n)) > 1 else "",
        })

        # Kategori untuk laporan
        if jumlah_sumber >= 4:
            kategori = "A - 4+ Leads"
        elif jumlah_sumber >= 2:
            kategori = "B - Multi Leads"
        else:
            kategori = "C - Single"

        if jumlah_sumber >= 2:
            laporan_duplikat_rows.append({
                "nama_bersih":   nama_terbaik,
                "hp_bersih":     hp,
                "total_entri":   jumlah_entry,
                "total_sumber":  jumlah_sumber,
                "sumber_gabung": " | ".join(sorted(set(label_list))),
                "nama_varian":   " / ".join(sorted(set(n for n in nama_list if n))),
                "kategori":      kategori,
            })

    # Gabung baris invalid (tidak punya HP valid) — deduplikasi by nama saja
    invalid_rows = []
    for nama, grp in df_invalid.groupby("nama_bersih"):
        if not nama:
            continue
        invalid_rows.append({
            "nama_bersih":    nama,
            "hp_bersih":      "",
            "valid":          False,
            "jumlah_sumber":  len(grp["label"].unique()),
            "sumber_gabung":  " | ".join(sorted(set(grp["label"].tolist()))),
            "sumber_detail":  " ;; ".join(list(grp["sumber"].unique())),
            "nama_varian":    "",
        })

    master_unik = pd.DataFrame(master_unik_rows + invalid_rows)
    laporan     = pd.DataFrame(laporan_duplikat_rows)

    if not laporan.empty:
        laporan = laporan.sort_values(
            ["total_sumber", "total_entri"], ascending=False
        ).reset_index(drop=True)

    return master_unik, laporan


# ─────────────────────────── MAIN ───────────────────────────────

def main():
    print("=" * 65)
    print("LANGKAH 2: Ekstrak, Bersihkan & Deduplikasi Data Excel")
    print("=" * 65)
    print(f"\nMencari file di: {ASSETS_DIR}\n")

    semua = []
    for (prefix, sheet_name, col_nama, col_hp, hdr) in SUMBER_DATA:
        display = f"{prefix}* > {sheet_name or '(auto-detect)'}"
        print(f"Memproses: {display}")
        df_src = ekstrak_satu_sumber(prefix, sheet_name, col_nama, col_hp, hdr)
        if not df_src.empty:
            semua.append(df_src)

    if not semua:
        print("\n[ERROR] Tidak ada data yang berhasil diekstrak.")
        return

    # ── Gabung ──────────────────────────────────────────────────
    master_raw = pd.concat(semua, ignore_index=True)
    print(f"\nTotal baris mentah (semua sumber, sebelum bersih): {len(master_raw):,}")

    # ── Tukang Sapu ─────────────────────────────────────────────
    print("\nMenerapkan Tukang Sapu (regex bersih)...")
    master_bersih_raw = bersihkan_master(master_raw)

    n_swap    = master_bersih_raw["swap_terjadi"].sum()
    n_valid   = master_bersih_raw["valid"].sum()
    n_invalid = len(master_bersih_raw) - n_valid

    print(f"  → Swap nama↔HP terjadi : {n_swap:,}")
    print(f"  → HP valid (mobile)    : {n_valid:,}")
    print(f"  → HP tidak valid/kosong: {n_invalid:,}")

    # ── DEDUPLIKASI ──────────────────────────────────────────────
    print("\nMendeduplikasi (satu HP = satu baris)...")
    master_unik, laporan = deduplikasi(master_bersih_raw)

    n_unik        = len(master_unik)
    n_valid_unik  = master_unik["valid"].sum()
    n_multi       = len(laporan)
    n_kat_a       = laporan[laporan["kategori"].str.startswith("A")].shape[0] if not laporan.empty else 0
    n_kat_b       = laporan[laporan["kategori"].str.startswith("B")].shape[0] if not laporan.empty else 0

    print(f"  → Total pasien unik    : {n_unik:,}")
    print(f"  → HP valid unik        : {n_valid_unik:,}")
    print(f"  → Pasien di >1 sumber  : {n_multi:,}")
    print(f"     Kategori A (4+ lead): {n_kat_a:,}  ← paling parah")
    print(f"     Kategori B (2-3 lead): {n_kat_b:,}")

    # ── Simpan ───────────────────────────────────────────────────
    out_raw     = os.path.join(OUT_DIR, "master_bersih_raw.csv")   # pre-dedup, untuk training step 3
    out_master  = os.path.join(OUT_DIR, "master_bersih.csv")        # post-dedup, untuk FAISS step 4/6
    out_laporan = os.path.join(OUT_DIR, "laporan_duplikat.csv")

    # master_bersih_raw.csv — semua baris (sebelum dedup), dipakai step 3 untuk pasangan training
    master_bersih_raw[["nama_bersih","hp_bersih","valid","sumber","label"]].to_csv(out_raw, index=False)
    print(f"\n[SAVED] {out_raw}  ({len(master_bersih_raw):,} baris, pre-dedup — untuk training)")

    # master_bersih.csv — satu baris per HP (post-dedup), dipakai FAISS
    master_unik.to_csv(out_master, index=False)
    print(f"[SAVED] {out_master}  ({n_unik:,} baris unik — untuk FAISS)")

    if not laporan.empty:
        laporan.to_csv(out_laporan, index=False)
        print(f"[SAVED] {out_laporan}  ({n_multi:,} baris perlu perhatian)")

    # ── Preview laporan duplikat ─────────────────────────────────
    if not laporan.empty:
        print("\n--- TOP 10 PASIEN LINTAS SUMBER (untuk review) ---")
        print(laporan[["nama_bersih","hp_bersih","total_entri","sumber_gabung","kategori"]]
              .head(10).to_string(index=False))

    print("\n--- Preview 5 baris master unik ---")
    print(master_unik[["nama_bersih","hp_bersih","sumber_gabung","nama_varian"]]
          .head(5).to_string(index=False))


if __name__ == "__main__":
    main()
