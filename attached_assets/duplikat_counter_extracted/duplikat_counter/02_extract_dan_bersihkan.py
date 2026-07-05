"""
Langkah 2 — Ekstrak, Bersihkan, dan Deduplikasi Data dari File Excel
====================================================================
MODE: AUTO-DISCOVERY — tidak perlu edit kode kalau ada leads source baru.

Cara kerja:
  1. Scan SEMUA file .xlsx di ASSETS_DIR secara otomatis
  2. Tiap sheet dicek: punya kolom Nama + HP? → ikut diproses
  3. Sheet non-leads (summary, helper, odoo, pivot, dll.) di-skip otomatis
  4. Tukang Sapu diterapkan ke semua data
  5. Deduplikasi: satu HP = satu baris master
  6. Laporan duplikat lintas-sumber disimpan

Cara tambah leads source baru:
  → Cukup taruh file .xlsx ke dalam ASSETS_DIR
  → Jalankan ulang script ini — auto-terdeteksi

Output:
  data/master_bersih_raw.csv   — pre-dedup, untuk step 3 (training pairs)
  data/master_bersih.csv       — post-dedup, untuk step 4/6 (FAISS)
  data/laporan_duplikat.csv    — pasien di >1 sumber (Kategori A/B)
  data/log_sheet_ditemukan.csv — audit: sheet mana saja yang diproses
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

_HERE      = os.path.dirname(os.path.abspath(__file__))               # .../duplikat_counter/
ASSETS_DIR = os.path.normpath(os.path.join(_HERE, "..", ".."))         # .../attached_assets/
OUT_DIR    = os.path.join(_HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Kolom yang diakui sebagai Nama ──────────────────────────────
NAME_KEYWORDS = [
    "name", "full name", "fullname", "nama", "nama pasien",
    "nama_pasien", "patient name", "customer name",
]

# ── Kolom yang diakui sebagai HP ────────────────────────────────
HP_KEYWORDS = [
    "phone", "phone number", "phonenumber", "hp", "no hp",
    "no. hp", "nomor hp", "telp", "telepon", "wa", "whatsapp",
    "mobile", "handphone", "nohp",
]

# ── Sheet yang PASTI bukan leads — di-skip tanpa cek kolom ──────
# Tambah keyword baru di sini kalau ada sheet non-leads baru.
SKIP_SHEET_KEYWORDS = [
    "summary", "helper", "odoo", "pivot", "chart", "target",
    "setup", "sheet10", "sheet18", "avg", "control", "copy of laporan",
    "import", "mt -", "laporan kasir x leads jan",  # sheet kasir bukan leads
    "2025 leads",                                    # format berbeda
]

# ── Pemetaan keyword → label singkat sumber ──────────────────────
# Urutan penting: keyword lebih spesifik di atas
LABEL_MAP = [
    ("cekat",        "CEKAT"),
    ("via",          "VIA"),
    ("appointment",  "VIA"),
    ("event",        "EVENT"),
    ("leads event",  "EVENT"),
    ("dm",           "DM"),
    ("leads dm",     "DM"),
    ("master data",  "FORM"),
    ("form",         "FORM"),
    ("referral",     "REFERRAL"),
    ("kasir",        "KASIR"),
]

def _label_dari_sheet(file_name: str, sheet_name: str) -> str:
    """Beri label singkat berdasarkan nama file + sheet."""
    teks = (file_name + " " + sheet_name).lower()
    for keyword, label in LABEL_MAP:
        if keyword in teks:
            return label
    # Fallback: 10 karakter pertama sheet
    return sheet_name.strip()[:10]


# ─────────────────────────── DETEKSI KOLOM ──────────────────────

def _cari_kolom(columns: list, keywords: list) -> str | None:
    """
    Cari kolom yang paling cocok dari daftar keywords.
    Coba exact match dulu → lalu partial match → lalu substring.
    """
    col_lower = {str(c).strip().lower(): c for c in columns}

    # 1. Exact match
    for kw in keywords:
        if kw in col_lower:
            return col_lower[kw]

    # 2. Starts-with match
    for kw in keywords:
        for clow, corig in col_lower.items():
            if clow.startswith(kw) or kw.startswith(clow):
                return corig

    # 3. Substring match
    for kw in keywords:
        for clow, corig in col_lower.items():
            if kw in clow or clow in kw:
                return corig

    return None


def _sheet_di_skip(sheet_name: str) -> bool:
    """True jika nama sheet mengandung keyword non-leads."""
    sn = sheet_name.strip().lower()
    return any(kw in sn for kw in SKIP_SHEET_KEYWORDS)


# ─────────────────────────── AUTO-DISCOVERY ─────────────────────

def discover_semua_sheet(assets_dir: str) -> list[dict]:
    """
    Scan semua .xlsx di assets_dir, kembalikan daftar sheet
    yang punya kolom Nama + HP dan bukan sheet non-leads.

    Returns
    -------
    list of dict: {file, sheet, col_nama, col_hp, label}
    """
    hasil = []
    xlsx_files = sorted(glob.glob(os.path.join(assets_dir, "*.xlsx")))

    if not xlsx_files:
        print(f"[WARN] Tidak ada file .xlsx di {assets_dir}")
        return hasil

    print(f"Ditemukan {len(xlsx_files)} file .xlsx:\n")

    for fpath in xlsx_files:
        fname = os.path.basename(fpath)
        try:
            xl = pd.ExcelFile(fpath)
        except Exception as e:
            print(f"  [ERROR] Tidak bisa buka {fname}: {e}")
            continue

        print(f"  📂 {fname}")
        for sheet in xl.sheet_names:
            # Skip sheet non-leads
            if _sheet_di_skip(sheet):
                print(f"      ↳ [SKIP] {sheet}")
                continue

            try:
                # Baca 5 baris untuk deteksi kolom (cepat)
                df_peek = xl.parse(sheet, nrows=5)
                if df_peek.empty or len(df_peek.columns) < 2:
                    continue

                cols = list(df_peek.columns)
                col_nama = _cari_kolom(cols, NAME_KEYWORDS)
                col_hp   = _cari_kolom(cols, HP_KEYWORDS)

                if col_hp is None:
                    # Tidak ada kolom HP → bukan sheet leads
                    continue

                label = _label_dari_sheet(fname, sheet)
                print(f"      ✓  {sheet}  →  nama='{col_nama or '(kosong)'}' | hp='{col_hp}' | label={label}")
                hasil.append({
                    "file":      fpath,
                    "file_name": fname,
                    "sheet":     sheet,
                    "col_nama":  col_nama,
                    "col_hp":    col_hp,
                    "label":     label,
                })
            except Exception as e:
                print(f"      ✗  {sheet}: {e}")
                continue

        print()

    return hasil


# ─────────────────────────── EKSTRAK SATU SHEET ─────────────────

def ekstrak_sheet(info: dict) -> pd.DataFrame:
    """Tarik kolom Nama + HP dari satu sheet, return DataFrame."""
    try:
        xl  = pd.ExcelFile(info["file"])
        df  = xl.parse(info["sheet"])
        col_n = info["col_nama"]
        col_h = info["col_hp"]

        rows = []
        for _, row in df.iterrows():
            nama_raw = str(row.get(col_n, "") or "") if col_n else ""
            hp_raw   = str(row.get(col_h, "") or "")
            if pd.isna(row.get(col_h)):
                hp_raw = ""
            if col_n and pd.isna(row.get(col_n)):
                nama_raw = ""
            if not nama_raw.strip() and not hp_raw.strip():
                continue
            rows.append({
                "nama_raw": nama_raw.strip(),
                "hp_raw":   hp_raw.strip(),
                "sumber":   f"{info['file_name']}|{info['sheet']}",
                "label":    info["label"],
            })

        return pd.DataFrame(rows)
    except Exception as e:
        print(f"  [ERROR] {info['file_name']}>{info['sheet']}: {e}")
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
    noise = {"no name", "noname", "test", "tes", "none", "null",
             "-", "--", "bismillah", "na", "n/a"}
    kandidat = [n for n in nama_list
                if n.strip() and n.strip().lower() not in noise]
    return max(kandidat, key=len) if kandidat else ""


def deduplikasi(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_valid   = df[df["valid"] == True].copy()
    df_invalid = df[df["valid"] == False].copy()

    master_rows   = []
    laporan_rows  = []

    for hp, group in df_valid.groupby("hp_bersih"):
        nama_list    = list(group["nama_bersih"])
        label_list   = sorted(set(group["label"].tolist()))
        sumber_list  = list(group["sumber"].unique())
        nama_terbaik = _pilih_nama_terbaik(nama_list)
        n_sumber     = len(label_list)
        n_entri      = len(group)
        nama_varian  = " / ".join(sorted(set(n for n in nama_list if n))) \
                       if len(set(n for n in nama_list if n)) > 1 else ""

        master_rows.append({
            "nama_bersih":   nama_terbaik,
            "hp_bersih":     hp,
            "valid":         True,
            "jumlah_sumber": n_sumber,
            "sumber_gabung": " | ".join(label_list),
            "sumber_detail": " ;; ".join(sumber_list),
            "nama_varian":   nama_varian,
        })

        if n_sumber >= 4:
            kategori = "A — 4+ Leads (Paling Parah)"
        elif n_sumber >= 2:
            kategori = "B — Multi Leads"
        else:
            kategori = "C — Single Source"

        if n_sumber >= 2:
            laporan_rows.append({
                "nama_bersih":   nama_terbaik,
                "hp_bersih":     hp,
                "total_entri":   n_entri,
                "total_sumber":  n_sumber,
                "sumber_gabung": " | ".join(label_list),
                "nama_varian":   nama_varian,
                "kategori":      kategori,
            })

    # Baris tanpa HP valid — dedup by nama saja
    for nama, grp in df_invalid.groupby("nama_bersih"):
        if not nama:
            continue
        master_rows.append({
            "nama_bersih":   nama,
            "hp_bersih":     "",
            "valid":         False,
            "jumlah_sumber": len(grp["label"].unique()),
            "sumber_gabung": " | ".join(sorted(set(grp["label"].tolist()))),
            "sumber_detail": " ;; ".join(list(grp["sumber"].unique())),
            "nama_varian":   "",
        })

    master_unik = pd.DataFrame(master_rows)
    laporan     = pd.DataFrame(laporan_rows)
    if not laporan.empty:
        laporan = laporan.sort_values(
            ["total_sumber", "total_entri"], ascending=False
        ).reset_index(drop=True)

    return master_unik, laporan


# ─────────────────────────── MAIN ───────────────────────────────

def main():
    print("=" * 65)
    print("LANGKAH 2: Auto-Discovery → Bersihkan → Deduplikasi")
    print("=" * 65)
    print(f"\nFolder sumber: {ASSETS_DIR}")
    print("(Taruh file .xlsx baru di folder ini → auto-terdeteksi)\n")
    print("-" * 65)

    # ── 1. Temukan semua sheet yang punya nama+HP ─────────────────
    sheet_list = discover_semua_sheet(ASSETS_DIR)

    if not sheet_list:
        print("[ERROR] Tidak ada sheet leads yang ditemukan.")
        return

    # Simpan log sheet yang diproses
    log_df = pd.DataFrame([{
        "file": s["file_name"], "sheet": s["sheet"],
        "col_nama": s["col_nama"], "col_hp": s["col_hp"], "label": s["label"],
    } for s in sheet_list])
    log_path = os.path.join(OUT_DIR, "log_sheet_ditemukan.csv")
    log_df.to_csv(log_path, index=False)
    print(f"[LOG] {len(sheet_list)} sheet aktif → {log_path}\n")
    print("-" * 65)

    # ── 2. Ekstrak semua ─────────────────────────────────────────
    print("\nEkstrak data dari semua sheet...\n")
    semua = []
    for info in sheet_list:
        df_src = ekstrak_sheet(info)
        if not df_src.empty:
            print(f"  {info['file_name']}>{info['sheet']}: {len(df_src):,} baris")
            semua.append(df_src)

    if not semua:
        print("[ERROR] Tidak ada data yang berhasil diekstrak.")
        return

    master_raw = pd.concat(semua, ignore_index=True)
    print(f"\nTotal baris mentah (semua sumber): {len(master_raw):,}")

    # ── 3. Tukang Sapu ───────────────────────────────────────────
    print("\nMenerapkan Tukang Sapu (regex bersih)...")
    master_bersih_raw = bersihkan_master(master_raw)

    n_swap   = master_bersih_raw["swap_terjadi"].sum()
    n_valid  = master_bersih_raw["valid"].sum()
    print(f"  → Swap nama↔HP : {n_swap:,}")
    print(f"  → HP valid     : {n_valid:,}")
    print(f"  → HP tidak valid: {len(master_bersih_raw) - n_valid:,}")

    # ── 4. Deduplikasi ───────────────────────────────────────────
    print("\nDeduplikasi (satu HP = satu baris)...")
    master_unik, laporan = deduplikasi(master_bersih_raw)

    n_unik   = len(master_unik)
    n_kat_a  = laporan[laporan["kategori"].str.startswith("A")].shape[0] if not laporan.empty else 0
    n_kat_b  = laporan[laporan["kategori"].str.startswith("B")].shape[0] if not laporan.empty else 0

    print(f"  → Pasien unik       : {n_unik:,}")
    print(f"  → Multi-sumber      : {len(laporan):,}")
    print(f"     Kategori A (4+)  : {n_kat_a:,}  ← paling parah")
    print(f"     Kategori B (2-3) : {n_kat_b:,}")

    # ── 5. Simpan ────────────────────────────────────────────────
    out_raw     = os.path.join(OUT_DIR, "master_bersih_raw.csv")
    out_master  = os.path.join(OUT_DIR, "master_bersih.csv")
    out_laporan = os.path.join(OUT_DIR, "laporan_duplikat.csv")

    master_bersih_raw[["nama_bersih","hp_bersih","valid","sumber","label"]].to_csv(out_raw, index=False)
    print(f"\n[SAVED] master_bersih_raw.csv  → {len(master_bersih_raw):,} baris (untuk training)")

    master_unik.to_csv(out_master, index=False)
    print(f"[SAVED] master_bersih.csv       → {n_unik:,} baris unik (untuk FAISS)")

    if not laporan.empty:
        laporan.to_csv(out_laporan, index=False)
        print(f"[SAVED] laporan_duplikat.csv    → {len(laporan):,} kasus perlu perhatian")

    print(f"[SAVED] log_sheet_ditemukan.csv → {len(sheet_list)} sheet diproses")

    # ── 6. Preview ───────────────────────────────────────────────
    if not laporan.empty:
        print("\n--- TOP 10 PASIEN LINTAS SUMBER ---")
        print(laporan[["nama_bersih","hp_bersih","total_entri","sumber_gabung","kategori"]]
              .head(10).to_string(index=False))

    print(f"\n✅ Selesai! Leads source baru? Taruh xlsx-nya dan jalankan ulang script ini.")


if __name__ == "__main__":
    main()
