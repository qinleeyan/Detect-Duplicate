"""
Tukang Sapu — Modul Regex Pembersih Data Mentah
================================================
Rule-based. Tidak butuh training.

Tugas:
  - Kalau ada angka di kolom Nama → pindahkan ke HP
  - Kalau ada huruf di kolom HP   → pindahkan ke Nama
  - Format ulang semua nomor jadi 628...
  - Buang noise: emoji, karakter aneh, tanda baca berlebih
  - Normalisasi unicode (NFKD) untuk karakter styled (𝓢𝓲𝓵 → Sil)
  - Filter nama placeholder: "No Name", "Test", "-", dll.
"""

import re
import unicodedata


# ─────────────────────────── KONSTANTA ───────────────────────────

_RE_MOSTLY_DIGIT = re.compile(r"^\+?[\d\s\-\(\)\.]{7,}$")
_RE_HAS_ALPHA    = re.compile(r"[a-zA-Z]")
_RE_DIGITS_ONLY  = re.compile(r"\D")
_RE_NOISE_NAME   = re.compile(
    r"^[\s\.\-\_\,\!\?\*\#\@\^\&\(\)\[\]\{\}\/\\\|\"\']+$"
)

# Nama placeholder yang tidak informatif — buang sebagai kosong
_PLACEHOLDER_NAMES = frozenset({
    "no name", "noname", "test", "tes", "nama", "name", "unknown",
    "anon", "anonymous", "user", "guest", "pelanggan", "customer",
    "none", "null", "n/a", "na", "-", "--", "---", "xxx", ".",
    "bapak", "ibu", "pak", "bu",   # terlalu generik tanpa nama setelahnya
})

# Panjang minimal nama yang dianggap valid (dalam karakter)
_MIN_NAME_LEN = 2
# Panjang minimal HP yang valid (dalam digit)
_MIN_PHONE_LEN = 9
# Panjang maksimal HP (lebih dari ini kemungkinan noise / concat dua nomor)
_MAX_PHONE_LEN = 15


# ─────────────────────────── HELPER ──────────────────────────────

def _normalize_unicode(text: str) -> str:
    """
    Normalisasi NFKD: ubah karakter styled Unicode ke ASCII.
    Contoh: 𝓢𝓲𝓵 → Sil, ａｂｃ → abc, ² → 2
    Juga hilangkan combining marks (Mn) setelah decompose.
    """
    try:
        nfkd = unicodedata.normalize("NFKD", text)
        return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    except Exception:
        return text


def _strip_emoji(text: str) -> str:
    """
    Buang emoji dan simbol setelah normalisasi NFKD.
    Urutan: normalize dulu → strip emoji → clean whitespace.
    """
    text = _normalize_unicode(text)
    cleaned = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("S") or cat == "Mn":
            cleaned.append(" ")
        else:
            cleaned.append(ch)
    return "".join(cleaned).strip()


def _normalize_phone(raw: str) -> str:
    """
    Ubah nomor HP ke format 628XXXXXXXXX (hanya nomor HP Indonesia mobile).

    Aturan:
      - 08xxx... (diawali 08)   → 628xxx...
      - +6281... / 6281...       → 6281...  (hapus + saja)
      - Prefix non-mobile (021, 031, 622, dll.) → kembalikan kosong
      - Panjang final valid: 11–15 digit
      - Lebih dari 15 digit → kemungkinan noise / dua nomor concat → kosong

    Contoh:
      08123456789   → 628123456789
      +6281234567   → 628123456789
      0812-3456-789 → 628123456789
      (021) 555-123 → ""  (bukan HP mobile)
      62227556487   → ""  (prefix 622, bukan mobile)
    """
    if not raw:
        return ""

    digits = _RE_DIGITS_ONLY.sub("", str(raw))
    if not digits:
        return ""

    # ── Normalisasi awalan ───────────────────────────────────────

    if digits.startswith("62"):
        rest = digits[2:]
        # Mobile Indonesia: harus diawali 8 setelah prefix 62
        if rest.startswith("8"):
            result = digits
        else:
            return ""   # bukan nomor mobile (021, 031, 022, dll.)
    elif digits.startswith("08"):
        result = "62" + digits[1:]   # 08xxx → 628xxx
    elif digits.startswith("8") and len(digits) >= 9:
        result = "62" + digits
    else:
        return ""   # tidak dikenali sebagai HP mobile Indonesia

    # ── Validasi panjang ────────────────────────────────────────
    if len(result) < _MIN_PHONE_LEN or len(result) > _MAX_PHONE_LEN:
        return ""

    return result


def _is_phone_like(value: str) -> bool:
    """True jika string tampak seperti nomor HP."""
    if not value:
        return False
    return bool(_RE_MOSTLY_DIGIT.match(str(value).strip()))


def _is_name_like(value: str) -> bool:
    """True jika string tampak seperti nama (ada huruf)."""
    if not value:
        return False
    return bool(_RE_HAS_ALPHA.search(str(value).strip()))


def _clean_name(raw: str) -> str:
    """
    Bersihkan dan validasi nama:
    1. Normalisasi unicode (NFKD → buang styled chars)
    2. Strip emoji
    3. Hapus karakter non-alfanumerik kecuali spasi, titik, tanda hubung, apostrof
    4. Filter placeholder / nama terlalu pendek
    """
    if not raw:
        return ""

    # Normalisasi unicode dulu (tangani 𝓢𝓲𝓵, ａｂｃ, dll.)
    s = _strip_emoji(str(raw))

    # Hapus karakter aneh, biarkan huruf, angka, spasi, -, ., '
    s = re.sub(r"[^\w\s\.\-\']", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()

    # Noise murni
    if _RE_NOISE_NAME.match(s) or len(s) < _MIN_NAME_LEN:
        return ""

    # Filter placeholder names (case-insensitive)
    if s.strip().lower() in _PLACEHOLDER_NAMES:
        return ""

    # Nama yang hanya angka setelah dibersihkan → bukan nama
    if re.match(r"^\d+$", s.strip()):
        return ""

    return s


# ─────────────────────────── FUNGSI UTAMA ───────────────────────

def sapu(nama_raw, hp_raw) -> dict:
    """
    Bersihkan satu baris data.

    Parameters
    ----------
    nama_raw : str | None  — isi kolom Nama dari sumber
    hp_raw   : str | None  — isi kolom HP dari sumber

    Returns
    -------
    dict dengan kunci:
        nama_bersih : str   — nama yang sudah dibersihkan
        hp_bersih   : str   — nomor HP format 628... (kosong jika non-mobile)
        swap_terjadi: bool  — True jika nama & HP ditukar
        valid       : bool  — True jika HP bersih valid (panjang 9–15 digit)
    """
    nama = str(nama_raw).strip() if nama_raw and str(nama_raw).strip() not in ("nan", "None", "") else ""
    hp   = str(hp_raw).strip()   if hp_raw   and str(hp_raw).strip()   not in ("nan", "None", "") else ""

    swap = False

    # ── Langkah 1: Deteksi swap ─────────────────────────────────
    nama_is_phone = _is_phone_like(nama)
    hp_is_name    = _is_name_like(hp) and not _is_phone_like(hp)

    if nama_is_phone and not nama == "" and hp_is_name:
        nama, hp = hp, nama
        swap = True
    elif nama_is_phone and not nama == "" and hp == "":
        hp   = nama
        nama = ""
        swap = True
    elif hp_is_name and hp != "" and nama == "":
        nama = hp
        hp   = ""
        swap = True

    # ── Langkah 2: Bersihkan nama ───────────────────────────────
    nama_bersih = _clean_name(nama)

    # ── Langkah 3: Format ulang nomor HP ────────────────────────
    # _normalize_phone mengembalikan "" untuk nomor non-mobile
    hp_bersih = _normalize_phone(hp)

    # Valid = HP bersih punya panjang cukup (sudah divalidasi di _normalize_phone)
    valid = len(hp_bersih) >= _MIN_PHONE_LEN

    return {
        "nama_bersih":  nama_bersih,
        "hp_bersih":    hp_bersih,
        "swap_terjadi": swap,
        "valid":        valid,
    }


def sapu_dataframe(df, kolom_nama: str, kolom_hp: str):
    """
    Terapkan sapu() ke seluruh DataFrame.

    Parameters
    ----------
    df         : pandas DataFrame
    kolom_nama : nama kolom Nama
    kolom_hp   : nama kolom HP

    Returns
    -------
    DataFrame dengan kolom tambahan: nama_bersih, hp_bersih, swap_terjadi, valid
    """
    import pandas as pd

    hasil = df.apply(
        lambda row: pd.Series(sapu(row.get(kolom_nama), row.get(kolom_hp))),
        axis=1,
    )
    return pd.concat([df, hasil], axis=1)


# ─────────────────────────── TEST CEPAT ─────────────────────────

if __name__ == "__main__":
    kasus_uji = [
        # (nama_raw, hp_raw, keterangan)
        ("Budi Santoso",          "08123456789",       "Normal"),
        ("08123456789",           "",                   "HP masuk kolom Nama"),
        ("628987654321",          "Siti Rahayu",        "HP & Nama tertukar"),
        ("😍😁🤲🏻",             "6281234567890",      "Emoji di Nama"),
        ("No Name",               "+62-812-3456-789",   "Placeholder name"),
        (".",                     "62987654321",        "Nama noise (titik)"),
        ("Masyaa Allah 😍😁",    "6281368220178",      "Nama + emoji"),
        ("Ronni Sudiarni",        "kellysabeth475@gmail.com", "Email di HP"),
        ("Si\U0001d4e2\U0001d4f2\U0001d4f5", "6281273744456", "Unicode styled (𝓢𝓲𝓵)"),
        ("Rohe Tama",             "62227556487",        "Nomor non-mobile (622)"),
        ("Test",                  "6281234567890",      "Placeholder 'Test'"),
        ("6281234",               "",                   "HP terlalu pendek"),
        ("62812345678901234",     "",                   "HP terlalu panjang"),
    ]

    print(f"{'Nama Raw':<32} {'HP Raw':<28} → {'Nama Bersih':<22} {'HP Bersih':<18} {'Swap':<6} {'Valid'}")
    print("─" * 120)
    for nama_r, hp_r, ket in kasus_uji:
        h = sapu(nama_r, hp_r)
        print(f"{nama_r:<32} {hp_r:<28} → {h['nama_bersih']:<22} {h['hp_bersih']:<18} {str(h['swap_terjadi']):<6} {h['valid']}  # {ket}")
