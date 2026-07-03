"""
main.py — Duplikat Engine CLI
==============================
Testing via terminal: masukkan nama + nomor, langsung dapat hasil.

Cara pakai:
  python main.py                        # mode interaktif (loop)
  python main.py --nama "Budi" --hp "08123456789"
  python main.py --csv data/baru.csv
  python main.py --csv data/baru.csv --out output/hasil.csv
"""

import os
import sys
import time
import argparse
import importlib.util as _ilu

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Import DuplikatEngine dari 05_predict.py ────────────────────
_spec = _ilu.spec_from_file_location("_predict", os.path.join(BASE_DIR, "05_predict.py"))
_mod  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
DuplikatEngine = _mod.DuplikatEngine

THRESHOLD_MERGE  = 0.95
THRESHOLD_INSERT = 0.60

# ── ANSI colors (dinonaktifkan otomatis jika bukan TTY) ──────────
_USE_COLOR = sys.stdout.isatty()

def _c(code, text):
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text

RED    = lambda t: _c("91", t)
GREEN  = lambda t: _c("92", t)
YELLOW = lambda t: _c("93", t)
CYAN   = lambda t: _c("96", t)
BOLD   = lambda t: _c("1",  t)
DIM    = lambda t: _c("2",  t)


# ── Tampilan hasil ───────────────────────────────────────────────

def cetak_hasil(hasil: dict, waktu_ms: int = 0):
    k = hasil["keputusan"]

    label = {
        "MERGE":  RED(   "● MERGE  — Duplikat, lakukan penggabungan"),
        "INSERT": GREEN( "● INSERT — Data baru, aman dimasukkan"),
        "REVIEW": YELLOW("● REVIEW — Zona abu-abu, cek manual"),
    }[k]

    print()
    print(BOLD("─" * 55))
    print(f"  {label}")
    print(BOLD("─" * 55))
    print(f"  Input bersih : {CYAN(hasil['nama_bersih'])} | {CYAN(hasil['hp_bersih'])}")
    if hasil.get("swap_terjadi"):
        print(f"  {YELLOW('⚠  Nama & HP ditukar otomatis')}")
    prob_str = f"{hasil['probabilitas']:.1%}"
    if hasil["probabilitas"] >= THRESHOLD_MERGE:
        prob_str = RED(prob_str)
    elif hasil["probabilitas"] >= THRESHOLD_INSERT:
        prob_str = YELLOW(prob_str)
    else:
        prob_str = GREEN(prob_str)
    print(f"  Probabilitas : {prob_str}", end="")
    if waktu_ms:
        print(f"  {DIM(f'({waktu_ms} ms)')}", end="")
    print()

    kandidat = hasil.get("kandidat") or []
    if kandidat:
        print()
        print(DIM("  Top Kandidat FAISS:"))
        print(DIM(f"  {'#':<4} {'Nama':<30} {'No. HP':<17} {'Sim':>5}  {'Prob':>6}"))
        print(DIM("  " + "─" * 68))
        for k_ in kandidat:
            prob_k = f"{k_['probabilitas']:.0%}"
            sim_k  = f"{k_['cos_sim']:.2f}"
            if k_["probabilitas"] >= THRESHOLD_MERGE:
                prob_k = RED(prob_k)
            elif k_["probabilitas"] >= THRESHOLD_INSERT:
                prob_k = YELLOW(prob_k)
            else:
                prob_k = GREEN(prob_k)
            print(f"  #{k_['rank']:<3} {k_['nama_kandidat']:<30} {k_['hp_kandidat']:<17} {sim_k:>5}  {prob_k:>6}")

    if hasil.get("best_match") and hasil["keputusan"] != "INSERT":
        bm = hasil["best_match"]
        print()
        print(f"  Best match : {BOLD(bm['nama_kandidat'])} ({bm['hp_kandidat']})")

    print()


# ── Mode interaktif ──────────────────────────────────────────────

def mode_interaktif(engine: DuplikatEngine):
    print()
    print(BOLD("╔══════════════════════════════════════════════╗"))
    print(BOLD("║   DUPLIKAT ENGINE — CLI INTERAKTIF           ║"))
    print(BOLD("║   Model dimuat sekali. Ketik 'exit' keluar.  ║"))
    print(BOLD("╚══════════════════════════════════════════════╝"))
    print()
    print(DIM("  Masukkan nama dan nomor HP untuk dicek."))
    print(DIM("  Kosongkan salah satu jika tidak ada."))
    print()

    while True:
        try:
            nama = input(BOLD("Nama  : ")).strip()
            if nama.lower() in ("exit", "quit", "q", "keluar", ""):
                if nama.lower() in ("exit", "quit", "q", "keluar"):
                    print("Sampai jumpa!")
                    break
            hp = input(BOLD("HP    : ")).strip()
            if hp.lower() in ("exit", "quit", "q", "keluar"):
                print("Sampai jumpa!")
                break

            if not nama and not hp:
                print(YELLOW("  ⚠  Isi minimal salah satu: Nama atau HP.\n"))
                continue

            t0 = time.perf_counter()
            hasil = engine.prediksi(nama, hp)
            ms = round((time.perf_counter() - t0) * 1000)
            cetak_hasil(hasil, waktu_ms=ms)

        except (KeyboardInterrupt, EOFError):
            print("\nKeluar.")
            break


# ── Mode batch CSV ───────────────────────────────────────────────

def mode_csv(engine: DuplikatEngine, csv_path: str, out_path: str):
    import pandas as pd

    if not os.path.exists(csv_path):
        print(RED(f"[ERROR] File tidak ditemukan: {csv_path}"))
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"Memproses {len(df)} baris dari {csv_path}...")

    t0 = time.perf_counter()
    df_hasil = engine.prediksi_batch(df)
    ms = round((time.perf_counter() - t0) * 1000)

    n_insert = (df_hasil["keputusan"] == "INSERT").sum()
    n_merge  = (df_hasil["keputusan"] == "MERGE").sum()
    n_review = (df_hasil["keputusan"] == "REVIEW").sum()

    print()
    print(BOLD("─" * 40))
    print(BOLD("  RINGKASAN"))
    print(BOLD("─" * 40))
    print(f"  {GREEN('● INSERT')}  : {n_insert}")
    print(f"  {RED(  '● MERGE ')}  : {n_merge}")
    print(f"  {YELLOW('● REVIEW')}  : {n_review}")
    print(f"  Total     : {len(df_hasil)}")
    print(f"  Waktu     : {ms} ms")
    print()

    if not out_path:
        out_path = os.path.join(BASE_DIR, "output", "hasil_prediksi.csv")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_hasil.to_csv(out_path, index=False)
    print(f"Hasil disimpan ke: {CYAN(out_path)}")
    print()
    print(df_hasil.to_string(index=False))


# ── Entry point ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Duplikat Engine — CLI Testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python main.py
  python main.py --nama "Budi Santoso" --hp "08123456789"
  python main.py --csv data/baru.csv
  python main.py --csv data/baru.csv --out output/hasil.csv
        """,
    )
    parser.add_argument("--nama", default="", help="Nama untuk dicek (satu query)")
    parser.add_argument("--hp",   default="", help="Nomor HP untuk dicek")
    parser.add_argument("--csv",  default="", help="Path CSV dengan kolom 'nama' dan 'hp'")
    parser.add_argument("--out",  default="", help="Simpan hasil ke file CSV (untuk --csv)")
    args = parser.parse_args()

    engine = DuplikatEngine()
    engine.load()

    if args.csv:
        mode_csv(engine, args.csv, args.out)
    elif args.nama or args.hp:
        t0    = time.perf_counter()
        hasil = engine.prediksi(args.nama, args.hp)
        ms    = round((time.perf_counter() - t0) * 1000)
        cetak_hasil(hasil, waktu_ms=ms)
    else:
        mode_interaktif(engine)


if __name__ == "__main__":
    main()
