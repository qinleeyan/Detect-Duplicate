"""
Langkah 7 — Server Daemon: REST API Duplikat Engine
=====================================================
Model dimuat SEKALI saat server start, lalu melayani request
berkali-kali tanpa reload. Cocok untuk integrasi CRM / webhook.

Cara pakai:
  python 07_server.py                  # default port 5000
  python 07_server.py --port 8080

Endpoint:
  POST /prediksi           — cek satu lead
  POST /prediksi/batch     — cek banyak lead (JSON array)
  GET  /status             — cek server hidup + jumlah vektor

Contoh curl:
  curl -s -X POST http://localhost:5000/prediksi \\
       -H "Content-Type: application/json" \\
       -d '{"nama": "Budi Santoso", "hp": "08123456789"}' | python3 -m json.tool
"""

import os
import sys
import json
import time
import argparse
import threading

# ─── Tambahkan folder duplikat_counter ke path ───────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from flask import Flask, request, jsonify

# Import DuplikatEngine dari file bernama angka (tidak bisa import biasa)
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("_predict", os.path.join(BASE_DIR, "05_predict.py"))
_mod  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
DuplikatEngine = _mod.DuplikatEngine


# ─────────────────────── INISIALISASI ────────────────────────────

app    = Flask(__name__)
engine = DuplikatEngine()
_lock  = threading.Lock()   # thread-safe untuk request paralel


# ─────────────────────── ENDPOINT ────────────────────────────────

@app.route("/status", methods=["GET"])
def status():
    """Cek server hidup dan info model."""
    return jsonify({
        "status": "ok",
        "model_loaded": engine._loaded,
        "faiss_vectors": int(engine.faiss_index.ntotal) if engine._loaded else 0,
        "encoder": getattr(engine, "_encoder_mode", "belum dimuat"),
    })


@app.route("/prediksi", methods=["POST"])
def prediksi_satu():
    """
    Cek satu lead.

    Body JSON:
      { "nama": "Budi Santoso", "hp": "08123456789" }

    Response:
      {
        "keputusan"    : "MERGE" | "INSERT" | "REVIEW",
        "probabilitas" : 0.999,
        "nama_bersih"  : "Budi Santoso",
        "hp_bersih"    : "628123456789",
        "waktu_ms"     : 42,
        "kandidat"     : [...]
      }
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Body harus JSON dengan field 'nama' dan 'hp'"}), 400

    nama = str(data.get("nama", "")).strip()
    hp   = str(data.get("hp",   "")).strip()

    if not nama and not hp:
        return jsonify({"error": "Minimal satu field 'nama' atau 'hp' harus diisi"}), 400

    t0 = time.perf_counter()
    with _lock:
        hasil = engine.prediksi(nama, hp)
    waktu_ms = round((time.perf_counter() - t0) * 1000)

    return jsonify({**hasil, "waktu_ms": waktu_ms})


@app.route("/prediksi/batch", methods=["POST"])
def prediksi_batch():
    """
    Cek banyak lead sekaligus.

    Body JSON:
      [
        {"nama": "Budi",  "hp": "08111"},
        {"nama": "Santi", "hp": "08222"},
        ...
      ]

    Response:
      {
        "total"      : 2,
        "INSERT"     : 1,
        "MERGE"      : 1,
        "REVIEW"     : 0,
        "waktu_ms"   : 120,
        "hasil"      : [...]
      }
    """
    data = request.get_json(silent=True)
    if not isinstance(data, list) or not data:
        return jsonify({"error": "Body harus JSON array: [{nama, hp}, ...]"}), 400

    if len(data) > 500:
        return jsonify({"error": "Maksimum 500 lead per request"}), 400

    import pandas as pd

    df_input = pd.DataFrame(data)
    if "nama" not in df_input.columns or "hp" not in df_input.columns:
        return jsonify({"error": "Setiap item harus punya field 'nama' dan 'hp'"}), 400

    t0 = time.perf_counter()
    with _lock:
        df_hasil = engine.prediksi_batch(df_input)
    waktu_ms = round((time.perf_counter() - t0) * 1000)

    records = df_hasil.to_dict(orient="records")
    return jsonify({
        "total"    : len(records),
        "INSERT"   : int((df_hasil["keputusan"] == "INSERT").sum()),
        "MERGE"    : int((df_hasil["keputusan"] == "MERGE").sum()),
        "REVIEW"   : int((df_hasil["keputusan"] == "REVIEW").sum()),
        "waktu_ms" : waktu_ms,
        "hasil"    : records,
    })


# ─────────────────────── ENTRY POINT ─────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Duplikat Engine — REST API Server")
    parser.add_argument("--port",  type=int, default=5000,
                        help="Port server (default: 5000)")
    parser.add_argument("--host",  default="0.0.0.0",
                        help="Host binding (default: 0.0.0.0)")
    parser.add_argument("--debug", action="store_true",
                        help="Flask debug mode (jangan pakai di produksi)")
    args = parser.parse_args()

    # Muat model sebelum server mulai (bukan saat request pertama)
    print("=" * 55)
    print("  DUPLIKAT ENGINE — SERVER DAEMON")
    print("=" * 55)
    engine.load()
    print(f"\n  Server siap di http://{args.host}:{args.port}")
    print(f"  Endpoint:")
    print(f"    GET  /status")
    print(f"    POST /prediksi")
    print(f"    POST /prediksi/batch")
    print(f"\n  Ctrl+C untuk matikan server.\n")

    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
