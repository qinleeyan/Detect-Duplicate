"""
main.py — Duplikat Engine: Web App + REST API
=============================================
Jalankan sekali, melayani UI testing + API tanpa reload model.

  python main.py              # port 5000 (default)
  PORT=8080 python main.py    # override via env

Endpoint:
  GET  /                   → UI testing (form nama + no. telp)
  GET  /status             → JSON health check
  POST /prediksi           → JSON { nama, hp }
  POST /prediksi/batch     → JSON [{ nama, hp }, ...]
"""

import os
import sys
import time
import threading
import importlib.util as _ilu

from flask import Flask, request, jsonify, render_template_string

# ── Import DuplikatEngine dari 05_predict.py ────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_spec = _ilu.spec_from_file_location("_predict", os.path.join(BASE_DIR, "05_predict.py"))
_mod  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
DuplikatEngine = _mod.DuplikatEngine

# ── App + Engine ─────────────────────────────────────────────────
app    = Flask(__name__)
engine = DuplikatEngine()
_lock  = threading.Lock()

# ── HTML Template ────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Duplikat Engine — MEC</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: #0f1117;
      color: #e2e8f0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 40px 16px 80px;
    }

    /* ── Header ── */
    .header {
      text-align: center;
      margin-bottom: 40px;
    }
    .header h1 {
      font-size: 1.9rem;
      font-weight: 700;
      letter-spacing: -0.5px;
      color: #f1f5f9;
    }
    .header p {
      margin-top: 6px;
      font-size: 0.9rem;
      color: #64748b;
    }
    .badge {
      display: inline-block;
      margin-top: 10px;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      background: #1e293b;
      color: #38bdf8;
      border: 1px solid #0ea5e9;
    }

    /* ── Card ── */
    .card {
      width: 100%;
      max-width: 560px;
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 16px;
      padding: 32px;
      box-shadow: 0 4px 32px rgba(0,0,0,.4);
    }

    /* ── Form ── */
    label {
      display: block;
      font-size: 0.8rem;
      font-weight: 600;
      color: #94a3b8;
      letter-spacing: .5px;
      text-transform: uppercase;
      margin-bottom: 6px;
    }
    input[type=text] {
      width: 100%;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid #334155;
      background: #0f1117;
      color: #f1f5f9;
      font-size: 1rem;
      outline: none;
      transition: border-color .2s;
      margin-bottom: 18px;
    }
    input[type=text]:focus { border-color: #38bdf8; }
    input[type=text]::placeholder { color: #475569; }

    button[type=submit] {
      width: 100%;
      padding: 13px;
      border: none;
      border-radius: 10px;
      background: linear-gradient(135deg, #0ea5e9, #6366f1);
      color: #fff;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      transition: opacity .2s, transform .1s;
      letter-spacing: .3px;
    }
    button[type=submit]:hover  { opacity: .88; }
    button[type=submit]:active { transform: scale(.98); }
    button[type=submit]:disabled { opacity: .5; cursor: wait; }

    /* ── Result box ── */
    #result { margin-top: 28px; display: none; }

    .verdict {
      border-radius: 12px;
      padding: 20px 24px;
      margin-bottom: 18px;
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .verdict-MERGE  { background: rgba(239,68,68,.12);  border: 1px solid #ef4444; }
    .verdict-INSERT { background: rgba(34,197,94,.12);  border: 1px solid #22c55e; }
    .verdict-REVIEW { background: rgba(234,179,8,.12);  border: 1px solid #eab308; }

    .verdict-icon { font-size: 2rem; line-height: 1; }
    .verdict-text h2 { font-size: 1.2rem; font-weight: 700; }
    .verdict-MERGE  .verdict-text h2 { color: #f87171; }
    .verdict-INSERT .verdict-text h2 { color: #4ade80; }
    .verdict-REVIEW .verdict-text h2 { color: #facc15; }

    .verdict-text p {
      font-size: 0.82rem;
      color: #94a3b8;
      margin-top: 4px;
    }

    .meta-row {
      display: flex;
      justify-content: space-between;
      font-size: 0.82rem;
      color: #64748b;
      margin-bottom: 18px;
    }
    .meta-row span b { color: #cbd5e1; }

    /* ── Candidate table ── */
    .cand-label {
      font-size: 0.78rem;
      font-weight: 600;
      color: #64748b;
      text-transform: uppercase;
      letter-spacing: .5px;
      margin-bottom: 10px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
    }
    th {
      text-align: left;
      padding: 6px 8px;
      color: #475569;
      font-weight: 600;
      border-bottom: 1px solid #334155;
    }
    td {
      padding: 8px 8px;
      color: #cbd5e1;
      border-bottom: 1px solid #1e293b;
      vertical-align: middle;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: rgba(255,255,255,.02); }

    .sim-bar-wrap { width: 60px; }
    .sim-bar {
      height: 4px;
      border-radius: 2px;
      background: #334155;
      overflow: hidden;
    }
    .sim-bar-fill { height: 100%; background: #38bdf8; border-radius: 2px; }

    .prob-high { color: #f87171; font-weight: 700; }
    .prob-med  { color: #facc15; font-weight: 700; }
    .prob-low  { color: #4ade80; }

    /* ── Error ── */
    .error-box {
      background: rgba(239,68,68,.1);
      border: 1px solid #ef4444;
      border-radius: 10px;
      padding: 14px 18px;
      color: #f87171;
      font-size: 0.9rem;
    }

    /* ── Spinner ── */
    .spinner {
      display: inline-block;
      width: 18px; height: 18px;
      border: 2px solid #334155;
      border-top-color: #38bdf8;
      border-radius: 50%;
      animation: spin .7s linear infinite;
      vertical-align: middle;
      margin-right: 8px;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* ── Status dot ── */
    .status-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.78rem;
      color: #475569;
      margin-bottom: 24px;
    }
    .dot { width: 7px; height: 7px; border-radius: 50%; }
    .dot-green { background: #22c55e; box-shadow: 0 0 5px #22c55e; }
    .dot-gray  { background: #475569; }
  </style>
</head>
<body>
  <div class="header">
    <h1>🔍 Duplikat Engine</h1>
    <p>Sistem deteksi leads duplikat — MEC</p>
    <span class="badge">MiniLM + FAISS + XGBoost</span>
  </div>

  <div class="card">
    <div class="status-row">
      <div class="dot" id="statusDot" style="background:#475569"></div>
      <span id="statusText">Memeriksa status server…</span>
    </div>

    <form id="form" autocomplete="off">
      <label for="nama">Nama Pasien</label>
      <input type="text" id="nama" name="nama" placeholder="contoh: Budi Santoso" autocomplete="off"/>

      <label for="hp">Nomor Telepon / HP</label>
      <input type="text" id="hp" name="hp" placeholder="contoh: 08123456789 atau 62812…" autocomplete="off"/>

      <button type="submit" id="btn">Cek Duplikat</button>
    </form>

    <div id="result"></div>
  </div>

  <script>
    // ── Status check ─────────────────────────────────────────────
    async function checkStatus() {
      try {
        const r = await fetch('/status');
        const d = await r.json();
        const dot  = document.getElementById('statusDot');
        const txt  = document.getElementById('statusText');
        if (d.status === 'ok') {
          dot.className = 'dot dot-green';
          txt.textContent = `Model siap — ${d.faiss_vectors.toLocaleString()} vektor FAISS dimuat`;
        } else {
          dot.className = 'dot dot-gray';
          txt.textContent = 'Model belum siap';
        }
      } catch {
        document.getElementById('statusText').textContent = 'Tidak bisa terhubung ke server';
      }
    }
    checkStatus();

    // ── Form submit ───────────────────────────────────────────────
    document.getElementById('form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const nama = document.getElementById('nama').value.trim();
      const hp   = document.getElementById('hp').value.trim();
      if (!nama && !hp) {
        showResult('<div class="error-box">Isi minimal salah satu: Nama atau Nomor HP.</div>');
        return;
      }

      const btn = document.getElementById('btn');
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner"></span>Menganalisis…';
      showResult('');

      try {
        const res = await fetch('/prediksi', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ nama, hp }),
        });
        const data = await res.json();
        if (!res.ok) {
          showResult(`<div class="error-box">${data.error || 'Terjadi kesalahan server.'}</div>`);
          return;
        }
        renderResult(data);
      } catch (err) {
        showResult(`<div class="error-box">Gagal menghubungi server: ${err.message}</div>`);
      } finally {
        btn.disabled = false;
        btn.textContent = 'Cek Duplikat';
      }
    });

    function showResult(html) {
      const el = document.getElementById('result');
      el.style.display = html ? 'block' : 'none';
      el.innerHTML = html;
    }

    function pct(v) { return Math.round(v * 100) + '%'; }
    function probClass(v) {
      if (v >= 0.95) return 'prob-high';
      if (v >= 0.60) return 'prob-med';
      return 'prob-low';
    }

    function renderResult(d) {
      const icons   = { MERGE: '🔴', INSERT: '🟢', REVIEW: '🟡' };
      const labels  = {
        MERGE:  'Duplikat — Lakukan Merge',
        INSERT: 'Data Baru — Masukkan ke Database',
        REVIEW: 'Zona Abu-abu — Review Manual',
      };
      const descs = {
        MERGE:  'Lead ini kemungkinan besar sudah ada di database.',
        INSERT: 'Lead ini tampak baru, aman untuk dimasukkan.',
        REVIEW: 'Ada kemiripan namun tidak cukup kuat. Perlu dicek manual.',
      };

      const rows = (d.kandidat || []).map((k, i) => {
        const simPct = Math.round(k.cos_sim * 100);
        return `
          <tr>
            <td><b>#${k.rank}</b></td>
            <td>${escHtml(k.nama_kandidat)}</td>
            <td style="color:#94a3b8">${escHtml(k.hp_kandidat)}</td>
            <td class="sim-bar-wrap">
              <div style="font-size:.78rem;color:#64748b;margin-bottom:3px">${simPct}%</div>
              <div class="sim-bar"><div class="sim-bar-fill" style="width:${simPct}%"></div></div>
            </td>
            <td class="${probClass(k.probabilitas)}">${pct(k.probabilitas)}</td>
          </tr>`;
      }).join('');

      const bm = d.best_match && d.keputusan !== 'INSERT'
        ? `<div style="font-size:.82rem;color:#94a3b8;margin-bottom:18px">
             Best match: <b style="color:#cbd5e1">${escHtml(d.best_match.nama_kandidat)}</b>
             — ${escHtml(d.best_match.hp_kandidat)}
           </div>` : '';

      showResult(`
        <div class="verdict verdict-${d.keputusan}">
          <div class="verdict-icon">${icons[d.keputusan]}</div>
          <div class="verdict-text">
            <h2>${labels[d.keputusan]}</h2>
            <p>${descs[d.keputusan]}</p>
          </div>
        </div>

        <div class="meta-row">
          <span>Input bersih: <b>${escHtml(d.nama_bersih)} — ${escHtml(d.hp_bersih)}</b></span>
          <span>Prob: <b>${pct(d.probabilitas)}</b> · ${d.waktu_ms}ms</span>
        </div>

        ${bm}

        <div class="cand-label">Top Kandidat FAISS</div>
        <table>
          <thead>
            <tr>
              <th>#</th><th>Nama</th><th>No. HP</th><th>Kemiripan</th><th>Prob</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `);
    }

    function escHtml(str) {
      if (!str) return '—';
      return String(str)
        .replace(/&/g,'&amp;').replace(/</g,'&lt;')
        .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    }
  </script>
</body>
</html>"""


# ── Routes ───────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/status")
def status():
    return jsonify({
        "status"       : "ok",
        "model_loaded" : engine._loaded,
        "faiss_vectors": int(engine.faiss_index.ntotal) if engine._loaded else 0,
        "encoder"      : getattr(engine, "_encoder_mode", "belum dimuat"),
    })


@app.route("/prediksi", methods=["POST"])
def prediksi_satu():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Body harus JSON dengan field 'nama' dan/atau 'hp'"}), 400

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
    import pandas as pd

    data = request.get_json(silent=True)
    if not isinstance(data, list) or not data:
        return jsonify({"error": "Body harus JSON array: [{nama, hp}, ...]"}), 400
    if len(data) > 500:
        return jsonify({"error": "Maksimum 500 lead per request"}), 400

    df_input = pd.DataFrame(data)
    if "nama" not in df_input.columns or "hp" not in df_input.columns:
        return jsonify({"error": "Setiap item harus punya field 'nama' dan 'hp'"}), 400

    t0 = time.perf_counter()
    with _lock:
        df_hasil = engine.prediksi_batch(df_input)
    waktu_ms = round((time.perf_counter() - t0) * 1000)

    return jsonify({
        "total"    : len(df_hasil),
        "INSERT"   : int((df_hasil["keputusan"] == "INSERT").sum()),
        "MERGE"    : int((df_hasil["keputusan"] == "MERGE").sum()),
        "REVIEW"   : int((df_hasil["keputusan"] == "REVIEW").sum()),
        "waktu_ms" : waktu_ms,
        "hasil"    : df_hasil.to_dict(orient="records"),
    })


# ── Entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", 5000))

    print("=" * 55)
    print("  DUPLIKAT ENGINE — WEB APP + API")
    print("=" * 55)

    # Muat semua model sebelum server start
    engine.load()

    print(f"\n  UI Testing : http://localhost:{PORT}/")
    print(f"  API        : POST http://localhost:{PORT}/prediksi")
    print(f"  Status     : GET  http://localhost:{PORT}/status")
    print(f"\n  Ctrl+C untuk matikan.\n")

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        use_reloader=False,   # jangan reload — nanti model di-load ulang
    )
