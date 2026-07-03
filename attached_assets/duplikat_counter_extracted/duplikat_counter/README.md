# Duplikat Counter — Sistem Deteksi Leads Duplikat

Sistem 4-lapis untuk mendeteksi leads duplikat dari data mentah webhook, dibangun dari data nyata MEC.

---

## Arsitektur

```
Data Mentah (webhook)
        │
        ▼
┌─────────────────────┐
│  1. Tukang Sapu     │  Rule-based Regex
│     (01_tukang_sapu)│  • Swap Nama ↔ HP jika tertukar
│                     │  • Format nomor → 628...
└────────┬────────────┘
         │ data bersih
         ▼
┌─────────────────────┐
│  2. MiniLM ONNX     │  Unsupervised / Pre-trained
│     (Penerjemah)    │  • Teks → vektor 384 dimensi
│                     │  • Format ONNX: 3x lebih ringan
└────────┬────────────┘
         │ vektor float32
         ▼
┌─────────────────────┐
│  3. FAISS HNSW      │  Vector Database
│     (Mesin Pencari) │  • Cari Top-5 kandidat terdekat
│                     │  • < 1ms untuk 500k+ entri
└────────┬────────────┘
         │ distance score + kandidat
         ▼
┌─────────────────────┐
│  4. XGBoost hist    │  Supervised Learning
│     (Sang Eksekutor)│  • Nilai probabilitas duplikat
│                     │  • prob > 95% → MERGE
│                     │  • prob < 60% → INSERT
│                     │  • antara keduanya → REVIEW
└─────────────────────┘
```

---

## Struktur Folder

```
duplikat_counter/
├── 01_tukang_sapu.py          ← Regex pembersih data
├── 02_extract_dan_bersihkan.py← Ekstrak + bersihkan 6 file Excel
├── 03_buat_pasangan.py        ← Buat dataset training XGBoost
├── 04_train_pipeline.py       ← Training MiniLM + FAISS + XGBoost
├── 05_predict.py              ← Inferensi data baru
├── jalankan_semua.py          ← Script all-in-one
├── requirements.txt           ← Daftar package Python
├── data/
│   ├── master_bersih.csv      ← Data gabungan semua Excel (setelah bersih)
│   └── dataset_pasangan.csv   ← Dataset training XGBoost (Label 0/1)
├── models/
│   ├── minilm.onnx            ← Model embedding (ONNX, ~90MB)
│   ├── tokenizer/             ← Tokenizer untuk ONNX
│   ├── faiss_hnsw.index       ← FAISS index (bisa 500k+ entri)
│   ├── xgboost_duplikat.json  ← Model XGBoost tertraining
│   ├── master_ids.csv         ← Mapping FAISS ID → data asli
│   ├── metadata.json          ← Info fitur & path model
│   └── laporan_training.txt   ← Accuracy, F1, AUC
└── output/
    └── hasil_prediksi.csv     ← Output prediksi batch
```

---

## Cara Menjalankan

### Pertama kali (training lengkap):
```bash
cd duplikat_counter
python jalankan_semua.py
```

### Prediksi satu data baru:
```bash
python 05_predict.py --nama "Budi Santoso" --hp "08123456789"
```

### Prediksi batch dari CSV:
```bash
# CSV harus punya kolom: nama, hp
python 05_predict.py --csv data/data_baru.csv --out output/hasil.csv
```

### Jalankan per step:
```bash
python 01_tukang_sapu.py          # Test regex (tanpa training)
python 02_extract_dan_bersihkan.py # Ekstrak Excel → master_bersih.csv
python 03_buat_pasangan.py         # Buat dataset_pasangan.csv
python 04_train_pipeline.py        # Training semua model
```

---

## Komponen Detail

### 1. Tukang Sapu (Regex)
Tidak butuh training. Rule sederhana:
- Nomor di kolom Nama → pindahkan ke HP
- Huruf di kolom HP → pindahkan ke Nama
- Format ulang: `0812...` → `62812...`, `+62...` → `62...`
- Buang emoji, karakter aneh, simbol

### 2. MiniLM ONNX
- Model: `paraphrase-multilingual-MiniLM-L12-v2` (mendukung Bahasa Indonesia)
- Pre-trained dari HuggingFace, tidak butuh training ulang
- Export ke ONNX pakai `optimum` → inferensi ~3x lebih cepat dari PyTorch
- Output: vektor 384 dimensi, dinormalisasi L2

### 3. FAISS HNSW
- Algoritma: Hierarchical Navigable Small World
- `M=32`: koneksi per node (akurasi vs kecepatan)
- `efConstruction=200`: kualitas index saat build
- Tidak perlu training ulang — cukup **tambahkan data baru** ke index
- Kecepatan: < 1ms per query untuk 500k+ entri

### 4. XGBoost
- `tree_method=hist`: 3-5x lebih cepat dari `exact`
- Butuh training dari dataset pasangan (Label 1=duplikat, 0=baru)
- **Fitur yang digunakan:**
  - `skor_nama`: kesamaan teks nama (SequenceMatcher)
  - `skor_hp`: kesamaan digit HP (8 digit terakhir)
  - `hp_identik`: apakah HP persis sama (0/1)
  - `faiss_cos_sim`: cosine similarity dari FAISS
  - `faiss_rank_b_dari_a`: ranking kandidat di Top-5 FAISS
  - + fitur turunan (max, min, rata-rata skor)
- **Threshold keputusan:**
  - `prob ≥ 0.95` → **MERGE** (duplikat pasti)
  - `prob < 0.60` → **INSERT** (data baru pasti)
  - `0.60 ≤ prob < 0.95` → **REVIEW** (cek manual)

---

## Sumber Data Training

| File Excel | Sheet | Kolom Nama | Kolom HP |
|---|---|---|---|
| Laporan Kasir x Leads | MEC LEADS DM 2024 | Name | Phone |
| Laporan Kasir x Leads | MEC LEADS EVENT 2025 | Name | Phone |
| Leads New | Master Data (Form) | Name | Phone |
| Leads New | CEKAT (WA) | Name | Phone |
| Leads Event | Master Leads Event | Name | Phone |
| VIA Appointment Form | Sheet utama | Full Name | Phone Number |

---

## Menambah Data ke FAISS (Production)

Saat ada data baru masuk ke database utama (500k+ entri), tidak perlu training ulang XGBoost. Cukup tambahkan vektor baru ke FAISS:

```python
import faiss, numpy as np
from sentence_transformers import SentenceTransformer

# Load index yang sudah ada
index = faiss.read_index("models/faiss_hnsw.index")

# Encode data baru
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
emb_baru = model.encode(["Nama Baru | 628123456"], convert_to_numpy=True).astype(np.float32)
faiss.normalize_L2(emb_baru)

# Tambahkan ke index
index.add(emb_baru)

# Simpan kembali
faiss.write_index(index, "models/faiss_hnsw.index")
```
