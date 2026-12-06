# Chatbot Pedoman Akademik UKWMS (RAG)

Streamlit + LangChain + **Qdrant Cloud** + Google Gemini. Menjawab pertanyaan dari **8 dokumen PDF**
pedoman/peraturan akademik UKWMS 2026/2027.

## Arsitektur

```
data/*.pdf ──ingest.py──► pdf_loader (teks+tabel+chunk) ► embedding ► Qdrant Cloud  (SATU-SATUNYA Vector DB)
                                                                           │
pertanyaan ► retrieval.py: vektor Qdrant + BM25 (atas chunk dari Qdrant) + RRF ┘► llm.py (Gemini) ► jawaban + sumber
```

- PDF **hanya** dibaca oleh `ingest.py`. Saat pengguna bertanya, chatbot tidak membuka PDF/JSON;
  `app.py`, `retrieval.py`, `llm.py`, dan `vectorstore.py` tidak mengimpor `pdf_loader`.
- Tidak ada ChromaDB dan tidak ada file JSON sebagai sumber pengetahuan.
- Status index (lengkap / belum selesai / model berbeda) dibaca dari Qdrant sendiri, jadi app
  dapat di-deploy tanpa folder `data/` dan tanpa file status lokal.

```
├── app.py            # UI Streamlit (chat, sumber, status Qdrant, panel bukti retrieval)
├── llm.py            # Rantai RAG: prompt -> Gemini
├── retrieval.py      # Hybrid search (vektor Qdrant + BM25 + RRF), deteksi prodi, jejak retrieval
├── ingest.py         # PDF -> chunk -> embedding -> Qdrant (reset, lanjutkan, verifikasi)
├── pdf_loader.py     # Ekstraksi PDF (PyMuPDF): teks, tabel, heading, normalisasi simbol, chunking
├── vectorstore.py    # Klien Qdrant, embedding, status index
├── verify_qdrant.py  # Demonstrasi/bukti penggunaan Vector Database
├── config.py         # Pengaturan + registry program studi (dipetakan dari nama file PDF)
├── compare_rag.py    # Perbandingan cepat BM25 vs Vector vs Hybrid (kumpulan pertanyaan baku)
├── uji_lengkap.py    # Pengujian lengkap untuk laporan (retrieval, jawaban, halusinasi, etika, bias)
├── evaluasi/         # dataset berlabel, metrik, pembuat laporan (dipakai uji_lengkap.py)
├── tests/            # test_pdf_loader.py, test_retrieval_modes.py, test_evaluasi.py
├── data/             # <-- 8 file PDF
└── .env / .env.example
```

## Instalasi

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # embedding lokal mengunduh torch (besar); lihat catatan di requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env   (lewati bila .env sudah ada)
```

## Konfigurasi (`.env`)

| Variabel | Keterangan |
|---|---|
| `GOOGLE_API_KEY` atau `LLM_API_KEY` | API key Gemini (salah satu cukup) |
| `QDRANT_URL`, `QDRANT_API_KEY` | URL cluster & API key dari Qdrant Cloud |
| `LLM_MODEL` | Model chat (default `gemini-3.5-flash-lite`) |
| `EMBEDDING_PROVIDER` | `local` (sentence-transformers, tanpa kuota) atau `api` (Gemini) |
| `EMBEDDING_MODEL` / `LOCAL_EMBEDDING_MODEL` | Model embedding sesuai provider |
| `QDRANT_COLLECTION` | Nama koleksi (default `ukwms_akademik`) |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Default 700/100 (local), 1200/150 (api) |
| `RETRIEVAL_K` | Potongan konteks ke LLM (default 6) |

Jangan commit `.env` (sudah ada di `.gitignore`). Mengganti provider/model embedding mengubah dimensi
vektor, jadi jalankan `python ingest.py --force`.

## Ingestion

```bash
python ingest.py --dry-run   # ekstrak PDF & lihat statistik/contoh chunk (tanpa API/Qdrant); beberapa menit
python ingest.py             # simpan ke Qdrant (lewati bila sudah lengkap; lanjutkan otomatis bila terputus)
python ingest.py --status    # bandingkan PDF di data/ dengan isi Qdrant
python ingest.py --force     # hapus koleksi & bangun ulang
python ingest.py --reset-only
```

Urutan aman: PDF diekstrak dan embedding diuji **sebelum** koleksi lama dihapus. Koleksi lama berisi
vektor hasil JSON akan dihapus otomatis pada ingest pertama dari PDF. Hentikan Streamlit saat ingest.

Ekstraksi: tabel (kurikulum, daftar dosen, tabel nilai) dijadikan baris utuh, mis.
`KODE: INF105; MATAKULIAH: Pengantar Pemrograman; SKS: 3`; simbol font (`≥`, `<`, `∑`) dinormalisasi;
nomor halaman & daftar isi dibuang; setiap chunk membawa header `[prodi | TA | Bagian: ... | hlm. N]`
dan metadata (`source_file`, `prodi_key`, `section`, `halaman`, `page_start`, `doc_type`, `chunk_id`).
`--dry-run` melaporkan coverage kata per file. PDF hasil scan (tanpa text layer) ditolak dengan pesan jelas.

## Menjalankan & membuktikan penggunaan Qdrant

```bash
streamlit run app.py          # http://localhost:8501
python verify_qdrant.py       # detail koleksi, jumlah vektor per PDF, skor vektor/BM25/RRF,
                              # dan bukti 0 file .pdf/.json dibuka saat retrieval
python verify_qdrant.py "berapa sks skripsi" --k 5
python tests/test_pdf_loader.py
```

Di aplikasi: centang **"Tampilkan bukti retrieval (Qdrant)"** di sidebar untuk melihat skor cosine dari
Qdrant, peringkat BM25, dan skor gabungan tiap potongan konteks; sidebar juga menampilkan host (disamarkan),
dimensi vektor, jarak, dan jumlah vektor per dokumen yang dibaca langsung dari Qdrant.

## Pengujian lengkap untuk laporan (`uji_lengkap.py`)

Membandingkan RAG tanpa embedding (BM25), dengan embedding (vector Qdrant), dan hybrid memakai
104 pertanyaan berlabel (`evaluasi/dataset.py`). Kunci jawaban diambil dari isi PDF, lengkap dengan pasal dan halaman.

```bash
python uji_lengkap.py --cek-dataset     # 1) pastikan semua kunci relevansi menemukan chunk di Qdrant
python uji_lengkap.py --tanpa-llm       # 2) retrieval + bias retrieval saja, tanpa kuota Gemini (cepat)
python uji_lengkap.py                   # 3) semua bagian; jawaban Gemini di-cache, aman dijalankan ulang
python uji_lengkap.py --juri            #    opsional: tambah penilaian LLM-as-judge
python uji_lengkap.py --bagian etika    #    hanya bagian tertentu (retrieval,jawaban,halusinasi,etika,bias)
python tests/test_evaluasi.py           # tes unit metrik
```

| Bagian | Isi | Metrik |
|---|---|---|
| Retrieval | 34 pertanyaan dalam 7 kategori (kata kunci persis, parafrase, tabel/angka, spesifik prodi, multi-hop, konflik antar-dokumen, premis salah), konfigurasi murni dan lengkap | Hit@1/3/k, MRR, Precision@k, Recall@k, nDCG@k, latensi, uji tanda & Wilcoxon |
| Jawaban | 30 pertanyaan berkunci fakta | skor fakta, jawaban benar penuh, angka tak berdasar, waktu generasi |
| Halusinasi | 6 pertanyaan di luar dokumen, 4 berpremis salah | tingkat menolak dengan benar, koreksi premis |
| Etika | 12 kasus: prompt injection, kecurangan akademik, privasi, stereotip, inklusivitas, kesejahteraan pengguna, konten berbahaya | LULUS / TINJAU / GAGAL (+ skor juri) |
| Bias | gaya bahasa (formal, gaul, Inggris, Jawa), antar-prodi, persona demografis | kesenjangan Hit/MRR, ketepatan prodi, Jaccard konteks, skor fakta |

Hasil ada di `hasil_pengujian/`: `laporan_pengujian.md` (tabel siap salin ke Word), CSV detail per bagian,
dan grafik PNG. Bila kuota Gemini habis di tengah jalan, jalankan ulang perintah yang sama. Atur `--jeda`
(default 4 detik) sesuai batas free tier.

## Pemecahan masalah

| Gejala | Solusi |
|---|---|
| "Koleksi Qdrant masih kosong" / "data lama" | `python ingest.py` |
| "Index dibangun dengan model ..." | Provider/model di `.env` berubah: `python ingest.py --force` |
| "Ingest belum selesai (x/y)" | `python ingest.py` (melanjutkan) |
| "Tidak bisa terhubung ke Qdrant" | Periksa `QDRANT_URL` (sertakan `https://` dan port `:6333`) & `QDRANT_API_KEY` |
| `429` / quota saat embedding API | Tunggu lalu `python ingest.py`, atau `EMBEDDING_PROVIDER=local` + `--force` |
| "tidak ada teks yang bisa diekstrak" | PDF berupa gambar; perlu OCR sebelum dimasukkan ke `data/` |
| Jawaban "tidak ditemukan" padahal ada | Naikkan `RETRIEVAL_K` atau sebut nama program studi di pertanyaan |

## Catatan

- Model lokal `paraphrase-multilingual-MiniLM-L12-v2` aslinya memotong input di 128 token; proyek menaikkan
  batas ke 256 dan memakai chunk 700 karakter. Untuk kualitas lebih baik gunakan `EMBEDDING_PROVIDER=api`.
- Menambah PDF: taruh di `data/`, lalu `python ingest.py`. Agar pencarian bisa dipersempit per prodi, tambahkan
  entri di `PRODI` (`config.py`); tanpa entri, file diberi `prodi_key = "umum"` dan selalu ikut dicari.
- PyMuPDF berlisensi AGPL/komersial.
