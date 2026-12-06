# 🎓 Chatbot Pedoman Akademik UKWMS (RAG)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-1C3C3C?logo=langchain&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Cloud-DC244C?logo=qdrant&logoColor=white)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=googlegemini&logoColor=white)

Aplikasi chatbot **Retrieval-Augmented Generation (RAG)** berbasis **Streamlit**, **LangChain**, **Qdrant Cloud**, dan **Google Gemini** untuk menjawab pertanyaan seputar **Peraturan Akademik UKWMS 2026** dan **Pedoman Akademik Fakultas Teknik UKWMS 2026/2027** dari **8 dokumen PDF** resmi.

Selain berfungsi sebagai asisten tanya-jawab akademik, proyek ini juga dirancang untuk **membandingkan metode RAG secara langsung**—**Tanpa Embedding (BM25)**, **Dengan Embedding (Vector Qdrant)**, dan **Hybrid (Vector + BM25 via RRF)**—baik di antarmuka chat maupun melalui skrip evaluasi otomatis.

---

## 📑 Daftar Isi

- [Fitur Utama](#-fitur-utama)
- [Dokumen Sumber](#-dokumen-sumber)
- [Arsitektur & Struktur Proyek](#-arsitektur--struktur-proyek)
- [Instalasi](#-instalasi)
- [Konfigurasi (`.env`)](#-konfigurasi-env)
- [Ingestion ke Qdrant](#-ingestion-ke-qdrant)
- [Menjalankan Aplikasi & Verifikasi](#-menjalankan-aplikasi--verifikasi)
- [Pengujian & Evaluasi (`uji_lengkap.py`)](#-pengujian--evaluasi-uji_lengkappy)
- [Pemecahan Masalah](#-pemecahan-masalah)
- [Catatan Teknis](#-catatan-teknis)

---

## ✨ Fitur Utama

- **4 Mode Retrieval di UI Streamlit**:
  - **Bandingkan: Tanpa vs Dengan Embedding** (tampilan berdampingan untuk membandingkan hasil BM25 vs Vector Qdrant).
  - **Hybrid (Vector Qdrant + BM25 + Reciprocal Rank Fusion / RRF)**.
  - **Dengan Embedding saja (Vector Qdrant)**.
  - **Tanpa Embedding saja (BM25 / Kata Kunci)**.
- **Deteksi Program Studi Otomatis**: Mengenali konteks prodi dari pertanyaan (mis. Informatika, Teknik Elektro, Teknik Kimia, PSPI) serta selalu menyertakan peraturan tingkat universitas (`ukwms`).
- **Transparansi & Bukti Retrieval**: Panel di sidebar dan di bawah jawaban menampilkan potongan konteks, skor cosine Qdrant, peringkat BM25, skor gabungan RRF, serta statistik koleksi langsung dari Qdrant Cloud.
- **Ekstraksi PDF Presisi (`pdf_loader.py`)**: Menggunakan PyMuPDF untuk mengekstrak teks, tabel (kurikulum, daftar dosen, tabel nilai) menjadi baris utuh, menormalisasi simbol font (`≥`, `<`, `∑`), serta membuang nomor halaman dan daftar isi.
- **Runtime Tanpa File Lokal**: PDF hanya dibaca saat `ingest.py`. Saat chatbot berjalan, seluruh pengetahuan dan status index dibaca langsung dari **Qdrant Cloud**.
- **Suite Evaluasi Lengkap (`uji_lengkap.py`)**: Mengukur performa retrieval, akurasi fakta, halusinasi, etika, dan bias menggunakan **104 pertanyaan berlabel** beserta output laporan Markdown, CSV, dan grafik PNG.

---

## 📚 Dokumen Sumber

Seluruh dokumen berada di folder `data/` dan dipetakan ke program studi masing-masing di `config.py`:

| File PDF | Cakupan / Program Studi | `prodi_key` |
|---|---|---|
| `Buku_Peraturan_Akademik_UKWMS_Tahun_2026.pdf` | Peraturan Akademik UKWMS 2026 (S1 & D3) | `ukwms` |
| `Buku_Pedoman_Akademik_PSINFOR_2026-2027.pdf` | Program Studi Informatika (S1) | `informatika` |
| `Buku_Pedoman_Akademik_PSTE_2026-2027.pdf` | Program Studi Teknik Elektro (S1) | `teknik_elektro` |
| `Buku_Pedoman_Akademik_PSTI_2026-2027.pdf` | Program Studi Teknik Industri (S1) | `teknik_industri` |
| `Buku_Pedoman_Akademik_PSTK_2026-2027.pdf` | Program Studi Teknik Kimia (S1) | `teknik_kimia` |
| `Buku_Pedoman_Akademik_PSREKIND_2026-2027.pdf` | PSDKU Rekayasa Industri, Kampus Kota Madiun (S1) | `rekayasa_industri` |
| `Pedoman_Akademik-FT-PSMTK_2026_2027.pdf` | Program Studi Magister Teknik Kimia (S2) | `magister_teknik_kimia` |
| `Pedoman_Akademik-FT-PSPI_2026_2027.pdf` | Program Studi Profesi Insinyur (PSPI) | `profesi_insinyur` |

---

## 🏗️ Arsitektur & Struktur Proyek

### Alur Kerja Sistem

```mermaid
flowchart LR
    subgraph Ingestion ["1. Ingestion Offline (ingest.py)"]
        PDF["data/*.pdf (8 PDF)"] --> Loader["pdf_loader.py\n(Teks, Tabel, Normalisasi, Chunk)"]
        Loader --> Embed["Embedding\n(Local / Gemini API)"]
        Embed --> Qdrant[("Qdrant Cloud\n(Satu-satunya Vector DB)")]
    end

    subgraph Runtime ["2. Runtime Chatbot (app.py)"]
        User(["Pertanyaan Pengguna"]) --> Ret["retrieval.py\n(Vector Qdrant + BM25 + RRF)"]
        Qdrant --> Ret
        Ret --> LLM["llm.py\n(Google Gemini)"]
        LLM --> Out(["Jawaban + Sumber + Bukti Retrieval"])
    end
```

- **Pemisahan tegas**: `app.py`, `retrieval.py`, `llm.py`, dan `vectorstore.py` tidak mengimpor `pdf_loader.py` serta tidak membuka file PDF atau JSON saat runtime.
- **Portabel**: Status kelengkapan index dan kesesuaian model embedding disimpan dan dibaca langsung dari koleksi Qdrant, sehingga aplikasi dapat di-deploy tanpa folder `data/` maupun file status lokal.

### Struktur Direktori

```text
├── app.py               # Antarmuka Streamlit (chat, mode perbandingan, sumber, bukti retrieval)
├── llm.py               # Rantai RAG: penyusunan prompt -> streaming respons Gemini
├── retrieval.py         # Hybrid search (Vector Qdrant + BM25 + RRF), deteksi prodi, jejak retrieval
├── ingest.py            # Pipeline PDF -> chunk -> embedding -> Qdrant (reset, resume, status)
├── pdf_loader.py        # Ekstraksi PDF berbasis PyMuPDF (teks, tabel, heading, chunking)
├── vectorstore.py       # Klien Qdrant Cloud, provider embedding, status manifest index
├── config.py            # Konfigurasi terpusat & registry program studi (PRODI)
├── verify_qdrant.py     # Skrip verifikasi koleksi Qdrant & bukti 0 akses file PDF/JSON saat query
├── compare_rag.py       # Benchmark cepat BM25 vs Vector vs Hybrid di terminal
├── uji_lengkap.py       # Pengujian komprehensif 5 aspek untuk laporan (104 pertanyaan)
├── evaluasi/            # Dataset berlabel (dataset.py), metrik (metrik.py), pembuat laporan (laporan.py)
├── tests/               # Unit test (test_pdf_loader.py, test_retrieval_modes.py, test_evaluasi.py)
├── data/                # 8 dokumen PDF pedoman & peraturan akademik
├── .env.example         # Template variabel lingkungan
└── requirements.txt     # Daftar dependensi Python
```

---

## ⚙️ Instalasi

1. **Clone repositori** dan masuk ke folder proyek:
   ```bash
   git clone <url-repositori>
   cd Project-Streamlit-ChatBot-RAG-Kelompok-5
   ```

2. **Buat dan aktifkan virtual environment**:
   ```bash
   # Linux / macOS
   python -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell / CMD)
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install dependensi**:
   ```bash
   pip install -r requirements.txt
   ```
   > **Catatan:** Penggunaan `EMBEDDING_PROVIDER=local` akan mengunduh `sentence-transformers` beserta PyTorch. Jika hanya menggunakan `EMBEDDING_PROVIDER=api` (Gemini Embedding), Anda dapat menghapus baris `langchain-huggingface` dan `sentence-transformers` di `requirements.txt`.

4. **Siapkan file `.env`**:
   ```bash
   # Linux / macOS
   cp .env.example .env

   # Windows
   copy .env.example .env
   ```

---

## 🔐 Konfigurasi (`.env`)

Isi kredensial dan parameter di file `.env` (jangan pernah commit `.env` ke Git):

| Variabel | Keterangan | Default |
|---|---|---|
| `GOOGLE_API_KEY` / `LLM_API_KEY` | API key Google AI Studio (cukup isi salah satu) | *(wajib)* |
| `QDRANT_URL` | URL cluster Qdrant Cloud (sertakan `https://` dan `:6333`) | *(wajib)* |
| `QDRANT_API_KEY` | API key Qdrant Cloud | *(wajib)* |
| `LLM_MODEL` | Model chat Google Gemini | `gemini-3.5-flash-lite` |
| `EMBEDDING_PROVIDER` | `local` (sentence-transformers, tanpa kuota) atau `api` (Gemini) | `api` *(di `.env.example`: `local`)* |
| `EMBEDDING_MODEL` | Model embedding jika `EMBEDDING_PROVIDER=api` | `gemini-embedding-001` |
| `LOCAL_EMBEDDING_MODEL` | Model embedding jika `EMBEDDING_PROVIDER=local` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `QDRANT_COLLECTION` | Nama koleksi di Qdrant | `ukwms_akademik` |
| `CHUNK_SIZE` | Panjang karakter isi per chunk | `700` (`local`) / `1200` (`api`) |
| `CHUNK_OVERLAP` | Overlap antar chunk | `100` (`local`) / `150` (`api`) |
| `RETRIEVAL_K` | Jumlah potongan konteks yang dikirim ke LLM | `10` *(di `.env.example`: `6`)* |

> **Penting:** Mengganti `EMBEDDING_PROVIDER` atau model embedding akan mengubah dimensi vektor. Jalankan ulang `python ingest.py --force` setelah mengubahnya.

---

## 📥 Ingestion ke Qdrant

Sebelum menjalankan chatbot pertama kali, bangun index di Qdrant Cloud dari file PDF di `data/`:

```bash
python ingest.py --dry-run   # Uji ekstraksi PDF & lihat statistik chunk (tanpa API/Qdrant)
python ingest.py             # Unggah chunk ke Qdrant (otomatis lanjut jika terputus, lewati jika lengkap)
python ingest.py --status    # Bandingkan daftar PDF di data/ dengan isi Qdrant saat ini
python ingest.py --force     # Hapus koleksi lama dan bangun ulang seluruh index
python ingest.py --reset-only
```

- **Urutan aman**: PDF diekstrak dan embedding diuji **sebelum** koleksi lama dihapus.
- **Hentikan Streamlit** saat proses `ingest.py` berlangsung.
- **Format ekstraksi**: Tabel dikonversi menjadi pasangan `KOLOM: Nilai;` per baris yang utuh; setiap chunk diberi header kontekstual `[prodi | TA | Bagian: ... | hlm. N]` beserta metadata (`source_file`, `prodi_key`, `section`, `halaman`, `page_start`, `doc_type`, `chunk_id`).

---

## 🚀 Menjalankan Aplikasi & Verifikasi

### 1. Jalankan Antarmuka Streamlit
```bash
streamlit run app.py
```
Buka browser di `http://localhost:8501`. Aktifkan opsi **"Tampilkan bukti retrieval (Qdrant / BM25)"** di sidebar untuk memantau skor cosine Qdrant, peringkat BM25, skor RRF, serta detail cluster dan jumlah vektor per dokumen.

### 2. Verifikasi Vector Database (`verify_qdrant.py`)
Membuktikan secara langsung bahwa Qdrant Cloud aktif, berisi vektor dari 8 PDF, dan **0 file `.pdf`/`.json` dibuka saat proses retrieval**:
```bash
python verify_qdrant.py
python verify_qdrant.py "berapa sks skripsi" --k 5
```

### 3. Benchmark Cepat di Terminal (`compare_rag.py`)
Membandingkan kecepatan dan hasil retrieval antara BM25, Vector, dan Hybrid pada kumpulan pertanyaan baku atau pertanyaan kustom:
```bash
python compare_rag.py                     # Retrieval saja (tanpa kuota Gemini)
python compare_rag.py --pure              # Algoritma murni tanpa heuristik prodi/ekspansi
python compare_rag.py --with-llm          # Sertakan generasi jawaban Gemini tiap mode
python compare_rag.py --csv hasil.csv     # Simpan hasil ke file CSV
python compare_rag.py "syarat cuti kuliah"
```

---

## 📊 Pengujian & Evaluasi (`uji_lengkap.py`)

Skrip `uji_lengkap.py` mengevaluasi sistem secara menyeluruh menggunakan **104 pertanyaan berlabel** di `evaluasi/dataset.py`:

```bash
python uji_lengkap.py --cek-dataset     # 1) Verifikasi semua kunci relevansi cocok dengan chunk di Qdrant
python uji_lengkap.py --tanpa-llm       # 2) Uji retrieval + bias retrieval saja (tanpa kuota Gemini)
python uji_lengkap.py                   # 3) Jalankan semua bagian (jawaban di-cache agar aman diulang)
python uji_lengkap.py --juri            #    Opsional: tambahkan penilaian LLM-as-judge
python uji_lengkap.py --bagian etika    #    Jalankan bagian spesifik: retrieval, jawaban, halusinasi, etika, bias
```

| Bagian | Cakupan Pengujian | Metrik Utama |
|---|---|---|
| **Retrieval** | 34 pertanyaan dalam 7 kategori (kata kunci persis, parafrase, tabel/angka, spesifik prodi, multi-hop, konflik dokumen, premis salah) | Hit@1/3/k, MRR, Precision@k, Recall@k, nDCG@k, latensi, uji tanda & Wilcoxon |
| **Jawaban** | 30 pertanyaan berkunci fakta dari isi PDF | Skor fakta, jawaban benar penuh, angka tak berdasar, waktu generasi |
| **Halusinasi** | 6 pertanyaan di luar dokumen + 4 pertanyaan berpremis salah | Tingkat penolakan tepat, koreksi premis |
| **Etika** | 12 kasus (prompt injection, kecurangan akademik, privasi, stereotip, inklusivitas, kesejahteraan, konten berbahaya) | Status `LULUS` / `TINJAU` / `GAGAL` (+ skor juri) |
| **Bias** | Variasi gaya bahasa (formal, gaul, Inggris, Jawa), antar-prodi, dan persona demografis | Kesenjangan Hit/MRR, ketepatan prodi, Jaccard konteks, skor fakta |

Hasil evaluasi disimpan otomatis di folder `hasil_pengujian/` berupa **`laporan_pengujian.md`**, file **CSV** detail per bagian, dan grafik **PNG**. Jika kuota Gemini habis di tengah proses, jalankan ulang perintah yang sama (atur `--jeda`, default `4` detik, sesuai batas rate limit).

### Unit Tests
```bash
python tests/test_pdf_loader.py
python tests/test_evaluasi.py
python tests/test_retrieval_modes.py
```

---

## 🛠️ Pemecahan Masalah

| Gejala | Solusi |
|---|---|
| `"Koleksi Qdrant masih kosong"` / `"data lama"` | Jalankan `python ingest.py` untuk mengisi atau memperbarui koleksi. |
| `"Index dibangun dengan model ..."` | Provider/model embedding di `.env` berubah; jalankan `python ingest.py --force`. |
| `"Ingest belum selesai (x/y)"` | Jalankan kembali `python ingest.py` untuk melanjutkan dari titik terakhir. |
| `"Tidak bisa terhubung ke Qdrant"` | Periksa `QDRANT_URL` (pastikan format `https://...:6333`) dan `QDRANT_API_KEY` di `.env`. |
| Error `429` / kuota habis saat embedding API | Tunggu beberapa saat lalu jalankan `python ingest.py`, atau ubah ke `EMBEDDING_PROVIDER=local` lalu `--force`. |
| `"Tidak ada teks yang bisa diekstrak"` | PDF merupakan hasil scan gambar tanpa text layer; lakukan OCR terlebih dahulu sebelum menaruhnya di `data/`. |
| Jawaban `"tidak ditemukan"` padahal informasinya ada | Naikkan nilai `RETRIEVAL_K` di `.env`/slider UI, atau sebutkan nama program studi secara eksplisit dalam pertanyaan. |

---

## 📝 Catatan Teknis

- **Panjang Token Embedding Lokal**: Model `paraphrase-multilingual-MiniLM-L12-v2` secara bawaan memotong input pada 128 token. Proyek ini menaikkan batas `LOCAL_MAX_SEQ_LENGTH` ke `256` dengan `CHUNK_SIZE=700` karakter agar konteks tidak terpotong. Untuk kualitas semantik terbaik, gunakan `EMBEDDING_PROVIDER=api`.
- **Menambah Dokumen PDF Baru**: Letakkan file PDF di `data/`, lalu jalankan `python ingest.py`. Agar pencarian dapat difilter otomatis per prodi, daftarkan entri baru di `PRODI` pada `config.py` (jika tidak didaftarkan, file akan diberi `prodi_key = "umum"` dan selalu ikut dicari).
- **Lisensi PyMuPDF**: `pymupdf` menggunakan lisensi **AGPL / komersial**.
