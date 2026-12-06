"""Konfigurasi terpusat: path, parameter PDF/chunking, Qdrant, registry program studi.

Semua nilai bisa diubah lewat file .env (lihat .env.example) tanpa mengedit kode.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Sumber pengetahuan (PDF) -> hanya dibaca oleh ingest.py, TIDAK oleh chatbot
# --------------------------------------------------------------------------- #
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", BASE_DIR / "data")).resolve()

# --------------------------------------------------------------------------- #
# Vector Database: Qdrant Cloud (satu-satunya penyimpanan vektor)
# --------------------------------------------------------------------------- #
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "ukwms_akademik")
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# "api"   = GoogleGenerativeAIEmbeddings (Gemini), kena kuota API
# "local" = HuggingFaceEmbeddings (sentence-transformers), tanpa kuota
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "api").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
LOCAL_EMBEDDING_MODEL = os.getenv(
    "LOCAL_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
# Model lokal dilatih dengan input pendek (128 token) dan akan MEMOTONG teks lebih panjang.
# Batas dinaikkan agar chunk (~700 karakter) tidak terpotong.
LOCAL_MAX_SEQ_LENGTH = int(os.getenv("LOCAL_MAX_SEQ_LENGTH", "256"))

# Pengaturan laju embedding (hanya provider "api"). Free tier Gemini ketat, jadi konservatif.
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "10"))     # teks per request
EMBED_BATCH_DELAY = float(os.getenv("EMBED_BATCH_DELAY", "8"))  # detik jeda antar batch
EMBED_RETRY_WAIT = float(os.getenv("EMBED_RETRY_WAIT", "65"))   # detik tunggu saat kena limit/menit
EMBED_MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "6"))
UPSERT_BATCH_SIZE = int(os.getenv("UPSERT_BATCH_SIZE", "64"))   # titik per upsert (provider local)


def get_api_key() -> str:
    """Kunci API Gemini: GOOGLE_API_KEY (baku LangChain) atau LLM_API_KEY (proyek lama).

    Nilai kosong atau placeholder (your_api_key_here) dilewati.
    """
    for name in ("GOOGLE_API_KEY", "LLM_API_KEY"):
        value = (os.getenv(name) or "").strip()
        if value and not value.lower().startswith("your_api_key"):
            return value
    raise RuntimeError(
        "API key belum diisi. Salin .env.example menjadi .env lalu isi GOOGLE_API_KEY "
        "(atau LLM_API_KEY)."
    )


# --------------------------------------------------------------------------- #
# Chunking PDF
# --------------------------------------------------------------------------- #
_LOCAL = EMBEDDING_PROVIDER == "local"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700" if _LOCAL else "1200"))        # karakter isi per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100" if _LOCAL else "150"))
MIN_SECTION_CHUNK = int(os.getenv("MIN_SECTION_CHUNK", str(CHUNK_SIZE // 3)))  # bagian sangat pendek digabung
LOADER_VERSION = "pdf-1"  # naikkan jika logika pdf_loader.py berubah -> index otomatis dianggap usang

# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
DEFAULT_K = int(os.getenv("RETRIEVAL_K", "10"))                  # chunk yang dikirim ke LLM
VECTOR_CANDIDATES = int(os.getenv("VECTOR_CANDIDATES", "20"))   # kandidat dari pencarian vektor
KEYWORD_CANDIDATES = int(os.getenv("KEYWORD_CANDIDATES", "20")) # kandidat dari pencarian kata kunci (BM25)

# --------------------------------------------------------------------------- #
# Registry program studi (dikenali dari NAMA FILE PDF; urutan penting)
# --------------------------------------------------------------------------- #
PRODI: dict[str, dict] = {
    "magister_teknik_kimia": {  # harus sebelum teknik_kimia
        "name": "Program Studi Magister Teknik Kimia (S2)",
        "title": "Pedoman Akademik Program Studi Magister Teknik Kimia",
        "file_hints": ["psmtk", "magister_teknik_kimia"],
        "aliases": [r"\bmagister\b", r"\bpascasarjana\b", r"\bs-?2\b", r"\bpsmtk\b"],
    },
    "teknik_kimia": {
        "name": "Program Studi Teknik Kimia (S1)",
        "title": "Pedoman Akademik Program Studi Teknik Kimia",
        "file_hints": ["pstk"],
        "aliases": [r"\bteknik kimia\b", r"\bpstk\b"],
    },
    "informatika": {
        "name": "Program Studi Informatika (S1)",
        "title": "Pedoman Akademik Program Studi Informatika",
        "file_hints": ["psinfor", "informatika"],
        "aliases": [r"\binformatika\b", r"\bpsinfor\b", r"\binf\d{3}p?\b"],
    },
    "teknik_elektro": {
        "name": "Program Studi Teknik Elektro (S1)",
        "title": "Pedoman Akademik Program Studi Teknik Elektro",
        "file_hints": ["pste"],
        "aliases": [r"\bteknik elektro\b", r"\belektro\b", r"\bpste\b"],
    },
    "teknik_industri": {
        "name": "Program Studi Teknik Industri (S1)",
        "title": "Pedoman Akademik Program Studi Teknik Industri",
        "file_hints": ["psti"],
        "aliases": [r"\bteknik industri\b", r"\bpsti\b"],
    },
    "rekayasa_industri": {
        "name": "PSDKU Rekayasa Industri, Kampus Kota Madiun (S1)",
        "title": "Pedoman Akademik PSDKU Rekayasa Industri",
        "file_hints": ["psrekind"],
        "aliases": [r"\brekayasa industri\b", r"\bpsrekind\b", r"\bpsdku\b", r"\bmadiun\b"],
    },
    "profesi_insinyur": {
        "name": "Program Studi Profesi Insinyur (PSPI)",
        "title": "Pedoman Akademik Program Studi Profesi Insinyur",
        "file_hints": ["pspi"],
        "aliases": [r"\bprofesi insinyur\b", r"\bpspi\b", r"\binsinyur\b"],
    },
    "ukwms": {  # peraturan tingkat universitas: berlaku untuk semua prodi
        "name": "Peraturan Akademik UKWMS 2026 (S1 & D3)",
        "title": "Peraturan Akademik UKWMS 2026 (Program Sarjana dan Diploma Tiga)",
        "file_hints": ["peraturan_akademik"],
        "aliases": [],
    },
}
# prodi_key yang SELALU ikut dicari walaupun pengguna menyebut prodi tertentu
SHARED_SCOPES = ("ukwms", "umum")


def prodi_for_file(filename: str) -> tuple[str, str | None]:
    """Kembalikan (prodi_key, nama tampilan) dari nama file; 'umum' jika tidak dikenali."""
    low = filename.lower()
    for key, spec in PRODI.items():
        if any(h in low for h in spec["file_hints"]):
            return key, spec["name"]
    return "umum", None


def title_for_prodi(prodi_key: str, fallback: str) -> str:
    spec = PRODI.get(prodi_key)
    return spec["title"] if spec else fallback
