"""Akses Qdrant Cloud + embedding, dipakai bersama oleh ingest.py, retrieval.py, dan app.py.

Qdrant adalah SATU-SATUNYA sumber kebenaran. Status index (sudah lengkap / belum selesai / model
berbeda) dibaca dari payload titik di Qdrant sendiri, bukan dari file lokal, sehingga chatbot
tetap benar saat di-deploy tanpa folder state apa pun dan tanpa folder data/ (PDF).
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient, models

import config


def ensure_event_loop() -> None:
    """Streamlit menjalankan script di thread tanpa event loop; klien Google (gRPC) memerlukannya."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            asyncio.get_event_loop()
        except RuntimeError:
            asyncio.set_event_loop(asyncio.new_event_loop())


def to_qdrant_id(chunk_id: str) -> str:
    """Konversi chunk_id string menjadi UUIDv5 deterministik yang valid untuk Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
def embedding_model_name() -> str:
    return config.LOCAL_EMBEDDING_MODEL if config.EMBEDDING_PROVIDER == "local" else config.EMBEDDING_MODEL


def model_key() -> str:
    """Identitas model embedding; jika berubah, index lama TIDAK kompatibel (dimensi vektor beda)."""
    return f"{config.EMBEDDING_PROVIDER}:{embedding_model_name()}"


@lru_cache(maxsize=1)
def get_embeddings():
    """GoogleGenerativeAIEmbeddings (api) atau HuggingFaceEmbeddings (local)."""
    ensure_event_loop()
    if config.EMBEDDING_PROVIDER == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        emb = HuggingFaceEmbeddings(model_name=config.LOCAL_EMBEDDING_MODEL)
        try:  # model dilatih dengan 128 token; naikkan batas agar chunk tidak terpotong
            emb._client.max_seq_length = config.LOCAL_MAX_SEQ_LENGTH
        except Exception:  # noqa: BLE001
            pass
        return emb

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    model = config.EMBEDDING_MODEL
    if not model.startswith("models/"):
        model = f"models/{model}"
    return GoogleGenerativeAIEmbeddings(model=model, google_api_key=config.get_api_key())


# --------------------------------------------------------------------------- #
# Koneksi Qdrant
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    if not config.QDRANT_URL or not config.QDRANT_API_KEY:
        raise RuntimeError("QDRANT_URL dan QDRANT_API_KEY belum diisi di file .env.")
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=60)


def masked_qdrant_host() -> str:
    """Host Qdrant untuk ditampilkan di UI tanpa membuka seluruh alamat cluster."""
    host = config.QDRANT_URL.split("://")[-1].split("/")[0].split(":")[0]
    head, _, tail = host.partition(".")
    return f"{head[:4]}…{('.' + tail) if tail else ''}" if head else "-"


def ensure_collection(client: QdrantClient) -> None:
    """Buat koleksi Qdrant beserta payload index prodi_key jika belum ada."""
    if client.collection_exists(config.COLLECTION_NAME):
        return
    dim = len(get_embeddings().embed_query("cek dimensi vektor"))
    client.create_collection(
        collection_name=config.COLLECTION_NAME,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
    )
    for field in ("metadata.prodi_key", "metadata.source_file"):
        client.create_payload_index(
            collection_name=config.COLLECTION_NAME,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def reset_collection() -> None:
    """Hapus koleksi di Qdrant (termasuk seluruh vektor lama)."""
    client = get_qdrant_client()
    if client.collection_exists(config.COLLECTION_NAME):
        client.delete_collection(config.COLLECTION_NAME)
        print(f"Koleksi Qdrant '{config.COLLECTION_NAME}' dihapus.")


def open_store():
    """Buka koneksi LangChain QdrantVectorStore."""
    from langchain_qdrant import QdrantVectorStore

    client = get_qdrant_client()
    ensure_collection(client)
    return QdrantVectorStore(client=client, collection_name=config.COLLECTION_NAME, embedding=get_embeddings())


def fetch_all_points() -> tuple[list[str], list[str], list[dict]]:
    """Ambil seluruh chunk (ids, texts, metadatas) dari Qdrant untuk BM25 & verifikasi resume."""
    client = get_qdrant_client()
    if not client.collection_exists(config.COLLECTION_NAME):
        return [], [], []
    ids: list[str] = []
    texts: list[str] = []
    metas: list[dict] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=config.COLLECTION_NAME, limit=256, offset=offset,
            with_payload=True, with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            meta = payload.get("metadata") or {}
            ids.append(meta.get("chunk_id") or str(pt.id))
            texts.append(payload.get("page_content", ""))
            metas.append(meta)
        if offset is None:
            break
    return ids, texts, metas


# --------------------------------------------------------------------------- #
# Fingerprint & status (dibaca dari Qdrant)
# --------------------------------------------------------------------------- #
def dataset_fingerprint(files: list[Path]) -> str:
    """Hash isi seluruh PDF + parameter chunking + model embedding. Hanya dipakai ingest.py."""
    h = hashlib.sha256()
    h.update(f"{model_key()}|{config.CHUNK_SIZE}|{config.CHUNK_OVERLAP}|{config.LOADER_VERSION}".encode())
    for p in sorted(files):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def index_info() -> dict:
    """Ringkasan koleksi: ada/tidak, jumlah titik, dan cap (fingerprint, total, model) dari ingest."""
    client = get_qdrant_client()
    if not client.collection_exists(config.COLLECTION_NAME):
        return {"exists": False, "count": 0}
    count = client.count(config.COLLECTION_NAME, exact=True).count
    info: dict = {"exists": True, "count": count}
    if count:
        pts, _ = client.scroll(config.COLLECTION_NAME, limit=1, with_payload=True, with_vectors=False)
        meta = ((pts[0].payload or {}).get("metadata") or {}) if pts else {}
        info.update(
            fingerprint=meta.get("index_fingerprint"),
            total=meta.get("index_total"),
            model_key=meta.get("embedding_model"),
            built_at=meta.get("ingested_at"),
        )
    return info


def collection_stats() -> dict:
    """Detail koleksi Qdrant untuk demonstrasi (jumlah titik, dimensi, jarak, status)."""
    client = get_qdrant_client()
    c = client.get_collection(config.COLLECTION_NAME)
    vec = c.config.params.vectors
    return {
        "collection": config.COLLECTION_NAME,
        "host": masked_qdrant_host(),
        "points": c.points_count,
        "vector_size": getattr(vec, "size", None),
        "distance": str(getattr(getattr(vec, "distance", None), "value", getattr(vec, "distance", ""))),
        "status": str(getattr(c.status, "value", c.status)),
    }


def index_status() -> dict:
    """Status index untuk UI. state: ok | partial | missing | legacy | model_mismatch | error."""
    try:
        info = index_info()
    except Exception as e:  # noqa: BLE001 - tampilkan penyebab koneksi
        return {"state": "error", "manifest": None, "message": f"Tidak bisa terhubung ke Qdrant: {e}"}
    if not info["count"]:
        return {"state": "missing", "manifest": None,
                "message": "Koleksi Qdrant masih kosong. Jalankan `python ingest.py` di terminal."}
    if not info.get("fingerprint"):
        return {"state": "legacy", "manifest": None,
                "message": "Koleksi berisi data lama (bukan hasil ingest PDF). Jalankan `python ingest.py`."}
    manifest = {"fingerprint": info["fingerprint"], "model_key": info.get("model_key"),
                "built_at": info.get("built_at"), "total_chunks": info["count"]}
    if info.get("model_key") != model_key():
        return {"state": "model_mismatch", "manifest": manifest,
                "message": (f"Index dibangun dengan model `{info.get('model_key')}`, sedangkan .env memakai "
                            f"`{model_key()}`. Jalankan ulang `python ingest.py --force`.")}
    if info["count"] != info.get("total"):
        return {"state": "partial", "manifest": manifest,
                "message": (f"Ingest belum selesai ({info['count']}/{info.get('total')} titik). "
                            "Jalankan `python ingest.py` untuk melanjutkan.")}
    return {"state": "ok", "manifest": manifest, "message": "Index lengkap di Qdrant."}
