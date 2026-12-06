"""Tes unit untuk mode retrieval ('bm25', 'vector', 'hybrid') tanpa koneksi Qdrant/API."""

import sys
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import retrieval  # noqa: E402


def _make_sample_corpus():
    docs = [
        Document(
            page_content="[Informatika] Mata kuliah INF105 Pengantar Pemrograman berbobot 3 SKS.",
            metadata={"chunk_id": "c1", "prodi_key": "informatika", "prodi_name": "Informatika", "section": "Kurikulum", "source_file": "infor.pdf", "page_start": 10},
        ),
        Document(
            page_content="[UKWMS] Mahasiswa dapat mengajukan cuti akademik maksimal dua semester.",
            metadata={"chunk_id": "c2", "prodi_key": "ukwms", "prodi_name": "UKWMS", "section": "Pasal 12", "source_file": "peraturan.pdf", "page_start": 5},
        ),
        Document(
            page_content="[UKWMS] Ketentuan yudisium dan kelulusan mensyaratkan IPK minimal 2,00.",
            metadata={"chunk_id": "c3", "prodi_key": "ukwms", "prodi_name": "UKWMS", "section": "Kelulusan", "source_file": "peraturan.pdf", "page_start": 12},
        ),
    ]
    corpus = retrieval._Corpus(
        [d.metadata["chunk_id"] for d in docs],
        [d.page_content for d in docs],
        [d.metadata for d in docs],
    )
    return docs, corpus


class _FakeStore:
    def __init__(self, hits):
        self.hits = hits
        self.called = 0

    def similarity_search_with_score(self, query, k=10, filter=None):
        self.called += 1
        return self.hits[:k]


def test_bm25_mode_skips_store_and_embeddings():
    docs, corpus = _make_sample_corpus()
    with (
        patch.object(retrieval, "index_status", return_value={"state": "model_mismatch", "manifest": {"fingerprint": "fp1"}, "message": "mismatch"}),
        patch.object(retrieval, "_corpus", return_value=corpus),
        patch.object(retrieval, "_store", side_effect=AssertionError("_store tidak boleh dipanggil di mode bm25")),
    ):
        res_docs, trace = retrieval.retrieve_with_trace("Berapa SKS INF105 di Informatika?", k=2, mode="bm25", pure=True)
    assert res_docs and res_docs[0].metadata["chunk_id"] == "c1"
    assert trace[0]["mode"] == "bm25"
    assert trace[0]["skor_vektor"] is None
    assert trace[0]["peringkat_vektor"] is None
    assert trace[0]["skor_bm25"] is not None and trace[0]["peringkat_bm25"] == 1


def test_vector_mode_skips_bm25():
    docs, corpus = _make_sample_corpus()
    fake_store = _FakeStore([(docs[1], 0.89), (docs[2], 0.72)])
    with (
        patch.object(retrieval, "index_status", return_value={"state": "ok", "manifest": {"fingerprint": "fp1"}, "message": "ok"}),
        patch.object(retrieval, "_store", return_value=fake_store),
        patch.object(corpus.bm25, "search", side_effect=AssertionError("BM25 tidak boleh dipanggil di mode vector")),
    ):
        res_docs, trace = retrieval.retrieve_with_trace("berhenti kuliah sementara", k=2, mode="vector", pure=True)
    assert fake_store.called == 1
    assert [d.metadata["chunk_id"] for d in res_docs] == ["c2", "c3"]
    assert trace[0]["mode"] == "vector"
    assert trace[0]["skor_vektor"] == 0.89
    assert trace[0]["peringkat_bm25"] is None
    assert trace[0]["skor_bm25"] is None


def test_hybrid_mode_combines_both():
    docs, corpus = _make_sample_corpus()
    fake_store = _FakeStore([(docs[2], 0.91), (docs[1], 0.65)])
    with (
        patch.object(retrieval, "index_status", return_value={"state": "ok", "manifest": {"fingerprint": "fp1"}, "message": "ok"}),
        patch.object(retrieval, "_store", return_value=fake_store),
        patch.object(retrieval, "_corpus", return_value=corpus),
    ):
        res_docs, trace = retrieval.retrieve_with_trace("cuti akademik", k=2, mode="hybrid", pure=True)
    assert fake_store.called == 1
    assert len(res_docs) == 2
    assert any(t["peringkat_vektor"] is not None and t["peringkat_bm25"] is not None for t in trace)


def test_invalid_mode_raises():
    try:
        retrieval.retrieve_with_trace("tes", mode="invalid")
        raise AssertionError("Seharusnya melempar ValueError")
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
