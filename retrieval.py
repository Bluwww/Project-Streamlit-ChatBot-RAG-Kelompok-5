"""Retriever presisi di atas Qdrant (hanya MEMBACA index; tidak membuka PDF/JSON, tidak membangun index).

Strategi (semua tanpa panggilan API tambahan selain embedding query):

1. Deteksi program studi. Banyak prodi punya mata kuliah/fasilitas yang mirip
   ("SKS Kalkulus", "visi misi"), jadi bila pengguna menyebut prodi (atau menyebutnya di
   pertanyaan sebelumnya), pencarian dibatasi ke prodi itu + peraturan universitas.
2. Hybrid search: pencarian vektor (Qdrant + embedding; paham makna) DIGABUNG dengan
   BM25 (paham kata persis seperti kode mata kuliah "INF105" atau "Pasal 12") memakai
   Reciprocal Rank Fusion.
3. Pertanyaan lanjutan yang pendek ("kalau semester 3?") diperkaya dengan pertanyaan
   sebelumnya supaya pencarian tidak kehilangan topik.
4. Penyelarasan semester & ekspansi saudara satu bagian (section): bila pengguna menyebut
   semester tertentu, potongan pada semester tersebut diprioritaskan dan chunk sebelum/sesudah
   dalam bagian yang sama ikut ditarik secara berurutan.

Kontrak publik: retrieve_documents(...) -> list[Document]; retrieve_context(...) -> list[str].
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from langchain_core.documents import Document
from qdrant_client import models

import config
from vectorstore import fetch_all_points, index_status, open_store

# --------------------------------------------------------------------------- #
# 1. BM25 ringan (tanpa dependensi tambahan)
# --------------------------------------------------------------------------- #
_STOPWORDS = frozenset("""
yang di ke dari dan atau untuk dengan pada dalam adalah itu ini apa apakah siapa kapan dimana mana
bagaimana berapa saja ada akan bisa dapat kah lah nya oleh sebagai para sudah belum juga serta atau
tentang jika bila agar supaya saya kami kita anda mohon tolong jelaskan sebutkan
""".split())

_SEM_TO_ROMAN = {
    "1": "i", "2": "ii", "3": "iii", "4": "iv",
    "5": "v", "6": "vi", "7": "vii", "8": "viii",
    "i": "i", "ii": "ii", "iii": "iii", "iv": "iv",
    "v": "v", "vi": "vi", "vii": "vii", "viii": "viii",
}
_ROMAN_TO_ARABIC = {
    "i": "1", "ii": "2", "iii": "3", "iv": "4",
    "v": "5", "vi": "6", "vii": "7", "viii": "8",
}
_ANY_SEM_RE = re.compile(r"\b(?:semester|smt)\s+([1-8]|viii|vii|vi|iv|v|iii|ii|i)\b", re.I)


def _detect_semester(text: str) -> str | None:
    """Kembalikan bentuk romawi huruf kecil ('i'..'viii') jika teks menyebut semester spesifik."""
    m = _ANY_SEM_RE.search(text)
    return _SEM_TO_ROMAN.get(m.group(1).lower()) if m else None


def _expand_semesters(text: str) -> str:
    """Samakan 'semester 3' dengan 'semester iii' untuk tokenisasi BM25."""
    def _repl(m: re.Match) -> str:
        rom = _SEM_TO_ROMAN.get(m.group(1).lower())
        if not rom:
            return m.group(0)
        arb = _ROMAN_TO_ARABIC[rom]
        return f"semester {arb} semester {rom}"

    return _ANY_SEM_RE.sub(_repl, text)


def tokenize(text: str) -> list[str]:
    expanded = _expand_semesters(text)
    return [t for t in re.findall(r"[a-z0-9]+", expanded.lower()) if t not in _STOPWORDS]


class _BM25:
    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.lengths = [len(t) for t in tokenized_docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self.inverted: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, tokens in enumerate(tokenized_docs):
            for term, freq in Counter(tokens).items():
                self.inverted[term].append((i, freq))
        n = len(tokenized_docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.inverted.items()}

    def search(self, query_tokens: list[str], allowed: set[int] | None, top_n: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(query_tokens):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, freq in self.inverted[term]:
                if allowed is not None and i not in allowed:
                    continue
                norm = freq + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                scores[i] += idf * freq * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]


class _Corpus:
    """Salinan seluruh chunk di memori (untuk BM25 & pemfilteran prodi), terurut sesuai urutan PDF."""

    def __init__(self, ids: list[str], texts: list[str], metas: list[dict]):
        order = sorted(range(len(ids)), key=lambda idx: ids[idx])
        self.ids = [ids[idx] for idx in order]
        self.texts = [texts[idx] for idx in order]
        self.metas = [metas[idx] for idx in order]
        self.bm25 = _BM25([tokenize(t) for t in self.texts])
        self.by_prodi: dict[str, set[int]] = defaultdict(set)
        for i, m in enumerate(self.metas):
            self.by_prodi[m.get("prodi_key", "umum")].add(i)

    def allowed(self, prodi_keys: set[str]) -> set[int]:
        out: set[int] = set()
        for key in prodi_keys:
            out |= self.by_prodi.get(key, set())
        return out

    def document(self, i: int) -> Document:
        return Document(page_content=self.texts[i], metadata=self.metas[i])


# --------------------------------------------------------------------------- #
# 2. Akses index (cache per versi index, jadi otomatis segar setelah ingest ulang)
# --------------------------------------------------------------------------- #
RETRIEVAL_MODES = ("hybrid", "vector", "bm25")


def _require_index(require_embedding: bool = True) -> str:
    st = index_status()
    if st["state"] == "ok":
        return st["manifest"]["fingerprint"]
    if st["state"] == "model_mismatch" and not require_embedding:
        return st["manifest"]["fingerprint"]
    raise RuntimeError(st["message"])


@lru_cache(maxsize=1)
def _store(_fingerprint: str):
    return open_store()


@lru_cache(maxsize=1)
def _corpus(_fingerprint: str) -> _Corpus:
    ids, texts, metas = fetch_all_points()
    return _Corpus(ids, texts, metas)


# --------------------------------------------------------------------------- #
# 3. Deteksi program studi & kontekstualisasi
# --------------------------------------------------------------------------- #
def detect_prodi(text: str) -> list[str]:
    """prodi_key yang disebut dalam teks (urutan registry)."""
    t = text.lower()
    found = [k for k, spec in config.PRODI.items() if any(re.search(p, t) for p in spec["aliases"])]
    # "Magister Teknik Kimia" juga cocok dengan alias "teknik kimia"; buang S1 kecuali disebut eksplisit.
    if "magister_teknik_kimia" in found and "teknik_kimia" in found:
        if not re.search(r"\bpstk\b|\bs-?1\b|\bsarjana\b", t):
            found.remove("teknik_kimia")
    return found


def _prodi_scope(query: str, history: list[dict] | None) -> list[str]:
    found = detect_prodi(query)
    if found:
        return found
    for msg in reversed((history or [])[-6:]):  # pertanyaan lanjutan: pakai prodi dari percakapan
        if msg.get("role") == "user":
            found = detect_prodi(msg.get("content", ""))
            if found:
                return found
    return []


def _contextualize(query: str, history: list[dict] | None) -> str:
    """Pertanyaan pendek ('kalau semester 3?') digabung dengan pertanyaan pengguna sebelumnya."""
    if history and len(tokenize(query)) <= 4:
        for msg in reversed(history):
            if msg.get("role") == "user":
                return f"{msg['content']} {query}"
    return query


# --------------------------------------------------------------------------- #
# 4. Pencarian hybrid
# --------------------------------------------------------------------------- #
_CODE_RE = re.compile(r"\b[a-z]{2,5}\d{2,4}[a-z]?\b")  # kode mata kuliah: INF105, MAT108, PPI150, INF100P


def _rrf(rank_lists: list[list[str]], weights: list[float], c: int = 60) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for ranked, w in zip(rank_lists, weights):
        for rank, cid in enumerate(ranked, 1):
            scores[cid] += w / (c + rank)
    return scores


def _expand_section_siblings(top_ids: list[str], corpus: _Corpus, pos: dict[str, int], max_extra: int = 6) -> list[str]:
    """Tarik chunk sebelum & sesudah (-2..+2) dalam file & section yang sama agar tabel tidak terpotong."""
    expanded: list[str] = []
    seen: set[str] = set()
    extra = 0

    for cid in top_ids:
        idx = pos.get(cid)
        if idx is None:
            if cid not in seen:
                expanded.append(cid)
                seen.add(cid)
            continue

        meta = corpus.metas[idx]
        sec = (meta.get("section") or "").lower()
        is_structured = (
            meta.get("doc_type") == "table"
            or any(k in sec for k in ("kurikulum", "mata kuliah", "semester"))
        )

        cluster: list[int] = [idx]
        if is_structured and extra < max_extra:
            for step in (-1, -2):
                prv = idx + step
                if prv < 0 or extra >= max_extra:
                    break
                pmeta = corpus.metas[prv]
                if pmeta.get("source_file") != meta.get("source_file") or pmeta.get("section") != meta.get("section"):
                    break
                if corpus.ids[prv] not in seen:
                    cluster.append(prv)
                    extra += 1

            for step in (1, 2):
                nxt = idx + step
                if nxt >= len(corpus.ids) or extra >= max_extra:
                    break
                nmeta = corpus.metas[nxt]
                if nmeta.get("source_file") != meta.get("source_file") or nmeta.get("section") != meta.get("section"):
                    break
                if corpus.ids[nxt] not in seen:
                    cluster.append(nxt)
                    extra += 1

        for c_idx in sorted(set(cluster)):
            c_id = corpus.ids[c_idx]
            if c_id not in seen:
                expanded.append(c_id)
                seen.add(c_id)

    return expanded


def _apply_semester_alignment(
    scores: dict[str, float],
    target_sem: str,
    corpus: _Corpus,
    allowed_idx: set[int] | None,
) -> None:
    """Naikkan skor chunk semester target dan turunkan semester lain agar tabel semester tepat."""
    candidate_indices = allowed_idx if allowed_idx is not None else range(len(corpus.ids))
    for i in candidate_indices:
        cid = corpus.ids[i]
        sec = (corpus.metas[i].get("section") or "").lower()
        header_line = corpus.texts[i].split("\n", 1)[0].lower()
        sems_in_header = {_SEM_TO_ROMAN[m.lower()] for m in _ANY_SEM_RE.findall(f"{sec} {header_line}")}
        if not sems_in_header:
            continue
        if target_sem in sems_in_header:
            bonus = 0.035 if ("mata kuliah inti" in sec or "struktur kurikulum" in sec) else 0.020
            scores[cid] = scores.get(cid, 0.0) + bonus
        elif cid in scores:
            scores[cid] -= 0.025


def _pin_exact_codes(query: str, kw_ids: list[str], corpus: _Corpus, pos: dict[str, int], k: int) -> list[str]:
    """Sematkan chunk yang mengandung kode mata kuliah persis (mis. INF105) di urutan teratas."""
    codes = _CODE_RE.findall(query.lower())
    if not codes:
        return []
    pinned: list[str] = []
    limit = max(2, k // 2)
    for cid in kw_ids:
        text = corpus.texts[pos[cid]].lower()
        if all(re.search(rf"\b{re.escape(c)}\b", text) for c in codes):
            pinned.append(cid)
        if len(pinned) >= limit:
            break
    return pinned


def retrieve_with_trace(
    query: str,
    k: int = config.DEFAULT_K,
    history: list[dict] | None = None,
    mode: str = "hybrid",
    pure: bool = False,
):
    """Ambil potongan konteks + jejak retrieval.

    mode:
      - "bm25"   : RAG tanpa embedding (hanya lexical BM25; tidak memanggil model embedding).
      - "vector" : RAG dengan embedding (hanya pencarian vektor Qdrant; tanpa BM25).
      - "hybrid" : Gabungan vektor Qdrant + BM25 melalui Reciprocal Rank Fusion (default).
    pure=True menonaktifkan heuristik tambahan (penyelarasan semester, code pinning, ekspansi saudara)
    agar perbandingan murni antara algoritma retrieval terlihat objektif.
    """
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Mode retrieval tidak dikenal: {mode!r}. Pilih salah satu dari {RETRIEVAL_MODES}.")

    use_vector = mode in ("hybrid", "vector")
    use_bm25 = mode in ("hybrid", "bm25")

    fp = _require_index(require_embedding=use_vector)
    prodi = _prodi_scope(query, history)
    allowed_keys = {*prodi, *config.SHARED_SCOPES} if prodi else None
    search_query = _contextualize(query, history)

    vec_ids: list[str] = []
    vec_score: dict[str, float] = {}
    docs_by_id: dict[str, Document] = {}
    if use_vector:
        store = _store(fp)
        flt = (
            models.Filter(must=[models.FieldCondition(key="metadata.prodi_key",
                                                      match=models.MatchAny(any=sorted(allowed_keys)))])
            if allowed_keys else None
        )
        vec_k = max(config.VECTOR_CANDIDATES, k)
        vec_hits = store.similarity_search_with_score(search_query, k=vec_k, filter=flt)
        vec_ids = [d.metadata["chunk_id"] for d, _ in vec_hits]
        vec_score = {d.metadata["chunk_id"]: sc for d, sc in vec_hits}
        docs_by_id = {d.metadata["chunk_id"]: d for d, _ in vec_hits}

    need_corpus = use_bm25 or not pure
    corpus = _corpus(fp) if need_corpus else None
    allowed_idx = corpus.allowed(allowed_keys) if (corpus and allowed_keys) else None

    kw_ids: list[str] = []
    kw_score: dict[str, float] = {}
    if use_bm25 and corpus is not None:
        kw_k = max(config.KEYWORD_CANDIDATES, k)
        kw_hits = corpus.bm25.search(tokenize(search_query), allowed_idx, kw_k)
        kw_ids = [corpus.ids[i] for i, _ in kw_hits]
        kw_score = {corpus.ids[i]: sc for i, sc in kw_hits}

    rank_lists = [lst for lst in (vec_ids if use_vector else None, kw_ids if use_bm25 else None) if lst is not None]
    fused = _rrf(rank_lists, weights=[1.0] * len(rank_lists))

    pos = {cid: i for i, cid in enumerate(corpus.ids)} if corpus is not None else {}
    pinned: list[str] = []
    if not pure and corpus is not None:
        target_sem = _detect_semester(search_query)
        if target_sem:
            _apply_semester_alignment(fused, target_sem, corpus, allowed_idx)
        if use_bm25:
            pinned = _pin_exact_codes(query, kw_ids, corpus, pos, k)

    rest = [cid for cid in sorted(fused, key=fused.get, reverse=True) if cid not in pinned]
    top_base = (pinned + rest)[:k]
    top = _expand_section_siblings(top_base, corpus, pos) if (not pure and corpus is not None) else top_base

    docs = [docs_by_id[cid] if cid in docs_by_id else corpus.document(pos[cid]) for cid in top]
    trace = [
        {
            "chunk_id": cid,
            "mode": mode,
            "peringkat_vektor": vec_ids.index(cid) + 1 if cid in vec_score else None,
            "skor_vektor": round(vec_score[cid], 4) if cid in vec_score else None,
            "peringkat_bm25": kw_ids.index(cid) + 1 if cid in kw_score else None,
            "skor_bm25": round(kw_score[cid], 3) if cid in kw_score else None,
            "skor_rrf": round(fused.get(cid, 0.0), 5),
            "disematkan_kode": cid in pinned,
            "prodi_difilter": sorted(allowed_keys) if allowed_keys else "semua",
        }
        for cid in top
    ]
    return docs, trace


def retrieve_documents(
    query: str,
    k: int = config.DEFAULT_K,
    history: list[dict] | None = None,
    mode: str = "hybrid",
    pure: bool = False,
) -> list[Document]:
    """Top-k Document (dengan metadata) untuk pertanyaan; mode: 'hybrid', 'vector', atau 'bm25'."""
    return retrieve_with_trace(query, k, history, mode=mode, pure=pure)[0]


def corpus_overview() -> dict[str, int]:
    """Jumlah chunk per file sumber, dihitung dari data yang tersimpan di Qdrant."""
    corpus = _corpus(_require_index(require_embedding=False))
    return dict(Counter(m.get("source_file", "-") for m in corpus.metas))


def describe_source(doc: Document) -> str:
    """Label sumber singkat untuk UI / prompt: prodi | bagian | halaman | file."""
    m = doc.metadata
    where = m.get("section") or "-"
    page = f" | hlm. {m['halaman']}" if m.get("halaman") else (f" | hlm. PDF {m['page_start']}" if m.get("page_start") else "")
    return f"{m.get('prodi_name', '-')} | {where}{page} | {m.get('source_file', '-')}"


def retrieve_context(
    query: str,
    k: int = config.DEFAULT_K,
    history: list[dict] | None = None,
    mode: str = "hybrid",
    pure: bool = False,
) -> list[str]:
    """Kompatibel dengan kontrak lama: list teks chunk, masing-masing berlabel sumber."""
    return [f"[Sumber: {describe_source(d)}]\n{d.page_content}" for d in retrieve_documents(query, k, history, mode=mode, pure=pure)]