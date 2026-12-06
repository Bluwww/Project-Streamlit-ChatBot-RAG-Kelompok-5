"""Antarmuka Streamlit untuk Chatbot Pedoman Akademik UKWMS (RAG: LangChain + Qdrant + Gemini).

Alur satu giliran chat:
    pertanyaan -> retrieve_with_trace (mode: hybrid / vector / bm25, atau perbandingan keduanya)
               -> stream_response (prompt + konteks -> Gemini) -> jawaban + sumber

app.py hanya UI. Index dibuat lewat terminal: `python ingest.py` (dari PDF di data/).
Aplikasi ini TIDAK membuka PDF/JSON sama sekali; seluruh pengetahuan datang dari Qdrant.
"""

import time

import streamlit as st

from vectorstore import collection_stats, ensure_event_loop, index_status

ensure_event_loop()

import config  # noqa: E402
from llm import stream_response  # noqa: E402
from retrieval import corpus_overview, describe_source, retrieve_with_trace  # noqa: E402

st.set_page_config(page_title="Chatbot Pedoman Akademik UKWMS", page_icon="🎓", layout="wide")
st.title("🎓 Chatbot Pedoman Akademik UKWMS")
st.caption("Tanya seputar Pedoman Akademik 2026/2027 Fakultas Teknik dan Peraturan Akademik UKWMS 2026.")

MODE_OPTIONS = {
    "Bandingkan: Tanpa vs Dengan Embedding": "compare",
    "Hybrid (Dengan Embedding + BM25)": "hybrid",
    "Dengan Embedding saja (Vector Qdrant)": "vector",
    "Tanpa Embedding saja (BM25 / Kata Kunci)": "bm25",
}


# ----------------------------- status index -------------------------------- #
@st.cache_data(ttl=60, show_spinner=False)
def _cached_status() -> dict:
    return index_status()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_overview(_fingerprint: str) -> tuple[dict, dict]:
    return collection_stats(), corpus_overview()


status = _cached_status()
manifest = status["manifest"]

with st.sidebar:
    st.header("Pengaturan")
    selected_label = st.radio(
        "Mode RAG",
        list(MODE_OPTIONS.keys()),
        index=0,
        help="Pilih satu metode retrieval atau jalankan perbandingan langsung tanpa embedding vs dengan embedding.",
    )
    rag_mode = MODE_OPTIONS[selected_label]

    k = st.slider(
        "Jumlah potongan konteks",
        3,
        12,
        config.DEFAULT_K,
        help="Semakin banyak, semakin lengkap konteks, tetapi jawaban bisa lebih lambat.",
    )
    pure_retrieval = st.checkbox(
        "Retrieval murni (tanpa heuristik)",
        value=False,
        help="Nonaktifkan bonus semester, code pinning, dan ekspansi bagian agar perbandingan algoritma murni.",
    )
    show_sources = st.checkbox("Tampilkan sumber jawaban", value=True)
    show_trace = st.checkbox(
        "Tampilkan bukti retrieval (Qdrant / BM25)",
        value=True if rag_mode == "compare" else False,
        help="Menampilkan skor vektor Qdrant, skor/peringkat BM25, dan skor gabungan tiap potongan konteks.",
    )
    if st.button("🗑️ Hapus riwayat chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Status Vector Database")
    if manifest:
        try:
            qstats, per_file = _cached_overview(manifest["fingerprint"])
        except Exception as e:  # noqa: BLE001
            qstats, per_file = None, {}
            st.warning(f"Detail koleksi tidak bisa dibaca: {e}")
        st.write(f"**{manifest['total_chunks']}** vector points dari **{len(per_file) or '?'}** dokumen PDF")
        st.caption(
            f"Engine: **Qdrant Cloud** (`{config.COLLECTION_NAME}`)  \n"
            f"Dibangun: {manifest['built_at']}  \n"
            f"Embedding: `{manifest['model_key']}`  \n"
            f"LLM: `{config.LLM_MODEL}`"
        )
        if qstats:
            st.caption(
                f"Host: `{qstats['host']}` · dimensi vektor: {qstats['vector_size']} · "
                f"jarak: {qstats['distance']} · status: {qstats['status']}"
            )
        with st.expander("Rincian koleksi vektor"):
            for name, n in sorted(per_file.items()):
                _, prodi_label = config.prodi_for_file(name)
                judul = prodi_label or name.removesuffix(".pdf").replace("_", " ").title()
                st.write(f"- {judul}: **{n}** vektor")
    else:
        st.write("Belum ada index.")

if status["state"] == "model_mismatch" and rag_mode == "bm25":
    st.warning(f"{status['message']} Mode Tanpa Embedding (BM25) tetap bisa digunakan.")
elif status["state"] != "ok":
    st.error(status["message"])
    st.info("Langkah: `python ingest.py` (lihat README.md), lalu muat ulang halaman ini.")
    st.stop()

# ----------------------------- riwayat chat -------------------------------- #
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(sources: list[str]) -> None:
    with st.expander(f"📚 Sumber ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            st.markdown(f"{i}. {s}")


def render_trace(docs, trace) -> None:
    """Bukti retrieval: skor vektor Qdrant dan/atau skor BM25, tanpa membaca file PDF/JSON."""
    with st.expander(f"🔬 Bukti retrieval ({len(trace)} potongan)"):
        st.caption(
            "Konteks diambil dari koleksi Qdrant (vektor / salinan teks chunk untuk BM25). "
            "Tidak ada file PDF/JSON yang dibuka saat menjawab."
        )
        rows = []
        for d, t in zip(docs, trace):
            rows.append(
                {
                    "Prodi/dokumen": d.metadata.get("prodi_name", "-"),
                    "Halaman": d.metadata.get("halaman") or d.metadata.get("page_start"),
                    "Bagian": d.metadata.get("section", "-"),
                    "Skor vektor": t["skor_vektor"],
                    "Peringk. vektor": t["peringkat_vektor"],
                    "Skor BM25": t["skor_bm25"],
                    "Peringk. BM25": t["peringkat_bm25"],
                    "Skor RRF": t["skor_rrf"],
                    "Cuplikan": d.page_content.split("\n", 1)[-1][:140],
                }
            )
        st.dataframe(rows, hide_index=True, use_container_width=True)


def _render_result_block(result: dict) -> None:
    if result.get("error"):
        st.error(result["content"])
    else:
        st.markdown(result["content"])
    if result.get("meta_caption"):
        st.caption(result["meta_caption"])
    if show_sources and result.get("sources"):
        render_sources(result["sources"])
    if show_trace and result.get("trace"):
        render_trace(result["docs"], result["trace"])


def _render_comparison_overlap(bm25_res: dict, vec_res: dict) -> None:
    ids_bm25 = [t["chunk_id"] for t in bm25_res.get("trace", [])]
    ids_vec = [t["chunk_id"] for t in vec_res.get("trace", [])]
    if not ids_bm25 and not ids_vec:
        return
    same = len(set(ids_bm25) & set(ids_vec))
    union = len(set(ids_bm25) | set(ids_vec))
    st.caption(
        f"📊 **Ringkasan Retrieval:** {same} dari {union} potongan konteks unik sama antara "
        f"Tanpa Embedding ({len(ids_bm25)} chunk, {bm25_res.get('retrieval_ms', 0):.0f} ms) dan "
        f"Dengan Embedding ({len(ids_vec)} chunk, {vec_res.get('retrieval_ms', 0):.0f} ms)."
    )


def _execute_mode(prompt: str, history: list[dict], mode: str) -> dict:
    """Jalankan satu mode RAG dan stream jawabannya ke kontainer Streamlit aktif."""
    t0 = time.perf_counter()
    try:
        with st.spinner("Mengambil konteks..."):
            t_ret = time.perf_counter()
            docs, trace = retrieve_with_trace(prompt, k=k, history=history, mode=mode, pure=pure_retrieval)
            retrieval_ms = (time.perf_counter() - t_ret) * 1000
        sources = list(dict.fromkeys(describe_source(d) for d in docs))
        reply = st.write_stream(stream_response(prompt, history, docs))
        total_s = time.perf_counter() - t0
        meta_caption = f"⏱️ Retrieval: `{retrieval_ms:.0f} ms` · Total: `{total_s:.2f} dtk` · Konteks: `{len(docs)}`"
        st.caption(meta_caption)
        if show_sources and sources:
            render_sources(sources)
        if show_trace and trace:
            render_trace(docs, trace)
        return {
            "content": reply,
            "sources": sources,
            "docs": docs,
            "trace": trace,
            "retrieval_ms": retrieval_ms,
            "meta_caption": meta_caption,
            "error": False,
        }
    except Exception as e:  # noqa: BLE001 - tampilkan pesan yang bisa ditindaklanjuti
        err_msg = f"⚠️ Terjadi kesalahan: {e}"
        st.error(err_msg)
        return {
            "content": err_msg,
            "sources": [],
            "docs": [],
            "trace": [],
            "retrieval_ms": 0.0,
            "meta_caption": "",
            "error": True,
        }


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("compare"):
            col_bm25, col_vec = st.columns(2)
            with col_bm25:
                st.markdown("#### 🔤 RAG Tanpa Embedding (BM25)")
                _render_result_block(msg["compare"]["bm25"])
            with col_vec:
                st.markdown("#### 🧠 RAG Dengan Embedding (Vector Qdrant)")
                _render_result_block(msg["compare"]["vector"])
            _render_comparison_overlap(msg["compare"]["bm25"], msg["compare"]["vector"])
        else:
            _render_result_block(msg)

# ----------------------------- satu giliran chat --------------------------- #
if prompt := st.chat_input("Tulis pertanyaan, mis. “Berapa SKS Kalkulus di Teknik Elektro?”"):
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if not m.get("error") and m.get("content")  # pesan error tidak dikirim ke LLM
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if rag_mode == "compare":
            col_bm25, col_vec = st.columns(2)
            with col_bm25:
                st.markdown("#### 🔤 RAG Tanpa Embedding (BM25)")
                bm25_res = _execute_mode(prompt, history, "bm25")
            with col_vec:
                st.markdown("#### 🧠 RAG Dengan Embedding (Vector Qdrant)")
                vec_res = _execute_mode(prompt, history, "vector")
            _render_comparison_overlap(bm25_res, vec_res)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": vec_res["content"] if not vec_res["error"] else bm25_res["content"],
                    "error": bm25_res["error"] and vec_res["error"],
                    "compare": {"bm25": bm25_res, "vector": vec_res},
                }
            )
        else:
            res = _execute_mode(prompt, history, rag_mode)
            st.session_state.messages.append({"role": "assistant", **res})
