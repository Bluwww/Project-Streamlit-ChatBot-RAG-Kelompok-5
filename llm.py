"""Rantai RAG (LCEL): prompt -> Gemini (ChatGoogleGenerativeAI) -> teks.

Konteks hasil retrieval (Qdrant) disisipkan ke prompt; model diinstruksikan menjawab
HANYA dari konteks tersebut. Model dipilih lewat LLM_MODEL di .env.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterator

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import config
from retrieval import describe_source
from vectorstore import ensure_event_loop

MAX_HISTORY_MESSAGES = 8  # 4 giliran terakhir cukup untuk pertanyaan lanjutan

SYSTEM_PROMPT = """Anda adalah asisten akademik resmi Universitas Katolik Widya Mandala Surabaya (UKWMS) \
yang menjawab pertanyaan mahasiswa dan calon mahasiswa seputar Pedoman Akademik 2026/2027 \
(Fakultas Teknik) dan Peraturan Akademik UKWMS 2026.

Aturan menjawab:
1. Jawab HANYA berdasarkan KONTEKS yang diberikan. Jangan memakai pengetahuan di luar konteks \
dan jangan mengarang angka, kode mata kuliah, nama, tanggal, atau pasal.
2. Jika konteks tidak memuat jawabannya, katakan terus terang bahwa informasinya tidak ditemukan \
di pedoman, lalu sarankan menghubungi program studi terkait atau BAAK UKWMS. Jika konteks hanya \
menjawab sebagian pertanyaan, jawab bagian yang ada dan sebutkan bagian yang tidak ditemukan.
3. Perhatikan program studi. Setiap potongan konteks diawali nama program studinya. Bila pengguna \
menanyakan hal yang jawabannya berbeda antarprogram studi dan tidak menyebut prodi, sebutkan jawaban \
per program studi atau tanyakan prodi yang dimaksud. Peraturan Akademik UKWMS berlaku untuk semua prodi.
4. Jika ada dua konteks yang saling bertentangan, sampaikan keduanya beserta sumbernya; jangan memilih diam-diam.
5. Gunakan Bahasa Indonesia yang jelas dan ringkas. Gunakan daftar atau tabel bila menyajikan \
banyak item (mis. daftar mata kuliah). Di akhir jawaban, sebutkan sumbernya secara singkat \
(program studi/dokumen dan bagian atau pasal)."""

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "KONTEKS:\n{context}\n\nPERTANYAAN: {question}"),
    ]
)


@lru_cache(maxsize=1)
def _chain():
    from langchain_google_genai import ChatGoogleGenerativeAI

    ensure_event_loop()
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=config.get_api_key(),
        temperature=config.LLM_TEMPERATURE,
        max_retries=2,
    )
    return _PROMPT | llm | StrOutputParser()


def format_context(docs: list[Document]) -> str:
    if not docs:
        return "(tidak ada konteks yang relevan ditemukan)"
    return "\n\n".join(f"[Dokumen {i}] Sumber: {describe_source(d)}\n{d.page_content}" for i, d in enumerate(docs, 1))


def _history_messages(history: list[dict]) -> list[BaseMessage]:
    msgs: list[BaseMessage] = []
    for m in history[-MAX_HISTORY_MESSAGES:]:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        msgs.append(cls(content=m["content"]))
    # Gemini mewajibkan giliran pertama dari pengguna
    while msgs and not isinstance(msgs[0], HumanMessage):
        msgs.pop(0)
    return msgs


def _inputs(question: str, history: list[dict], docs: list[Document]) -> dict:
    return {"history": _history_messages(history), "context": format_context(docs), "question": question}


def generate_response(question: str, history: list[dict], docs: list[Document]) -> str:
    """Jawaban lengkap (non-streaming)."""
    return _chain().invoke(_inputs(question, history, docs))


def stream_response(question: str, history: list[dict], docs: list[Document]) -> Iterator[str]:
    """Jawaban bertahap untuk st.write_stream."""
    yield from _chain().stream(_inputs(question, history, docs))
