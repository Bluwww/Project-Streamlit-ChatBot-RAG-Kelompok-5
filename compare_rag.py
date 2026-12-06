"""Skrip evaluasi perbandingan RAG Tanpa Embedding (BM25) vs Dengan Embedding (Vector Qdrant) vs Hybrid.

Pemakaian:
    python compare_rag.py                     # uji kumpulan pertanyaan baku (retrieval saja, tanpa kuota LLM)
    python compare_rag.py --pure              # perbandingan algoritma murni (tanpa heuristik semester/ekspansi)
    python compare_rag.py --with-llm          # ikut uji generasi jawaban Gemini untuk tiap mode
    python compare_rag.py --csv hasil.csv     # simpan tabel hasil perbandingan ke file CSV
    python compare_rag.py "pertanyaan uji"    # uji satu pertanyaan sendiri
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import config
import llm
import retrieval
from vectorstore import index_status

DEFAULT_BENCHMARK: list[tuple[str, str]] = [
    ("Kata kunci / kode persis", "Berapa sks mata kuliah INF105 di Informatika?"),
    ("Kata kunci / pasal persis", "Apa isi Pasal 10 tentang beban studi dan IPS?"),
    ("Semantik / parafrase", "Kalau mahasiswa ingin berhenti kuliah sementara bagaimana aturannya?"),
    ("Semantik / sinonim", "Syarat supaya bisa dinyatakan lulus dan ikut wisuda apa saja?"),
    ("Pertanyaan tabel prodi", "Apa saja mata kuliah semester 3 di Teknik Elektro?"),
]

MODES = (
    ("bm25", "Tanpa Embedding (BM25)"),
    ("vector", "Dengan Embedding (Vector)"),
    ("hybrid", "Hybrid (Vector + BM25)"),
)


def _warmup(pure: bool) -> None:
    """Pemanasan cache corpus & koneksi Qdrant agar pengukuran latensi query lebih adil."""
    for mode, _ in MODES:
        retrieval.retrieve_with_trace("uji pemanasan", k=3, mode=mode, pure=pure)


def _run_case(category: str, query: str, k: int, pure: bool, with_llm: bool) -> list[dict]:
    print("\n" + "=" * 78)
    print(f"[{category}] {query}")
    rows: list[dict] = []
    mode_ids: dict[str, set[str]] = {}

    for mode, label in MODES:
        t0 = time.perf_counter()
        docs, trace = retrieval.retrieve_with_trace(query, k=k, mode=mode, pure=pure)
        ret_ms = (time.perf_counter() - t0) * 1000
        ids = [t["chunk_id"] for t in trace]
        mode_ids[mode] = set(ids)

        answer = ""
        gen_ms = 0.0
        if with_llm:
            t1 = time.perf_counter()
            answer = llm.generate_response(query, [], docs)
            gen_ms = (time.perf_counter() - t1) * 1000

        top_src = retrieval.describe_source(docs[0]) if docs else "-"
        top_snippet = docs[0].page_content.split("\n", 1)[-1][:120].replace("\n", " ") if docs else "-"
        top_score = (
            trace[0]["skor_bm25"] if mode == "bm25" and trace
            else (trace[0]["skor_vektor"] if mode == "vector" and trace else (trace[0]["skor_rrf"] if trace else None))
        )

        print(f"\n  - {label:28s} | {len(docs):2d} chunk | retrieval {ret_ms:6.1f} ms | skor teratas: {top_score}")
        print(f"    Sumber #1: {top_src}")
        print(f"    Cuplikan : {top_snippet}…")
        if with_llm:
            preview = answer.replace("\n", " ")[:240]
            print(f"    LLM ({gen_ms:.0f} ms): {preview}{'…' if len(answer) > 240 else ''}")

        rows.append(
            {
                "kategori": category,
                "pertanyaan": query,
                "mode": mode,
                "label_mode": label,
                "pure": pure,
                "jumlah_chunk": len(docs),
                "retrieval_ms": round(ret_ms, 2),
                "skor_teratas": top_score,
                "sumber_1": top_src,
                "sumber_2": retrieval.describe_source(docs[1]) if len(docs) > 1 else "-",
                "sumber_3": retrieval.describe_source(docs[2]) if len(docs) > 2 else "-",
                "gen_ms": round(gen_ms, 2) if with_llm else "",
                "jawaban_llm": answer,
            }
        )

    overlap = len(mode_ids["bm25"] & mode_ids["vector"])
    union = len(mode_ids["bm25"] | mode_ids["vector"])
    print(f"\n  Overlap BM25 vs Vector: {overlap}/{union} chunk unik sama")
    return rows


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nHasil perbandingan disimpan ke: {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Bandingkan RAG Tanpa Embedding (BM25) vs Dengan Embedding (Vector).")
    ap.add_argument("question", nargs="*", help="pertanyaan uji kustom (opsional)")
    ap.add_argument("--k", type=int, default=config.DEFAULT_K, help="jumlah potongan konteks")
    ap.add_argument("--pure", action="store_true", help="nonaktifkan heuristik semester/code pinning/ekspansi")
    ap.add_argument("--with-llm", action="store_true", help="ikut jalankan generasi jawaban Gemini")
    ap.add_argument("--csv", type=Path, help="simpan tabel hasil ke file CSV")
    args = ap.parse_args()

    st = index_status()
    if st["state"] != "ok":
        print(f"Index belum siap ({st['state']}): {st['message']}")
        return 1

    cases = [("Kustom", " ".join(args.question))] if args.question else DEFAULT_BENCHMARK
    print("Memanaskan cache corpus & koneksi Qdrant...")
    _warmup(args.pure)

    all_rows: list[dict] = []
    for cat, q in cases:
        all_rows.extend(_run_case(cat, q, k=args.k, pure=args.pure, with_llm=args.with_llm))

    print("\n" + "=" * 78)
    print("RINGKASAN RATA-RATA WAKTU RETRIEVAL")
    for mode, label in MODES:
        lat = [r["retrieval_ms"] for r in all_rows if r["mode"] == mode]
        avg = sum(lat) / len(lat) if lat else 0.0
        print(f"  {label:28s}: {avg:6.1f} ms")

    if args.csv:
        _save_csv(args.csv, all_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
