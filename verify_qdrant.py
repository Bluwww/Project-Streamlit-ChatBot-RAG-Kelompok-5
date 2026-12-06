"""Demonstrasi & bukti penggunaan Vector Database (Qdrant Cloud).

    python verify_qdrant.py                      # pertanyaan contoh
    python verify_qdrant.py "berapa sks skripsi"  # pertanyaan sendiri
    python verify_qdrant.py --k 5 "INF105"

Yang dibuktikan:
  1. Koneksi ke Qdrant Cloud & detail koleksi (jumlah titik, dimensi, jarak, status).
  2. Jumlah vektor per dokumen PDF dan contoh payload yang tersimpan.
  3. Pencarian vektor murni (skor cosine dari Qdrant), BM25 murni, dan hybrid (RRF).
  4. Selama retrieval, TIDAK ada file .pdf/.json yang dibuka (dipantau dengan audit hook Python).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

opened: list[str] = []


def _hook(event: str, args: tuple) -> None:
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        path = args[0].decode() if isinstance(args[0], bytes) else args[0]
        norm = path.replace("\\", "/").lower()
        if norm.endswith((".pdf", ".json")) and "site-packages" not in norm and "/.cache/" not in norm:
            opened.append(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*", help="pertanyaan uji")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    questions = [" ".join(args.question)] if args.question else [
        "Berapa batas maksimal masa studi program sarjana?",
        "Berapa sks mata kuliah INF105 di Informatika?",
    ]

    import config
    import retrieval
    from vectorstore import collection_stats, index_status

    print("=" * 72)
    print("1. KONEKSI & KOLEKSI QDRANT")
    st = index_status()
    print(f"   status index : {st['state']} - {st['message']}")
    if st["state"] != "ok":
        return 1
    for k, v in collection_stats().items():
        print(f"   {k:12s}: {v}")

    print("\n2. ISI KOLEKSI")
    per_file = retrieval.corpus_overview()
    for name, n in sorted(per_file.items()):
        print(f"   {n:5d} vektor  {name}")
    corpus = retrieval._corpus(retrieval._require_index())
    sample = corpus.document(len(corpus.ids) // 2)
    print("   contoh payload dari Qdrant:")
    print("   metadata    :", {k: v for k, v in sample.metadata.items() if not k.startswith("index_")})
    print("   page_content:", sample.page_content[:200].replace("\n", " ⏎ "), "…")

    sys.addaudithook(_hook)  # mulai pantau akses file
    print("\n3. RETRIEVAL")
    for q in questions:
        print(f"\n   Pertanyaan: {q}")
        t = time.time()
        docs, trace = retrieval.retrieve_with_trace(q, k=args.k)
        ms = (time.time() - t) * 1000
        print(f"   {len(docs)} potongan dalam {ms:.0f} ms | filter prodi: {trace[0]['prodi_difilter'] if trace else '-'}")
        print(f"   {'#':>2} {'vektor':>7} {'r.vek':>5} {'r.bm25':>6} {'rrf':>8}  sumber")
        for i, (d, t_) in enumerate(zip(docs, trace), 1):
            print(f"   {i:>2} {str(t_['skor_vektor']):>7} {str(t_['peringkat_vektor'] or '-'):>5} "
                  f"{str(t_['peringkat_bm25'] or '-'):>6} {t_['skor_rrf']:>8}  {retrieval.describe_source(d)}")
        print("   teratas:", docs[0].page_content.split("\n", 1)[-1][:220].replace("\n", " ⏎ "))

    print("\n4. BUKTI TANPA MEMBACA FILE DATASET")
    print(f"   file .pdf/.json yang dibuka selama retrieval: {len(opened)}")
    for p in opened:
        print("   !", p)
    print("   HASIL:", "LULUS - semua konteks berasal dari Qdrant" if not opened else "GAGAL")
    return 0 if not opened else 1


if __name__ == "__main__":
    sys.exit(main())