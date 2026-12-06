"""Ingestion: baca SEMUA PDF di data/ -> chunk -> embedding -> simpan ke Qdrant Cloud.

Pemakaian:
    python ingest.py               # sinkronkan: lewati jika sudah lengkap, lanjutkan jika terputus,
                                   # selain itu hapus koleksi lama & bangun ulang dari PDF
    python ingest.py --force       # paksa hapus & bangun ulang
    python ingest.py --dry-run     # hanya ekstrak PDF & tampilkan statistik/contoh chunk (tanpa API/DB)
    python ingest.py --status      # bandingkan PDF di data/ dengan isi Qdrant (tanpa mengubah apa pun)
    python ingest.py --reset-only  # hanya hapus koleksi di Qdrant
    python ingest.py --data-dir D  # pakai folder PDF lain

Urutan aman: PDF diekstrak DAN embedding diuji dulu; baru koleksi lama dihapus. Jadi PDF rusak
atau API key salah tidak akan menghapus database yang masih bagus.
Progres tersimpan di Qdrant itu sendiri (tiap titik memuat cap fingerprint & total), jadi proses
yang terputus (kuota/Ctrl+C) otomatis dilanjutkan pada eksekusi berikutnya.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import config
from pdf_loader import discover_pdf_files, load_all
from vectorstore import (
    collection_stats,
    dataset_fingerprint,
    embedding_model_name,
    fetch_all_points,
    get_embeddings,
    index_info,
    model_key,
    open_store,
    reset_collection,
    to_qdrant_id,
)


class QuotaExhausted(RuntimeError):
    """Kuota habis; progres tersimpan di Qdrant, jalankan `python ingest.py` lagi nanti."""


def _is_rate_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return any(s in msg for s in ("429", "resource_exhausted", "resource exhausted", "quota",
                                  "rate limit", "rate_limit", "too many requests"))


def _is_daily_quota(err: Exception) -> bool:
    msg = str(err).lower().replace(" ", "").replace("_", "")
    return any(s in msg for s in ("perday", "daily", "dailylimit", "quotaexceededfortheday"))


def _add_with_retry(store, batch) -> None:
    for attempt in range(1, config.EMBED_MAX_RETRIES + 1):
        try:
            store.add_documents(batch, ids=[to_qdrant_id(d.metadata["chunk_id"]) for d in batch])
            return
        except Exception as e:  # noqa: BLE001 - tiap SDK punya kelas error berbeda
            if not _is_rate_limit(e):
                raise
            if _is_daily_quota(e) or attempt == config.EMBED_MAX_RETRIES:
                raise QuotaExhausted(str(e)) from e
            wait = config.EMBED_RETRY_WAIT * attempt
            print(f"  Kena limit per menit; menunggu {wait:.0f} dtk (percobaan {attempt}/{config.EMBED_MAX_RETRIES})...")
            time.sleep(wait)


def _print_stats(docs, per_file, reports) -> None:
    print(f"\nTotal chunk: {len(docs)}")
    by_name = {r.name: r for r in reports}
    for name, n in per_file.items():
        r = by_name[name]
        print(f"  {n:5d} chunk | {r.pages:3d} hlm | {r.tables:2d} tabel (cadangan {r.table_fallback}) | "
              f"daftar-isi dibuang {r.toc_lines:3d} baris | coverage kata {r.coverage:.1%} | {name}")
    types = Counter(d.metadata.get("doc_type") for d in docs)
    lens = sorted(len(d.page_content) for d in docs)
    print(f"Jenis: {dict(types)}")
    print(f"Panjang chunk (karakter): min {lens[0]}, median {lens[len(lens) // 2]}, maks {lens[-1]}")
    print("Catatan: coverage = kata halaman yang masuk chunk (+ daftar isi/nomor halaman yang sengaja dibuang).")


def _status(files, fp) -> int:
    info = index_info()
    print(f"PDF di data/ : {len(files)} file, fingerprint {fp[:12]}…")
    if not info["exists"] or not info["count"]:
        print("Qdrant       : koleksi kosong / belum ada")
        return 1
    same = info.get("fingerprint") == fp
    print(f"Qdrant       : {info['count']} titik (total seharusnya {info.get('total')}), "
          f"fingerprint {str(info.get('fingerprint'))[:12]}…, model {info.get('model_key')}")
    print("Kesimpulan   :", "SESUAI dengan PDF saat ini" if same and info["count"] == info.get("total")
          else "TIDAK sesuai / belum lengkap -> jalankan `python ingest.py`")
    return 0 if same else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest seluruh PDF di data/ ke Qdrant Cloud.")
    ap.add_argument("--force", action="store_true", help="hapus & bangun ulang walau sudah up-to-date")
    ap.add_argument("--resume", action="store_true", help="(opsional) lanjutan otomatis sudah menjadi perilaku bawaan")
    ap.add_argument("--dry-run", action="store_true", help="hanya ekstrak & tampilkan statistik (tanpa API/DB)")
    ap.add_argument("--status", action="store_true", help="bandingkan PDF dengan isi Qdrant")
    ap.add_argument("--reset-only", action="store_true", help="hanya hapus koleksi Qdrant")
    ap.add_argument("--data-dir", type=Path, help="folder PDF (default: ./data atau RAG_DATA_DIR)")
    args = ap.parse_args()

    if args.data_dir:
        config.DATA_DIR = args.data_dir.resolve()

    if args.reset_only:
        reset_collection()
        print("Selesai: koleksi Qdrant dihapus. Jalankan `python ingest.py` untuk membangun index.")
        return 0

    files = discover_pdf_files()
    print(f"Dataset PDF: {config.DATA_DIR}")
    for f in files:
        print(f"  - {f.name}")
    fp = dataset_fingerprint(files)

    if args.status:
        return _status(files, fp)

    # --- a. Ekstrak PDF (belum menyentuh database lama) ---------------------- #
    t0 = time.time()
    print("\nMengekstrak PDF (deteksi tabel memakan waktu beberapa menit)...")
    docs, per_file, reports = load_all()
    _print_stats(docs, per_file, reports)
    print(f"Ekstraksi selesai dalam {time.time() - t0:.0f} dtk.")

    if args.dry_run:
        print("\nContoh chunk:")
        tables = [d for d in docs if d.metadata.get("doc_type") == "table"]
        for d in (docs[len(docs) // 3], tables[len(tables) // 2], docs[-1]):
            print("-" * 70)
            print(d.page_content[:600])
            print(f"metadata: {d.metadata}")
        print("\n(dry-run) Tidak ada perubahan pada Qdrant.")
        return 0

    # --- b. Tentukan: lewati / lanjutkan / bangun ulang ---------------------- #
    info = index_info()
    same_fp = info.get("fingerprint") == fp
    complete = same_fp and info["count"] == info.get("total")
    if complete and not args.force:
        print(f"\nIndex di Qdrant sudah lengkap dan sesuai PDF ({info['count']} titik). Pakai --force untuk bangun ulang.")
        return 0
    resuming = same_fp and not complete and not args.force and info["count"] > 0

    # --- c. Uji embedding SEBELUM menghapus apa pun --------------------------- #
    print(f"\nEmbedding: {model_key()}")
    try:
        get_embeddings().embed_query("uji koneksi")
    except Exception as e:  # noqa: BLE001
        print(f"\nGAGAL menguji embedding ({embedding_model_name()}): {e}")
        print("Database lama TIDAK diubah. Periksa API key / nama model / koneksi di .env.")
        return 1

    if not resuming:
        reset_collection()  # buang vektor lama (mis. hasil ingest JSON)
    store = open_store()

    stamp = {"index_fingerprint": fp, "index_total": len(docs), "embedding_model": model_key(),
             "ingested_at": datetime.now().isoformat(timespec="seconds")}
    for d in docs:
        d.metadata.update(stamp)

    done: set[str] = set()
    if resuming:
        done = set(fetch_all_points()[0])
    todo = [d for d in docs if d.metadata["chunk_id"] not in done]
    print(("Melanjutkan: " if resuming else "Membangun baru: ") +
          f"{len(done)}/{len(docs)} chunk sudah ada di Qdrant; {len(todo)} akan diproses.")

    api = config.EMBEDDING_PROVIDER != "local"
    size = config.EMBED_BATCH_SIZE if api else config.UPSERT_BATCH_SIZE
    try:
        for i in range(0, len(todo), size):
            batch = todo[i: i + size]
            _add_with_retry(store, batch)
            print(f"  tersimpan di Qdrant {len(done) + i + len(batch)}/{len(docs)}")
            if api and i + size < len(todo):
                time.sleep(config.EMBED_BATCH_DELAY)
    except QuotaExhausted as e:
        print(f"\nBERHENTI: kuota/limit API habis.\n{e}\n")
        print("Progres tersimpan di Qdrant. Lanjutkan nanti dengan: python ingest.py")
        print("Atau pakai embedding lokal tanpa kuota: EMBEDDING_PROVIDER=local di .env, lalu `python ingest.py --force`.")
        return 2
    except KeyboardInterrupt:
        print("\nDihentikan. Progres tersimpan di Qdrant. Lanjutkan dengan: python ingest.py")
        return 130

    # --- d. Verifikasi langsung ke Qdrant ------------------------------------- #
    final = index_info()
    if final["count"] != len(docs):
        print(f"PERINGATAN: {final['count']} titik tersimpan, seharusnya {len(docs)}. Jalankan --force.")
        return 1
    stats = collection_stats()
    print(f"\nSELESAI. {final['count']} chunk tersimpan di Qdrant")
    print(f"  koleksi={stats['collection']} host={stats['host']} dimensi={stats['vector_size']} "
          f"jarak={stats['distance']} status={stats['status']}")
    print("Buktikan penggunaan Vector Database: python verify_qdrant.py")
    print("Jalankan aplikasi: streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
