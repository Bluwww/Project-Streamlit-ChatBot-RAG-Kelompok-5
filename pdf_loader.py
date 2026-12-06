"""Membaca SEMUA file .pdf di folder dataset dan mengubahnya menjadi Document LangChain.

Modul ini HANYA dipakai oleh ingest.py. Chatbot saat menjawab tidak pernah membuka PDF;
semua pengetahuan diambil dari Qdrant.

Tahapan (per PDF):

1. Ekstraksi teks per halaman dengan PyMuPDF (berikut ukuran font & status tebal tiap baris).
2. Tabel (mis. kurikulum per semester) dideteksi terpisah dan diubah menjadi baris utuh
   "KODE: INF105; MATAKULIAH: Pengantar Pemrograman; SKS: 3; ...". Tanpa ini teks polos PDF
   memecah tiap sel menjadi baris sendiri sehingga SKS/kode tidak lagi menempel ke mata kuliahnya.
3. Normalisasi: glyph font Symbol/Wingdings (\\uf0b3 -> "≥", \\uf03c -> "<", dst.), hyphen/baris
   terpotong, nomor halaman dan daftar isi (garis titik-titik) dibuang.
4. Heading (baris tebal: BAB, Pasal, "1. Struktur Kurikulum", "SEMESTER I", ...) dilacak sebagai
   jalur bagian, mis. "BAB V EVALUASI PENDIDIKAN > Pasal 22 Hasil Studi Mahasiswa".
5. Chunking sadar-struktur: teks dipecah per bagian; tabel dipecah per kelompok baris dengan
   header kolom ikut diulang. Setiap chunk diberi HEADER (prodi, tahun, bagian, halaman) supaya
   embedding & BM25 tahu konteksnya - penting karena banyak prodi punya mata kuliah yang mirip.
6. Pemeriksaan kelengkapan: jumlah kata yang masuk chunk dibandingkan dengan kata di halaman
   (laporan `coverage`), dan tabel yang tidak bisa direkonstruksi lengkap otomatis memakai
   cadangan berbasis baris visual.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

warnings.filterwarnings("ignore", category=FutureWarning)
try:  # PyMuPDF menulis pesan ke stderr; matikan agar log ingest tetap bersih
    pymupdf.TOOLS.mupdf_display_errors(False)
except Exception:  # noqa: BLE001
    pass

# --------------------------------------------------------------------------- #
# 1. Pembersihan teks
# --------------------------------------------------------------------------- #
# Glyph "private use" dari font Symbol/Wingdings. Hasil pindai ke-8 PDF: hanya 6 kode ini
# yang muncul; kode lain (jika ada di PDF baru) dibuang agar tidak mengotori teks.
SYMBOL_MAP = {
    "\uf0b3": "≥",
    "\uf0a3": "≤",
    "\uf03c": "<",
    "\uf03e": ">",
    "\uf0e5": "∑",
    "\uf0b4": "×",
    "\uf0b1": "±",
    "\uf0b9": "≠",
    "\uf0ae": "→",
    "\uf0b7": "•",
    "\uf0a7": "•",
    "\uf0d8": "•",
    "\uf06f": "☐",
    "\uf0fc": "✓",
    "\uf028": "Telp.",
}
_PUA = re.compile(r"[\ue000-\uf8ff]")
_SPACES = re.compile(r"[ \t\u00a0\u2009\u200b]+")
_DOT_LEADER = re.compile(r"\.{4,}|(?:\. ){5,}")
_PAGE_NO = re.compile(r"^(?:\d{1,3}|[ivxlc]{1,6})$", re.I)
_LIST_START = re.compile(r"^(?:\(?\d{1,2}[\.\)]\s|\(?[a-z][\.\)]\s|[•\-–▪●○☐✓]\s*\S|\d+(?:\.\d+)+\s)")


def clean(s: str) -> str:
    """Normalisasi satu potong teks (tanpa menyentuh baris baru)."""
    for src, dst in SYMBOL_MAP.items():
        s = s.replace(src, dst)
    s = _PUA.sub("", s)
    s = s.replace("\u00ad", "")
    return _SPACES.sub(" ", s).strip()


def _tokens(text: str) -> Counter:
    return Counter(re.findall(r"\w+", text.lower()))


def _overlap(expected: Counter, got: Counter) -> int:
    return sum(min(n, got.get(t, 0)) for t, n in expected.items())


# --------------------------------------------------------------------------- #
# 2. Tabel
# --------------------------------------------------------------------------- #
_NUMERIC_CELL = re.compile(r"^[\d.,\-–/ ]+$")
_ROW_NO = re.compile(r"^\d{1,3}[.)]?$")
WIDE_GRID_COLS = 8  # tabel dengan >= 8 kolom mentah umumnya berisi sel yang digabung


def _cell_text(words: list, bbox: tuple[float, float, float, float]) -> str:
    """Teks satu sel: kata yang titik tengahnya di dalam sel, diurut per baris visual."""
    x0, y0, x1, y1 = bbox
    sel = [w for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]
    sel.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: list[list] = []  # [y_tengah, [kata...]]
    for w in sel:
        yc, h = (w[1] + w[3]) / 2, max(w[3] - w[1], 1.0)
        if lines and abs(yc - lines[-1][0]) <= 0.6 * h:
            lines[-1][1].append(w)
        else:
            lines.append([yc, [w]])
    text = " ".join(" ".join(x[4] for x in sorted(ln[1], key=lambda w: w[0])) for ln in lines)
    return clean(text)


def _visual_lines(words: list, bbox) -> list[str]:
    """Cadangan: baris visual di dalam bbox, kolom dipisah ' | ' berdasarkan jarak horizontal."""
    x0, y0, x1, y1 = bbox
    sel = [w for w in words if x0 - 1 <= (w[0] + w[2]) / 2 <= x1 + 1 and y0 - 1 <= (w[1] + w[3]) / 2 <= y1 + 1]
    sel.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows: list[list] = []
    for w in sel:
        yc, h = (w[1] + w[3]) / 2, max(w[3] - w[1], 1.0)
        if rows and abs(yc - rows[-1][0]) <= 0.6 * h:
            rows[-1][1].append(w)
        else:
            rows.append([yc, [w]])
    out = []
    for _, ws in rows:
        ws.sort(key=lambda w: w[0])
        parts, cur, prev_x1 = [], [], None
        for w in ws:
            if prev_x1 is not None and w[0] - prev_x1 > 14:
                parts.append(" ".join(cur))
                cur = []
            cur.append(w[4])
            prev_x1 = w[2]
        parts.append(" ".join(cur))
        line = clean(" | ".join(p for p in parts if p))
        if line:
            out.append(line)
    return out


def _looks_like_header(row: list[str]) -> bool:
    cells = [c for c in row if c]
    if len(row) < 3 or len(cells) < max(2, len(row) * 0.5):
        return False
    if any(c in (":", "-", "–") or len(c) > 70 for c in cells):  # baris "Label : Nilai" / sel isi, bukan header
        return False
    return not any(_NUMERIC_CELL.match(c) for c in cells)


def _merge_raw(prev: list[str], cur: list[str]) -> list[str]:
    return [f"{a} {b}".strip() if b else a for a, b in zip(prev, cur)]


def _table_rows(raw: list[list[str]]) -> list[list[str]]:
    """Rapikan baris tabel mentah: buang baris/kolom kosong, gabungkan baris lanjutan."""
    raw = [r for r in raw if any(r)]
    if not raw:
        return []
    ncols = len(raw[0])
    wide = ncols >= WIDE_GRID_COLS

    merged: list[list[str]] = []
    for i, row in enumerate(raw):
        first = next((c for c in row if c), "")
        if wide:
            continuation = bool(merged) and i > 0 and not _ROW_NO.match(first)
        else:
            continuation = bool(merged) and i > 0 and not row[0] and len(merged[-1]) == len(row) and any(row[1:])
        if continuation:
            merged[-1] = _merge_raw(merged[-1], row)
        else:
            merged.append(list(row))

    if wide:  # sel digabung: ratakan per baris (buang sel kosong)
        return [[c for c in r if c] for r in merged]
    keep = [j for j in range(ncols) if any(r[j] for r in merged)]  # buang kolom yang kosong semua
    return [[r[j] for j in keep] for r in merged]


def _render_rows(header: list[str] | None, rows: list[list[str]]) -> list[str]:
    lines = []
    for r in rows:
        if header and len(header) == len(r):
            pairs = [f"{h}: {v}" for h, v in zip(header, r) if v and h.lower().strip(". ") not in ("no", "nomor")]
            lines.append("; ".join(pairs))
        else:
            lines.append(" | ".join(c for c in r if c and c != ":"))
    return [ln for ln in lines if ln]


@dataclass
class TableBlock:
    page: int
    printed: str | None
    header: list[str] | None
    lines: list[str]            # satu baris teks per baris tabel
    fallback: bool = False      # True bila direkonstruksi dari baris visual
    paired: bool = False        # True bila tiap baris sudah berformat "Header: nilai"
    coverage: float = 1.0


def _extract_table(table, words: list, last_header: dict, page: int, printed: str | None) -> TableBlock | None:
    raw = [[_cell_text(words, c) if c else "" for c in r.cells] for r in table.rows]
    rows = _table_rows(raw)
    if not rows:
        return None

    header: list[str] | None = None
    if _looks_like_header(rows[0]):
        header = rows[0]
        rows = rows[1:]
        last_header[len(header)] = header
    elif rows and len(rows[0]) in last_header:  # tabel lanjutan di halaman berikutnya (tanpa header)
        header = last_header[len(rows[0])]
    lines = _render_rows(header, rows)
    if header and rows and not any(r for r in rows):
        lines = []

    expected = _tokens(clean(" ".join(w[4] for w in words if table.bbox[0] - 1 <= (w[0] + w[2]) / 2 <= table.bbox[2] + 1
                                       and table.bbox[1] - 1 <= (w[1] + w[3]) / 2 <= table.bbox[3] + 1)))
    got = _tokens(" ".join(([" ".join(header)] if header else []) + lines))
    if header:  # kolom nomor baris sengaja tidak dirender (tidak berguna untuk pencarian)
        for j, h in enumerate(header):
            if h.lower().strip(". ") in ("no", "nomor"):
                got.update(_tokens(" ".join(r[j] for r in rows if len(r) == len(header))))
    total = sum(expected.values()) or 1
    coverage = _overlap(expected, got) / total
    if coverage < 0.97:  # rekonstruksi sel kehilangan teks -> pakai baris visual (tanpa kehilangan teks)
        return TableBlock(page, printed, None, _visual_lines(words, table.bbox), fallback=True, coverage=coverage)
    paired = bool(header and rows and all(len(r) == len(header) for r in rows))
    return TableBlock(page, printed, header, lines, paired=paired, coverage=coverage)


# --------------------------------------------------------------------------- #
# 3. Halaman -> urutan item (heading / paragraf / tabel)
# --------------------------------------------------------------------------- #
@dataclass
class Item:
    kind: str                    # "heading" | "para" | "table"
    page: int
    printed: str | None
    text: str = ""
    table: TableBlock | None = None


def _line_is_bold(spans: list[dict]) -> float:
    chars = [(len(s["text"].strip()), bool(s["flags"] & 16) or "bold" in s["font"].lower()) for s in spans if s["text"].strip()]
    total = sum(n for n, _ in chars)
    return sum(n for n, b in chars if b) / total if total else 0.0


def _is_heading(text: str, bold_ratio: float) -> bool:
    return (
        bold_ratio >= 0.9
        and 2 <= len(text) <= 120
        and not text.endswith(":")
        and not re.fullmatch(r"[\d\s.,]+", text)
        and not _DOT_LEADER.search(text)
    )


def _join_lines(lines: list[str]) -> list[str]:
    """Gabungkan baris hasil pemotongan visual menjadi paragraf; butir daftar tetap terpisah."""
    paras: list[str] = []
    for ln in lines:
        if not paras:
            paras.append(ln)
        elif _LIST_START.match(ln):
            paras.append(ln)
        elif paras[-1].endswith("-") and ln[:1].isalpha() and not paras[-1].endswith(" -"):
            paras[-1] = paras[-1] + ln  # "Wisconsin-" + "Madison"
        else:
            paras[-1] = paras[-1] + " " + ln
    return paras


def _parse_page(page, page_no: int, last_header: dict, stats: Counter) -> tuple[list[Item], Counter, Counter]:
    """Kembalikan (items, token_halaman, token_dibuang) untuk satu halaman."""
    height = page.rect.height
    words = page.get_text("words")
    page_tokens = _tokens(clean(" ".join(w[4] for w in words)))

    found: list = []
    try:
        # find_tables() lambat (~0,3 dtk/halaman) dan mengandalkan garis tabel; halaman tanpa
        # objek gambar/garis pasti tanpa tabel, jadi dilewati.
        if len(page.get_drawings()) >= 1:
            found = list(page.find_tables().tables)
    except Exception:  # noqa: BLE001 - halaman aneh: lanjut tanpa deteksi tabel
        found = []
    boxes = [pymupdf.Rect(t.bbox) for t in found]

    blocks = [b for b in page.get_text("dict", sort=True)["blocks"] if b["type"] == 0]

    # nomor halaman cetak (blok angka di bagian bawah halaman)
    printed: str | None = None
    body_blocks = []
    for b in blocks:
        text = clean(" ".join("".join(s["text"] for s in ln["spans"]) for ln in b["lines"]))
        if b["bbox"][1] > height * 0.90 and _PAGE_NO.match(text):
            printed = text
            continue
        body_blocks.append(b)

    tables = [(t, _extract_table(t, words, last_header, page_no, printed)) for t in found]
    pending = sorted(((t.bbox[1], tb) for t, tb in tables if tb), key=lambda x: x[0])

    items: list[Item] = []
    dropped = Counter()

    def flush_tables(up_to_y: float | None) -> None:
        while pending and (up_to_y is None or pending[0][0] <= up_to_y):
            _, tb = pending.pop(0)
            tb.printed = printed
            items.append(Item("table", page_no, printed, table=tb))
            stats["tables"] += 1
            stats["table_fallback"] += int(tb.fallback)

    # Kumpulkan baris teks di luar tabel, lalu gabungkan potongan yang SEBARIS (mis. "Course" ":"
    # "CHINESE IV" yang tersimpan sebagai tiga baris terpisah) menjadi satu baris visual.
    raw_lines: list[dict] = []
    for bi, b in enumerate(body_blocks):
        for ln in b["lines"]:
            lb = pymupdf.Rect(ln["bbox"])
            cx, cy = (lb.x0 + lb.x1) / 2, (lb.y0 + lb.y1) / 2
            if any(r.x0 - 1 <= cx <= r.x1 + 1 and r.y0 - 1 <= cy <= r.y1 + 1 for r in boxes):
                continue  # isi tabel sudah ditangani terpisah
            spans = [s for s in ln["spans"] if s["text"].strip()]
            text = clean("".join(s["text"] for s in ln["spans"]))
            if not spans or not text:
                continue
            raw_lines.append({"y": cy, "x": lb.x0, "h": max(lb.height, 1.0), "text": text,
                              "bold": _line_is_bold(spans), "block": bi, "y0": lb.y0})

    rows: list[list[dict]] = []
    for ln in raw_lines:  # raw_lines sudah berurutan (sort=True); kelompokkan yang sebaris
        for row in rows[-3:]:
            if abs(row[0]["y"] - ln["y"]) <= 0.6 * ln["h"] and ln["block"] != row[0]["block"]:
                row.append(ln)
                break
        else:
            rows.append([ln])

    para_lines: list[str] = []
    para_block = -1

    def end_para() -> None:
        for p in _join_lines(para_lines):
            items.append(Item("para", page_no, printed, text=p))
        para_lines.clear()

    for row in rows:
        row.sort(key=lambda r: r["x"])
        flush_tables(row[0]["y0"])
        text = clean(" ".join(r["text"] for r in row))
        if _DOT_LEADER.search(text):  # baris daftar isi
            dropped.update(_tokens(text))
            stats["toc_lines"] += 1
            continue
        if row[0]["block"] != para_block:
            end_para()
            para_block = row[0]["block"]
        # heading hanya bila baris itu satu potongan tebal (bukan "Label : nilai")
        if len(row) == 1 and _is_heading(text, row[0]["bold"]):
            end_para()
            items.append(Item("heading", page_no, printed, text=text))
        else:
            para_lines.append(text)
    end_para()
    flush_tables(None)

    if printed:
        dropped.update(_tokens(printed))
    return items, page_tokens, dropped


# --------------------------------------------------------------------------- #
# 4. Heading -> jalur bagian
# --------------------------------------------------------------------------- #
_BAB = re.compile(r"^BAB\s+[IVXLC\d]+\b", re.I)
_PASAL = re.compile(r"^Pasal\s+\d+", re.I)
_LABEL_ONLY = re.compile(r"^(?:BAB\s+[IVXLC\d]+|Pasal\s+\d+[A-Za-z]?)$", re.I)
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)[\.\)]?\s+\S")
_LETTERED = re.compile(r"^[A-Z][\.\)]\s+\S")


@dataclass
class _H:
    level: int
    kind: str  # "bab" | "pasal" | "num" | "plain"
    text: str


def _push_heading(stack: list[_H], text: str) -> None:
    if _BAB.match(text):
        level, kind = 0, "bab"
    elif _PASAL.match(text):
        level, kind = 1, "pasal"
    elif m := _NUMBERED.match(text):
        level, kind = len(m.group(1).split(".")), "num"
    elif _LETTERED.match(text):
        level, kind = 2, "num"
    else:
        kind = "plain"
        if not stack:
            level = 1
        elif stack[-1].kind == "plain":
            level = stack[-1].level  # saudara (mis. SEMESTER I -> SEMESTER II)
        else:
            level = stack[-1].level + 1
    while stack and stack[-1].level >= level:
        stack.pop()
    stack.append(_H(level, kind, text[:90]))


def _section_path(stack: list[_H]) -> str:
    return " > ".join(h.text for h in stack)


# --------------------------------------------------------------------------- #
# 5. Chunking per dokumen
# --------------------------------------------------------------------------- #
class _DocBuilder:
    def __init__(self, path: Path):
        self.path = path
        self.prodi_key, prodi_name = config.prodi_for_file(path.name)
        pretty = path.stem.replace("_", " ").replace("-", " ")
        self.prodi_name = prodi_name or pretty
        self.doc_title = config.title_for_prodi(self.prodi_key, pretty)
        self.tahun = ""
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "; ", ". ", " ", ""],
            add_start_index=True,
        )
        self.docs: list[Document] = []
        self._n = 0
        # buffer teks untuk satu rangkaian bagian: [(teks, halaman, halaman_cetak)]
        self._buf: list[tuple[str, int, str | None]] = []
        self._buf_section = ""

    # -- header & metadata ------------------------------------------------- #
    def _tag(self, what: str, section: str, pages: str) -> str:
        parts = [self.prodi_name]
        if self.tahun:
            parts.append(f"TA {self.tahun}")
        parts.append(f"{what}: {section}" if section else what)
        if pages:
            parts.append(f"hlm. {pages}")
        return "[" + " | ".join(parts) + "]"

    @staticmethod
    def _page_span(pages: list[int], printed: list[str | None]) -> tuple[str, int, int]:
        p = [x for x in printed if x]
        label = (p[0] if len(set(p)) == 1 else f"{p[0]}-{p[-1]}") if p else ""
        return label, min(pages), max(pages)

    def _emit(self, prefix_what: str, section: str, body: str, doc_type: str,
              pages: list[int], printed: list[str | None]) -> None:
        label, p0, p1 = self._page_span(pages, printed)
        self._n += 1
        self.docs.append(
            Document(
                page_content=f"{self._tag(prefix_what, section, label)}\n{body}".strip(),
                metadata={
                    k: v
                    for k, v in {
                        "source_file": self.path.name,
                        "doc_title": self.doc_title,
                        "prodi_key": self.prodi_key,
                        "prodi_name": self.prodi_name,
                        "tahun_akademik": self.tahun,
                        "doc_type": doc_type,
                        "section": section,
                        "page_start": p0,
                        "page_end": p1,
                        "halaman": label,
                        "chunk_id": f"{self.prodi_key}:{self.path.stem}:{self._n:04d}",
                    }.items()
                    if v not in (None, "")
                },
            )
        )

    # -- teks -------------------------------------------------------------- #
    def add_text(self, text: str, section: str, page: int, printed: str | None) -> None:
        if not self._buf:
            self._buf_section = section
        self._buf.append((text, page, printed))

    def section_changed(self, new_section: str) -> None:
        """Dipanggil saat heading berganti: tutup buffer bila sudah cukup besar."""
        size = sum(len(t) + 1 for t, _, _ in self._buf)
        if self._buf and size >= config.MIN_SECTION_CHUNK:
            self.flush_text()

    def flush_text(self) -> None:
        if not self._buf:
            return
        pieces: list[str] = []
        offsets: list[tuple[int, int, str | None]] = []
        pos = 0
        for text, page, printed in self._buf:
            offsets.append((pos, page, printed))
            pieces.append(text)
            pos += len(text) + 1
        body = "\n".join(pieces)
        section = self._buf_section
        self._buf = []

        for ch in self.splitter.create_documents([body]):
            start = ch.metadata.get("start_index", 0)
            end = start + len(ch.page_content)
            # halaman = segmen paragraf yang beririsan dengan potongan ini
            seg = [
                (pg, pr)
                for k, (off, pg, pr) in enumerate(offsets)
                if off < end and (k + 1 == len(offsets) or offsets[k + 1][0] > start)
            ] or [(offsets[-1][1], offsets[-1][2])]
            part = ch.page_content.strip()
            if part:
                self._emit("Bagian", section, part, "text", [s[0] for s in seg], [s[1] for s in seg])

    # -- tabel ------------------------------------------------------------- #
    def add_table(self, tb: TableBlock, section: str) -> None:
        self.flush_text()
        if not tb.lines:
            return
        head = (" | ".join(tb.header) + "\n") if (tb.header and not tb.paired) else ""
        group: list[str] = []
        size = 0
        limit = config.CHUNK_SIZE

        def flush() -> None:
            if group:
                self._emit("Tabel", section, head + "\n".join(group), "table", [tb.page], [tb.printed])
                group.clear()

        for ln in tb.lines:
            if len(ln) > limit * 1.5:  # satu baris sangat panjang: pecah dengan splitter
                flush()
                size = 0
                for piece in self.splitter.split_text(ln):
                    self._emit("Tabel", section, head + piece, "table", [tb.page], [tb.printed])
                continue
            if group and size + len(ln) + 1 > limit:
                flush()
                size = 0
            group.append(ln)
            size += len(ln) + 1
        flush()


def _detect_year(doc: pymupdf.Document) -> str:
    text = " ".join(doc[i].get_text() for i in range(min(4, len(doc))))
    m = re.search(r"(20\d\d)\s*/\s*(20\d\d)", text)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    m = re.search(r"\b(20\d\d)\b", text)
    return m.group(1) if m else ""


@dataclass
class FileReport:
    name: str
    pages: int = 0
    chunks: int = 0
    tables: int = 0
    table_fallback: int = 0
    toc_lines: int = 0
    coverage: float = 1.0
    empty_pages: list[int] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 6. API publik
# --------------------------------------------------------------------------- #
def discover_pdf_files(data_dir: Path | None = None) -> list[Path]:
    """Semua file .pdf di folder dataset (rekursif, terurut agar hasil deterministik)."""
    data_dir = Path(data_dir or config.DATA_DIR)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {data_dir}")
    files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    if not files:
        raise FileNotFoundError(f"Tidak ada file .pdf di {data_dir}")
    return files


def load_file(path: Path) -> tuple[list[Document], FileReport]:
    path = Path(path)
    report = FileReport(name=path.name)
    try:
        pdf = pymupdf.open(path)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Gagal membuka {path.name}: {e}") from e

    builder = _DocBuilder(path)
    builder.tahun = _detect_year(pdf)
    report.pages = len(pdf)

    stats: Counter = Counter()
    last_header: dict[int, list[str]] = {}
    stack: list[_H] = []
    seen_tokens, page_tokens_all, dropped_all = Counter(), Counter(), Counter()
    pending_label: _H | None = None
    used = True  # apakah heading terakhir sudah punya isi (paragraf/tabel)

    for i, page in enumerate(pdf, start=1):
        items, ptok, dropped = _parse_page(page, i, last_header, stats)
        page_tokens_all.update(ptok)
        dropped_all.update(dropped)
        if not items:
            report.empty_pages.append(i)
            continue
        for it in items:
            if it.kind == "heading":
                seen_tokens.update(_tokens(it.text))  # heading masuk header/teks chunk
                # "Pasal 10" + judulnya di baris berikut digabung jadi satu heading
                if stack and _LABEL_ONLY.match(stack[-1].text) and pending_label is stack[-1]:
                    stack[-1].text = f"{stack[-1].text} {it.text}"[:90]
                    pending_label = None
                else:
                    builder.section_changed(_section_path(stack))
                    if stack and not used and not _LABEL_ONLY.match(stack[-1].text):
                        # heading sebelumnya belum punya isi dan akan tergantikan: simpan teksnya
                        builder.add_text(stack[-1].text, _section_path(stack[:-1]), it.page, it.printed)
                    _push_heading(stack, it.text)
                    used = False
                    pending_label = stack[-1] if _LABEL_ONLY.match(it.text) else None
                continue
            pending_label = None
            used = True
            if it.kind == "para":
                builder.add_text(it.text, _section_path(stack), it.page, it.printed)
                seen_tokens.update(_tokens(it.text))
            else:
                tb = it.table
                builder.add_table(tb, _section_path(stack))
                seen_tokens.update(_tokens(" ".join(([" ".join(tb.header)] if tb.header else []) + tb.lines)))
    builder.flush_text()

    report.chunks = len(builder.docs)
    report.tables = stats["tables"]
    report.table_fallback = stats["table_fallback"]
    report.toc_lines = stats["toc_lines"]
    # coverage: kata di halaman yang sudah muncul di chunk atau sengaja dibuang (daftar isi / nomor halaman)
    covered = _overlap(page_tokens_all, seen_tokens + dropped_all)
    report.coverage = covered / (sum(page_tokens_all.values()) or 1)
    return builder.docs, report


def load_all(data_dir: Path | None = None) -> tuple[list[Document], dict[str, int], list[FileReport]]:
    """Muat seluruh dataset PDF. Kembalikan (documents, chunk_per_file, laporan_per_file)."""
    docs: list[Document] = []
    per_file: dict[str, int] = {}
    reports: list[FileReport] = []
    for path in discover_pdf_files(data_dir):
        file_docs, rep = load_file(path)
        if not file_docs:
            raise RuntimeError(f"{path.name}: tidak ada teks yang bisa diekstrak (PDF hasil scan? perlu OCR).")
        per_file[path.name] = len(file_docs)
        reports.append(rep)
        docs.extend(file_docs)

    ids = Counter(d.metadata["chunk_id"] for d in docs)
    dupes = [i for i, n in ids.items() if n > 1]
    if dupes:
        raise RuntimeError(f"chunk_id duplikat ({len(dupes)}), contoh: {dupes[:3]}")
    return docs, per_file, reports
