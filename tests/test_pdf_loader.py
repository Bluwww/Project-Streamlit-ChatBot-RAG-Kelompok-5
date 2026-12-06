"""Tes ringan untuk pdf_loader (tanpa API/Qdrant). Jalankan: python tests/test_pdf_loader.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import pdf_loader  # noqa: E402


def test_clean_symbols():
    assert pdf_loader.clean("IPK \uf0b3 2,00") == "IPK ≥ 2,00"
    assert pdf_loader.clean("IPK \uf03c 2,75") == "IPK < 2,75"
    assert "\uf0e5" not in pdf_loader.clean("\uf0e5 K")


def test_prodi_mapping():
    expect = {
        "Buku_Pedoman_Akademik_PSINFOR_2026-2027.pdf": "informatika",
        "Pedoman_Akademik-FT-PSMTK_2026_2027.pdf": "magister_teknik_kimia",
        "Buku_Pedoman_Akademik_PSTK_2026-2027.pdf": "teknik_kimia",
        "Buku_Peraturan_Akademik_UKWMS_Tahun_2026.pdf": "ukwms",
    }
    for name, key in expect.items():
        assert config.prodi_for_file(name)[0] == key, name


def test_peraturan_pdf():
    path = config.DATA_DIR / "Buku_Peraturan_Akademik_UKWMS_Tahun_2026.pdf"
    docs, rep = pdf_loader.load_file(path)
    text = "\n".join(d.page_content for d in docs)
    assert len(docs) > 50 and rep.coverage > 0.97 and rep.table_fallback == 0
    assert "IPK ≥ 2,00" in text                          # simbol font Symbol dinormalisasi
    assert "2,00 – 2,49 | 18" in text                    # tabel IPS -> sks utuh per baris
    assert any("Pasal 10" in d.metadata.get("section", "") for d in docs)
    assert all(d.metadata["prodi_key"] == "ukwms" and d.metadata["page_start"] >= 1 for d in docs)
    assert len({d.metadata["chunk_id"] for d in docs}) == len(docs)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
