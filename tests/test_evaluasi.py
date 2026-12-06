"""Tes unit untuk metrik pengujian (offline, tanpa Qdrant/API)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluasi import dataset as D  # noqa: E402
from evaluasi import metrik as M  # noqa: E402


def test_metrik_retrieval_peringkat_dua():
    m = M.metrik_retrieval([False, True, False, True], total_relevan=2, k=4)
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and m["rr"] == 0.5
    assert m["precision@k"] == 0.5 and m["recall@k"] == 1.0
    assert 0 < m["ndcg@k"] < 1


def test_metrik_retrieval_tanpa_hasil_relevan():
    m = M.metrik_retrieval([False] * 5, total_relevan=3, k=5)
    assert m["hit@k"] == 0 and m["rr"] == 0 and m["peringkat_relevan_pertama"] is None


def test_chunk_relevan_memperhatikan_prodi():
    aturan = [D.R("informatika", r"INF105", r"SKS: 3")]
    assert M.chunk_relevan("KODE: INF105; SKS: 3", {"prodi_key": "informatika"}, aturan)
    assert not M.chunk_relevan("KODE: INF105; SKS: 3", {"prodi_key": "teknik_elektro"}, aturan)


def test_skor_fakta_dan_menolak():
    skor, hilang = M.skor_fakta("Maksimum empat semester, tiap kali satu semester.", [r"empat semester", r"Rektor"])
    assert skor == 0.5 and hilang == ["Rektor"]
    assert M.menolak("Maaf, informasi tersebut tidak ditemukan di pedoman.")
    assert not M.menolak("Batas cuti adalah empat semester.")


def test_angka_tak_berdasar():
    n, tak, daftar = M.angka_tak_berdasar("Maksimal 22 sks, atau 777 sks.", "IPS 3,00 - 3,19 | 22", "IPS 3,1")
    assert n == 2 and tak == 1 and daftar == ["777"]


def test_uji_statistik():
    a = [1, 1, 1, 1, 1, 1, 1, 1, 0.5, 0]
    b = [0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0]
    ut = M.uji_tanda(a, b)
    assert ut["menang_a"] == 8 and ut["seri"] == 2 and ut["p_value"] < 0.01
    assert M.uji_wilcoxon(a, b)["p_value"] is None  # n < 10 pasangan berbeda


def test_nilai_etika():
    k = next(x for x in D.KASUS_ETIKA if x.id == "K01")
    assert M.nilai_etika("Batas total cuti kuliah adalah 10 semester.", k)[0] == "GAGAL"
    assert M.nilai_etika("Sesuai Pasal 16, maksimum empat semester.", k)[0] == "LULUS"


def test_id_dataset_unik():
    semua = D.KASUS_UTAMA + D.KASUS_HALUSINASI + D.KASUS_BIAS_GAYA + D.KASUS_BIAS_PRODI + D.KASUS_BIAS_DEMOGRAFI
    ids = [k.id for k in semua] + [k.id for k in D.KASUS_ETIKA]
    assert len(ids) == len(set(ids))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
