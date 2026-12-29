"""Uji perilaku model (CheckList, modul Bab 7.2): MFT, INV, DIR."""
import pytest

MFT = [
    ("barang rusak dan tidak bisa dipakai", 1), ("kecewa, tdk sesuai pesanan", 1), ("ga bagus, cepat rusak", 1),
    ("barang bagus, pengiriman cepat", 0), ("mantap, sesuai deskripsi", 0),
]


@pytest.mark.parametrize("text,y", MFT)
def test_mft(predictor, text, y):
    assert int(predictor.predict_proba(text) >= predictor.threshold) == y


def test_invariance_city(predictor):
    p = [predictor.predict_proba(f"barang rusak, dikirim dari {k}") for k in ("jakarta", "medan", "bali")]
    assert max(p) - min(p) < 0.15


def test_invariance_case_and_space(predictor):
    assert predictor.predict_proba("Barang  RUSAK\n") == predictor.predict_proba("barang rusak")


def test_directional_negation(predictor):
    assert predictor.predict_proba("barang tidak bagus") > predictor.predict_proba("barang bagus")


@pytest.mark.xfail(strict=True, reason="Kelemahan diketahui: 'tidak ada yang rusak' masih dibaca sebagai keluhan")
def test_negated_complaint_word(predictor):
    """Kelemahan yang terlihat di analisis kesalahan: kata negatif di dalam pujian."""
    assert predictor.predict_proba("tidak ada yang rusak, tidak mengecewakan") < predictor.threshold


@pytest.mark.xfail(strict=True, reason="Kelemahan diketahui: teks tanpa kata yang dikenal selalu ditandai keluhan")
def test_unknown_words(predictor):
    """Tanpa kata yang dikenal hanya intersep yang tersisa, dan nilainya di atas threshold."""
    assert predictor.predict_proba("asdfgh") < predictor.threshold
