import pytest
from data import load_clean, normalize_text, split_dev_test


@pytest.fixture(scope="module")
def df():
    return load_clean()


def test_clean_size(df):
    assert len(df) == 5288
    assert df["text"].is_unique
    assert set(df["y"]) == {0, 1}
    assert (df["text"].str.len() > 0).all()


def test_no_product_overlap(df):
    dev, test = split_dev_test(df)
    assert set(dev["product"]).isdisjoint(test["product"])
    assert abs(dev["y"].mean() - test["y"].mean()) < 0.03
    assert 0.18 < len(test) / len(df) < 0.22


def test_normalize():
    assert normalize_text("  Barang  TIDAK\nsesuai ") == "barang tidak sesuai"
