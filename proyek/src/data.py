"""Memuat, membersihkan, dan membagi data ulasan PRDECT-ID."""
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "PRDECT-ID Dataset.csv"


def normalize_text(text: str) -> str:
    """Huruf kecil dan spasi dirapikan. Dipakai saat melatih dan saat melayani."""
    return " ".join(text.lower().split())


def load_clean(path=RAW) -> pd.DataFrame:
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "row_id": raw.index,
        "text": raw["Customer Review"].map(normalize_text),
        "y": (raw["Sentiment"] == "Negative").astype(int),
        "product": raw["Product Name"],
        "category": raw["Category"],
        "price": raw["Price"],
        "rating": raw["Customer Rating"],
    })
    return df.drop_duplicates("text").reset_index(drop=True)


def split_dev_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Satu dari lima lipatan per produk menjadi data uji."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev, test = next(splitter.split(df["text"], df["y"], df["product"]))
    return df.iloc[dev].reset_index(drop=True), df.iloc[test].reset_index(drop=True)


def assign_folds(dev: pd.DataFrame) -> pd.Series:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold = pd.Series(-1, index=dev.index)
    for k, (_, val) in enumerate(splitter.split(dev["text"], dev["y"], dev["product"])):
        fold.iloc[val] = k
    return fold


if __name__ == "__main__":
    dev, test = split_dev_test(load_clean())
    dev["fold"] = assign_folds(dev)
    dev.to_csv(ROOT / "data" / "dev.csv", index=False)
    test.to_csv(ROOT / "data" / "test.csv", index=False)
    digest = hashlib.sha256((ROOT / "data" / "test.csv").read_bytes()).hexdigest()
    (ROOT / "hasil" / "kunci_test.txt").write_text(f"sha256 test.csv: {digest}\n", encoding="utf-8")
    print(f"dev {len(dev)} (keluhan {dev.y.mean():.3f}, produk {dev['product'].nunique()}), "
          f"test {len(test)} (keluhan {test.y.mean():.3f}, produk {test['product'].nunique()})")
