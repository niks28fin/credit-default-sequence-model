from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_labeled(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df['S_2'] = pd.to_datetime(df['S_2'], format='%Y-%m-%d')
    df = df.sort_values(['customer_ID','S_2']).reset_index(drop=True)
    return df


def make_splits(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15,
                seed: int = 42) -> pd.DataFrame:
    cust = df.groupby('customer_ID')['target'].first().reset_index()
    rest, test = train_test_split(cust, test_size=test_size,
                                  stratify=cust["target"], random_state=seed)
    val_frac = val_size / (1 - test_size)
    train, val = train_test_split(rest, test_size=val_frac,
                                  stratify=rest["target"], random_state=seed)
    splits = pd.concat([train.assign(split="train"),
                        val.assign(split="val"),
                        test.assign(split="test")], ignore_index=True)
    _check_splits(splits, cust)
    return splits

def _check_splits(splits: pd.DataFrame, cust: pd.DataFrame, tol: float = 0.005) -> None:
    """Sanity checks: disjoint, complete, stratified."""
    assert splits["customer_ID"].is_unique, "a customer appears in more than one split"
    assert len(splits) == len(cust), "splits do not cover every customer"
    overall = cust["target"].mean()
    rates = splits.groupby("split")["target"].mean()
    assert (rates - overall).abs().max() < tol, f"default rates not stratified: {rates.to_dict()}"

def save_splits(splits: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    splits[["customer_ID", "target", "split"]].to_parquet(path, index=False)

def load_splits(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[2]      
    DATA = ROOT / "data"

    df = load_labeled(DATA / "train_labeled.parquet")
    splits = make_splits(df)
    save_splits(splits, DATA / "splits.parquet")

    summary = splits.groupby("split")["target"].agg(customers="size", default_rate="mean")
    print(summary)