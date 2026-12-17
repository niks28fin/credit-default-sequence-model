"""Customer-level aggregate features for the baseline models (LR, LightGBM, MLP).

Each customer's statement history is collapsed into one row of summary
statistics. Every statistic uses only that customer's own rows, so building
features BEFORE splitting does not leak information between customers.
Anything fit across customers (imputation medians, scalers, encoders) is done
later, inside each model's pipeline, on the training split only.
"""
from pathlib import Path

import pandas as pd

CAT_COLS = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120",
            "D_126", "D_63", "D_64", "D_66", "D_68"]
ID, DATE, TARGET = "customer_ID", "S_2", "target"


def clean_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Integer columns encode missing as -1: turn it into NaN (in place, to save memory).

    Categorical columns keep -1 as its own category ('unknown').
    """
    int_cols = [c for c in df.select_dtypes("integer").columns
                if c not in CAT_COLS and c != TARGET]
    for c in int_cols:
        df[c] = df[c].astype("float32").where(df[c] != -1)
    return df


def numeric_aggregates(df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    g = df.groupby(ID)[num_cols]

    agg = g.agg(["mean", "std", "min", "max"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]

    # value at the LAST statement (keeps NaN; groupby.last() would skip NaN)
    last = df.groupby(ID).tail(1).set_index(ID)[num_cols]
    first = df.groupby(ID).head(1).set_index(ID)[num_cols]

    out = pd.concat([
        last.add_suffix("_last"),
        agg,
        (last - first).add_suffix("_delta"),                  # change over the history
        (last - agg.filter(like="_mean").set_axis(num_cols, axis=1)).add_suffix("_last_minus_mean"),
    ], axis=1)
    return out


def categorical_aggregates(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    last = df.groupby(ID).tail(1).set_index(ID)[cat_cols].add_suffix("_last")
    nuniq = df.groupby(ID)[cat_cols].nunique().add_suffix("_nunique")
    return pd.concat([last, nuniq], axis=1)


def missing_flags(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """1 if the value is missing at the customer's last statement."""
    last = df.groupby(ID).tail(1).set_index(ID)[cols]
    return last.isna().astype("int8").add_suffix("_is_missing")


def build_features(df: pd.DataFrame, missing_threshold: float = 0.5) -> pd.DataFrame:
    """One row per customer: aggregates + missing flags + n_statements + target."""
    df = clean_missing(df)
    cat_cols = [c for c in CAT_COLS if c in df.columns]
    num_cols = [c for c in df.columns if c not in (ID, DATE, TARGET, *cat_cols)]

    miss_rate = df[num_cols].isna().mean()
    flag_cols = miss_rate[miss_rate > missing_threshold].index.tolist()

    feats = pd.concat([
        numeric_aggregates(df, num_cols),
        categorical_aggregates(df, cat_cols),
        missing_flags(df, flag_cols),
        df.groupby(ID).size().rename("n_statements"),
        df.groupby(ID)[TARGET].first(),
    ], axis=1)

    # downcast floats to save memory (~half)
    float_cols = feats.select_dtypes("float64").columns
    feats[float_cols] = feats[float_cols].astype("float32")
    return feats


if __name__ == "__main__":
    import sys
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.append(str(ROOT / "src"))
    from creditseq.data import load_labeled

    DATA = ROOT / "data"
    df = load_labeled(DATA / "train_labeled.parquet")
    feats = build_features(df)
    feats.reset_index().to_parquet(DATA / "features.parquet", index=False)

    print(feats.shape)
    print(f"memory: {feats.memory_usage(deep=True).sum() / 1e9:.2f} GB")