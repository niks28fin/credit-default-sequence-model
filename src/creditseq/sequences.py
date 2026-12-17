"""Build padded monthly sequences for the GRU, streaming from disk (low RAM).

Output (in `seq_dir`):
  X_num.npy   float16 (N, T, F)  standardized numeric features + missing indicators
  X_cat.npy   int16   (N, T, C)  categorical codes; 0 = padding / unseen category
  lengths.npy int8    (N,)       number of real statements (1..T)
  index.parquet                  customer_ID, row, target, split
  stats.pkl                      the fitted SequenceStats (needed again at serving time)

Layout: RIGHT padding. A customer's statements fill positions 0..len-1 in date
order; positions len..T-1 are zeros. Because a GRU is causal, its output at
position len-1 never sees the padding, so reading the output there is exact.

Two streaming passes over the raw parquet file, one chunk of whole customers
at a time, so the 5.5M-row table is never fully in memory:
  1. fit: means, stds, missing rates and category lists from TRAIN customers only
  2. transform: standardize, encode, pad, write each chunk into memory-mapped .npy files
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

log = logging.getLogger(__name__)

ID, DATE = "customer_ID", "S_2"
CAT_COLS = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120",
            "D_126", "D_63", "D_64", "D_66", "D_68"]
T_MAX = 13


# ----------------------------------------------------------------- reading
def iter_customer_chunks(path: str | Path, rows_per_batch: int = 400_000,
                         columns: list[str] | None = None) -> Iterator[pd.DataFrame]:
    """Yield DataFrames that each contain only COMPLETE customers.

    Requires the file to keep each customer's rows contiguous (the AmEx parquet
    does). The last customer of each batch is carried over to the next batch.
    """
    pf = pq.ParquetFile(path)
    carry = None
    for batch in pf.iter_batches(batch_size=rows_per_batch, columns=columns):
        df = batch.to_pandas()
        if carry is not None:
            df = pd.concat([carry, df], ignore_index=True)
        last_id = df[ID].iloc[-1]
        is_last = df[ID].to_numpy() == last_id
        carry, df = df[is_last], df[~is_last]
        if len(df):
            yield df
    if carry is not None and len(carry):
        yield carry


# ------------------------------------------------------------------- stats
@dataclass
class SequenceStats:
    """Everything learned from training customers; applied unchanged to every split."""
    num_cols: list[str] = field(default_factory=list)
    int_num_cols: list[str] = field(default_factory=list)   # integer cols where -1 means missing
    cat_cols: list[str] = field(default_factory=list)
    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    indicator_cols: list[str] = field(default_factory=list)  # cols that also get a missing flag
    categories: dict[str, np.ndarray] = field(default_factory=dict)
    clip: float = 5.0

    @property
    def feature_names(self) -> list[str]:
        return self.num_cols + [f"{c}_is_missing" for c in self.indicator_cols]

    @property
    def cat_cardinalities(self) -> list[int]:
        return [len(self.categories[c]) + 1 for c in self.cat_cols]     # +1 for code 0

    # -- fit (pass 1)
    @classmethod
    def fit(cls, path: str | Path, train_ids: set[str], indicator_threshold: float = 0.05,
            rows_per_batch: int = 400_000) -> "SequenceStats":
        schema = pq.read_schema(path)
        all_cols = [c for c in schema.names if c not in (ID, DATE)]
        cat_cols = [c for c in CAT_COLS if c in all_cols]
        num_cols = [c for c in all_cols if c not in cat_cols]
        int_num_cols = [c for c in num_cols if pd.api.types.is_integer_dtype(
            schema.field(c).type.to_pandas_dtype())]

        s = np.zeros(len(num_cols)); ss = np.zeros(len(num_cols)); cnt = np.zeros(len(num_cols))
        n_rows = 0
        cats = {c: set() for c in cat_cols}
        for df in iter_customer_chunks(path, rows_per_batch):
            df = df[df[ID].isin(train_ids)]
            if df.empty:
                continue
            X = _numeric_matrix(df, num_cols, int_num_cols).astype(np.float64)
            ok = ~np.isnan(X)
            s += np.where(ok, X, 0).sum(0)
            ss += np.where(ok, X * X, 0).sum(0)
            cnt += ok.sum(0)
            n_rows += len(df)
            for c in cat_cols:
                cats[c].update(df[c].dropna().unique().tolist())

        means = s / np.maximum(cnt, 1)
        stds = np.sqrt(np.maximum(ss / np.maximum(cnt, 1) - means ** 2, 0))
        stds[stds < 1e-6] = 1.0
        miss_rate = 1 - cnt / max(n_rows, 1)
        indicator_cols = [c for c, m in zip(num_cols, miss_rate) if m > indicator_threshold]
        log.info("fit on %d train rows: %d numeric, %d indicators, %d categorical",
                 n_rows, len(num_cols), len(indicator_cols), len(cat_cols))
        return cls(num_cols=num_cols, int_num_cols=int_num_cols, cat_cols=cat_cols,
                   means=means.astype(np.float32), stds=stds.astype(np.float32),
                   indicator_cols=indicator_cols,
                   categories={c: np.array(sorted(v)) for c, v in cats.items()})

    # -- transform (rows -> per-row feature matrices)
    def transform_rows(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = _numeric_matrix(df, self.num_cols, self.int_num_cols)
        missing = np.isnan(X)
        Z = np.clip((X - self.means) / self.stds, -self.clip, self.clip)
        Z[missing] = 0.0                                   # mean imputation (0 after scaling)
        ind_idx = [self.num_cols.index(c) for c in self.indicator_cols]
        num = np.hstack([Z, missing[:, ind_idx].astype(np.float32)])

        cat = np.zeros((len(df), len(self.cat_cols)), dtype=np.int16)
        for j, c in enumerate(self.cat_cols):
            known = self.categories[c]
            v = df[c].to_numpy()
            pos = np.searchsorted(known, v)
            pos_c = np.clip(pos, 0, len(known) - 1)
            hit = (len(known) > 0) & (known[pos_c] == v)
            cat[:, j] = np.where(hit, pos_c + 1, 0)          # unseen / NaN -> 0
        return num.astype(np.float32), cat

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "SequenceStats":
        with open(path, "rb") as f:
            return pickle.load(f)


def _numeric_matrix(df: pd.DataFrame, num_cols: list[str], int_num_cols: list[str]) -> np.ndarray:
    X = df[num_cols].to_numpy(dtype=np.float32, na_value=np.nan)
    for j, c in enumerate(num_cols):
        if c in int_num_cols:
            col = X[:, j]
            col[col == -1] = np.nan                        # -1 encodes missing in integer columns
    return X


# ---------------------------------------------------------------- building
def to_padded(df: pd.DataFrame, stats: SequenceStats, t_max: int = T_MAX):
    """Rows of complete customers -> (ids, X_num, X_cat, lengths), right-padded."""
    df = df.sort_values([ID, DATE], kind="mergesort")
    cust = df.groupby(ID, sort=False).ngroup().to_numpy()
    n_cust = cust.max() + 1
    length = np.bincount(cust, minlength=n_cust)
    pos = df.groupby(ID, sort=False).cumcount().to_numpy()
    pos = pos - np.maximum(length[cust] - t_max, 0)        # keep only the last t_max statements
    keep = pos >= 0

    num, cat = stats.transform_rows(df)
    Xn = np.zeros((n_cust, t_max, num.shape[1]), dtype=np.float16)
    Xc = np.zeros((n_cust, t_max, cat.shape[1]), dtype=np.int16)
    Xn[cust[keep], pos[keep]] = num[keep]
    Xc[cust[keep], pos[keep]] = cat[keep]
    ids = df[ID].drop_duplicates().to_numpy()
    return ids, Xn, Xc, np.minimum(length, t_max).astype(np.int8)


def build_sequences(raw_path: str | Path, splits: pd.DataFrame, seq_dir: str | Path,
                    rows_per_batch: int = 400_000) -> SequenceStats:
    """Two streaming passes: fit stats on train customers, then write padded arrays."""
    seq_dir = Path(seq_dir)
    seq_dir.mkdir(parents=True, exist_ok=True)
    train_ids = set(splits.loc[splits["split"] == "train", ID])

    stats = SequenceStats.fit(raw_path, train_ids, rows_per_batch=rows_per_batch)
    stats.save(seq_dir / "stats.pkl")

    N, F, C = len(splits), len(stats.feature_names), len(stats.cat_cols)
    Xn = np.lib.format.open_memmap(seq_dir / "X_num.npy", mode="w+", dtype=np.float16, shape=(N, T_MAX, F))
    Xc = np.lib.format.open_memmap(seq_dir / "X_cat.npy", mode="w+", dtype=np.int16, shape=(N, T_MAX, C))
    L = np.lib.format.open_memmap(seq_dir / "lengths.npy", mode="w+", dtype=np.int8, shape=(N,))

    all_ids, offset = [], 0
    for chunk in iter_customer_chunks(raw_path, rows_per_batch):
        ids, xn, xc, lengths = to_padded(chunk, stats)
        if offset + len(ids) > N:
            raise ValueError("more customers in the raw file than in splits; is the file contiguous by customer?")
        Xn[offset:offset + len(ids)] = xn
        Xc[offset:offset + len(ids)] = xc
        L[offset:offset + len(ids)] = lengths
        all_ids.append(ids)
        offset += len(ids)
        log.info("written %d / %d customers", offset, N)
    Xn.flush(); Xc.flush(); L.flush()

    ids = np.concatenate(all_ids)
    if offset != N or len(set(ids)) != N:
        raise ValueError(f"wrote {offset} rows for {len(set(ids))} unique customers, expected {N}")
    index = (pd.DataFrame({ID: ids, "row": np.arange(N)})
             .merge(splits[[ID, "target", "split"]], on=ID, how="left", validate="one_to_one"))
    if index["split"].isna().any():
        raise ValueError("some customers in the raw file have no split")
    index.to_parquet(seq_dir / "index.parquet", index=False)

    meta = {"n_customers": N, "t_max": T_MAX, "feature_names": stats.feature_names,
            "cat_cols": stats.cat_cols, "cat_cardinalities": stats.cat_cardinalities}
    (seq_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("done: X_num %s (%.2f GB on disk)", Xn.shape, Xn.nbytes / 1e9)
    return stats


# ----------------------------------------------------------------- dataset
class SequenceDataset(Dataset):
    """Reads whole batches from the memory-mapped arrays (indexed by a LIST of positions).

    Batches are (x_num float32 (B,T,F), x_cat long (B,T,C), lengths long (B,), y float32 (B,)).
    """

    def __init__(self, seq_dir: str | Path, rows: np.ndarray):
        seq_dir = Path(seq_dir)
        self.X_num = np.load(seq_dir / "X_num.npy", mmap_mode="r")
        self.X_cat = np.load(seq_dir / "X_cat.npy", mmap_mode="r")
        self.lengths = np.load(seq_dir / "lengths.npy", mmap_mode="r")
        index = pd.read_parquet(seq_dir / "index.parquet")
        self._y_all = np.zeros(len(index), dtype=np.float32)
        self._y_all[index["row"].to_numpy()] = index["target"].to_numpy()
        self.rows = np.sort(np.asarray(rows))              # sorted -> sequential disk reads

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def y(self) -> np.ndarray:
        """Labels in dataset order (the order `predict` returns probabilities in)."""
        return self._y_all[self.rows]

    def __getitem__(self, positions):
        r = np.sort(self.rows[np.asarray(positions)])
        return (torch.from_numpy(self.X_num[r].astype(np.float32)),
                torch.from_numpy(self.X_cat[r].astype(np.int64)),
                torch.from_numpy(self.lengths[r].astype(np.int64)),
                torch.from_numpy(self._y_all[r]))


def make_seq_loader(ds: SequenceDataset, batch_size: int = 1024, shuffle: bool = False,
                    seed: int = 42) -> DataLoader:
    sampler = (RandomSampler(range(len(ds)), generator=torch.Generator().manual_seed(seed))
               if shuffle else SequentialSampler(range(len(ds))))
    # batch_size=None: the BatchSampler hands a whole list of positions to ds[...] at once
    return DataLoader(ds, sampler=BatchSampler(sampler, batch_size, drop_last=False), batch_size=None)


def split_rows(seq_dir: str | Path, split: str) -> np.ndarray:
    index = pd.read_parquet(Path(seq_dir) / "index.parquet")
    return index.loc[index["split"] == split, "row"].to_numpy()
