"""Preprocessing for models that need dense, scaled numeric input (LR, MLP).

Follows the scikit-learn fit/transform contract:
  * `fit` learns every statistic from the TRAINING split only
  * `transform` applies those frozen statistics to any split
  * `save` / `load` persist the fitted object, so the exact same
    transformation runs at serving time (FastAPI) as at training time.
"""
from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CAT_BASE = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120",
            "D_126", "D_63", "D_64", "D_66", "D_68"]
NON_FEATURES = {"customer_ID", "target", "split"}


@dataclass
class TabularPreprocessor:
    clip: float = 10.0                       # cap |z-score| to limit outlier influence

    # learned in fit()
    num_cols: list[str] = field(default_factory=list)
    cat_cols: list[str] = field(default_factory=list)
    categories: dict[str, list] = field(default_factory=dict)
    medians: pd.Series | None = None
    means: pd.Series | None = None
    stds: pd.Series | None = None
    dropped: list[str] = field(default_factory=list)
    fitted: bool = False

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        cols = [c for c in df.columns if c not in NON_FEATURES]
        cols = self._drop_constant_and_duplicates(df, cols)

        self.cat_cols = [c for c in cols if c.removesuffix("_last") in CAT_BASE and c.endswith("_last")]
        self.num_cols = [c for c in cols if c not in self.cat_cols]
        self.categories = {c: sorted(df[c].dropna().unique().tolist()) for c in self.cat_cols}

        Xn = df[self.num_cols].astype("float32")
        self.medians = Xn.median()
        Xn = Xn.fillna(self.medians)
        self.means = Xn.mean()
        self.stds = Xn.std().replace(0, 1.0)
        self.fitted = True
        return self

    def _drop_constant_and_duplicates(self, df: pd.DataFrame, cols: list[str]) -> list[str]:
        keep, seen = [], set()
        for c in cols:
            values = df[c].to_numpy()
            if pd.Series(values).nunique(dropna=False) <= 1:
                self.dropped.append(c)
                continue
            h = hashlib.md5(np.ascontiguousarray(values).tobytes()).hexdigest()
            if h in seen:
                self.dropped.append(c)
                continue
            seen.add(h)
            keep.append(c)
        return keep

    # ------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit() before transform()")
        missing = set(self.num_cols + self.cat_cols) - set(df.columns)
        if missing:
            raise KeyError(f"input is missing {len(missing)} columns, e.g. {sorted(missing)[:5]}")

        Xn = df[self.num_cols].astype("float32").fillna(self.medians)
        Xn = ((Xn - self.means) / self.stds).clip(-self.clip, self.clip)

        onehots = []
        for c in self.cat_cols:
            known = df[c].where(df[c].isin(self.categories[c]))     # unseen category -> NaN -> all-zero row
            onehots.append(pd.get_dummies(pd.Categorical(known, categories=self.categories[c]),
                                          prefix=c, dtype="float32").to_numpy())
        return np.hstack([Xn.to_numpy(np.float32), *onehots]).astype(np.float32, copy=False)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    @property
    def feature_names(self) -> list[str]:
        cats = [f"{c}_{v}" for c in self.cat_cols for v in self.categories[c]]
        return self.num_cols + cats

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    # ----------------------------------------------------------- persist
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "TabularPreprocessor":
        with open(path, "rb") as f:
            return pickle.load(f)
