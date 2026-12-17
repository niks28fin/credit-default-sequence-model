"""Tests for sequence building and the GRU. Run with:  pytest -q"""
import numpy as np
import pandas as pd
import pytest
import torch

from creditseq.models import GRUClassifier
from creditseq.sequences import (SequenceDataset, build_sequences, make_seq_loader,
                                 split_rows)


@pytest.fixture
def raw(tmp_path):
    """Tiny raw file: 60 customers, 1-13 statements each, one int column with -1 = missing."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        n = 13 if i % 3 else int(rng.integers(1, 13))
        for t in range(n):
            rows.append({"customer_ID": f"c{i:03d}",
                         "S_2": (pd.Timestamp("2017-03-01") + pd.DateOffset(months=13 - n + t)).strftime("%Y-%m-%d"),
                         "P_2": float(rng.random()) if rng.random() > .1 else np.nan,
                         "D_39": int(rng.integers(-1, 5)),
                         "D_63": int(rng.integers(-1, 3))})
    df = pd.DataFrame(rows).astype({"D_39": "int8", "D_63": "int8"})
    path = tmp_path / "train.parquet"
    df.to_parquet(path, index=False)

    cust = df.groupby("customer_ID").size().reset_index(name="n")
    cust["target"] = (np.arange(len(cust)) % 4 == 0).astype(int)
    cust["split"] = np.where(np.arange(len(cust)) < 40, "train", "val")
    return path, df, cust[["customer_ID", "target", "split"]], tmp_path / "seq"


def test_build_shapes_lengths_and_padding(raw):
    path, df, splits, seq_dir = raw
    stats = build_sequences(path, splits, seq_dir, rows_per_batch=50)   # tiny batches -> exercises the carry-over
    Xn = np.load(seq_dir / "X_num.npy"); L = np.load(seq_dir / "lengths.npy")
    idx = pd.read_parquet(seq_dir / "index.parquet")

    assert Xn.shape == (60, 13, len(stats.feature_names))
    true_len = df.groupby("customer_ID").size()
    assert (L[idx["row"]] == true_len.loc[idx["customer_ID"]].to_numpy()).all()
    for r, n in zip(idx["row"], L[idx["row"]]):
        assert np.all(Xn[r, n:] == 0)                    # right padding is zero


def test_minus_one_is_missing_not_a_value(raw):
    path, df, splits, seq_dir = raw
    stats = build_sequences(path, splits, seq_dir)
    assert "D_39" in stats.int_num_cols
    train = df[df["customer_ID"].isin(splits.loc[splits.split == "train", "customer_ID"])]
    expected_mean = train.loc[train["D_39"] != -1, "D_39"].mean()
    assert np.isclose(stats.means[stats.num_cols.index("D_39")], expected_mean, atol=1e-4)


def test_dataset_labels_align_with_predict_order(raw):
    path, _, splits, seq_dir = raw
    build_sequences(path, splits, seq_dir)
    ds = SequenceDataset(seq_dir, split_rows(seq_dir, "val"))
    ys = np.concatenate([b[-1].numpy() for b in make_seq_loader(ds, batch_size=7)])
    np.testing.assert_array_equal(ys, ds.y)


def test_gru_output_ignores_padding(raw):
    path, _, splits, seq_dir = raw
    stats = build_sequences(path, splits, seq_dir)
    ds = SequenceDataset(seq_dir, split_rows(seq_dir, "train"))
    xn, xc, L, _ = ds[list(range(len(ds)))]
    model = GRUClassifier(xn.shape[-1], stats.cat_cardinalities, hidden=16).eval()

    short = L < 13
    assert short.any()
    xn2 = xn.clone()
    for i in torch.where(short)[0]:
        xn2[i, L[i]:] = torch.randn_like(xn2[i, L[i]:]) * 100     # garbage in the padding
    with torch.no_grad():
        torch.testing.assert_close(model(xn, xc, L), model(xn2, xc, L))
