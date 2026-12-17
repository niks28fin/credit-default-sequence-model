"""Model-agnostic PyTorch training loop for binary classification.

Works for any nn.Module that maps a batch of inputs to one logit per example
(the MLP now, the GRU later). Features:
  * reproducible seeding and automatic device choice (CUDA / Apple MPS / CPU)
  * AdamW + learning-rate reduction on plateau + gradient clipping
  * early stopping on validation AUC, keeping the best weights
  * a history of per-epoch metrics for learning-curve plots
"""
from __future__ import annotations

import copy
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 30
    patience: int = 4                 # epochs without val-AUC improvement before stopping
    lr_patience: int = 1              # epochs without improvement before halving the LR
    grad_clip: float = 1.0
    seed: int = 42
    num_workers: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(X, y=None, batch_size: int = 2048, shuffle: bool = False,
                num_workers: int = 0, seed: int = 42) -> DataLoader:
    """Wrap numpy arrays (or an existing Dataset) in a DataLoader without copying."""
    if isinstance(X, Dataset):
        ds = X
    else:
        tensors = [torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))]
        if y is not None:
            tensors.append(torch.from_numpy(np.asarray(y, dtype=np.float32)))
        ds = TensorDataset(*tensors)
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=g, drop_last=False)


def _to_device(batch, device):
    if isinstance(batch, (list, tuple)):
        return [b.to(device, non_blocking=True) for b in batch]
    return batch.to(device, non_blocking=True)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device | None = None,
            labeled: bool = True) -> np.ndarray:
    """Probabilities for every example in `loader`.

    `labeled=True`: batches are (inputs..., y) and y is ignored.
    `labeled=False`: batches contain inputs only (e.g. new customers at serving time).
    """
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for batch in loader:
        batch = _to_device(batch, device)
        x = batch[:-1] if labeled else batch
        logits = model(*x)
        out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out)


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                val_y: np.ndarray, cfg: TrainConfig,
                checkpoint: str | Path | None = None) -> tuple[nn.Module, list[dict]]:
    """Train with early stopping on validation AUC. Returns (best model, history).

    Each batch from the loaders is (inputs..., y): one or more input tensors
    followed by the label tensor, so the same loop serves the MLP (x, y) and
    the GRU (x, mask, y).

    Call `set_seed(cfg.seed)` BEFORE constructing the model so the initial
    weights are reproducible too; this function re-seeds only the data order.
    """
    set_seed(cfg.seed)
    device = get_device()
    model.to(device)
    log.info("training on %s | %s", device, asdict(cfg))

    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5,
                                                       patience=cfg.lr_patience)

    best_auc, best_state, bad_epochs, history = -np.inf, None, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            *x, y = _to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += loss.item() * len(y)
            n += len(y)

        p_val = predict(model, val_loader, device)
        val_auc = roc_auc_score(val_y, p_val)
        val_loss = float(nn.functional.binary_cross_entropy(
            torch.from_numpy(p_val).clamp(1e-7, 1 - 1e-7), torch.from_numpy(val_y.astype(np.float32))))
        sched.step(val_auc)

        row = {"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_auc": val_auc,
               "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)
        log.info("epoch %2d | train_loss %.4f | val_loss %.4f | val_auc %.4f | lr %.1e | %.0fs",
                 *row.values())

        if val_auc > best_auc + 1e-4:
            best_auc, bad_epochs = val_auc, 0
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint:
                Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, checkpoint)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                log.info("early stopping: no val AUC gain in %d epochs (best %.4f)", cfg.patience, best_auc)
                break

    model.load_state_dict(best_state)
    return model, history
