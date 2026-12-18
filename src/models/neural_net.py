"""
PyTorch Residual Tabular Neural Network with Entity Embeddings for categorical features
(league, referee, managers). Uses CUDA GPU automatically in Google Colab when available.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from src.utils import get_logger

logger = get_logger(__name__)


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _TabularResNet(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[tuple[int, int]],
        hidden_dims: list[int],
        dropout: float = 0.3,
        n_classes: int = 3,
    ):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(num_cat, emb_dim) for num_cat, emb_dim in cat_cardinalities])
        emb_total = sum(emb_dim for _, emb_dim in cat_cardinalities)
        in_dim = n_num + emb_total

        first_dim = hidden_dims[0] if hidden_dims else 128
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, first_dim),
            nn.LayerNorm(first_dim),
            nn.SiLU(),
        )
        self.res_block = _ResidualBlock(first_dim, dropout=dropout)

        layers: list[nn.Module] = []
        prev = first_dim
        for h in hidden_dims[1:]:
            layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)])
            prev = h
        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Linear(prev, n_classes)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if len(self.embeddings) > 0 and x_cat.shape[1] > 0:
            embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
            x = torch.cat([x_num] + embs, dim=1)
        else:
            x = x_num
        x = self.input_proj(x)
        x = self.res_block(x)
        x = self.mlp(x)
        return self.head(x)


class TabularNNWrapper:
    """Sklearn-like wrapper handling imputation, scaling, categorical encoding, GPU training, and save/load."""

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        hidden_dims: list[int] | None = None,
        dropout: float = 0.30,
        lr: float = 1e-3,
        weight_decay: float = 5e-4,
        batch_size: int = 256,
        epochs: int = 40,
        patience: int = 8,
        n_classes: int = 3,
    ):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.hidden_dims = list(hidden_dims or [256, 128, 64])
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.n_classes = n_classes

        self.medians_: np.ndarray | None = None
        self.scaler_: RobustScaler | None = None
        self.cat_maps_: dict[str, dict[str, int]] = {}
        self.cat_cardinalities_: list[tuple[int, int]] = []
        self.model_: _TabularResNet | None = None
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _transform_num(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        raw = df[self.num_cols].to_numpy(dtype=np.float32, copy=True)
        # Replace +/- inf with NaN
        raw[~np.isfinite(raw)] = np.nan
        if fit:
            med = np.nanmedian(raw, axis=0)
            med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
            self.medians_ = med
        assert self.medians_ is not None
        # Impute NaNs with training median
        nan_mask = np.isnan(raw)
        if nan_mask.any():
            raw[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        # Clip extreme outliers before scaling
        if fit:
            self.scaler_ = RobustScaler()
            scaled = self.scaler_.fit_transform(raw)
        else:
            assert self.scaler_ is not None
            scaled = self.scaler_.transform(raw)
        return np.clip(scaled, -8.0, 8.0).astype(np.float32)

    def _transform_cat(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if not self.cat_cols:
            return np.zeros((len(df), 0), dtype=np.int64)
        out = np.zeros((len(df), len(self.cat_cols)), dtype=np.int64)
        if fit:
            self.cat_maps_ = {}
            self.cat_cardinalities_ = []
        for i, col in enumerate(self.cat_cols):
            vals = df[col].fillna("UNKNOWN").astype(str)
            if fit:
                counts = vals.value_counts()
                # Keep categories seen at least 5 times; map rare/unseen -> 0 (UNKNOWN)
                keep = counts[counts >= 5].index.tolist()
                cmap = {k: idx + 1 for idx, k in enumerate(keep) if k != "UNKNOWN"}
                self.cat_maps_[col] = cmap
                n_cat = len(cmap) + 1
                emb_dim = min(16, max(4, int(round(n_cat ** 0.45))))
                self.cat_cardinalities_.append((n_cat, emb_dim))
            cmap = self.cat_maps_[col]
            out[:, i] = vals.map(lambda v: cmap.get(v, 0)).to_numpy(dtype=np.int64)
        return out

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> "TabularNNWrapper":
        xn_tr = self._transform_num(X_train, fit=True)
        xc_tr = self._transform_cat(X_train, fit=True)
        xn_va = self._transform_num(X_val, fit=False)
        xc_va = self._transform_cat(X_val, fit=False)

        ds_tr = TensorDataset(
            torch.from_numpy(xn_tr),
            torch.from_numpy(xc_tr),
            torch.from_numpy(np.asarray(y_train, dtype=np.int64)),
        )
        dl_tr = DataLoader(ds_tr, batch_size=self.batch_size, shuffle=True, drop_last=False)

        t_xn_va = torch.from_numpy(xn_va).to(self.device_)
        t_xc_va = torch.from_numpy(xc_va).to(self.device_)
        t_y_va = torch.from_numpy(np.asarray(y_val, dtype=np.int64)).to(self.device_)

        model = _TabularResNet(
            n_num=xn_tr.shape[1],
            cat_cardinalities=self.cat_cardinalities_,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            n_classes=self.n_classes,
        ).to(self.device_)

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))
        criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
        eval_criterion = nn.CrossEntropyLoss()

        best_loss = float("inf")
        best_state: dict[str, Any] | None = None
        no_improve = 0

        for epoch in range(self.epochs):
            model.train()
            for bxn, bxc, by in dl_tr:
                bxn = bxn.to(self.device_)
                bxc = bxc.to(self.device_)
                by = by.to(self.device_)
                optimizer.zero_grad()
                logits = model(bxn, bxc)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(t_xn_va, t_xc_va)
                val_loss = float(eval_criterion(val_logits, t_y_va).item())

            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        self.model_ = model
        logger.info("PyTorch ResNet trained on %s (best val CE: %.4f, stopped at epoch %d)", self.device_, best_loss, epoch + 1)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        xn = self._transform_num(X, fit=False)
        xc = self._transform_cat(X, fit=False)
        self.model_.eval()
        preds: list[np.ndarray] = []
        bs = 1024
        with torch.no_grad():
            for i in range(0, len(X), bs):
                tx = torch.from_numpy(xn[i : i + bs]).to(self.device_)
                tc = torch.from_numpy(xc[i : i + bs]).to(self.device_)
                logits = self.model_(tx, tc)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                preds.append(probs)
        return np.vstack(preds) if preds else np.zeros((0, self.n_classes), dtype=np.float64)

    def to_state(self) -> dict[str, Any]:
        assert self.model_ is not None
        return {
            "num_cols": self.num_cols,
            "cat_cols": self.cat_cols,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "n_classes": self.n_classes,
            "medians_": self.medians_,
            "scaler_": self.scaler_,
            "cat_maps_": self.cat_maps_,
            "cat_cardinalities_": self.cat_cardinalities_,
            "state_dict": {k: v.detach().cpu() for k, v in self.model_.state_dict().items()},
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "TabularNNWrapper":
        w = cls(
            num_cols=state["num_cols"],
            cat_cols=state["cat_cols"],
            hidden_dims=state["hidden_dims"],
            dropout=state["dropout"],
            n_classes=state["n_classes"],
        )
        w.medians_ = state["medians_"]
        w.scaler_ = state["scaler_"]
        w.cat_maps_ = state["cat_maps_"]
        w.cat_cardinalities_ = state["cat_cardinalities_"]
        model = _TabularResNet(
            n_num=len(w.num_cols),
            cat_cardinalities=w.cat_cardinalities_,
            hidden_dims=w.hidden_dims,
            dropout=w.dropout,
            n_classes=w.n_classes,
        )
        model.load_state_dict(state["state_dict"])
        model.to(w.device_)
        model.eval()
        w.model_ = model
        return w
