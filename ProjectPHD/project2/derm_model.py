"""
derm_model.py – PyTorch architecture and training utilities.

Residual MLP that predicts the *correction* to the ESOL approximation:
    final_logS = ESOL_approx + correction
    correction = correction_limit * tanh(raw_output)   ← bounded by design

Imports: derm_train.py, derm_pipeline.py
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ──────────────────────────────────────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────────────────────────────────────

class SolubilityDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# ──────────────────────────────────────────────────────────────────────────────
# MODEL COMPONENTS
# ──────────────────────────────────────────────────────────────────────────────

class FeatureAttention(nn.Module):
    """
    Sigmoid-gated feature scaling.  Each feature gets an independent gate
    in (0, 2):  gate = 2 * sigmoid(w),  init w=1.0  →  gate ≈ 1.46.
    Unlike softmax gating, features can be independently suppressed or boosted.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.log_scale = nn.Parameter(torch.ones(input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = 2.0 * torch.sigmoid(self.log_scale)
        return x * gate

    def get_gates(self) -> np.ndarray:
        return (2.0 * torch.sigmoid(self.log_scale)).detach().cpu().numpy()


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ResidualSolubilityMLP(nn.Module):
    """
    Input  : scaled feature vector (length = input_dim)
    Output : neural correction in [-correction_limit, +correction_limit]
    Final  : predicted_logS = ESOL_approx + correction
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        n_blocks: int = 4,
        dropout: float = 0.20,
        correction_limit: float = 1.5,
    ):
        super().__init__()
        self.correction_limit = correction_limit
        self.attention   = FeatureAttention(input_dim)
        self.input_proj  = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x   = self.attention(x)
        x   = self.input_proj(x)
        x   = self.blocks(x)
        raw = self.head(x)
        # tanh clamps the correction so the network can never add an arbitrarily
        # large offset for novel derm structures far from the training manifold.
        return self.correction_limit * torch.tanh(raw)


# ──────────────────────────────────────────────────────────────────────────────
# LOSS
# ──────────────────────────────────────────────────────────────────────────────

_CORRECTION_PENALTY = 0.5   # stronger penalty → smaller, precise corrections


def loss_fn(
    pred: torch.Tensor,
    target: torch.Tensor,
    correction: torch.Tensor,
) -> torch.Tensor:
    """Huber loss + L2 penalty that discourages large neural corrections.

    The penalty keeps the model close to the ESOL prior, which is especially
    important for lipophilic derm drugs that are under-represented in training.
    """
    base    = F.huber_loss(pred, target, delta=1.0)
    penalty = _CORRECTION_PENALTY * torch.mean(correction ** 2)
    return base + penalty


# ──────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: ResidualSolubilityMLP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        correction = model(X_b)
        loss = loss_fn(correction, y_b, correction)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: ResidualSolubilityMLP,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, targets = [], []
    for X_b, y_b in loader:
        preds.append(model(X_b.to(device)).cpu().numpy())
        targets.append(y_b.numpy())
    return np.concatenate(preds).flatten(), np.concatenate(targets).flatten()


def fit(
    model: ResidualSolubilityMLP,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float,
    n_epochs: int,
    patience: int,
    label: str = "",
) -> ResidualSolubilityMLP:
    """Train with AdamW + cosine LR schedule + early stopping.
    Restores the best checkpoint before returning.
    """
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * 0.01
    )

    best_val   = float("inf")
    no_improve = 0
    best_state = None

    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()

        val_preds, val_targets = evaluate(model, val_loader, device)
        val_mse = float(np.mean((val_preds - val_targets) ** 2))

        if val_mse < best_val:
            best_val   = val_mse
            no_improve = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if epoch % 50 == 0:
            print(
                f"  [{label}] epoch {epoch:3d} | train_loss={train_loss:.4f}"
                f" | val_mse={val_mse:.4f} | best={best_val:.4f}"
                f" | lr={scheduler.get_last_lr()[0]:.2e}"
            )

        if no_improve >= patience:
            print(
                f"  [{label}] early stop at epoch {epoch}"
                f"  (best val_mse={best_val:.4f})"
            )
            break

    model.load_state_dict(best_state)
    return model
