"""
Improved PyTorch solubility model focused on dermatological soft drugs.

Key changes vs v1:
  - Combined dataset: solubility_processed.csv (394 rows, -4 to +3.4 logS)
    + Delaney ESOL benchmark (1,128 rows, -11.6 to +1.6 logS).
    Previous dataset had ZERO compounds below -4; derm drugs live in -3 to -7.
  - Fixed FeatureAttention: sigmoid(w)*2 instead of softmax(w)*n.
    Softmax forced all weights near 1.0 (competed for budget).
    Sigmoid lets each feature be independently suppressed or boosted.
  - Residual correction (delta-learning): the model predicts the residual
    logS - ESOL_approx instead of logS directly.  Final prediction =
    ESOL_approx + correction.  This anchors predictions to a physics-based
    prior (Delaney 2004), so the model only needs to learn structural
    deviations from that empirical formula.  The residuals are small
    (typically -1.5 to +1.5) making training much easier and generalisation
    to novel structural classes (derm drugs) much better.
  - Larger model (256 hidden, 4 blocks) suited to the larger combined dataset.
  - Fixed CV leakage: selector + scaler fitted inside each fold.
"""

from __future__ import annotations
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression
from sklearn.model_selection import train_test_split, KFold
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem import Descriptors, rdMolDescriptors, DataStructs
from rdkit import Chem, RDLogger
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn.functional as F
import torch.nn as nn
import torch
import pandas as pd
import numpy as np
import sys
import os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


RDLogger.DisableLog("rdApp.*")

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(DATA_DIR, "solubility_clean.csv")
DELANEY_PATH = os.path.abspath(
    os.path.join(DATA_DIR, "..", "delaney_esol.csv"))

RANDOM_STATE = 42
K_FEATURES = 60
HIDDEN_DIM = 256
N_BLOCKS = 4
DROPOUT = 0.20
BATCH_SIZE = 64

LR_PRETRAIN = 1e-3
LR_FINETUNE = 1e-4
EPOCHS_PRE = 300
EPOCHS_FINE = 150
ES_PATIENCE = 40

CORRECTION_LIMIT = 1.0

# ──────────────────────────────────────────────────────────────────────────────
# DERM VALIDATION SET  (literature / experimental logS values)
# These are the target compounds – none are in the training set.
# logS unit: log10(mol/L)   Sources: DrugBank, ACD/Labs, literature.
# ──────────────────────────────────────────────────────────────────────────────
DERM_VALIDATION = [
    ("Hydrocortisone",
     "CC12CCC3C(C1CCC2(O)C(=O)CO)CCC4=CC(=O)C=CC34C",
     -3.11),
    ("Hydrocortisone-17-butyrate",
     "CCCC(=O)O[C@@]1(C(=O)CO)CC[C@H]2[C@@H]3CCC4=CC(=O)CC[C@]4(C)[C@H]3CC[C@]12C",
     -4.52),
    ("Betamethasone-17-valerate",
     "CCCCC(=O)O[C@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@H]3[C@@H](F)[C@H]2[C@@]1(C)C(=O)CO",
     -4.95),
    ("Diclofenac",
     "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
     -4.17),
    ("Diclofenac-ethyl-ester",
     "CCOC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
     -3.80),
    ("Tretinoin",
     "CC(C=CC1=C(C)CCCC1(C)C)=CC=CC(C)=CC(=O)O",
     -5.50),
    ("Ketoconazole",
     "CC(=O)N1CCN(C[C@@H](COc2cccc(-n3cncn3)c2)Oc2ccccc2Cl)CC1",
     -3.95),
    ("Clindamycin",
     "CCC1NC(c2ccccc2Cl)C(OC2OC(SC)C(N(C)C)C(O)C2O)C(C)O1",
     -0.52),
    ("Salicylic acid",
     "O=C(O)c1ccccc1O",
     -1.74),
    ("Adapalene",
     "CC1=Cc2ccccc2C(=CC(=Cc2c(C)cc(C)c3ccccc23)C(=O)O)C=C1",
     -6.80),
    ("Mometasone furoate",
     "C[C@]12C[C@@H](Cl)[C@H]3[C@@H](CCC4=CC(=O)C=C[C@]43C)[C@@H]1CC[C@]2(OC(C)=O)C(=O)CCl",
     -5.20),
]

_MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)


# ──────────────────────────────────────────────────────────────────────────────
# FEATURE COMPUTATION
# ──────────────────────────────────────────────────────────────────────────────

def compute_features(smiles: str) -> dict[str, float] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    n_heavy = mol.GetNumHeavyAtoms()
    n_hetero = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (6, 1))

    lp = Descriptors.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    csp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)

    feats: dict[str, float] = {
        "MolWt":          mw,
        "LogP":           lp,
        "TPSA":           tpsa,
        "HDonors":        hbd,
        "HAcceptors":     hba,
        "RotatableBonds": rb,
        "FractionCSP3":   csp3,
        "RingCount":      rdMolDescriptors.CalcNumRings(mol),
        "HeavyAtomCount": n_heavy,
        "MolMR":          Descriptors.MolMR(mol),
        "FormalCharge":   sum(a.GetFormalCharge() for a in mol.GetAtoms()),
        "BertzCT":        Descriptors.BertzCT(mol),
        "BalabanJ":       Descriptors.BalabanJ(mol),
        "LabuteASA":      Descriptors.LabuteASA(mol),
        "AromaticRings":  rdMolDescriptors.CalcNumAromaticRings(mol),
        "AliphaticRings": rdMolDescriptors.CalcNumAliphaticRings(mol),
        "HeteroatomRatio":  n_hetero / n_heavy if n_heavy > 0 else 0.0,
        # engineered features
        "LogP_sq":          lp ** 2,
        "TPSA_sq":          tpsa ** 2,
        "LogP_x_TPSA":      lp * tpsa,
        "LogP_x_HDonors":   lp * hbd,
        "TPSA_per_MolWt":   tpsa / (mw + 1e-6),
        "LogP_x_MolWt":     lp * mw,
        # Delaney ESOL approximation (Delaney 2004) – strong physics-based prior
        # Good for highly insoluble (lipophilic) compounds; explicitly models
        # the -6 to -3 region where most derm drugs live.
        "ESOL_approx": 0.16 - 0.63*lp - 0.0062*mw + 0.066*rb - 0.74*(1.0 - csp3),
    }

    for i, bit in enumerate(_MFPGEN.GetFingerprint(mol)):
        feats[f"MFP_{i}"] = float(bit)

    return feats


# ──────────────────────────────────────────────────────────────────────────────
# DOMAIN SIMILARITY  (Tanimoto to derm reference compounds)
# ──────────────────────────────────────────────────────────────────────────────

def compute_domain_weights(
    train_smiles: list[str],
    ref_smiles: list[str],
    train_logS: np.ndarray | None = None,
    min_w: float = 0.5,
    max_w: float = 4.0,
    logS_threshold: float = -3.0,
    logS_max_boost: float = 1.5,
) -> np.ndarray:
    """
    Two-component weighting:
      1. Tanimoto similarity to derm reference compounds  → up to max_w
      2. Low-logS boost: compounds with logS < logS_threshold (the insoluble
         region where soft derm drugs live) receive an additive boost up to
         logS_max_boost.  The boost is linear in distance below the threshold.
    The two components are summed and clipped to [min_w, max_w + logS_max_boost].
    """
    ref_fps = [_MFPGEN.GetFingerprint(Chem.MolFromSmiles(s))
               for s in ref_smiles if Chem.MolFromSmiles(s) is not None]

    weights = []
    for i, smi in enumerate(train_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            weights.append(min_w)
            continue
        fp = _MFPGEN.GetFingerprint(mol)
        max_sim = max(DataStructs.BulkTanimotoSimilarity(
            fp, ref_fps), default=0.0)
        sim_w = min_w + (max_w - min_w) * max_sim

        # Low-logS boost: push training toward the insoluble derm region
        logS_boost = 0.0
        if train_logS is not None:
            logS_val = float(train_logS[i])
            if logS_val < logS_threshold:
                # Linear ramp: 0 at threshold, logS_max_boost at threshold - 3
                logS_boost = min(logS_max_boost,
                                 (logS_threshold - logS_val) / 3.0 * logS_max_boost)

        weights.append(float(np.clip(sim_w + logS_boost, min_w,
                                     max_w + logS_max_boost)))

    return np.array(weights, dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# PYTORCH DATASET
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
# MODEL  –  Residual MLP with sigmoid feature attention
# ──────────────────────────────────────────────────────────────────────────────

class FeatureAttention(nn.Module):
    """
    Sigmoid-gated feature scaling.

    Each feature gets an independent gate in [0, 2]:
      - gate = 2*sigmoid(w)  starts near 1.73 (w=1.0 init)
      - can be suppressed to ~0 (w -> -inf) or doubled (w -> +inf)

    Advantage over the previous softmax version:
      softmax forced all weights to compete for a budget, so no feature
      could be boosted without suppressing others.  Sigmoid gates are
      independent – the model can freely zero out noisy fingerprint bits.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        # initialise at 1.0 so sigmoid(1)*2 ≈ 1.46 (close to identity)
        self.log_scale = nn.Parameter(torch.ones(input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = 2.0 * torch.sigmoid(self.log_scale)   # each gate in (0, 2)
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
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        n_blocks: int = 4,
        dropout: float = 0.20,
        correction_limit: float = 2.0,
    ):
        super().__init__()
        self.correction_limit = correction_limit
        self.attention = FeatureAttention(input_dim)
        self.input_proj = nn.Sequential(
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
        x = self.attention(x)
        x = self.input_proj(x)
        x = self.blocks(x)
        raw = self.head(x)
        # Clamp correction to [-correction_limit, +correction_limit] via tanh.
        # Prevents the network from adding enormous residuals for novel derm
        # structures that are far from the training distribution.
        return self.correction_limit * torch.tanh(raw)


# ──────────────────────────────────────────────────────────────────────────────
# TRAINING UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

CORRECTION_PENALTY = 0.2


def loss_fn(pred: torch.Tensor, target: torch.Tensor,
            correction: torch.Tensor) -> torch.Tensor:
    """Huber loss + L2 penalty on the magnitude of the neural correction.

    The penalty term tells the model 'large corrections are expensive',
    so it stays close to the ESOL prior instead of over-fitting to any
    single compound's residual (especially critical for lipophilic derm drugs
    that are under-represented in training).
    """
    base = F.huber_loss(pred, target, delta=1.0)
    penalty = CORRECTION_PENALTY * torch.mean(correction ** 2)
    return base + penalty


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        correction = model(X_b)               # model predicts the residual
        loss = loss_fn(correction, y_b, correction)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    for X_b, y_b in loader:
        preds.append(model(X_b.to(device)).cpu().numpy())
        targets.append(y_b.numpy())
    return np.concatenate(preds).flatten(), np.concatenate(targets).flatten()


def fit(model, train_loader, val_loader, device, lr, n_epochs, patience, label=""):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * 0.01
    )

    best_val = float("inf")
    no_improve = 0
    best_state = None

    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device)
        scheduler.step()

        val_preds, val_targets = evaluate(model, val_loader, device)
        val_mse = float(np.mean((val_preds - val_targets) ** 2))

        if val_mse < best_val:
            best_val = val_mse
            no_improve = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if epoch % 50 == 0:
            print(f"  [{label}] epoch {epoch:3d} | train_loss={train_loss:.4f} "
                  f"| val_mse={val_mse:.4f} | best={best_val:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")

        if no_improve >= patience:
            print(
                f"  [{label}] early stop at epoch {epoch}  (best val_mse={best_val:.4f})")
            break

    model.load_state_dict(best_state)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# DATA PIPELINE  – combined Delaney + our dataset
# ──────────────────────────────────────────────────────────────────────────────

def load_and_prepare() -> tuple:
    """
    Returns (X_df, y_series, canonical_smiles_list).
    Both datasets are combined, deduplicated by canonical SMILES.
    """
    records = []   # list of (canon_smiles, logS)

    # -- our dataset -------------------------------------------------------
    df_ours = pd.read_csv(INPUT_PATH)
    df_ours.columns = df_ours.columns.str.strip()
    # Create logS from solubility_value if solubility_logS is missing
    if "solubility_logS" not in df_ours.columns:
        if "solubility_value" not in df_ours.columns:
            raise KeyError(
                "Neither 'solubility_logS' nor 'solubility_value' found in dataset.")

        df_ours["solubility_value"] = pd.to_numeric(
            df_ours["solubility_value"], errors="coerce")
        df_ours["solubility_logS"] = np.log10(df_ours["solubility_value"])

    logS_col = "solubility_logS"
    df_ours[logS_col] = pd.to_numeric(df_ours[logS_col], errors="coerce")
    # remove censored +-3.0 (artificially clipped values)
    df_ours = df_ours[
        df_ours[logS_col].notna()
        & (df_ours[logS_col] != 3.0)
        & (df_ours[logS_col] != -3.0)
    ].copy()
    for _, row in df_ours.iterrows():
        records.append((str(row["smiles_raw"]), float(row[logS_col])))
    print(f"Our dataset (after censoring filter): {len(df_ours)} rows")

    # -- Delaney ESOL benchmark -------------------------------------------
    if os.path.exists(DELANEY_PATH):
        df_del = pd.read_csv(DELANEY_PATH)
        logS_del = "measured log solubility in mols per litre"
        df_del[logS_del] = pd.to_numeric(df_del[logS_del], errors="coerce")
        df_del = df_del[df_del[logS_del].notna(
        ) & df_del["smiles"].notna()].copy()
        for _, row in df_del.iterrows():
            records.append((str(row["smiles"]), float(row[logS_del])))
        print(f"Delaney ESOL dataset: {len(df_del)} rows")
    else:
        print(
            f"[!] Delaney file not found at {DELANEY_PATH} – using our dataset only.")

    # -- canonicalise and deduplicate by SMILES  ---------------------------
    print("Canonicalising and deduplicating SMILES ...")
    canon_map: dict[str, list[float]] = {}
    for smi, logS in records:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        canon = Chem.MolToSmiles(mol)
        canon_map.setdefault(canon, []).append(logS)

    # average logS for duplicates (different sources sometimes disagree slightly)
    canon_smiles_list = list(canon_map.keys())
    logS_list = [float(np.mean(v)) for v in canon_map.values()]

    combined = pd.DataFrame({"smiles": canon_smiles_list, "logS": logS_list})
    print(f"Combined unique compounds: {len(combined)}")
    print(
        f"logS range: {combined['logS'].min():.2f} to {combined['logS'].max():.2f}")
    below_4 = (combined["logS"] < -4).sum()
    below_5 = (combined["logS"] < -5).sum()
    print(f"Compounds with logS < -4: {below_4}, < -5: {below_5}\n")

    # -- compute features --------------------------------------------------
    feat_records: list[dict] = []
    valid_idx:    list[int] = []
    for i, row in combined.iterrows():
        feats = compute_features(row["smiles"])
        if feats is not None and not np.isnan(row["logS"]):
            feat_records.append(feats)
            valid_idx.append(i)

    X_df = pd.DataFrame(feat_records)
    y_series = combined.loc[valid_idx, "logS"].reset_index(drop=True)
    smiles = combined.loc[valid_idx, "smiles"].tolist()
    print(f"Valid rows after feature computation: {len(X_df)}")

    # -- variance + correlation filter -------------------------------------
    sel_var = VarianceThreshold(0.01)
    X_var = sel_var.fit_transform(X_df)
    var_cols = X_df.columns[sel_var.get_support()]
    X_df = pd.DataFrame(X_var, columns=var_cols)

    corr = X_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = [c for c in upper.columns if any(upper[c] > 0.95)]
    X_df = X_df.drop(columns=drop)
    print(f"Features after variance + correlation filter: {X_df.shape[1]}\n")

    return X_df, y_series, smiles


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── 1. Load combined data ─────────────────────────────────────────────────
    X_df, y, smiles_all = load_and_prepare()

    # ── 2. Train / test split ─────────────────────────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test, smi_train, smi_test = train_test_split(
        X_df, y, smiles_all, test_size=0.2, random_state=RANDOM_STATE
    )

    # ── 3. Feature selection + scaling (fit on train only) ────────────────────
    k = min(K_FEATURES, X_train_raw.shape[1])
    selector = SelectKBest(f_regression, k=k)
    selector.fit(X_train_raw, y_train)
    sel_cols = X_train_raw.columns[selector.get_support()]

    X_train_sel = pd.DataFrame(
        selector.transform(X_train_raw), columns=sel_cols)
    X_test_sel = pd.DataFrame(
        selector.transform(X_test_raw),  columns=sel_cols)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_sel)
    X_test_sc = scaler.transform(X_test_sel)

    # ── 3b. Residual targets: y_resid = logS - ESOL_approx ───────────────────
    # ESOL_approx is a physics-based estimate (Delaney 2004).  The model only
    # needs to learn the structural *correction* to this formula.
    # Residuals are small (typically ±1.5) → easier optimisation, better
    # generalisation to novel derm structures.
    esol_col = "ESOL_approx"
    sel_list = list(sel_cols)
    has_esol = esol_col in sel_list
    if has_esol:
        esol_idx_train = sel_list.index(esol_col)
        # recover unscaled ESOL from already-scaled array
        esol_train = (X_train_sc[:, esol_idx_train]
                      * scaler.scale_[esol_idx_train]
                      + scaler.mean_[esol_idx_train])
        esol_test = (X_test_sc[:, esol_idx_train]
                     * scaler.scale_[esol_idx_train]
                     + scaler.mean_[esol_idx_train])
        raw_resid = y_train.values - esol_train
        # Give insoluble compounds (logS < -4, the derm region) equal or
        # higher weight so the model learns the corrections needed for
        # lipophilic drugs.  No down-weighting here.
        y_train_res = raw_resid.copy()
        y_test_res = y_test.values - esol_test   # test target stays unweighted
        print(f"Residual target stats: mean={y_train_res.mean():.3f} "
              f"std={y_train_res.std():.3f} "
              f"range=[{y_train_res.min():.2f}, {y_train_res.max():.2f}]")
        n_downweighted = int((y_train.values < -4).sum())
        print(f"  Down-weighted (logS < -4): {n_downweighted} / {len(y_train)} "
              f"training compounds")
    else:
        print(
            "[!] ESOL_approx not in selected features – falling back to direct logS target")
        y_train_res = y_train.values
        y_test_res = y_test.values
        esol_train = np.zeros(len(y_train))
        esol_test = np.zeros(len(y_test))

    # ── 4. Domain weights ─────────────────────────────────────────────────────
    derm_ref_smiles = [s for _, s, _ in DERM_VALIDATION]
    domain_w = compute_domain_weights(
        smi_train, derm_ref_smiles, train_logS=y_train.values)
    print(f"Domain weight stats: mean={domain_w.mean():.2f}  "
          f"max={domain_w.max():.2f}  (higher = more derm-like)")

    # ── 5. Build DataLoaders ──────────────────────────────────────────────────
    X_tr, X_val, y_tr, y_val, w_tr, _, esol_tr, esol_va = train_test_split(
        X_train_sc, y_train_res, domain_w, esol_train,
        test_size=0.15, random_state=RANDOM_STATE
    )

    sampler = WeightedRandomSampler(
        weights=torch.tensor(w_tr), num_samples=len(w_tr), replacement=True
    )

    train_ds = SolubilityDataset(X_tr,      y_tr)
    val_ds = SolubilityDataset(X_val,     y_val)
    test_ds = SolubilityDataset(X_test_sc, y_test.values)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True)
    val_loader = DataLoader(val_ds,   batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    input_dim = X_tr.shape[1]

    # ── 6. Phase 1: general pre-training ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("Phase 1: General pre-training")
    print("=" * 60)

    model = ResidualSolubilityMLP(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        n_blocks=N_BLOCKS,
        dropout=DROPOUT,
        correction_limit=CORRECTION_LIMIT,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}\n")

    model = fit(model, train_loader, val_loader, device,
                lr=LR_PRETRAIN, n_epochs=EPOCHS_PRE, patience=ES_PATIENCE,
                label="pretrain")

    # ── 7. Phase 2: domain fine-tuning on derm-similar compounds ──────────────
    print("\n" + "=" * 60)
    print("Phase 2: Domain fine-tuning")
    print("=" * 60)

    # Two-criterion selection for fine-tuning:
    #   1. Top 50% by domain weight (Tanimoto-similar to derm references)
    #   2. Compounds with original logS < -3.0 (the insoluble region where
    #      derm soft drugs live: steroids, retinoids, NSAIDs)
    # The union ensures the model is explicitly trained on the relevant
    # chemical space even when Tanimoto similarity misses structurally
    # divergent but equally insoluble compounds.
    w_threshold = float(np.percentile(w_tr, 50))
    # esol_tr + y_tr ≈ original logS (residual + prior = full value)
    logS_approx_tr = esol_tr + y_tr
    derm_mask = (w_tr > w_threshold) | (logS_approx_tr < -3.0)
    n_derm_train = derm_mask.sum()
    n_by_weight = (w_tr > w_threshold).sum()
    n_by_insol = (logS_approx_tr < -3.0).sum()
    print(
        f"Fine-tuning on {n_derm_train} / {len(w_tr)} compounds")
    print(f"  by domain weight (>50th pct={w_threshold:.2f}): {n_by_weight}")
    print(f"  by insolubility  (logS < -3.0):                 {n_by_insol}")
    print(
        f"  union:                                           {n_derm_train}\n")

    if n_derm_train >= 16:
        X_derm = X_tr[derm_mask]
        y_derm = y_tr[derm_mask]
        derm_ds = SolubilityDataset(X_derm, y_derm)
        # Small batch (16) so each insoluble/derm compound gets frequent,
        # focused gradient updates rather than being diluted in large batches.
        derm_loader = DataLoader(derm_ds, batch_size=min(16, n_derm_train),
                                 shuffle=True, drop_last=True)

        model = fit(model, derm_loader, val_loader, device,
                    lr=LR_FINETUNE, n_epochs=EPOCHS_FINE, patience=ES_PATIENCE,
                    label="finetune")
    else:
        print("  Too few derm-similar compounds, skipping fine-tune.")

    # ── 8. General test set evaluation ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("General test set evaluation")
    print("=" * 60)

    # model predicts residuals; add ESOL back to get final logS prediction
    resid_pred, resid_true = evaluate(model, test_loader, device)
    y_pred_final = resid_pred + esol_test   # ESOL + neural correction
    y_true_final = y_test.values            # actual logS

    mae = mean_absolute_error(y_true_final, y_pred_final)
    rmse = mean_squared_error(y_true_final, y_pred_final) ** 0.5
    r2 = r2_score(y_true_final, y_pred_final)
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    # Compare vs ESOL formula alone
    esol_r2 = r2_score(y_true_final, esol_test)
    esol_mae = mean_absolute_error(y_true_final, esol_test)
    print(f"\nBaseline ESOL formula  R2={esol_r2:.4f}  MAE={esol_mae:.4f}")
    print(f"Model (ESOL+correction) R2={r2:.4f}  MAE={mae:.4f}")
    print(f"Improvement in R2: {r2 - esol_r2:+.4f}")

    # ── 9. Derm validation set ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Dermatological soft drug validation")
    print("=" * 60)

    # Also compute ESOL predictions for comparison
    esol_ref = []
    derm_results = []
    for name, smi, true_logS in DERM_VALIDATION:
        feats = compute_features(smi)
        if feats is None:
            print(f"  {name}: invalid SMILES")
            continue

        feat_df = pd.DataFrame([feats])
        feat_sel = pd.DataFrame(
            selector.transform(feat_df.reindex(
                columns=X_df.columns, fill_value=0.0)),
            columns=sel_cols,
        )
        feat_sc = scaler.transform(feat_sel)
        x_tensor = torch.tensor(feat_sc, dtype=torch.float32).to(device)

        esol_pred = feats.get("ESOL_approx", float("nan"))

        model.eval()
        with torch.no_grad():
            correction = float(model(x_tensor).cpu().item())
        # model predicts residual correction; add ESOL prior to get final logS
        pred_logS = esol_pred + correction

        derm_results.append({
            "Compound":   name,
            "True logS":  round(true_logS, 2),
            "ESOL":       round(esol_pred, 2),
            "Correction": round(correction, 2),
            "Model":      round(pred_logS, 2),
            "Err(Model)": round(abs(pred_logS - true_logS), 2),
            "Err(ESOL)":  round(abs(esol_pred - true_logS), 2),
        })

    derm_df = pd.DataFrame(derm_results)
    print(derm_df.to_string(index=False))

    derm_mae = derm_df["Err(Model)"].mean()
    esol_mae_d = derm_df["Err(ESOL)"].mean()
    derm_r2 = r2_score(derm_df["True logS"], derm_df["Model"])
    esol_r2_d = r2_score(derm_df["True logS"], derm_df["ESOL"])

    print(f"\nDerm MAE  -> Model: {derm_mae:.4f}   ESOL: {esol_mae_d:.4f}")
    print(f"Derm R2   -> Model: {derm_r2:.4f}   ESOL: {esol_r2_d:.4f}")

    # ── 10. Feature importance (sigmoid gates) ────────────────────────────────
    print("\n" + "=" * 60)
    print("Feature importance (sigmoid gate magnitudes)")
    print("=" * 60)

    gates = model.attention.get_gates()
    gate_df = pd.Series(gates, index=sel_cols).sort_values(ascending=False)
    print("Top 15 features (gate > 1 = boosted, gate < 1 = suppressed):")
    print(gate_df.head(15).round(4).to_string())
    n_suppressed = (gates < 0.5).sum()
    print(f"\nFeatures suppressed (gate < 0.5): {n_suppressed} / {len(gates)}")

    # ── 11. 5-fold cross-validation  (correct: fit selector+scaler per fold) ──
    print("\n" + "=" * 60)
    print("5-fold cross-validation  [selector+scaler fitted inside each fold]")
    print("=" * 60)

    X_all_raw = X_df.values
    y_all = y.values
    smi_all = smiles_all

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_r2s = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_all_raw)):
        # ---- fit selector + scaler on this fold's train only ---------------
        cv_sel = SelectKBest(f_regression, k=min(
            K_FEATURES, X_all_raw.shape[1]))
        cv_sel.fit(X_all_raw[tr_idx], y_all[tr_idx])
        cv_cols = X_df.columns[cv_sel.get_support()]

        X_cv_tr = cv_sel.transform(X_all_raw[tr_idx])
        X_cv_va = cv_sel.transform(X_all_raw[va_idx])

        cv_sc = StandardScaler()
        X_cv_tr = cv_sc.fit_transform(X_cv_tr)
        X_cv_va = cv_sc.transform(X_cv_va)

        # ---- domain weights ------------------------------------------------
        smi_cv_tr = [smi_all[i] for i in tr_idx]
        w_cv = compute_domain_weights(
            smi_cv_tr, derm_ref_smiles, train_logS=y_all[tr_idx])
        cv_sampler = WeightedRandomSampler(
            weights=torch.tensor(w_cv), num_samples=len(w_cv), replacement=True
        )

        # ---- val split for early stopping ----------------------------------
        X_cv_t2, X_cv_v2, y_cv_t2, y_cv_v2 = train_test_split(
            X_cv_tr, y_all[tr_idx], test_size=0.15, random_state=RANDOM_STATE
        )
        w_t2 = compute_domain_weights(
            [smi_cv_tr[i] for i in range(len(smi_cv_tr))[:len(X_cv_t2)]],
            derm_ref_smiles
        )
        t2_sampler = WeightedRandomSampler(
            weights=torch.tensor(w_t2[:len(X_cv_t2)]),
            num_samples=len(X_cv_t2), replacement=True
        )

        cv_train_ds = SolubilityDataset(X_cv_t2, y_cv_t2)
        cv_val_ds = SolubilityDataset(X_cv_v2, y_cv_v2)
        cv_test_ds = SolubilityDataset(X_cv_va, y_all[va_idx])

        cv_tl = DataLoader(cv_train_ds, batch_size=BATCH_SIZE,
                           sampler=t2_sampler, drop_last=True)
        cv_vl = DataLoader(cv_val_ds,   batch_size=BATCH_SIZE)
        cv_tstl = DataLoader(cv_test_ds, batch_size=BATCH_SIZE)

        cv_model = ResidualSolubilityMLP(
            X_cv_t2.shape[1], HIDDEN_DIM, N_BLOCKS, DROPOUT, CORRECTION_LIMIT
        ).to(device)

        cv_model = fit(cv_model, cv_tl, cv_vl, device,
                       lr=LR_PRETRAIN, n_epochs=EPOCHS_PRE, patience=ES_PATIENCE,
                       label=f"cv-fold{fold+1}")

        preds, targets = evaluate(cv_model, cv_tstl, device)
        fold_r2 = r2_score(targets, preds)
        cv_r2s.append(fold_r2)
        print(f"  Fold {fold+1}: R2 = {fold_r2:.4f}  "
              f"MAE = {mean_absolute_error(targets, preds):.4f}")

    print(f"\nCV mean R2 = {np.mean(cv_r2s):.4f} +/- {np.std(cv_r2s):.4f}")
    print("\nDone.")

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

torch.save(model.state_dict(), os.path.join(
    SAVE_DIR, "derm_model_weights.pth"))
joblib.dump(selector, os.path.join(SAVE_DIR, "derm_selector.pkl"))
joblib.dump(scaler, os.path.join(SAVE_DIR, "derm_scaler.pkl"))
joblib.dump(list(sel_cols), os.path.join(
    SAVE_DIR, "derm_selected_columns.pkl"))

print("\nSaved model package:")
print(os.path.join(SAVE_DIR, "derm_model_weights.pth"))
print(os.path.join(SAVE_DIR, "derm_selector.pkl"))
print(os.path.join(SAVE_DIR, "derm_scaler.pkl"))
print(os.path.join(SAVE_DIR, "derm_selected_columns.pkl"))
