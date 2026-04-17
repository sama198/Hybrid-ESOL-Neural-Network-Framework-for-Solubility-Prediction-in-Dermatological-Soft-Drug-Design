import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator

from project2_scoring import (
    soft_drug_score,
    short_interpretation,
    interpret_soft_drug_result,
)

# =========================================================
# PATHS
# =========================================================
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_CSV = os.path.join(DATA_DIR, "candidate_soft_drugs.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "ranked_soft_drugs_from_pytorch.csv")

MODEL_PATH = os.path.join(DATA_DIR, "derm_model_weights.pth")
SELECTOR_PATH = os.path.join(DATA_DIR, "derm_selector.pkl")
SCALER_PATH = os.path.join(DATA_DIR, "derm_scaler.pkl")
COLUMNS_PATH = os.path.join(DATA_DIR, "derm_selected_columns.pkl")

# =========================================================
# MODEL CONFIG
# must match training architecture
# =========================================================
HIDDEN_DIM = 256
N_BLOCKS = 4
DROPOUT = 0.20
CORRECTION_LIMIT = 1.0

_MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)


# =========================================================
# MODEL CLASSES
# must match the saved checkpoint exactly
# =========================================================
class FeatureAttention(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.log_scale = nn.Parameter(torch.ones(input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = 2.0 * torch.sigmoid(self.log_scale)
        return x * gate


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
        correction_limit: float = 1.0,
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
        return self.correction_limit * torch.tanh(raw)


# =========================================================
# FEATURE GENERATION
# must match training features
# =========================================================
def compute_features(smiles: str):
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

    feats = {
        "MolWt": mw,
        "LogP": lp,
        "TPSA": tpsa,
        "HDonors": hbd,
        "HAcceptors": hba,
        "RotatableBonds": rb,
        "FractionCSP3": csp3,
        "RingCount": rdMolDescriptors.CalcNumRings(mol),
        "HeavyAtomCount": n_heavy,
        "MolMR": Descriptors.MolMR(mol),
        "FormalCharge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
        "BertzCT": Descriptors.BertzCT(mol),
        "BalabanJ": Descriptors.BalabanJ(mol),
        "LabuteASA": Descriptors.LabuteASA(mol),
        "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "AliphaticRings": rdMolDescriptors.CalcNumAliphaticRings(mol),
        "HeteroatomRatio": n_hetero / n_heavy if n_heavy > 0 else 0.0,
        "LogP_sq": lp ** 2,
        "TPSA_sq": tpsa ** 2,
        "LogP_x_TPSA": lp * tpsa,
        "LogP_x_HDonors": lp * hbd,
        "TPSA_per_MolWt": tpsa / (mw + 1e-6),
        "LogP_x_MolWt": lp * mw,
        "ESOL_approx": 0.16 - 0.63 * lp - 0.0062 * mw + 0.066 * rb - 0.74 * (1.0 - csp3),
    }

    fp = _MFPGEN.GetFingerprint(mol)
    for i, bit in enumerate(fp):
        feats[f"MFP_{i}"] = float(bit)

    return feats


# =========================================================
# LOAD TRAINED PACKAGE
# =========================================================
def load_package():
    needed = [MODEL_PATH, SELECTOR_PATH, SCALER_PATH, COLUMNS_PATH]
    missing = [p for p in needed if not os.path.exists(p)]

    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")

    selector = joblib.load(SELECTOR_PATH)
    scaler = joblib.load(SCALER_PATH)
    selected_columns = joblib.load(COLUMNS_PATH)

    model = ResidualSolubilityMLP(
        input_dim=len(selected_columns),
        hidden_dim=HIDDEN_DIM,
        n_blocks=N_BLOCKS,
        dropout=DROPOUT,
        correction_limit=CORRECTION_LIMIT,
    )

    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    model.eval()

    return model, selector, scaler, selected_columns


# =========================================================
# SINGLE PREDICTION
# =========================================================
def predict_logS(smiles: str, model, selector, scaler, selected_columns):
    feats = compute_features(smiles)
    if feats is None:
        return None

    full_df = pd.DataFrame([feats])

    # Select the exact feature columns used during training, filling any
    # missing columns with 0.  This is correct because the selector was
    # fitted after a variance+correlation filter that is not saved as a
    # separate artefact; using the column names avoids column-count mismatches.
    X_sel = full_df.reindex(columns=selected_columns, fill_value=0.0)
    X_scaled = scaler.transform(X_sel)

    x_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        correction = float(model(x_tensor).cpu().item())

    esol = feats["ESOL_approx"]
    pred_logS = esol + correction
    return pred_logS


# =========================================================
# MAIN
# =========================================================
def main():
    pd.set_option("display.max_colwidth", None)

    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    model, selector, scaler, selected_columns = load_package()

    df = pd.read_csv(INPUT_CSV)
    df.columns = df.columns.str.lower().str.strip()

    print("Detected columns:", df.columns.tolist())

    possible_cols = ["smiles", "smiles_raw",
                     "structure", "mol", "canonical_smiles"]

    smiles_col = None
    for col in possible_cols:
        if col in df.columns:
            smiles_col = col
            break

    if smiles_col is None:
        raise ValueError(
            f"No SMILES column found. Columns detected: {df.columns.tolist()}")

    print(f"Using SMILES column: {smiles_col}")

    results = []

    for idx, row in df.iterrows():
        smiles = str(row[smiles_col]).strip()
        compound_name = (
            str(row["compound_name"]).strip()
            if "compound_name" in df.columns
            else f"compound_{idx}"
        )

        pred_logS = predict_logS(
            smiles, model, selector, scaler, selected_columns
        )

        if pred_logS is None:
            results.append({
                "compound_name": compound_name,
                "smiles": smiles,
                "predicted_logS": None,
                "final_score": None,
                "short_interp": "Invalid molecule.",
                "interpretation": "Invalid molecule.",
            })
            continue

        score_result = soft_drug_score(smiles, pred_logS)

        results.append({
            "compound_name": compound_name,
            "smiles": smiles,
            "predicted_logS": pred_logS,
            "MolWt": score_result["MolWt"],
            "LogP": score_result["LogP"],
            "TPSA": score_result["TPSA"],
            "HBD": score_result["HBD"],
            "HBA": score_result["HBA"],
            "RotBonds": score_result["RotBonds"],
            "final_score": score_result["final_score"],
            "short_interp": short_interpretation(score_result),
            "interpretation": interpret_soft_drug_result(score_result),
        })

    out_df = pd.DataFrame(results)
    out_df = out_df.sort_values(
        by="final_score",
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    out_df.to_csv(OUTPUT_CSV, index=False)

    print("\nTop candidates from PyTorch model:")
    print(
        out_df[
            ["compound_name", "predicted_logS", "final_score", "short_interp"]
        ].head(10).to_string(index=False)
    )
    print(f"\nSaved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    print("RUNNING project2_pipeline_pytorch.py")
    main()
