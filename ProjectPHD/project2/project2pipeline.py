from project2_pytorch_derm import (
    ResidualSolubilityMLP,
    compute_features
)
from rdkit import Chem
from project2_scoring import soft_drug_score, short_interpretation
import torch
import os
import numpy as np
import pandas as pd
pd.set_option('display.max_colwidth', None)


# IMPORTANTE: importa tu modelo y funciones

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH = "model.pth"   # luego lo guardaremos
INPUT_FILE = "solubility_model_clean.csv"
OUTPUT_FILE = "ranked_soft_drugs_full.csv"


# ─────────────────────────────────────────────
# CONVERT mg/mL → logS (aproximación)
# ─────────────────────────────────────────────
def mgml_to_logS(mg_ml, molwt):
    if mg_ml <= 0 or molwt <= 0:
        return None

    mol_L = (mg_ml / 1000.0) / molwt
    return np.log10(mol_L)


# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
def load_model(input_dim):
    model = ResidualSolubilityMLP(input_dim)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────
def main():

    print("FULL PIPELINE RUNNING")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(base_dir, INPUT_FILE)
    output_path = os.path.join(base_dir, OUTPUT_FILE)

    df = pd.read_csv(input_path)
    df.columns = df.columns.str.strip()

    results = []

    print(f"Loaded dataset: {df.shape}")

    for idx, row in df.iterrows():

        smiles = str(row["smiles_raw"]).strip()
        compound = row["compound_name"]

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue

        molwt = float(row["source"] if "MolWt" not in row else row["MolWt"])
        mg_ml = float(row["solubility_value"])

        logS = mgml_to_logS(mg_ml, molwt)

        if logS is None:
            continue

        # scoring directo (sin modelo todavía)
        result = soft_drug_score(smiles, logS)

        if result is None:
            continue

        record = {
            "compound_name": compound,
            "smiles": smiles,
            "logS_estimated": logS,
            "final_score": result["final_score"],
            "short_interp": short_interpretation(result),
            "LogP": result["LogP"],
            "TPSA": result["TPSA"],
            "MolWt": result["MolWt"],
            "interpretation": short_interpretation(result)
        }

        results.append(record)

    out_df = pd.DataFrame(results)

    out_df = out_df.sort_values(
        by="final_score",
        ascending=False
    ).reset_index(drop=True)

    out_df.to_csv(output_path, index=False)

    print("\nTop candidates:")
    print(out_df.head(10)[
        ["compound_name", "logS_estimated", "final_score", "short_interp"]
    ])

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
