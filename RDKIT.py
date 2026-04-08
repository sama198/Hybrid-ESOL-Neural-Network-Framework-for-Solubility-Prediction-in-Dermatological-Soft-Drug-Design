import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors


# -----------------------------
# 1️⃣ Load CSV from same folder
# -----------------------------

base_path = os.path.dirname(__file__)
csv_path = os.path.join(base_path, "ingredients.csv")

df = pd.read_csv(csv_path)

print("Columns detected:")
print(df.columns)


# -----------------------------
# 2️⃣ Descriptor function
# -----------------------------

def calculate_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return pd.Series({
            "MW": None,
            "LogP": None,
            "TPSA": None,
            "HBD": None,
            "HBA": None
        })

    return pd.Series({
        "MW": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol)
    })


# -----------------------------
# 3️⃣ Apply descriptor calculation
# -----------------------------

descriptor_df = df["SMILES"].apply(calculate_descriptors)

df = pd.concat([df, descriptor_df], axis=1)


# -----------------------------
# 4️⃣ Show final result
# -----------------------------

print("\nFinal DataFrame:")
print(df)
