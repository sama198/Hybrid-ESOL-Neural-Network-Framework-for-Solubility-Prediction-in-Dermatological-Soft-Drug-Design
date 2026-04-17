import pandas as pd
from rdkit import Chem, RDLogger

# silence RDKit parse warnings
RDLogger.DisableLog("rdApp.*")

df = pd.read_csv(
    r"C:\Users\samir\OneDrive\Escritorio\curso python\ProjectPHD\solubility_raw.csv"
)


def is_valid_smiles(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    return mol is not None


df["valid_smiles"] = df["smiles_raw"].apply(is_valid_smiles)

valid_df = df[df["valid_smiles"]].copy()
invalid_df = df[~df["valid_smiles"]].copy()

# also remove rows with missing required fields from the clean dataset
valid_df = valid_df.dropna(subset=[
    "molecule_id",
    "compound_name",
    "smiles_raw",
    "solvent",
    "solubility_value",
    "solubility_unit",
    "source"
])

# save files
invalid_df.to_csv(
    r"C:\Users\samir\OneDrive\Escritorio\curso python\ProjectPHD\invalid_smiles.csv",
    index=False
)

valid_df.drop(columns=["valid_smiles"]).to_csv(
    r"C:\Users\samir\OneDrive\Escritorio\curso python\ProjectPHD\solubility_clean.csv",
    index=False
)

print("Total rows:", len(df))
print("Valid rows kept:", len(valid_df))
print("Invalid rows removed:", len(invalid_df))
print("\nFirst invalid compounds:")
print(invalid_df[["molecule_id", "compound_name"]].head(
    20).to_string(index=False))
