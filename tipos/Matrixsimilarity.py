import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs

# Load data safely
base_path = os.path.dirname(__file__)
csv_path = os.path.join(base_path, "ingredients.csv")
df = pd.read_csv(csv_path)

# Convert SMILES to RDKit molecule objects
df["Mol"] = df["SMILES"].apply(Chem.MolFromSmiles)

# Generate Morgan fingerprints
df["Fingerprint"] = df["Mol"].apply(
    lambda mol: AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
)

# Build similarity matrix
similarity_matrix = []

for i in range(len(df)):
    row = []

    for j in range(len(df)):
        fp1 = df.loc[i, "Fingerprint"]
        fp2 = df.loc[j, "Fingerprint"]

        sim = DataStructs.TanimotoSimilarity(fp1, fp2)
        row.append(sim)

    similarity_matrix.append(row)

# Convert matrix to DataFrame
sim_df = pd.DataFrame(
    similarity_matrix,
    index=df["Name"],
    columns=df["Name"]
)

print(sim_df)
