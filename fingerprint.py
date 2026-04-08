import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs

# Load CSV safely
base_path = os.path.dirname(__file__)
csv_path = os.path.join(base_path, "ingredients.csv")
df = pd.read_csv(csv_path)


def generate_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


df["Fingerprint"] = df["SMILES"].apply(generate_fingerprint)

print(df[["Name", "Fingerprint"]])
fp1 = df.loc[0, "Fingerprint"]
fp2 = df.loc[1, "Fingerprint"]

similarity = DataStructs.TanimotoSimilarity(fp1, fp2)

print("Similarity between first two molecules:", similarity)
average_similarities = []

for i in range(len(df)):
    similarities = []

    for j in range(len(df)):
        if i != j:
            fp1 = df.loc[i, "Fingerprint"]
            fp2 = df.loc[j, "Fingerprint"]

            if fp1 is None or fp2 is None:
                continue

            sim = DataStructs.TanimotoSimilarity(fp1, fp2)
            similarities.append(sim)

    if len(similarities) > 0:
        avg_sim = sum(similarities) / len(similarities)
    else:
        avg_sim = None

    average_similarities.append(avg_sim)
    print(f"Average similarity for {df.loc[i, 'Name']}: {avg_sim}")

molecules = {
    "Caffeine": "Cn1cnc2n(C)c(=O)n(C)c(=O)c12",
    "Ethanol": "CCO",
    "Salicylic Acid": "O=C(O)c1ccccc1O"
}

fingerprints = {}

for name, smiles in molecules.items():
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    fingerprints[name] = fp

for name_i in fingerprints:
    similarities = []

    for name_j in fingerprints:
        if name_i != name_j:
            sim = DataStructs.TanimotoSimilarity(
                fingerprints[name_i],
                fingerprints[name_j]
            )
            print(f"{name_i} vs {name_j} = {sim}")
            similarities.append(sim)

    avg_sim = sum(similarities) / len(similarities)
    print(f"Average similarity for {name_i}: {avg_sim}")
    print("-" * 40)
