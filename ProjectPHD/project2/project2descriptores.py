import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, GraphDescriptors, AllChem

RDLogger.DisableLog("rdApp.*")

print("PROJECT2DESCRIPTORES.PY RUNNING")

INPUT_PATH = r"C:\Users\samir\OneDrive\Escritorio\curso python\ProjectPHD\solubility_model_clean.csv"
OUTPUT_PATH = r"C:\Users\samir\OneDrive\Escritorio\curso python\ProjectPHD\solubility_model_with_descriptors.csv"

df = pd.read_csv(INPUT_PATH)
df.columns = df.columns.str.strip()


def get_descriptors(smiles: str) -> pd.Series:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return pd.Series([None] * 20)

    formal_charge = Chem.GetFormalCharge(mol)
    aromatic_rings = Descriptors.NumAromaticRings(mol)
    aliphatic_rings = Descriptors.NumAliphaticRings(mol)

    heavy_atoms = Descriptors.HeavyAtomCount(mol)
    heteroatoms = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() != 6)
    hetero_ratio = heteroatoms / heavy_atoms if heavy_atoms > 0 else 0

    return pd.Series([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.FractionCSP3(mol),
        Descriptors.RingCount(mol),
        Descriptors.HeavyAtomCount(mol),
        Descriptors.MolMR(mol),
        Descriptors.NumValenceElectrons(mol),
        Descriptors.MaxPartialCharge(mol),
        Descriptors.MinPartialCharge(mol),
        formal_charge,
        aromatic_rings,
        aliphatic_rings,
        hetero_ratio,
        Descriptors.BertzCT(mol),
        GraphDescriptors.BalabanJ(mol),
        Descriptors.LabuteASA(mol),
    ])


def get_fingerprint(smiles: str) -> list[int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [0] * 1024

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
    return list(fp)


descriptor_cols = [
    "MolWt",
    "LogP",
    "TPSA",
    "HDonors",
    "HAcceptors",
    "RotatableBonds",
    "FractionCSP3",
    "RingCount",
    "HeavyAtomCount",
    "MolMR",
    "NumValenceElectrons",
    "MaxPartialCharge",
    "MinPartialCharge",
    "FormalCharge",
    "AromaticRings",
    "AliphaticRings",
    "HeteroatomRatio",
    "BertzCT",
    "BalabanJ",
    "LabuteASA",
]

df[descriptor_cols] = df["smiles_raw"].apply(get_descriptors)

fp_df = df["smiles_raw"].apply(get_fingerprint)
fp_df = pd.DataFrame(fp_df.tolist(), index=df.index)
fp_df.columns = [f"FP_{i}" for i in range(fp_df.shape[1])]

df = pd.concat([df, fp_df], axis=1)

df["solubility_logS"] = np.log10(df["solubility_value"])
df = df.dropna(subset=descriptor_cols + ["solubility_logS"]).copy()

df.to_csv(OUTPUT_PATH, index=False)

print("Descriptor file saved")
print("Shape:", df.shape)
print("Saved to:", OUTPUT_PATH)
print(df[["compound_name", "solubility_logS"]].head(10).to_string(index=False))
