import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# cargar dataset
df = pd.read_csv("solubility_raw.csv")

# función para calcular MW


def get_mw(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.MolWt(mol)


# calcular peso molecular
df["molecular_weight"] = df["smiles_raw"].apply(get_mw)

# convertir mg/mL → mol/L
df["solubility_mol_L"] = df["solubility_value"] / df["molecular_weight"]

# calcular logS
df["solubility_logS"] = np.log10(df["solubility_mol_L"])

# clasificar


def classify(logS):
    if logS > -2:
        return "high"
    elif logS > -4:
        return "medium"
    else:
        return "low"


df["solubility_class"] = df["solubility_logS"].apply(classify)

# guardar nuevo dataset
df.to_csv("solubility_processed.csv", index=False)

df = pd.read_csv("solubility_processed.csv")

print(df.head())
print("\nColumnas:")
print(df.columns)

print("\nTipos de datos:")
print(df.dtypes)

print("\nValores nulos:")
print(df.isnull().sum())

print("\nResumen numérico:")
print(df[["molecular_weight", "solubility_mol_L", "solubility_logS"]].describe())

print("\nConteo por clase:")
print(df["solubility_class"].value_counts())
