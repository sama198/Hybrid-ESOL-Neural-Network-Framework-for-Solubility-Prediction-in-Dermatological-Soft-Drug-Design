import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.decomposition import PCA

base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "ingredients.csv")

df = pd.read_csv(file_path)

fingerprints = []
names = []

for i in range(len(df)):
    smiles = df.loc[i, "SMILES"]
    name = df.loc[i, "Name"]

    mol = Chem.MolFromSmiles(smiles)

    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        arr = np.array(list(fp))
        fingerprints.append(arr)
        names.append(name)

X = np.array(fingerprints)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(6, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1])

for i in range(len(names)):
    plt.text(X_pca[i, 0], X_pca[i, 1], names[i], fontsize=9)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Chemical Space PCA")
plt.show()

# 1. Locate the CSV file
base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "ingredients.csv")

# 2. Read the data
df = pd.read_csv(file_path)

# 3. Prepare lists
fingerprints = []
names = []

# 4. Convert SMILES to fingerprints
for i in range(len(df)):
    smiles = df.loc[i, "SMILES"]
    name = df.loc[i, "Name"]

    mol = Chem.MolFromSmiles(smiles)

    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        arr = np.array(list(fp))
        fingerprints.append(arr)
        names.append(name)

# 5. Convert fingerprints to NumPy array
X = np.array(fingerprints)

print("Number of valid molecules:", len(X))

# 6. Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("PCA result shape:", X_pca.shape)
print(X_pca)

# 7. Create the plot
plt.figure(figsize=(6, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1])

# 8. Add labels
for i in range(len(names)):
    plt.text(X_pca[i, 0], X_pca[i, 1], names[i], fontsize=9)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Chemical Space PCA")

# 9. Save the plot
output_path = os.path.join(base_path, "pca_plot.png")
plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("Plot saved at:", output_path)

# 1. Define molecules
molecules = {
    "Benzene": "c1ccccc1",
    "Toluene": "Cc1ccccc1",
    "Phenol": "Oc1ccccc1",
    "Ethanol": "CCO"
}

# 2. Generate Morgan fingerprints
names = []
fingerprints = []

for name, smiles in molecules.items():
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=128)
    arr = np.array(list(fp))

    names.append(name)
    fingerprints.append(arr)

# 3. Convert to matrix
X = np.array(fingerprints)

# 4. Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# 5. Print coordinates
for i in range(len(names)):
    print(names[i], "->", X_pca[i])

# 6. Plot
plt.figure(figsize=(6, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1])

for i in range(len(names)):
    plt.text(X_pca[i, 0], X_pca[i, 1], names[i], fontsize=10)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Simple PCA example with molecular fingerprints")
plt.show()

output_path = os.path.join(os.path.dirname(__file__), "pca_map.png")

plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("Map saved at:", output_path)
