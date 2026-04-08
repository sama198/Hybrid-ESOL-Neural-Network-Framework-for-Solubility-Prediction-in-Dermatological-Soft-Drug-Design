from sklearn.decomposition import PCA
from rdkit.Chem import AllChem
from rdkit import Chem
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")


print("START", flush=True)
print("Current working directory:", os.getcwd(), flush=True)
print("This script is located at:", __file__, flush=True)

molecules = {
    "Benzene": "c1ccccc1",
    "Toluene": "Cc1ccccc1",
    "Phenol": "Oc1ccccc1",
    "Ethanol": "CCO"
}

names = []
fingerprints = []

for name, smiles in molecules.items():
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 128)
    arr = np.array(list(fp))
    names.append(name)
    fingerprints.append(arr)

print("Names:", names, flush=True)
print("Number of fingerprints:", len(fingerprints), flush=True)

X = np.array(fingerprints)
print("Shape of X:", X.shape, flush=True)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("PCA coordinates:", flush=True)
print(X_pca, flush=True)

plt.figure(figsize=(7, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1])

for i in range(len(names)):
    plt.text(X_pca[i, 0] + 0.05, X_pca[i, 1], names[i], fontsize=10)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Chemical Space (PCA)")

output_path = r"C:\Users\samir\OneDrive\Escritorio\pca_map.png"
print("Saving to:", output_path, flush=True)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Map saved at:", output_path, flush=True)
print("File exists?", os.path.exists(output_path), flush=True)
