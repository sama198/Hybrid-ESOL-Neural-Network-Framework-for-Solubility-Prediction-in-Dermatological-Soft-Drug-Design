import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs
molecules = {
    "Caffeine": "Cn1cnc2n(C)c(=O)n(C)c(=O)c12",
    "Ethanol": "CCO",
    "Salicylic Acid": "O=C(O)c1ccccc1O"
}

names = list(molecules.keys())
fingerprints = []
for smiles in molecules.values():
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
    fingerprints.append(fp)
n = len(fingerprints)
sim_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        sim = DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
        sim_matrix[i, j] = sim

print(sim_matrix)
