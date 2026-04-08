import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
import pickle


# ==============================
# 1. CARGAR MODELO
# ==============================

with open("ProjectPHD/model.pkl", "rb") as f:
    model = pickle.load(f)


# ==============================
# 2. FUNCIÓN DESCRIPTORES
# ==============================

def compute_descriptors(mol):
    return {
        "MW": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "H_donors": Descriptors.NumHDonors(mol),
        "H_acceptors": Descriptors.NumHAcceptors(mol),
        "RotatableBonds": Descriptors.NumRotatableBonds(mol)
    }


# ==============================
# 3. FEATURES (IMPORTANTE)
# ==============================

features = [
    "api_MW", "api_LogP", "api_TPSA", "api_H_donors", "api_H_acceptors", "api_RotatableBonds",
    "exc_MW", "exc_LogP", "exc_TPSA", "exc_H_donors", "exc_H_acceptors", "exc_RotatableBonds",
    "delta_LogP", "delta_TPSA", "delta_MW", "polarity_match"
]


# ==============================
# 4. FUNCIÓN DE PREDICCIÓN
# ==============================

def predict_compatibility(api_smiles, excipient_smiles):
    api_mol = Chem.MolFromSmiles(api_smiles)
    exc_mol = Chem.MolFromSmiles(excipient_smiles)

    if api_mol is None:
        raise ValueError("api_smiles inválido")
    if exc_mol is None:
        raise ValueError("excipient_smiles inválido")

    api_d = compute_descriptors(api_mol)
    exc_d = compute_descriptors(exc_mol)

    row = {
        "api_MW": api_d["MW"],
        "api_LogP": api_d["LogP"],
        "api_TPSA": api_d["TPSA"],
        "api_H_donors": api_d["H_donors"],
        "api_H_acceptors": api_d["H_acceptors"],
        "api_RotatableBonds": api_d["RotatableBonds"],

        "exc_MW": exc_d["MW"],
        "exc_LogP": exc_d["LogP"],
        "exc_TPSA": exc_d["TPSA"],
        "exc_H_donors": exc_d["H_donors"],
        "exc_H_acceptors": exc_d["H_acceptors"],
        "exc_RotatableBonds": exc_d["RotatableBonds"],
    }

    # features inteligentes
    row["delta_LogP"] = row["api_LogP"] - row["exc_LogP"]
    row["delta_TPSA"] = row["api_TPSA"] - row["exc_TPSA"]
    row["delta_MW"] = row["api_MW"] - row["exc_MW"]

    row["polarity_match"] = int(
        ((row["api_LogP"] > 2) and (row["exc_LogP"] > 2)) or
        ((row["api_LogP"] < 1) and (row["exc_LogP"] < 1))
    )

    X_new = pd.DataFrame([row])
    X_new = X_new[features]

    pred = model.predict(X_new)[0]
    proba = model.predict_proba(X_new)[0]

    label_map = {
        0: "Incompatible",
        1: "Partially compatible",
        2: "Compatible"
    }

    return {
        "prediction": label_map[pred],
        "probabilities": {
            label_map[i]: float(proba[i]) for i in range(len(proba))
        }
    }


# ==============================
# 5. TEST
# ==============================

result = predict_compatibility(
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # ibuprofen
    "CC(O)CO"                         # propylene glycol
)

print("\n=== RESULTADO ===")
print(result)
