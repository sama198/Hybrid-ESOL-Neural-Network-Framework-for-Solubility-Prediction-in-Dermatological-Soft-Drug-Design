from rdkit.Chem import Descriptors
from rdkit import Chem
import pickle
import pandas as pd
import streamlit as st
import os
print("Ruta actual:", os.getcwd())


# ==============================
# CARGAR MODELO
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
print("BASE_DIR:", BASE_DIR)

model_path = os.path.join(BASE_DIR, "model.pkl")
print("model_path:", model_path)

with open(model_path, "rb") as f:
    model = pickle.load(f)


# ==============================
# FUNCIÓN DESCRIPTORES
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
# FEATURES
# ==============================

features = [
    "api_MW", "api_LogP", "api_TPSA", "api_H_donors", "api_H_acceptors", "api_RotatableBonds",
    "exc_MW", "exc_LogP", "exc_TPSA", "exc_H_donors", "exc_H_acceptors", "exc_RotatableBonds",
    "delta_LogP", "delta_TPSA", "delta_MW", "polarity_match"
]


# ==============================
# FUNCIÓN DE PREDICCIÓN
# ==============================

def predict_compatibility(api_smiles, excipient_smiles):
    api_mol = Chem.MolFromSmiles(api_smiles)
    exc_mol = Chem.MolFromSmiles(excipient_smiles)

    if api_mol is None:
        raise ValueError("El API SMILES no es válido.")
    if exc_mol is None:
        raise ValueError("El excipient SMILES no es válido.")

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
        },
        "features_used": row
    }


# ==============================
# INTERFAZ STREAMLIT
# ==============================

st.set_page_config(
    page_title="Drug–Excipient Compatibility Predictor", page_icon="🧪")

st.title("🧪 Drug–Excipient Compatibility Predictor")
st.write("Ingresa un API SMILES y un excipient SMILES para predecir compatibilidad.")

api_smiles = st.text_area("API SMILES", height=100)
excipient_smiles = st.text_area("Excipient SMILES", height=100)

if st.button("Predict compatibility"):
    try:
        result = predict_compatibility(api_smiles, excipient_smiles)

        st.subheader("Prediction")
        st.success(f"Predicted class: {result['prediction']}")

        st.subheader("Probabilities")
        probs_df = pd.DataFrame(
            list(result["probabilities"].items()),
            columns=["Class", "Probability"]
        )
        st.dataframe(probs_df, use_container_width=True)

        st.subheader("Features used")
        feat_df = pd.DataFrame(
            list(result["features_used"].items()),
            columns=["Feature", "Value"]
        )
        st.dataframe(feat_df, use_container_width=True)

    except Exception as e:
        st.error(f"Error: {e}")
