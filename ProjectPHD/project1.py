import pickle
from xgboost import XGBClassifier
from sklearn.decomposition import PCA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# ==============================
# 1. CARGAR DATASET
# ==============================

df = pd.read_csv("ProjectPHD/derm.csv")

print("Dataset original:")
print(df.head())
print(df.shape)


# ==============================
# 2. FILTRAR FILAS CON SMILES
# ==============================

df = df[df["api_smiles"].notna() & df["excipient_smiles"].notna()].copy()

print("\nDataset filtrado:")
print(df[["api_name", "excipient_name", "label"]].head())
print(df.shape)


# ==============================
# 3. CONVERTIR SMILES A MOLÉCULAS
# ==============================

def smiles_to_mol(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except:
        return None


df["api_mol"] = df["api_smiles"].apply(smiles_to_mol)
df["excipient_mol"] = df["excipient_smiles"].apply(smiles_to_mol)

df = df[df["api_mol"].notna() & df["excipient_mol"].notna()].copy()

print("\nDespués de convertir SMILES a moléculas:")
print(df[["api_name", "excipient_name", "api_mol", "excipient_mol"]].head())
print(df.shape)


# ==============================
# 4. CALCULAR DESCRIPTORES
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


# Descriptores para APIs
api_desc = df["api_mol"].apply(compute_descriptors).apply(pd.Series)
api_desc = api_desc.add_prefix("api_")

# Descriptores para excipientes
exc_desc = df["excipient_mol"].apply(compute_descriptors).apply(pd.Series)
exc_desc = exc_desc.add_prefix("exc_")

# Unir al dataframe original
df = pd.concat([df, api_desc, exc_desc], axis=1)

print("\nDataframe con descriptores:")
print(df[[
    "api_name", "excipient_name",
    "api_MW", "api_LogP", "api_TPSA",
    "exc_MW", "exc_LogP", "exc_TPSA"
]].head())

# Guardar intermedio
df.to_csv("ProjectPHD/derm_with_descriptors.csv", index=False)
print("\nArchivo guardado como: ProjectPHD/derm_with_descriptors.csv")


# ==============================
# 5. FEATURES INTELIGENTES
# ==============================

df["delta_LogP"] = df["api_LogP"] - df["exc_LogP"]
df["delta_TPSA"] = df["api_TPSA"] - df["exc_TPSA"]
df["delta_MW"] = df["api_MW"] - df["exc_MW"]

df["polarity_match"] = (
    ((df["api_LogP"] > 2) & (df["exc_LogP"] > 2)) |
    ((df["api_LogP"] < 1) & (df["exc_LogP"] < 1))
).astype(int)

print("\nFeatures nuevas:")
print(df[[
    "api_name", "excipient_name",
    "delta_LogP", "delta_TPSA", "delta_MW", "polarity_match"
]].head())


# ==============================
# 6. PREPARAR X e y (solo descriptores)
# ==============================

features = [
    "api_MW", "api_LogP", "api_TPSA", "api_H_donors", "api_H_acceptors", "api_RotatableBonds",
    "exc_MW", "exc_LogP", "exc_TPSA", "exc_H_donors", "exc_H_acceptors", "exc_RotatableBonds",
    "delta_LogP", "delta_TPSA", "delta_MW", "polarity_match"
]

X = df[features]
y = df["label"]

print("\nShape de X:", X.shape)
print("Shape de y:", y.shape)
print("Clases:", y.value_counts().to_dict())


# ==============================
# 7. TRAIN / TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)


# ==============================
# 8. RANDOM FOREST (DESCRIPTORES)
# ==============================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# ==============================
# 9. EVALUAR MODELO
# ==============================

y_pred = model.predict(X_test)

print("\n=== RESULTADOS SOLO DESCRIPTORES ===")
print("Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification report:")
print(classification_report(y_test, y_pred))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))


# ==============================
# 10. IMPORTANCIA DE VARIABLES
# ==============================

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=True)

print("\nImportancia de variables:")
print(importance_df)

plt.figure(figsize=(8, 6))
plt.barh(importance_df["feature"], importance_df["importance"])
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()


# ==============================
# 11. GUARDAR DATASET FINAL
# ==============================

df.to_csv("ProjectPHD/derm_with_features.csv", index=False)
print("\nArchivo guardado como: ProjectPHD/derm_with_features.csv")


# ==============================
# 12. CROSS-VALIDATION (SOLO DESCRIPTORES)
# ==============================

scores = cross_val_score(model, X, y, cv=3)

print("\nCross-validation scores (descriptores):", scores)
print("Mean accuracy (descriptores):", scores.mean())


# ==============================
# 13. FINGERPRINTS MOLECULARES
# ==============================

def mol_to_morgan_bits(mol, radius=2, n_bits=1024):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=int)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


# Fingerprints para APIs
api_fp_array = df["api_mol"].apply(lambda mol: mol_to_morgan_bits(mol))
api_fp_df = pd.DataFrame(api_fp_array.tolist(), index=df.index)
api_fp_df.columns = [f"api_fp_{i}" for i in range(api_fp_df.shape[1])]

# Fingerprints para excipientes
exc_fp_array = df["excipient_mol"].apply(lambda mol: mol_to_morgan_bits(mol))
exc_fp_df = pd.DataFrame(exc_fp_array.tolist(), index=df.index)
exc_fp_df.columns = [f"exc_fp_{i}" for i in range(exc_fp_df.shape[1])]

print("\nShape fingerprints API:", api_fp_df.shape)
print("Shape fingerprints excipiente:", exc_fp_df.shape)

# ==============================
# 14. CREAR DATASETS COMBINADOS
# ==============================

descriptor_features = [
    "api_MW", "api_LogP", "api_TPSA", "api_H_donors", "api_H_acceptors", "api_RotatableBonds",
    "exc_MW", "exc_LogP", "exc_TPSA", "exc_H_donors", "exc_H_acceptors", "exc_RotatableBonds",
    "delta_LogP", "delta_TPSA", "delta_MW", "polarity_match"
]

X_desc = df[descriptor_features]
X_fp = pd.concat([api_fp_df, exc_fp_df], axis=1)
y = df["label"]

print("Shape descriptores:", X_desc.shape)
print("Shape fingerprints:", X_fp.shape)

# ==============================
# 15. REDUCIR FINGERPRINTS CON PCA
# ==============================


pca = PCA(n_components=10)
X_fp_reduced = pca.fit_transform(X_fp)

print("Shape fingerprints reducidos:", X_fp_reduced.shape)

# unir descriptores + fingerprints reducidos
X_combined_reduced = np.concatenate([X_desc.values, X_fp_reduced], axis=1)

print("Shape combinado reducido:", X_combined_reduced.shape)

# ==============================
# 16. MODELO CON PCA
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X_combined_reduced,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model_pca = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

model_pca.fit(X_train, y_train)

y_pred_pca = model_pca.predict(X_test)

print("\n=== RESULTADOS CON PCA ===")
print("Accuracy:", accuracy_score(y_test, y_pred_pca))
print("\nClassification report:")
print(classification_report(y_test, y_pred_pca))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred_pca))

# ==============================
# 17. CROSS-VALIDATION CON PCA
# ==============================

scores_pca = cross_val_score(
    model_pca,
    X_combined_reduced,
    y,
    cv=3
)

print("Cross-validation scores PCA:", scores_pca)
print("Mean accuracy PCA:", scores_pca.mean())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model_xgb = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    objective="multi:softprob",
    num_class=3,
    random_state=42,
    eval_metric="mlogloss"
)

model_xgb.fit(X_train, y_train)

y_pred_xgb = model_xgb.predict(X_test)

print("\n=== RESULTADOS XGBOOST (DESCRIPTORES) ===")
print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
print("\nClassification report:")
print(classification_report(y_test, y_pred_xgb))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred_xgb))

scores_xgb = cross_val_score(model_xgb, X, y, cv=3)

print("\nCross-validation scores XGBoost:", scores_xgb)
print("Mean accuracy XGBoost:", scores_xgb.mean())

with open("ProjectPHD/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Modelo guardado en ProjectPHD/model.pkl")
