import pandas as pd

print("MODEL CLEANING SCRIPT RUNNING")

INPUT_PATH = r"C:\Users\samir\OneDrive\Escritorio\curso python\ProjectPHD\solubility_processed.csv"
OUTPUT_PATH = r"C:\Users\samir\OneDrive\Escritorio\curso python\ProjectPHD\solubility_model_curated.csv"

df = pd.read_csv(INPUT_PATH)
df.columns = df.columns.str.strip()

print("Initial shape:", df.shape)

# ---------------------------
# 1. Remove duplicate column base names
# ---------------------------
clean_cols = {}
for col in df.columns:
    base = col.split(".")[0]
    if base not in clean_cols:
        clean_cols[base] = col

df = df[list(clean_cols.values())].copy()
print("After duplicate column cleanup:", df.shape)

# ---------------------------
# 2. Drop rows with missing critical fields
# ---------------------------
required_cols = [
    "compound_name",
    "smiles_raw",
    "solubility_value",
    "solubility_logS",
]

df = df.dropna(subset=required_cols).copy()
print("After dropping missing critical fields:", df.shape)

# ---------------------------
# 3. Remove censored values at ±3
# ---------------------------
df = df[
    (df["solubility_logS"] > -3.0) &
    (df["solubility_logS"] < 3.0)
].copy()
print("After removing censored ±3 logS rows:", df.shape)

# ---------------------------
# 4. Remove duplicate names
# Keep first occurrence only
# ---------------------------
before = len(df)
df = df.drop_duplicates(subset=["compound_name"]).copy()
print("Removed duplicate compound names:", before - len(df))
print("Shape after duplicate names:", df.shape)

# ---------------------------
# 5. Remove duplicate SMILES
# ---------------------------
before = len(df)
df = df.drop_duplicates(subset=["smiles_raw"]).copy()
print("Removed duplicate SMILES:", before - len(df))
print("Shape after duplicate SMILES:", df.shape)

# ---------------------------
# 6. Remove salts / counterions / formulations by name
# ---------------------------
bad_keywords = [
    "sulfate", "chloride", "bromide", "iodide", "acetate", "phosphate",
    "sodium", "potassium", "calcium", "magnesium", "aluminum",
    "topical", "oral", "solution", "cream", "foam", "suspension",
    "capsule", "tablet", "complex", "liposomal", "iv", "ophthalmic",
    "filler", "device", "extract"
]

pattern = "|".join(bad_keywords)

before = len(df)
df = df[~df["compound_name"].str.lower().str.contains(pattern, na=False)].copy()
print("Removed salts/formulations by name:", before - len(df))
print("Shape after keyword filtering:", df.shape)

# ---------------------------
# 7. Remove mixtures from SMILES
# '.' often means salts / mixtures / multicomponent systems
# ---------------------------
before = len(df)
df = df[~df["smiles_raw"].str.contains(r"\.", na=False)].copy()
print("Removed multi-component SMILES:", before - len(df))
print("Shape after mixture removal:", df.shape)

# ---------------------------
# 8. Optional: remove a few especially problematic compounds by exact name
# ---------------------------
manual_exclude = [
    "Thalidomide Topical",
    "Hydroxychloroquine Sulfate",
    "Benzethonium Chloride",
    "Aluminum Chloride",
]

before = len(df)
df = df[~df["compound_name"].isin(manual_exclude)].copy()
print("Removed manual exclusions:", before - len(df))
print("Shape after manual exclusions:", df.shape)

# ---------------------------
# 9. Save
# ---------------------------
df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved curated dataset to:")
print(OUTPUT_PATH)

print("\nFinal shape:", df.shape)
print("\nExample compounds:")
print(df[["compound_name", "solubility_logS"]].head(20).to_string(index=False))
