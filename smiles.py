import pandas as pd
data = {
    "Name": ["Niacinamide", "Caffeine", "Retinol"],
    "MW": [122.12, 194.19, 286.45],
    "LogP": [-0.37, -0.07, 6.3],
    "SMILES": [
        "NC(=O)c1ccncc1",
        "Cn1cnc2n(C)c(=O)n(C)c(=O)c12",
        "CC1=C(C(=O)C=CC1=O)C=CC(=C)C=CC=C(C)C"
    ]
}

df = pd.DataFrame(data)

print(df)
print(df["SMILES"])
conda - -version
