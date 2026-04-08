import pandas as pd
df = pd.read_csv("curso python/ingredients.csv")
print(df)
print(df.head())
print(df.info())
print(df.describe())
df[df["MW"] == df["MW"].max()]
(df["LogP"] > 3).sum()
df["MW"].mean()


def classify_logp(logp):
    if logp < 0:
        return "hydrophilic"
    elif logp > 3:
        return "lipophilic"
    else:
        return "moderate"
    df["Polarity"] = df[logp]-apply(classify_logp)


def classify_logp(logp):
    if logp < 0:
        return "hydrophilic"
    elif logp > 3:
        return "lipophilic"
    else:
        return "moderate"


df["Polarity"] = df["LogP"].apply(classify_logp)

print(df)


def classify_Mw(Mw):
    if Mw < 150:
        return "small"

    elif 150 <= Mw <= 250:
        return "medium"
    else:
        return "large"


df["MW"] = df["MW"].apply(classify_Mw)
print(df)
