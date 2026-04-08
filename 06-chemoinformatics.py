import pandas as pd
ingredients = [
    {"Name": "Niacinamide", "MW": 122.12, "LogP": -0.37},
    {"Name": "Caffeine", "MW": 194.19, "LogP": -0.07},
    {"Name": "Retinol", "MW": 286.45, "LogP": 6.3}
]
logp_values = []
for molecule in ingredients:
    logp_values.append(molecule["LogP"])

print(logp_values)
average_logp = sum(logp_values)/len(logp_values)
print(average_logp)
max_logp = max(logp_values)
print(max_logp)
for molecule in ingredients:
    if molecule["LogP"] == max_logp:
        print(molecule["Name"])
count_hydrophilic = 0
for molecule in ingredients:
    if molecule["LogP"] < 0:
        count_hydrophilic += 1
        print(count_hydrophilic)
Mw_values = []
for molecule in ingredients:
    Mw_values.append(molecule["MW"])
print(Mw_values)
average_Mw = sum(Mw_values)/len(Mw_values)
print(average_Mw)
min_mw = min(Mw_values)
for molecule in ingredients:
    if molecule["MW"] == min_mw:
        print(molecule["Name"])
data = {"Name": ["Niacinamide", "Caffeine", "Retinol"],
        "MW": [122.12, 194.19, 286.45],
        "LogP": [-0.37, -0.07, 6.3]
        }
df = pd.DataFrame(data)
print(df)
print(df["LogP"].mean())
print(df["MW"].min())
print(df["MW"].max())
hydrophilic = df[df["LogP"] < 0]
print(hydrophilic)
smallest = df[df["MW"] == df["MW"].min()]
print(smallest)


def classify_logp(logp):
    if logp < 0:
        return "hydrophilic"
    elif logp > 3:
        return "lipophilic"
    else:
        return "moderate"
    df["Polarity"] = df[LogP].apply(classify_logp)
    print(df)


average_Mw = df["MW"].mean()
print(average_Mw)
high_logp = df[df["LogP"] > 3]
print(high_logp)
hydrophilic_count = (df["LogP"] < 0).sum()
print(hydrophilic_count)
