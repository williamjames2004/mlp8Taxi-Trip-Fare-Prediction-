import pandas as pd

data = pd.read_csv("data.csv")

df = data.dropna()

# Save cleaned data back to CSV
df.to_csv("data.csv", index=False)