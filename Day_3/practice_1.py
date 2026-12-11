import pandas as pd
import numpy as np

df = pd.DataFrame({
    "Name": ["A", "B", "C", "D"],
    "Age": [20, 21, 19, 22],
    "Marks": [85, 65, 90, 75]
})

print(df.iloc[0:3])

print(df.loc[2, ["Name", "Marks"]])

print(df[df["Marks"] > 80])

print(df[(df["Marks"] > 70) & (df["Age"] > 17)])