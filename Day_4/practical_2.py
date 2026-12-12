import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.DataFrame({
    "Study_Hours": [1, 2, 3, 4, 5],
    "Marks": [20, 30, 40, 50, 60]
})

corr = df.corr(method="pearson");
print(corr)
print("Sckewed", df["Study_Hours"].skew())
plt.figure(figsize=(10, 7))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    vmax=1,
    vmin=1
)

plt.title("Correlation between both columns")
plt.show()

