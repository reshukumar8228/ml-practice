import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.DataFrame({
    "Study_Hours": [1, 2, 3, 4, 5, 6],
    "Attendance": [50, 55, 60, 70, 80, 90],
    "Marks": [30, 35, 50, 60, 75, 90]
})

corr = df.corr(method="pearson")
print(corr)

plt.figure(figsize=(7, 5))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    vmax=1,
    vmin=1
)

plt.title("Feature Correlation Heatmap")
plt.show()

print("\nCorrelation with Marks:")
print(corr["Marks"].sort_values(ascending=False))