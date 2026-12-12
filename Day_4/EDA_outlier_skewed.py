import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.DataFrame({
    "Study_Hours": [2, 3, 4, 5, 3, 6, 4, 5, 7, 100]
})

Q1 = df["Study_Hours"].quantile(0.25)
Q3 = df["Study_Hours"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR


outlier = df[
    (df["Study_Hours"] < lower) | (df["Study_Hours"] > upper)
]

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Potential Outliers:\n", outlier)

print("Skewness", df["Study_Hours"].skew())

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.boxenplot(x=df["Study_Hours"])
plt.title("Outlier Detection")

plt.subplot(1, 2, 2)
sns.histplot(df["Study_Hours"], kde=True)
plt.title("Distribution Analysis")

plt.tight_layout()
plt.show()