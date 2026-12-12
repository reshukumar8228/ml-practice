import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

df = pd.DataFrame({
    "data": [10, 12, 14, 16, 18, 20, 22, 100]
})

Q1 = df["data"].quantile(0.25)
Q3 = df["data"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR

outlier = df[
    (df["data"] < lower) | (df["data"] > upper)
]

print("Q1 =", Q1)
print("Q3 =", Q3)
print("IQR =", IQR)
print("lower bound =", lower)
print("upper bound =", upper)
print("Outliers", outlier)