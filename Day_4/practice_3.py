import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = sns.load_dataset("tips")

print(df.info())
print(df.head())
print(df.describe())

corr = df.corr(method="pearson", numeric_only=True)
print(corr)


#histmap
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="total_bill",
    bins=20,
    kde=True,
    color="skyblue"
)

plt.title("Distribution of total Bills")
plt.xlabel("Total Bills($)")
plt.ylabel("Frequency")
plt.show()

#boxplot
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="day",
    y="total_bill",
    hue="day",
    palette="Set2",
    legend=False
)

plt.title("Total Bill Distribution by Day")
plt.xlabel("Day")
plt.ylabel("Total Bill ($)")

plt.show()


#Correlation 
numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("correlation Heatmap")
plt.show()