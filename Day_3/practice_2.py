import pandas as pd


df = pd.DataFrame({
    "Department": ["CSE", "AI", "CSE", "AI", "CSE"],
    "Marks": [80, 90, None, 70, 100]
})

print(df.isna().sum())

df["Marks"] = df["Marks"].fillna(df["Marks"].mean())

avg_marks = df.groupby("Department")["Marks"].mean()

max_marks = df.groupby("Department")["Marks"].max()

print(df)
print(avg_marks)
print(max_marks)