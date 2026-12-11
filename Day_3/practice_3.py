import pandas as pd

df = pd.DataFrame({
    "Employee": ["A", "B", "C", "D", "E", "F"],
    "Department": ["IT", "HR", "IT", "HR", "IT", "HR"],
    "Age": [25, 30, 28, 24, 35, 29],
    "Salary": [50000, 40000, None, 45000, 70000, None]
})

print(df.iloc[0:4])

print(df.loc[[0, 3], ["Employee", "Salary"]])

print(df[df["Age"] > 25])

print(df["Salary"].isna().sum())

df["Salary"] = df["Salary"].fillna(df["Salary"].mean())

print(df)

avg_salary = df.groupby("Department")["Salary"].mean()

print(avg_salary)

employee_count = df.groupby("Department")["Employee"].count()

print(employee_count)