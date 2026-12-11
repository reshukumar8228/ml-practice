import pandas as pd
import numpy as np

df = pd.read_csv("Messy_Employee_dataset.csv")

print(df.info())

print(df.describe())

print(df.isna().sum())


df["Salary"] = df["Salary"].fillna(df["Salary"].median())

print("="*50)
print(df.isna().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())
print("="*50)
print(df.isna().sum())

print(df["Department_Region"].unique())
employee_each_deaprtment = df.groupby("Department_Region")["Employee_ID"].count();
print("="*50)
print(employee_each_deaprtment)
print("="*50)
salary_analysis = df.groupby("Department_Region")["Salary"].agg(
    ["mean", "median", "min", "max", "count"]
)

print(salary_analysis)
print("="*50)

employee_analysis = df.groupby("Department_Region").agg(
    total_employees=("Employee_ID", "count"),
    average_salary=("Salary", "mean"),
    median_salary=("Salary", "median"),
    average_age=("Age", "mean")
)

print(employee_analysis)

highest_salary_department_wise = df.groupby("Department_Region")["Salary"].max()

print(highest_salary_department_wise)