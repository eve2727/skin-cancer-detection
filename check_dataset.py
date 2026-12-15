import pandas as pd

CSV_PATH = r"D:\Ham10000\ham10000_metadata.csv"

df = pd.read_csv(CSV_PATH)

# Remove indeterminate cases for binary classification
df = df[df["diagnosis_1"].isin(["Benign", "Malignant"])]

print("Class distribution:")
print(df["diagnosis_1"].value_counts())

print("\nTotal usable images:", len(df))
