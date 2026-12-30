
import pandas as pd
import os

# STEP 1: Load Dataset

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

df = pd.read_csv(url)

# Save original dataset
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

df.to_csv("data/raw/titanic.csv", index=False)

print("Original Dataset:")
print(df.head())

# STEP 2: Understand the Dataset

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# STEP 3: Remove Duplicate Rows

df = df.drop_duplicates()

# STEP 4: Handle Missing Values

# Fill missing age with median
df["age"] = df["age"].fillna(df["age"].median())

# Fill missing embarked with mode
df["embarked"] = df["embarked"].fillna(
    df["embarked"].mode()[0]
)

# Remove deck column due to many missing values
df = df.drop(columns=["deck"])

# STEP 5: Encode Categorical Data

# Convert sex into numerical values
df["sex"] = df["sex"].map({
    "male": 0,
    "female": 1
})

# One-hot encode embarked column
df = pd.get_dummies(
    df,
    columns=["embarked"],
    dtype=int
)

# STEP 6: Feature Creation

df["family_size"] = df["sibsp"] + df["parch"] + 1

# STEP 7: Remove Unnecessary Columns

df = df.drop(
    columns=["who", "adult_male", "alive", "class", "alone"]
)

# STEP 8: Check Final Dataset

print("\nPreprocessed Dataset:")
print(df.head())

print("\nMissing Values After Preprocessing:")
print(df.isnull().sum())

print("\nFinal Dataset Information:")
print(df.info())

# STEP 9: Save Preprocessed Dataset

df.to_csv(
    "data/processed/titanic_cleaned.csv",
    index=False
)

print("\nPreprocessing Completed Successfully!")
