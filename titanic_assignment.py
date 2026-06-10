import pandas as pd
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("train.csv")

print("===== DATASET INFO =====")
print(df.info())

print("\n===== DATASET DESCRIPTION =====")
print(df.describe())

print("\n===== MISSING VALUES BEFORE CLEANING =====")
print(df.isnull().sum())

# Handle Missing Values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop Cabin Column
df.drop('Cabin', axis=1, inplace=True)

print("\n===== MISSING VALUES AFTER CLEANING =====")
print(df.isnull().sum())

# Label Encoding
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])

print("\n===== SEX COLUMN AFTER LABEL ENCODING =====")
print(df[['Sex']].head())

# One Hot Encoding
df = pd.get_dummies(df, columns=['Embarked'])

print("\n===== DATA AFTER ONE HOT ENCODING =====")
print(df.head())

# Save Cleaned Dataset
df.to_csv("cleaned_titanic.csv", index=False)

print("\nCleaned dataset saved as cleaned_titanic.csv")

# Visualization
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)

plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Count")

plt.savefig("age_distribution.png")

plt.show()

print("\nAssignment Completed Successfully!")