import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Sample dataset with missing values and categorical columns
data = {
    'Age': [20, 21, np.nan, 23, 22, np.nan, 24],
    'Marks': [85, np.nan, 78, 92, np.nan, 88, 95],
    'Attendance': [90, 85, 80, np.nan, 88, 92, 95],
    'City': ['Mysuru', 'Bengaluru', 'Mysuru', 'Hubballi', 'Bengaluru', 'Mysuru', 'Hubballi'],
    'Grade': ['A', 'B', 'B', 'A', 'B', 'A', 'A']
}
df = pd.DataFrame(data)
print("Original DataFrame:\n", df)

# 1. Handling missing values
df_imputed = df.copy()
df_imputed['Age'] = df_imputed['Age'].fillna(df_imputed['Age'].mean())         # Mean imputation
df_imputed['Marks'] = df_imputed['Marks'].fillna(df_imputed['Marks'].median()) # Median imputation
df_imputed['Attendance'] = df_imputed['Attendance'].ffill()                    # Forward fill

print("\nAfter Imputation:\n", df_imputed)

# 2. Encoding categorical variables
# Label Encoding for ordinal/target-like column
le = LabelEncoder()
df_imputed['Grade_Encoded'] = le.fit_transform(df_imputed['Grade'])

# One-Hot Encoding for nominal column
df_final = pd.get_dummies(df_imputed, columns=['City'], drop_first=False, dtype=int)

print("\nAfter Encoding:\n", df_final)
