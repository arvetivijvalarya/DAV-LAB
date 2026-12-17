import numpy as np
import pandas as pd
from scipy import stats

# Sample dataset with clear outliers
data = {'Score': [50, 52, 53, 54, 55, 56, 57, 58, 59, 60, 120, 5]}
df = pd.DataFrame(data)
print("Original Data:\n", df.T)

# 1. IQR Method
Q1 = df['Score'].quantile(0.25)
Q3 = df['Score'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

iqr_outliers = df[(df['Score'] < lower_bound) | (df['Score'] > upper_bound)]
print(f"\nIQR Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
print("IQR Outliers:\n", iqr_outliers)

# Treatment: Capping (Winsorizing)
df['Score_Capped'] = np.clip(df['Score'], lower_bound, upper_bound)

# 2. Z-Score Method
df['Z_Score'] = np.abs(stats.zscore(df['Score']))
z_outliers = df[df['Z_Score'] > 2.5] # Threshold 2.5 (or 3.0 for larger datasets)
print("\nZ-Score Outliers (|z| > 2.5):\n", z_outliers[['Score', 'Z_Score']])

# Treatment: Removal
df_removed = df[df['Z_Score'] <= 2.5].copy()
print("\nData After Removing Z-Score Outliers:\n", df_removed['Score'].values)
print("\nData After IQR Capping:\n", df['Score_Capped'].values)
