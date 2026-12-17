import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error

# Synthetic dataset
np.random.seed(42)
n = 100
hours_studied = np.random.uniform(1, 10, n)
sleep_hours = np.random.uniform(5, 9, n)
exam_score = 5 * hours_studied + 3 * sleep_hours + 15 + np.random.normal(0, 3, n)

df = pd.DataFrame({'Hours': hours_studied, 'Sleep': sleep_hours, 'Score': exam_score})

# --- Simple Linear Regression ---
X_simple = df[['Hours']]
y = df['Score']
X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(X_simple, y, test_size=0.2, random_state=42)

model_simple = LinearRegression()
model_simple.fit(X_tr_s, y_tr_s)
pred_simple = model_simple.predict(X_te_s)

print("=== Simple Linear Regression ===")
print(f"R² Score: {r2_score(y_te_s, pred_simple):.4f}")
print(f"RMSE:     {root_mean_squared_error(y_te_s, pred_simple):.4f}")

# --- Multiple Linear Regression ---
X_multi = df[['Hours', 'Sleep']]
X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(X_multi, y, test_size=0.2, random_state=42)

model_multi = LinearRegression()
model_multi.fit(X_tr_m, y_tr_m)
pred_multi = model_multi.predict(X_te_m)

print("\n=== Multiple Linear Regression ===")
print(f"R² Score: {r2_score(y_te_m, pred_multi):.4f}")
print(f"RMSE:     {root_mean_squared_error(y_te_m, pred_multi):.4f}")
print("Coefficients:", model_multi.coef_, "| Intercept:", model_multi.intercept_)

# Assumption Check: Residuals plot (homoscedasticity & linearity)
residuals = y_te_m - pred_multi
plt.figure(figsize=(7, 4))
plt.scatter(pred_multi, residuals, color='teal', edgecolor='k')
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted (Multiple Linear Regression)')
plt.grid(True)
plt.show()
