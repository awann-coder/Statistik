import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. MEMBACA DATA DARI CSV
nama_file = 'Analisis Regresi Linear Sederhana dan Random Forest.csv'
df = pd.read_csv(nama_file)

print("--- Informasi Dataset ---")
print(f"Total baris data: {len(df)}")
print(df.head(), "\n")

# 2. MENENTUKAN VARIABEL X DAN Y
X = df[['Jumlah_Puskesmas_X']]  # Fitur / Prediktor
y = df['Jumlah_Personel_Medis_Y']  # Target

# 3. MEMBAGI DATA (TRAINING & TESTING)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. PEMODELAN 1: REGRESI LINEAR SEDERHANA
# >>> PARAMETER BARU DITAROH DI SINI: fit_intercept=True <<<
model_lr = LinearRegression(fit_intercept=True)
model_lr.fit(X_train, y_train)
y_pred_lr = model_lr.predict(X_test)

# 5. PEMODELAN 2: RANDOM FOREST REGRESSOR
# >>> PARAMETER BARU DITAROH DI SINI: max_depth=5 dan min_samples_split=2 <<<
model_rf = RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_split=2, random_state=42)
model_rf.fit(X_train, y_train)
y_pred_rf = model_rf.predict(X_test)

# 6. EVALUASI DAN PERBANDINGAN PERFORMA MODEL
print("--- Hasil Evaluasi Model ---")
print("[Regresi Linear Sederhana]")
print(f"  MSE  : {mean_squared_error(y_test, y_pred_lr):.2f}")
print(f"  R2 Score (Akurasi): {r2_score(y_test, y_pred_lr):.4f}")
print(f"  Persamaan: Y = {model_lr.intercept_:.2f} + {model_lr.coef_[0]:.2f} * X\n")

print("[Random Forest Regressor]")
print(f"  MSE  : {mean_squared_error(y_test, y_pred_rf):.2f}")
print(f"  R2 Score (Akurasi): {r2_score(y_test, y_pred_rf):.4f}\n")

# 7. VISUALISASI PERBANDINGAN PREDIKSI
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='black', label='Data Aktual (Asli)', zorder=5)
plt.plot(X_test, y_pred_lr, color='blue', linewidth=2, label='Prediksi Regresi Linear')
plt.scatter(X_test, y_pred_rf, color='red', marker='x', s=80, label='Prediksi Random Forest')

plt.title('Perbandingan Prediksi Jumlah Tenaga Kesehatan di Sulawesi Tengah')
plt.xlabel('Jumlah Puskesmas (X)')
plt.ylabel('Jumlah Personel Medis (Y)')
plt.legend()
plt.grid(True, linestyle='--')
plt.show()