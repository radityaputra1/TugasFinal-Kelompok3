import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
import os

# ==========================================
# KONFIGURASI
# ==========================================
NAMA_FILE_DATASET = 'Dataset/RTA Dataset.csv'
FOLDER_MODEL = '.' 
RANDOM_STATE = 42
# ==========================================

print(f"Membaca dataset: {NAMA_FILE_DATASET}...")

# 1. LOAD DATA
try:
    df = pd.read_csv(NAMA_FILE_DATASET)
    # Cek delimiter jika berantakan
    if len(df.columns) < 5:
        df = pd.read_csv(NAMA_FILE_DATASET, sep=';')
    print("✅ Dataset berhasil dibaca!")
except FileNotFoundError:
    print(f"❌ ERROR: File {NAMA_FILE_DATASET} tidak ditemukan.")
    exit()

# 2. SELEKSI FITUR (PENTING!)

target_col = 'Accident_severity'
used_cols = [
    "Number_of_casualties", 
    "Number_of_vehicles_involved",
    "Day_of_week", 
    "Weather_conditions", 
    "Type_of_collision", 
    "Light_conditions",
    target_col
]

# Filter dataset hanya kolom yang dipakai
df = df[used_cols].copy()

# Bersihkan Missing Value (Simple drop/fill)
df = df.dropna()

# 3. MAPPING TARGET (Sesuai logika app.py)
# App: pred == 1 -> Serious/Fatal (Risiko Tinggi)
# App: pred == 0 -> Slight (Risiko Rendah)
def map_target(val):
    if 'Slight' in str(val):
        return 0
    else:
        return 1

df['target'] = df[target_col].apply(map_target)
y = df['target']

# 4. MANUAL PREPROCESSING

# A. Numerical Scaling
# Urutan kolom harus sama persis dengan 'make_input_frame' di app.py
num_cols = ["Number_of_casualties", "Number_of_vehicles_involved"]
X_num = df[num_cols]

scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)
X_num_df = pd.DataFrame(X_num_scaled, columns=num_cols)

# B. Categorical Encoding
cat_cols = ["Day_of_week", "Weather_conditions", "Type_of_collision", "Light_conditions"]
X_cat = df[cat_cols]

# Gunakan get_dummies (One-Hot Encoding)
X_cat_encoded = pd.get_dummies(X_cat)

# Gabungkan Num dan Cat
X_final = pd.concat([X_num_df, X_cat_encoded.reset_index(drop=True)], axis=1)

# Simpan daftar nama kolom (feature_cols) agar urutannya bisa direplikasi di app.py
feature_columns = X_final.columns.tolist()

print(f"Total Fitur setelah encoding: {len(feature_columns)}")

# 5. TRAINING MODEL
# Teman Anda menulis di caption dashboard bahwa ini Logistic Regression
print("Melatih Model Logistic Regression...")
model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
model.fit(X_final, y)

# 6. EXPORT 3 FILE (SESUAI REQUEST)
print("Menyimpan 3 file .pkl...")

# File 1: accident_model.pkl
joblib.dump(model, 'accident_model.pkl')

# File 2: feature_columns.pkl (Berisi list nama kolom hasil get_dummies)
joblib.dump(feature_columns, 'feature_columns.pkl')

# File 3: scaler.pkl (Scaler yang sudah di-fit dengan data numerik)
joblib.dump(scaler, 'scaler.pkl')

print("\n Model berhasil dibuat:")