import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import pickle

# 🔄 Đọc lại dữ liệu gốc
df = pd.read_csv("fraud_dataset.csv")

# 🎯 Tách dữ liệu
X = df.drop("Class", axis=1)
y = df["Class"]

print("✅ Dữ liệu gốc:", X.shape, y.shape)

# 📊 Chia train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("📊 Train:", X_train.shape, " Test:", X_test.shape)

# 📏 Chuẩn hoá dữ liệu
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("📏 Đã chuẩn hoá dữ liệu")

# ⚖️ Cân bằng dữ liệu bằng SMOTE
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)
print("⚖️ Sau SMOTE:\n", y_train.value_counts())

# 💾 Lưu dữ liệu đã xử lý đúng định dạng
with open("processed_data.pkl", "wb") as f:
    pickle.dump((X_train, X_test, y_train, y_test), f)

print("💾 Đã lưu dữ liệu đã xử lý vào file 'processed_data.pkl'")
