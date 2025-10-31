import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 🔄 Tải dữ liệu
with open("processed_data.pkl", "rb") as f:
    X_train, X_test, y_train, y_test = pickle.load(f)

print("🌲 Đang huấn luyện mô hình Random Forest...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("🧮 Đang đánh giá mô hình...")
y_pred = model.predict(X_test)

# 🎯 Kết quả
print("\n🎯 Kết quả đánh giá:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nBáo cáo chi tiết:\n", classification_report(y_test, y_pred))
print("\nMa trận nhầm lẫn:\n", confusion_matrix(y_test, y_pred))

# 💾 Lưu mô hình
with open("fraud_detection_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n💾 Đã lưu mô hình vào 'fraud_detection_model.pkl'")
