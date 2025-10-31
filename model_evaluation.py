import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 🔄 Đang tải dữ liệu đã xử lý
print("🔄 Đang tải dữ liệu đã xử lý...")
with open("processed_data.pkl", "rb") as f:
    X_train, X_test, y_train, y_test = pickle.load(f)

# 🔄 Tải mô hình
print("🔄 Đang tải mô hình đã huấn luyện...")
with open("fraud_detection_model.pkl", "rb") as f:
    model = pickle.load(f)

# 🧮 Dự đoán và đánh giá
y_pred = model.predict(X_test)
print("\n🎯 Kết quả đánh giá mô hình:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nBáo cáo chi tiết:\n", classification_report(y_test, y_pred))
print("\nMa trận nhầm lẫn:\n", confusion_matrix(y_test, y_pred))
