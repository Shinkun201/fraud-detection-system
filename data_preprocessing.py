import pandas as pd

# 📁 Đường dẫn file dataset
file_path = "fraud_dataset.csv"

# 🔹 Đọc dữ liệu
df = pd.read_csv(file_path)

# 📊 Kiểm tra kích thước
print("📊 Kích thước dữ liệu:", df.shape, "\n")

# 📋 Kiểu dữ liệu
print("📋 Kiểu dữ liệu:\n", df.dtypes, "\n")

# 🔍 Kiểm tra giá trị thiếu
print("🔍 Các giá trị thiếu:\n", df.isnull().sum(), "\n")

# 🧩 In vài dòng đầu
print("🧩 Dữ liệu mẫu:")
print(df.head(), "\n")

# ⚠️ Kiểm tra cột đích
if 'Class' not in df.columns:
    print("⚠️ Cột 'Class' không tồn tại — vui lòng kiểm tra tên cột trong dataset.")
else:
    print("✅ Cột 'Class' đã sẵn sàng cho huấn luyện.")
