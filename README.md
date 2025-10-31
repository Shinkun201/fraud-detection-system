# 🛡️ AI Fraud Detection System

Hệ thống phát hiện gian lận giao dịch sử dụng Machine Learning với Flask và Streamlit.

## ✨ Tính năng chính

### 🎯 Flask Web Application
- **Phân tích đơn lẻ**: Form nhập liệu thân thiện
- **Phân tích hàng loạt**: Xử lý file CSV linh hoạt  
- **Dashboard**: Thống kê và biểu đồ trực quan
- **Báo cáo**: Báo cáo chi tiết và export

### 🤖 AI/ML Components
- **Xử lý dữ liệu**: `data_preprocessing.py`, `data_preparation.py`
- **Huấn luyện model**: `model_training.py`
- **Đánh giá model**: `model_evaluation.py`
- **Dự đoán thời gian thực**: Random Forest Classifier

### 📊 Streamlit App
- Giao diện alternative với Streamlit
- Phân tích nhanh và trực quan

## 🚀 Quick Start

### Cài đặt
```bash
git clone https://github.com/your-username/fraud-detection-system.git
cd fraud-detection-system
pip install -r requirements.txt