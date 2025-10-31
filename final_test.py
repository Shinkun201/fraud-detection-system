# final_test.py
import os
import sys
import pickle
import pandas as pd
import numpy as np

def check_system():
    """Kiểm tra toàn bộ hệ thống"""
    print("🔍 KIỂM TRA HỆ THỐNG FRAUD DETECTION")
    print("=" * 50)
    
    all_checks_passed = True
    
    # 1. Kiểm tra file tồn tại
    print("\n📁 KIỂM TRA FILE:")
    required_files = [
        ("fraud_dataset.csv", "Dữ liệu gốc"),
        ("fraud_detection_model.pkl", "Mô hình đã train"),
        ("processed_data.pkl", "Dữ liệu đã xử lý"),
        ("scaler.pkl", "Scaler chuẩn hóa")
    ]
    
    for filename, description in required_files:
        if os.path.exists(filename):
            file_size = os.path.getsize(filename) / 1024  # KB
            print(f"✅ {description}: {filename} ({file_size:.1f} KB)")
        else:
            print(f"❌ {description}: {filename} - KHÔNG TỒN TẠI")
            all_checks_passed = False
    
    # 2. Kiểm tra thư viện
    print("\n📚 KIỂM TRA THƯ VIỆN:")
    try:
        import pandas as pd
        print(f"✅ pandas: {pd.__version__}")
    except ImportError:
        print("❌ pandas: CHƯA CÀI ĐẶT")
        all_checks_passed = False
    
    try:
        import sklearn
        print(f"✅ scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("❌ scikit-learn: CHƯA CÀI ĐẶT")
        all_checks_passed = False
    
    try:
        import numpy as np
        print(f"✅ numpy: {np.__version__}")
    except ImportError:
        print("❌ numpy: CHƯA CÀI ĐẶT")
        all_checks_passed = False
    
    try:
        import flask
        print("✅ flask: ĐÃ CÀI ĐẶT")
    except ImportError:
        print("⚠️ flask: CHƯA CÀI ĐẶT (cần cho app.py)")
    
    try:
        import streamlit
        print("✅ streamlit: ĐÃ CÀI ĐẶT")
    except ImportError:
        print("⚠️ streamlit: CHƯA CÀI ĐẶT (cần cho streamlit_app.py)")
    
    # 3. Kiểm tra model
    print("\n🤖 KIỂM TRA MODEL:")
    try:
        with open("fraud_detection_model.pkl", "rb") as f:
            model = pickle.load(f)
        print("✅ Model: LOAD THÀNH CÔNG")
        print(f"   - Kiểu model: {type(model).__name__}")
        
        if hasattr(model, 'feature_importances_'):
            print(f"   - Số features: {len(model.feature_importances_)}")
        if hasattr(model, 'n_estimators'):
            print(f"   - Số cây: {model.n_estimators}")
            
    except Exception as e:
        print(f"❌ Model: LỖI - {e}")
        all_checks_passed = False
    
    # 4. Kiểm tra dữ liệu
    print("\n📊 KIỂM TRA DỮ LIỆU:")
    try:
        df = pd.read_csv("fraud_dataset.csv")
        print(f"✅ Dataset: {df.shape[0]} dòng, {df.shape[1]} cột")
        if 'Class' in df.columns:
            fraud_count = df['Class'].sum()
            total_count = len(df)
            fraud_percentage = (fraud_count / total_count) * 100
            print(f"   - Giao dịch gian lận: {fraud_count} ({fraud_percentage:.3f}%)")
    except Exception as e:
        print(f"❌ Dataset: LỖI - {e}")
        all_checks_passed = False
    
    # 5. Kiểm tra dữ liệu đã xử lý
    print("\n⚙️ KIỂM TRA DỮ LIỆU ĐÃ XỬ LÝ:")
    try:
        with open("processed_data.pkl", "rb") as f:
            X_train, X_test, y_train, y_test = pickle.load(f)
        print(f"✅ Dữ liệu đã xử lý:")
        print(f"   - X_train: {X_train.shape}")
        print(f"   - X_test: {X_test.shape}")
        print(f"   - y_train: {y_train.shape} (unique: {np.unique(y_train, return_counts=True)})")
        print(f"   - y_test: {y_test.shape} (unique: {np.unique(y_test, return_counts=True)})")
    except Exception as e:
        print(f"❌ Dữ liệu đã xử lý: LỖI - {e}")
        all_checks_passed = False
    
    # 6. Kiểm tra Python script
    print("\n🐍 KIỂM TRA PYTHON SCRIPTS:")
    scripts_to_check = [
        "data_preprocessing.py",
        "data_preparation.py", 
        "model_training.py",
        "model_evaluation.py",
        "app.py",
        "streamlit_app.py"
    ]
    
    for script in scripts_to_check:
        if os.path.exists(script):
            try:
                with open(script, 'r', encoding='utf-8') as f:
                    content = f.read()
                print(f"✅ {script}: TỒN TẠI ({len(content)} ký tự)")
            except:
                print(f"⚠️ {script}: KHÔNG ĐỌC ĐƯỢC")
        else:
            print(f"❌ {script}: KHÔNG TỒN TẠI")
    
    # KẾT QUẢ
    print("\n" + "=" * 50)
    if all_checks_passed:
        print("🎉 TẤT CẢ KIỂM TRA PASSED! Hệ thống sẵn sàng.")
        print("\n🚀 HƯỚNG DẪN CHẠY:")
        print("1. Web app Flask: python app.py")
        print("2. Web app Streamlit: streamlit run streamlit_app.py")
        print("3. Truy cập: http://localhost:5000 (Flask) hoặc http://localhost:8501 (Streamlit)")
    else:
        print("⚠️ CÓ LỖI CẦN SỬA. Vui lòng kiểm tra lại.")
        print("\n💡 GỢI Ý SỬA LỖI:")
        print("- Chạy lại data_preprocessing.py và data_preparation.py")
        print("- Chạy lại model_training.py để tạo model mới")
        print("- Cài đặt thư viện thiếu: pip install pandas scikit-learn numpy flask streamlit")

if __name__ == "__main__":
    check_system()