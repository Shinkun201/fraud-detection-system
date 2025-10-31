# fallback_chart.py - Tạo biểu đồ dự phòng
import matplotlib.pyplot as plt
import numpy as np
import os

def create_fallback_charts():
    """Tạo biểu đồ dự phòng nếu có lỗi"""
    
    # Biểu đồ phân phối rủi ro
    plt.figure(figsize=(10, 6))
    categories = ['THẤP', 'TRUNG BÌNH', 'CAO']
    values = [65, 25, 10]
    colors = ['#28a745', '#ffc107', '#dc3545']
    
    bars = plt.bar(categories, values, color=colors, alpha=0.8)
    plt.title('📊 PHÂN PHỐI MỨC ĐỘ RỦI RO (DỮ LIỆU MẪU)', fontweight='bold')
    plt.ylabel('Số Lượng Giao Dịch')
    
    # Thêm số liệu trên cột
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{value}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('static/risk_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Biểu đồ xu hướng
    plt.figure(figsize=(12, 8))
    
    # Dữ liệu mẫu
    time_points = range(1, 21)
    probabilities = [0.1, 0.2, 0.15, 0.3, 0.25, 0.4, 0.35, 0.6, 0.5, 0.7, 
                     0.65, 0.8, 0.75, 0.9, 0.85, 0.7, 0.6, 0.5, 0.4, 0.3]
    
    plt.plot(time_points, probabilities, marker='o', linewidth=2, color='#3498db')
    plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Ngưỡng cảnh báo')
    
    # Tô màu vùng
    plt.fill_between(time_points, probabilities, alpha=0.3, color='#3498db')
    plt.fill_between(time_points, 0.7, 1.0, alpha=0.2, color='red', label='Vùng nguy cơ cao')
    plt.fill_between(time_points, 0.3, 0.7, alpha=0.2, color='orange', label='Vùng cảnh báo')
    
    plt.title('📈 XU HƯỚNG XÁC SUẤT GIAN LẬN (DỮ LIỆU MẪU)', fontweight='bold')
    plt.xlabel('Giao Dịch')
    plt.ylabel('Xác Suất Gian Lận')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('static/probability_trend.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("✅ Đã tạo biểu đồ dự phòng")

if __name__ == "__main__":
    create_fallback_charts()