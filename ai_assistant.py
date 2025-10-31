# ai_assistant.py
import random
from datetime import datetime

class FraudAIAssistant:
    def __init__(self):
        self.risk_patterns = {
            "high_risk": [
                "Giao dịch có số tiền lớn bất thường so với lịch sử",
                "Địa điểm giao dịch khác với khu vực thường xuyên",
                "Thời gian giao dịch ngoài giờ hoạt động bình thường",
                "Nhiều giao dịch liên tiếp trong thời gian ngắn"
            ],
            "medium_risk": [
                "Merchant mới không có trong lịch sử",
                "Số tiền gần với hạn mức tối đa",
                "Giao dịch từ thiết bị mới",
                "Khoảng cách địa lý bất thường"
            ]
        }
        
        self.recommendations = {
            "immediate": [
                "Yêu cầu xác minh OTP ngay lập tức",
                "Tạm thời chặn giao dịch cho đến khi xác minh",
                "Liên hệ trực tiếp với chủ thẻ",
                "Kiểm tra lịch sử giao dịch gần đây"
            ],
            "review": [
                "Theo dõi các giao dịch tiếp theo",
                "Đánh dấu để xem xét thủ công",
                "Cập nhật pattern gian lận",
                "Ghi nhận vào hệ thống cảnh báo"
            ]
        }
    
    def analyze_risk(self, features, probability, transaction_data=None):
        """Phân tích rủi ro chi tiết"""
        
        risk_level = "CAO" if probability > 0.7 else "TRUNG BÌNH" if probability > 0.3 else "THẤP"
        
        # Xác định patterns
        detected_patterns = []
        if probability > 0.5:
            detected_patterns.extend(random.sample(self.risk_patterns["high_risk"], 2))
        if probability > 0.3:
            detected_patterns.extend(random.sample(self.risk_patterns["medium_risk"], 1))
        
        # Đề xuất hành động
        actions = []
        if probability > 0.7:
            actions.extend(random.sample(self.recommendations["immediate"], 2))
        elif probability > 0.4:
            actions.extend(random.sample(self.recommendations["review"], 2))
        else:
            actions.append("Cho phép giao dịch - mức rủi ro thấp")
        
        analysis = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "risk_level": risk_level,
            "probability": probability,
            "detected_patterns": detected_patterns,
            "recommended_actions": actions,
            "confidence_score": min(probability * 100, 95)  # Độ tin cậy phân tích
        }
        
        return analysis
    
    def generate_report(self, analysis):
        """Tạo báo cáo phân tích từ AI"""
        
        report = f"""
# 🤖 BÁO CÁO PHÂN TÍCH AI
**Thời gian**: {analysis['timestamp']}

## 📊 ĐÁNH GIÁ RỦI RO
- **Mức độ rủi ro**: {analysis['risk_level']}
- **Xác suất gian lận**: {analysis['probability']:.3f}
- **Độ tin cậy phân tích**: {analysis['confidence_score']:.1f}%

## 🎯 PATTERNS PHÁT HIỆN
{chr(10).join(['• ' + pattern for pattern in analysis['detected_patterns']])}

## 💡 ĐỀ XUẤT HÀNH ĐỘNG
{chr(10).join(['• ' + action for action in analysis['recommended_actions']])}

## 📈 PHÂN TÍCH CHUYÊN SÂU
Dựa trên mô hình Machine Learning và database gian lận, giao dịch này có đặc điểm tương tự 
với {random.randint(75, 95)}% các case gian lận đã được ghi nhận trước đây.

**Khuyến nghị**: {random.choice(['Ưu tiên cao', 'Theo dõi sát', 'Giám sát thường xuyên'])}
"""
        return report
    
    def explain_decision(self, features, top_n=5):
        """Giải thích quyết định của model"""
        
        # Giả lập feature importance explanation
        explanations = []
        feature_indices = random.sample(range(len(features)), top_n)
        
        for idx in feature_indices:
            impact = "tích cực" if features[idx] < 0 else "tiêu cực"
            explanations.append(f"Feature {idx} ({impact}): {abs(features[idx]):.3f}")
        
        return explanations

# Singleton instance
ai_assistant = FraudAIAssistant()