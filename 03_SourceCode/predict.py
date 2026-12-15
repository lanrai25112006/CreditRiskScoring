
import os
import sys
import joblib
import pandas as pd

# Đảm bảo import được CreditFeatureEngineer từ features.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import features  # noqa: F401 - Cần import để joblib nạp được Custom Transformer

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")


def load_model(model_path: str = MODEL_PATH):
    """Tải Pipeline mô hình đã đóng gói."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Không tìm thấy file mô hình tại {model_path}. "
            "Hãy chạy 02_Modeling_Evaluation.ipynb trước."
        )
    return joblib.load(model_path)


def predict_credit_risk(customer_data: dict, threshold: float = 0.5) -> dict:
    """Dự đoán xác suất vỡ nợ và phân loại rủi ro cho 1 khách hàng mới."""
    model = load_model()
    df_input = pd.DataFrame([customer_data])

    prob_default = float(model.predict_proba(df_input)[0, 1])
    is_bad = int(prob_default >= threshold)

    if prob_default < 0.25:
        risk_level = "THẤP (An toàn - Đề xuất DUYỆT)"
    elif prob_default < threshold:
        risk_level = "TRUNG BÌNH (Cần thẩm định bổ sung)"
    else:
        risk_level = "CAO (Nguy cơ vỡ nợ - Đề xuất TỪ CHỐI)"

    return {
        "probability_default": round(prob_default, 4),
        "prediction": is_bad,
        "label": "Vỡ nợ (BAD = 1)" if is_bad == 1 else "Trả nợ tốt (BAD = 0)",
        "risk_level": risk_level,
        "threshold_used": threshold
    }


if __name__ == "__main__":
    # Thử nghiệm 2 hồ sơ mẫu (1 hồ sơ rủi ro cao, 1 hồ sơ an toàn)
    sample_high_risk = {
        "LOAN": 15000, "MORTDUE": 70000, "VALUE": 85000,
        "REASON": "DebtCon", "JOB": "Sales", "YOJ": 2.0,
        "DEROG": 2.0, "DELINQ": 3.0, "CLAGE": 80.0,
        "NINQ": 4.0, "CLNO": 15.0, "DEBTINC": None  # Thiếu DEBTINC!
    }

    sample_low_risk = {
        "LOAN": 20000, "MORTDUE": 60000, "VALUE": 150000,
        "REASON": "HomeImp", "JOB": "Office", "YOJ": 12.0,
        "DEROG": 0.0, "DELINQ": 0.0, "CLAGE": 240.0,
        "NINQ": 0.0, "CLNO": 20.0, "DEBTINC": 28.5
    }

    print("=== TEST HỒ SƠ 1 (RỦI RO CAO) ===")
    print(predict_credit_risk(sample_high_risk, threshold=0.35))
    print("\n=== TEST HỒ SƠ 2 (AN TOÀN) ===")
    print(predict_credit_risk(sample_low_risk, threshold=0.35))