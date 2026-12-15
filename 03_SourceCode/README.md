\# Hệ thống Chấm điểm Tín dụng \& Dự báo Nguy cơ Vỡ nợ (Credit Risk Scoring)

\- \*\*Học phần:\*\* Học máy (Machine Learning) - Mã HP: 608807 (Khoa CNTT - ĐH Xây dựng Hà Nội)

\- \*\*Dữ liệu:\*\* Home Equity Dataset (HMEQ) - 5.960 hồ sơ, 12 đặc trưng.

\- \*\*Mô hình tối ưu:\*\* XGBoost (Tuned) tích hợp hoàn toàn trong Scikit-learn Pipeline.

\- \*\*Kết quả trên tập Test độc lập:\*\* ROC-AUC = `0.9599` | PR-AUC = `0.8871` | F1 (Vỡ nợ) = `0.77`.



\## 1. Cấu trúc mã nguồn

\- `data/hmeq.csv`: Bộ dữ liệu gốc.

\- `features.py`: Custom Transformer (`CreditFeatureEngineer`) tạo đặc trưng tài chính \& cờ khuyết thiếu.

\- `notebooks/01\_EDA\_Preprocessing.ipynb`: Phân tích EDA, tiền xử lý \& Baseline Model.

\- `notebooks/02\_Modeling\_Evaluation.ipynb`: So sánh đa mô hình, SMOTE, Tuning, Learning Curve \& xuất `.joblib`.

\- `models/best\_model.joblib`: Pipeline mô hình tối ưu đã đóng gói.

\- `predict.py`: Script suy luận mẫu khách hàng mới qua dòng lệnh.

\- `app.py`: Giao diện Webapp Demo bằng Streamlit.



\## 2. Hướng dẫn cài đặt và chạy thử

```bash

pip install -r requirements.txt

python predict.py

streamlit run app.py

```

