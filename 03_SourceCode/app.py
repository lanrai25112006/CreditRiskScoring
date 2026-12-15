
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from predict import load_model

st.set_page_config(
    page_title="Hệ thống Chấm điểm Tín dụng (Credit Risk Scoring)",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Hệ thống Chấm điểm Tín dụng & Dự báo Nguy cơ Vỡ nợ")
st.caption("Đồ án môn Học máy (608807 - HUCE) | Mô hình tối ưu: XGBoost Pipeline (Test ROC-AUC: 0.96)")

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

# Thanh bên: Cấu hình ngưỡng nghiệp vụ ngân hàng
st.sidebar.header("⚙️ Cấu hình Thẩm định")
threshold = st.sidebar.slider(
    "Ngưỡng cảnh báo vỡ nợ (Decision Threshold)",
    min_value=0.10, max_value=0.80, value=0.35, step=0.05,
    help="Ngưỡng càng thấp -> Ngân hàng càng thận trọng (tăng Recall, giảm bỏ sót ca vỡ nợ)."
)
st.sidebar.info(
    "Gợi ý: Giảm ngưỡng xuống 0.30 - 0.35 giúp giảm tỷ lệ False Negative "
    "(bỏ sót khách hàng vỡ nợ)."
)

# Form nhập thông tin hồ sơ vay
with st.form("credit_form"):
    st.subheader("Nhập thông tin hồ sơ khách hàng vay vốn")
    col1, col2, col3 = st.columns(3)

    with col1:
        loan = st.number_input("Số tiền muốn vay (LOAN - $)", min_value=1000, max_value=200000, value=18000, step=500)
        mortdue = st.number_input("Dư nợ thế chấp hiện tại (MORTDUE - $)", min_value=0, max_value=500000, value=65000, step=1000)
        value = st.number_input("Giá trị tài sản thế chấp (VALUE - $)", min_value=5000, max_value=1000000, value=110000, step=1000)
        reason = st.selectbox("Lý do vay (REASON)", ["DebtCon", "HomeImp", "Missing"])

    with col2:
        job = st.selectbox("Nghề nghiệp (JOB)", ["Office", "ProfExe", "Mgr", "Other", "Self", "Sales", "Missing"])
        yoj = st.number_input("Số năm làm việc (YOJ)", min_value=0.0, max_value=50.0, value=7.0, step=1.0)
        derog = st.number_input("Số báo cáo nợ xấu nghiêm trọng (DEROG)", min_value=0, max_value=15, value=0, step=1)
        delinq = st.number_input("Số hạn mức tín dụng quá hạn (DELINQ)", min_value=0, max_value=15, value=0, step=1)

    with col3:
        clage = st.number_input("Tuổi tài khoản tín dụng lâu nhất (CLAGE - tháng)", min_value=0.0, max_value=1000.0, value=180.0, step=10.0)
        ninq = st.number_input("Số lần truy vấn tín dụng gần đây (NINQ)", min_value=0, max_value=20, value=1, step=1)
        clno = st.number_input("Tổng số tài khoản tín dụng (CLNO)", min_value=0, max_value=80, value=20, step=1)
        missing_debtinc = st.checkbox("Khách hàng KHÔNG cung cấp tỷ lệ nợ/thu nhập (DEBTINC)?", value=False)
        debtinc = st.number_input(
            "Tỷ lệ nợ trên thu nhập (DEBTINC - %)",
            min_value=0.0, max_value=200.0, value=34.0, step=1.0,
            disabled=missing_debtinc
        )

    submitted = st.form_submit_button("Đánh giá Rủi ro Tín dụng", use_container_width=True)

if submitted:
    customer = {
        "LOAN": loan,
        "MORTDUE": mortdue,
        "VALUE": value,
        "REASON": np.nan if reason == "Missing" else reason,
        "JOB": np.nan if job == "Missing" else job,
        "YOJ": yoj,
        "DEROG": derog,
        "DELINQ": delinq,
        "CLAGE": clage,
        "NINQ": ninq,
        "CLNO": clno,
        "DEBTINC": np.nan if missing_debtinc else debtinc
    }

    df_in = pd.DataFrame([customer])
    prob = float(model.predict_proba(df_in)[0, 1])
    credit_score = int(round((1 - prob) * 550 + 300))  # Quy đổi thang điểm tín dụng 300 - 850

    st.divider()
    res1, res2, res3 = st.columns(3)
    res1.metric("Xác suất Vỡ nợ (PD)", f"{prob * 100:.2f}%")
    res2.metric("Điểm Tín dụng quy đổi (300 - 850)", f"{credit_score} điểm")
    res3.metric("Ngưỡng thẩm định hiện tại", f"{threshold * 100:.0f}%")

    if prob >= threshold:
        st.error("CẢNH BÁO RỦI RO CAO (BAD = 1): Đề xuất TỪ CHỐI hoặc yêu cầu bổ sung tài sản đảm bảo.")
    elif prob >= threshold * 0.6:
        st.warning("RỦI RO TRUNG BÌNH (BAD = 0): Đề xuất chuyên viên thẩm định bổ sung hồ sơ thu nhập.")
    else:
        st.success("RỦI RO THẤP (BAD = 0): Hồ sơ an toàn, Đề xuất PHÊ DUYỆT khoản vay.")