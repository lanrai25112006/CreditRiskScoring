from sklearn.base import BaseEstimator, TransformerMixin


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Tạo các đặc trưng tài chính và flag báo khuyết thiếu từ dữ liệu HMEQ."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["DEBTINC_MISSING"] = X["DEBTINC"].isnull().astype(int)
        X["MISSING_COUNT"] = X.isnull().sum(axis=1)
        X["LTV"] = X["LOAN"] / (X["VALUE"] + 1e-5)
        X["CLTV"] = (X["LOAN"] + X["MORTDUE"]) / (X["VALUE"] + 1e-5)
        return X