# -*- coding: utf-8 -*-
"""Nạp mô hình đã huấn luyện và dự đoán mức độ béo phì. Dùng chung cho train và app."""
import json
import os
import numpy as np
import pandas as pd
import joblib
from . import config as C

# Thứ tự nhãn của bộ dữ liệu UCI (7 mức). Mã số = vị trí trong danh sách.
LABELS = ["Insufficient_Weight", "Normal_Weight", "Overweight_Level_I", "Overweight_Level_II",
          "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III"]
LABELS_VI = {
    "Insufficient_Weight": "Thiếu cân",
    "Normal_Weight": "Bình thường",
    "Overweight_Level_I": "Thừa cân mức I",
    "Overweight_Level_II": "Thừa cân mức II",
    "Obesity_Type_I": "Béo phì loại I",
    "Obesity_Type_II": "Béo phì loại II",
    "Obesity_Type_III": "Béo phì loại III",
}

# Đặc trưng số và phân loại (tên cột giống bộ dữ liệu UCI)
NUM_FEATURES = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CAT_FEATURES = ["Gender", "family_history_with_overweight", "FAVC", "CAEC", "SMOKE", "SCC", "CALC", "MTRANS"]
HW_FEATURES = ["Height", "Weight"]


def bmi_baseline_label(bmi_value: float) -> str:
    """Phân loại 7 mức theo BMI (WHO). Ngưỡng 27,5 tách thừa cân I/II là giả định xấp xỉ."""
    if bmi_value < 18.5: return "Insufficient_Weight"
    if bmi_value < 25: return "Normal_Weight"
    if bmi_value < 27.5: return "Overweight_Level_I"
    if bmi_value < 30: return "Overweight_Level_II"
    if bmi_value < 35: return "Obesity_Type_I"
    if bmi_value < 40: return "Obesity_Type_II"
    return "Obesity_Type_III"


def build_row(u: dict) -> pd.DataFrame:
    """u: dict với khóa theo tên cột UCI, Height tính bằng MÉT (dataset gốc dùng mét)."""
    row = {
        "Age": float(u["Age"]), "Height": float(u["Height"]), "Weight": float(u["Weight"]),
        "FCVC": float(u["FCVC"]), "NCP": float(u["NCP"]), "CH2O": float(u["CH2O"]),
        "FAF": float(u["FAF"]), "TUE": float(u["TUE"]),
        "Gender": u["Gender"], "family_history_with_overweight": u["family_history_with_overweight"],
        "FAVC": u["FAVC"], "CAEC": u["CAEC"], "SMOKE": u["SMOKE"], "SCC": u["SCC"],
        "CALC": u["CALC"], "MTRANS": u["MTRANS"],
    }
    return pd.DataFrame([row])


def load_bundle(models_dir: str = C.MODELS_DIR):
    """Trả về dict gồm hai mô hình (full, no_hw) và metadata; None nếu chưa huấn luyện."""
    full_p = os.path.join(models_dir, "model_full.joblib")
    nohw_p = os.path.join(models_dir, "model_no_hw.joblib")
    if not (os.path.exists(full_p) and os.path.exists(nohw_p)):
        return None
    return {
        "full": joblib.load(full_p),
        "no_hw": joblib.load(nohw_p),
        "meta": json.load(open(os.path.join(models_dir, "meta.json"), encoding="utf-8")),
    }


def predict(bundle, u: dict):
    """Trả về (nhãn, độ tin cậy, phân bố xác suất, dự đoán chỉ từ thói quen không dùng chiều cao/cân nặng)."""
    X = build_row(u)
    proba = bundle["full"].predict_proba(X)[0]
    idx = int(np.argmax(proba))
    proba_nohw = bundle["no_hw"].predict_proba(X.drop(columns=HW_FEATURES))[0]
    idx_nohw = int(np.argmax(proba_nohw))
    return {
        "label": LABELS[idx],
        "label_vi": LABELS_VI[LABELS[idx]],
        "confidence": float(proba[idx]),
        "proba": {LABELS_VI[l]: float(p) for l, p in zip(LABELS, proba)},
        "habits_only_label_vi": LABELS_VI[LABELS[idx_nohw]],
        "habits_only_confidence": float(proba_nohw[idx_nohw]),
    }


def risk_factors(u: dict):
    """Giải thích bằng luật từ các câu trả lời (không phải kết quả mô hình)."""
    out = []
    if u["family_history_with_overweight"] == "yes":
        out.append("Có người thân thừa cân/béo phì")
    if u["FAVC"] == "yes":
        out.append("Thường ăn thực phẩm nhiều calo")
    if u["FCVC"] < 2:
        out.append("Ít ăn rau xanh")
    if u["NCP"] >= 3 and u["CAEC"] in ("Frequently", "Always"):
        out.append("Ăn vặt thường xuyên giữa các bữa")
    if u["FAF"] < 1:
        out.append("Ít hoạt động thể chất")
    if u["CH2O"] < 2:
        out.append("Uống ít nước")
    if u["TUE"] >= 2:
        out.append("Thời gian dùng thiết bị điện tử nhiều")
    if u["SMOKE"] == "yes":
        out.append("Hút thuốc lá")
    return out
