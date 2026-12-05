# -*- coding: utf-8 -*-
"""Tính BMI, BMR, TDEE, mục tiêu năng lượng và chỉ tiêu dinh dưỡng."""
from . import config as C


def bmi(weight_kg: float, height_cm: float) -> float:
    return weight_kg / ((height_cm / 100) ** 2)


def bmi_category(value: float):
    """Phân loại BMI theo ngưỡng dùng trong ứng dụng gốc (WHO châu Á)."""
    if value < 18.5:
        return "Thiếu cân", "Thấp"
    if value < 23:
        return "Bình thường", "Trung bình"
    if value < 25:
        return "Thừa cân / tiền béo phì", "Tăng nhẹ"
    if value < 30:
        return "Béo phì độ I", "Cao"
    return "Béo phì độ II", "Rất cao"


def bmr_mifflin(sex: str, weight_kg: float, height_cm: float, age: int) -> float:
    """Mifflin-St Jeor (1990): công thức ước tính năng lượng nghỉ cơ bản."""
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if sex == "Nam" else base - 161


def build_targets(sex, age, height_cm, weight_kg, activity_label, goal) -> dict:
    """Trả về nhu cầu năng lượng và chỉ tiêu đa lượng (gam/ngày) cho mục tiêu đã chọn."""
    bmr = bmr_mifflin(sex, weight_kg, height_cm, age)
    tdee = bmr * C.ACTIVITY_LEVELS[activity_label]

    adjust = {"Duy trì cân nặng": 0,
              "Giảm cân": -C.DEFICIT_KCAL,
              "Tăng cân": C.SURPLUS_KCAL}[goal]
    raw_kcal = tdee + adjust
    floor = C.MIN_KCAL[sex]
    kcal = max(raw_kcal, floor)

    p_lo, p_hi = C.MACRO_PCT["protein"]
    f_lo, f_hi = C.MACRO_PCT["fat"]
    c_lo, c_hi = C.MACRO_PCT["carb"]

    return {
        "goal": goal,
        "bmr": round(bmr),
        "tdee": round(tdee),
        "kcal_raw": round(raw_kcal),
        "kcal": round(kcal),
        "floored": raw_kcal < floor,
        "protein_min": round(kcal * p_lo / 4, 1),   # 1 g protein ~ 4 kcal
        "protein_max": round(kcal * p_hi / 4, 1),
        "fat_min": round(kcal * f_lo / 9, 1),       # 1 g chất béo ~ 9 kcal
        "fat_max": round(kcal * f_hi / 9, 1),
        "carb_min": round(kcal * c_lo / 4, 1),      # 1 g carb ~ 4 kcal
        "carb_max": round(kcal * c_hi / 4, 1),
        "fiber_min": C.FIBER_MIN_G[sex],
        "chol_max": C.CHOLESTEROL_MAX_MG,
    }


def check_eligibility(age: int, pregnant: bool, condition: bool):
    """Chỉ phục vụ người trưởng thành khỏe mạnh theo phạm vi đồ án."""
    if age < C.AGE_MIN or age > C.AGE_MAX:
        return False, f"Hệ thống chỉ hỗ trợ người từ {C.AGE_MIN} đến {C.AGE_MAX} tuổi."
    if pregnant:
        return False, "Phụ nữ mang thai cần chế độ riêng do bác sĩ/chuyên gia dinh dưỡng chỉ định."
    if condition:
        return False, "Người có bệnh lý cần chế độ ăn riêng cần tham khảo bác sĩ hoặc chuyên gia dinh dưỡng."
    return True, ""
