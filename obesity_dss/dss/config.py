# -*- coding: utf-8 -*-
"""Các tham số và giả định của hệ thống. Chỉnh tại đây, không cần sửa code khác."""

# Đối tượng: người trưởng thành khỏe mạnh (theo góp ý của cô)
AGE_MIN, AGE_MAX = 18, 65

# Hệ số vận động (nhân với BMR để ra TDEE) - nguồn: Harris-Benedict/FAO-WHO-UNU, dùng phổ biến
ACTIVITY_LEVELS = {
    "Ít vận động (dân văn phòng, ít tập thể thao)": 1.2,
    "Vận động nhẹ (tập 1-3 ngày/tuần)": 1.375,
    "Vận động vừa (tập 3-5 ngày/tuần)": 1.55,
    "Vận động cao (tập 6-7 ngày/tuần)": 1.725,
}

# Điều chỉnh năng lượng theo mục tiêu (kcal/ngày)
# Thâm hụt 500 kcal/ngày ~ giảm ~0,45 kg/tuần; thặng dư 300 kcal/ngày ~ tăng chậm, an toàn
DEFICIT_KCAL = 500
SURPLUS_KCAL = 300

# Mức năng lượng tối thiểu an toàn cho người trưởng thành (giả định, tham khảo khuyến nghị lâm sàng)
MIN_KCAL = {"Nam": 1500, "Nữ": 1200}

# Tỉ lệ năng lượng từ đa lượng (% kcal) - theo khoảng AMDR của WHO/FAO
MACRO_PCT = {
    "protein": (0.15, 0.30),
    "fat": (0.20, 0.35),
    "carb": (0.45, 0.60),
}

# Chất xơ tối thiểu (g/ngày) và cholesterol tối đa (mg/ngày) - giả định, có thể điều chỉnh
FIBER_MIN_G = {"Nam": 30, "Nữ": 25}
CHOLESTEROL_MAX_MG = 300

# Cho phép lệch so với năng lượng mục tiêu
ENERGY_TOLERANCE = 0.05

# Từ khóa món ít lành mạnh được loại mặc định (có thể tắt trong giao diện)
AVOID_KEYWORDS = ("chiên", "rán")

# Đa dạng thực đơn
MIN_ITEMS = 6
MIN_GROUPS = 3

# Đường dẫn
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG_PATH = os.path.join(ROOT, "data", "food_catalog.csv")
MODELS_DIR = os.path.join(ROOT, "models")
