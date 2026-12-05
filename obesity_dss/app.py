# -*- coding: utf-8 -*-
"""
Hệ hỗ trợ quyết định chế độ ăn uống dựa trên mức độ béo phì và chế độ sinh hoạt.
Chạy:  streamlit run app.py
"""
import os
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from dss import config as C
from dss.food_data import load_catalog
from dss.nutrition import bmi, bmi_category, build_targets, check_eligibility
from dss.classifier import load_bundle, predict, risk_factors
from dss.optimizer import solve_menus, PRESETS, BLOCK_NAMES_VI

st.set_page_config(page_title="Hệ hỗ trợ quyết định dinh dưỡng", page_icon="🥗", layout="wide")

# Thành viên nhóm
MEMBERS = [
    ("Bùi Lê Minh Nhựt", "25TH0015"),
    ("Phạm Thị Minh Thuyết", "25TH0035"),
    ("Phan Minh Lãm", "25TH0029"),
]

WEEKDAYS = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]

st.markdown("""
<style>
.main-title {font-size:2rem;color:#1E3A8A;font-weight:700;margin-bottom:0.2rem;}
.sub-title {font-size:1rem;color:#4B5563;margin-bottom:1rem;}
.disclaimer {background:#FEF3C7;border-left:5px solid #D97706;padding:10px 14px;border-radius:6px;font-size:0.9rem;}
.day-card-past {background:#8B3A2B;color:#fff;padding:10px 6px;border-radius:10px;text-align:center;margin-bottom:6px;}
.day-card-today {background:#C29B38;color:#fff;padding:10px 6px;border-radius:10px;text-align:center;border:3px solid #1E3A8A;margin-bottom:6px;}
.day-card-future {background:#C29B38;color:#fff;padding:10px 6px;border-radius:10px;text-align:center;margin-bottom:6px;}
.date-label {font-size:0.85rem;font-weight:600;}
.cal-value {font-size:1.1rem;font-weight:800;}
.status-tag {font-size:0.75rem;margin-top:2px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_catalog():
    return load_catalog()


@st.cache_resource
def get_models():
    return load_bundle()


catalog = get_catalog()
bundle = get_models()

DEFAULT_PROFILE = {
    "Age": 32, "Gender": "Nam", "Height_cm": 168.0, "Weight": 76.5, "waist": 88.0, "hip": 100.0,
    "activity": "Vận động nhẹ (tập 1-3 ngày/tuần)",
    "FCVC": 2, "NCP": 3, "CH2O": 2, "FAF": 1, "TUE": 1,
    "FAVC": "no", "CAEC": "Sometimes", "CALC": "Sometimes", "SMOKE": "no", "SCC": "no",
    "MTRANS": "Public_Transportation", "family_history_with_overweight": "yes",
}

CAEC_OPTS = {"Không bao giờ": "no", "Thỉnh thoảng": "Sometimes", "Thường xuyên": "Frequently", "Luôn luôn": "Always"}
MTRANS_OPTS = {"Xe buýt/tàu điện": "Public_Transportation", "Đi bộ": "Walking", "Ô tô": "Automobile",
               "Xe máy": "Motorbike", "Xe đạp": "Bike"}
FAF_OPTS = {"Không tập": 0, "1–2 ngày/tuần": 1, "3–4 ngày/tuần": 2, "5 ngày trở lên": 3}
TUE_OPTS = {"0–2 giờ/ngày": 0, "3–5 giờ/ngày": 1, "Trên 5 giờ/ngày": 2}
CH2O_OPTS = {"Dưới 1 lít": 1, "1–2 lít": 2, "Trên 2 lít": 3}
FCVC_OPTS = {"Hiếm khi": 1, "Thỉnh thoảng": 2, "Thường xuyên": 3}
GOALS = ["Duy trì cân nặng", "Giảm cân", "Tăng cân"]

st.session_state.setdefault("profile", None)
st.session_state.setdefault("assessment", None)
st.session_state.setdefault("targets", None)
st.session_state.setdefault("goal", "Giảm cân")
st.session_state.setdefault("menu_result", None)
st.session_state.setdefault("schedule", {})
st.session_state.setdefault("approved_plan", None)


def yn(v):
    return "yes" if v == "Có" else "no"


# ---------------------------------------------------------
# Hàm dùng chung
# ---------------------------------------------------------
def require_targets():
    if st.session_state["profile"] is None or st.session_state["targets"] is None:
        st.warning("Hãy nhập thông tin ở chức năng 1 và chọn mục tiêu ở chức năng 2 trước.")
        st.stop()
    ok, msg = check_eligibility(st.session_state["profile"]["Age"], False, False)
    if not ok:
        st.error(msg)
        st.stop()
    return st.session_state["targets"]


def day_totals(items):
    keys = ["kcal", "protein", "fat", "carb", "fiber", "chol"]
    return {k: round(sum(it[k] for it in items), 1) for k in keys}


def manual_item(row, grams):
    f = grams / 100
    return {
        "food": row["food_name"], "grams": grams,
        "kcal": round(row["calories"] * f), "protein": round(row["protein"] * f, 1),
        "fat": round(row["fat"] * f, 1), "carb": round(row["carbohydrates"] * f, 1),
        "fiber": round(row["fiber"] * f, 1), "chol": round(row["cholesterol"] * f, 1),
    }


def add_items(day_iso, items):
    day = st.session_state["schedule"].setdefault(day_iso, [])
    for it in items:
        day.append({k: it[k] for k in ["food", "grams", "kcal", "protein", "fat", "carb", "fiber", "chol"]})


def remaining_targets(t, tot):
    """Mục tiêu còn lại trong ngày sau khi đã ăn một phần."""
    r = dict(t)
    r["kcal"] = max(0, round(t["kcal"] - tot["kcal"]))
    r["protein_min"] = max(0.0, round(t["protein_min"] - tot["protein"], 1))
    r["protein_max"] = max(0.0, round(t["protein_max"] - tot["protein"], 1))
    r["fat_min"] = max(0.0, round(t["fat_min"] - tot["fat"], 1))
    r["fat_max"] = max(0.0, round(t["fat_max"] - tot["fat"], 1))
    r["carb_min"] = max(0.0, round(t["carb_min"] - tot["carb"], 1))
    r["carb_max"] = max(0.0, round(t["carb_max"] - tot["carb"], 1))
    r["fiber_min"] = max(0.0, round(t["fiber_min"] - tot["fiber"], 1))
    r["chol_max"] = max(0.0, round(t["chol_max"] - tot["chol"], 1))
    return r


def render_assessment(a):
    ok, msg = a["eligible"]
    if not ok:
        st.error(msg)
        return

    ml = a["ml"]
    st.markdown("### Kết quả dự đoán")
    if ml is None:
        st.info("Chưa có mô hình học máy, chỉ hiển thị đánh giá theo BMI.")
    else:
        st.markdown(f"## {ml['label_vi']}")
        st.progress(ml["confidence"], text=f"Độ tin cậy của mô hình: {ml['confidence']*100:.0f}%")
        st.markdown(f"**Chỉ dựa trên thói quen** (không dùng chiều cao, cân nặng): "
                    f"{ml['habits_only_label_vi']} ({ml['habits_only_confidence']*100:.0f}%)")
        with st.expander("Xác suất các nhóm"):
            st.bar_chart(pd.Series(ml["proba"], name="Xác suất"))

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Chỉ số BMI", f"{a['bmi']:.1f} kg/m²")
        st.metric("Tỉ lệ eo/mông (WHR)", f"{a['whr']:.2f}")
        st.markdown(f"**Phân loại theo BMI:** {a['bmi_cat'][0]} — nguy cơ chuyển hóa: `{a['bmi_cat'][1]}`")
    with c2:
        st.markdown("##### Các yếu tố nguy cơ từ thói quen")
        if a["risks"]:
            for r in a["risks"]:
                st.write(f"- {r}")
        else:
            st.write("- Chưa ghi nhận yếu tố nguy cơ nổi bật từ thói quen.")

    st.markdown('<div class="disclaimer">⚠️ Kết quả chỉ mang tính tham khảo cho đồ án, không thay thế chẩn đoán của bác sĩ hoặc tư vấn của chuyên gia dinh dưỡng.</div>', unsafe_allow_html=True)

    with st.expander("Mô hình học máy đã được đánh giá như thế nào?"):
        path = os.path.join(C.MODELS_DIR, "metrics_summary.csv")
        if os.path.exists(path):
            st.dataframe(pd.read_csv(path, encoding="utf-8-sig").round(3), hide_index=True)
            st.caption("Bộ dữ liệu có phần lớn bản ghi tổng hợp, nên kết quả chỉ mang tính tham khảo.")
        else:
            st.write("Chưa có kết quả. Hãy chạy script huấn luyện để tạo bảng so sánh.")


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
st.sidebar.title("🥗 Hệ hỗ trợ quyết định")
page = st.sidebar.radio("Chức năng", [
    "1. Đánh giá tình trạng cân nặng",
    "2. Nhu cầu dinh dưỡng & mục tiêu",
    "3. Đề xuất & tối ưu thực đơn",
    "4. Lịch trình dinh dưỡng",
    "5. Danh mục thực phẩm",
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Thành viên nhóm 9 (NT25CTH)**")
for name, mssv in MEMBERS:
    st.sidebar.markdown(f"- {name} – {mssv}")
if bundle is None:
    st.sidebar.warning("Chưa có mô hình học máy. Chạy `python -m ml.train_model --data data/obesity.csv` để huấn luyện.")


# ---------------------------------------------------------
# 1. ĐÁNH GIÁ TÌNH TRẠNG CÂN NẶNG
# ---------------------------------------------------------
if page.startswith("1."):
    st.markdown('<div class="main-title">📊 Đánh giá tình trạng cân nặng</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Nhập thông tin cá nhân và thói quen sinh hoạt, kết quả hiển thị ở trên cùng.</div>', unsafe_allow_html=True)
    st.info("Ứng dụng phù hợp với người trưởng thành khỏe mạnh, không mắc các bệnh tim mạch, chuyển hóa.")

    result_slot = st.container()
    p = st.session_state["profile"] or DEFAULT_PROFILE

    with st.form("assess_form"):
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Thông tin nhân trắc")
            age = st.slider("Tuổi", C.AGE_MIN, C.AGE_MAX, p["Age"])
            gender = st.selectbox("Giới tính", ["Nam", "Nữ"], index=0 if p["Gender"] == "Nam" else 1)
            height = st.number_input("Chiều cao (cm)", 120.0, 220.0, float(p["Height_cm"]), 0.5)
            weight = st.number_input("Cân nặng (kg)", 30.0, 200.0, float(p["Weight"]), 0.5)
            waist = st.number_input("Vòng eo (cm)", 50.0, 150.0, float(p["waist"]), 0.5)
            hip = st.number_input("Vòng mông (cm)", 60.0, 160.0, float(p["hip"]), 0.5)
            activity = st.selectbox("Mức độ vận động (dùng để tính nhu cầu năng lượng)",
                                    list(C.ACTIVITY_LEVELS.keys()),
                                    index=list(C.ACTIVITY_LEVELS.keys()).index(p["activity"]))
        with c2:
            st.subheader("Thói quen sinh hoạt")
            fcvc_lbl = st.radio("Tần suất ăn rau xanh", list(FCVC_OPTS.keys()),
                                index=list(FCVC_OPTS.values()).index(p["FCVC"]), horizontal=True)
            ncp = st.select_slider("Số bữa chính mỗi ngày", [1, 2, 3, 4], value=p["NCP"])
            ch2o_lbl = st.radio("Lượng nước mỗi ngày", list(CH2O_OPTS.keys()),
                                index=list(CH2O_OPTS.values()).index(p["CH2O"]), horizontal=True)
            faf_lbl = st.selectbox("Tần suất vận động thể chất", list(FAF_OPTS.keys()),
                                   index=list(FAF_OPTS.values()).index(p["FAF"]))
            tue_lbl = st.selectbox("Thời gian dùng điện thoại/máy tính mỗi ngày", list(TUE_OPTS.keys()),
                                   index=list(TUE_OPTS.values()).index(p["TUE"]))
            favc = st.radio("Thường ăn đồ nhiều calo (đồ chiên, fast food, đồ ngọt)?", ["Không", "Có"],
                            index=1 if p["FAVC"] == "yes" else 0, horizontal=True)
            caec_lbl = st.selectbox("Ăn vặt giữa các bữa", list(CAEC_OPTS.keys()),
                                    index=list(CAEC_OPTS.values()).index(p["CAEC"]))
            calc_lbl = st.selectbox("Uống rượu bia", list(CAEC_OPTS.keys()),
                                    index=list(CAEC_OPTS.values()).index(p["CALC"]))
            smoke = st.radio("Hút thuốc lá?", ["Không", "Có"],
                             index=1 if p["SMOKE"] == "yes" else 0, horizontal=True)
            scc = st.radio("Có theo dõi lượng calo nạp vào?", ["Không", "Có"],
                           index=1 if p["SCC"] == "yes" else 0, horizontal=True)
            mtrans_lbl = st.selectbox("Phương tiện di chuyển chính", list(MTRANS_OPTS.keys()),
                                      index=list(MTRANS_OPTS.values()).index(p["MTRANS"]))
            family = st.radio("Gia đình có người thừa cân/béo phì?", ["Không", "Có"],
                              index=1 if p["family_history_with_overweight"] == "yes" else 0, horizontal=True)
        submitted = st.form_submit_button("Đánh giá", type="primary")

    if submitted:
        st.session_state["profile"] = {
            "Age": age, "Gender": gender, "Height_cm": height, "Weight": weight, "waist": waist, "hip": hip,
            "activity": activity,
            "FCVC": FCVC_OPTS[fcvc_lbl], "NCP": ncp, "CH2O": CH2O_OPTS[ch2o_lbl], "FAF": FAF_OPTS[faf_lbl],
            "TUE": TUE_OPTS[tue_lbl], "FAVC": yn(favc), "CAEC": CAEC_OPTS[caec_lbl], "CALC": CAEC_OPTS[calc_lbl],
            "SMOKE": yn(smoke), "SCC": yn(scc), "MTRANS": MTRANS_OPTS[mtrans_lbl],
            "family_history_with_overweight": yn(family),
        }
        pr = st.session_state["profile"]
        ml_user = {
            "Age": pr["Age"], "Gender": "Male" if gender == "Nam" else "Female",
            "Height": pr["Height_cm"] / 100, "Weight": pr["Weight"],  # dataset UCI dùng chiều cao tính bằng mét
            "FCVC": pr["FCVC"], "NCP": pr["NCP"], "CH2O": pr["CH2O"], "FAF": pr["FAF"], "TUE": pr["TUE"],
            "FAVC": pr["FAVC"], "CAEC": pr["CAEC"], "SMOKE": pr["SMOKE"], "SCC": pr["SCC"],
            "CALC": pr["CALC"], "MTRANS": pr["MTRANS"],
            "family_history_with_overweight": pr["family_history_with_overweight"],
        }
        bmi_val = bmi(pr["Weight"], pr["Height_cm"])
        st.session_state["assessment"] = {
            "bmi": bmi_val,
            "bmi_cat": bmi_category(bmi_val),
            "whr": pr["waist"] / pr["hip"],
            "ml": predict(bundle, ml_user) if bundle is not None else None,
            "risks": risk_factors(ml_user),
            "eligible": check_eligibility(pr["Age"], False, False),
        }

    with result_slot:
        a = st.session_state["assessment"]
        if a is None:
            st.caption("Nhập thông tin ở form bên dưới và bấm Đánh giá để xem kết quả.")
        else:
            render_assessment(a)


# ---------------------------------------------------------
# 2. NHU CẦU DINH DƯỠNG & MỤC TIÊU
# ---------------------------------------------------------
elif page.startswith("2."):
    st.markdown('<div class="main-title">🎯 Nhu cầu dinh dưỡng & mục tiêu</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Calories mục tiêu được tính theo cân nặng bạn nhập ở đây.</div>', unsafe_allow_html=True)

    if st.session_state["profile"] is None:
        st.warning("Hãy nhập thông tin ở chức năng 1 trước.")
        st.stop()
    pr = st.session_state["profile"]
    ok, msg = check_eligibility(pr["Age"], False, False)
    if not ok:
        st.error(msg)
        st.stop()

    c_w, c_g = st.columns([1, 2])
    with c_w:
        weight_goal = st.number_input("Cân nặng để tính mục tiêu (kg)", 30.0, 200.0,
                                      float(pr["Weight"]), 0.5)
    with c_g:
        goal = st.radio("Chọn mục tiêu", GOALS, index=GOALS.index(st.session_state["goal"]), horizontal=True)
    st.session_state["goal"] = goal

    t = build_targets(pr["Gender"], pr["Age"], pr["Height_cm"], weight_goal, pr["activity"], goal)
    st.session_state["targets"] = t
    st.caption(f"Tính theo cân nặng {weight_goal:.1f} kg, chiều cao {pr['Height_cm']:.0f} cm, tuổi {pr['Age']}.")

    ap = st.session_state["approved_plan"]
    if ap:
        if ap["targets"]["kcal"] != t["kcal"]:
            st.warning(f"Phương án đã duyệt tính cho mục tiêu {ap['targets']['kcal']} kcal, "
                       f"hiện tại là {t['kcal']} kcal. Nên duyệt lại phương án ở mục 3.")
        st.info(f"Phương án đã duyệt: **{ap['preset']}**, {ap['totals']['kcal']} kcal, "
                f"{len(ap['items'])} món. Thêm vào lịch trình bằng nút ở mục 3.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Năng lượng nghỉ cơ bản (BMR)", f"{t['bmr']} kcal")
    c2.metric("Năng lượng tiêu hao (TDEE)", f"{t['tdee']} kcal")
    c3.metric("Mục tiêu hằng ngày", f"{t['kcal']} kcal")
    if t["floored"]:
        st.warning(f"Mục tiêu giảm cân ban đầu là {t['kcal_raw']} kcal, thấp hơn mức tối thiểu an toàn. "
                   f"Đã nâng lên {t['kcal']} kcal. Nên giảm chậm hơn hoặc chọn duy trì cân nặng.")

    st.markdown("##### Chỉ tiêu đa lượng và vi lượng (mỗi ngày)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Protein", f"{t['protein_min']:.0f}–{t['protein_max']:.0f} g")
    m2.metric("Chất béo", f"{t['fat_min']:.0f}–{t['fat_max']:.0f} g")
    m3.metric("Carbohydrate", f"{t['carb_min']:.0f}–{t['carb_max']:.0f} g")
    m4.metric("Chất xơ tối thiểu", f"{t['fiber_min']} g")
    st.caption(f"Cholesterol tối đa: {t['chol_max']} mg/ngày.")

    with st.expander("Công thức, nguồn tham khảo và giả định"):
        st.markdown(f"""
- **BMR (Mifflin–St Jeor, 1990):** Nam = 10·cân nặng + 6,25·chiều cao(cm) − 5·tuổi + 5; Nữ = … − 161.
- **TDEE = BMR × hệ số vận động** (1,2 / 1,375 / 1,55 / 1,725 theo mức vận động).
- **Mục tiêu:** Duy trì = TDEE; Giảm cân = TDEE − {C.DEFICIT_KCAL} kcal (≈0,45 kg/tuần); Tăng cân = TDEE + {C.SURPLUS_KCAL} kcal.
- **Mức sàn an toàn:** Nam {C.MIN_KCAL['Nam']} kcal, Nữ {C.MIN_KCAL['Nữ']} kcal/ngày (giả định của nhóm).
- **Đa lượng:** protein {int(C.MACRO_PCT['protein'][0]*100)}–{int(C.MACRO_PCT['protein'][1]*100)}%, chất béo {int(C.MACRO_PCT['fat'][0]*100)}–{int(C.MACRO_PCT['fat'][1]*100)}%, carb {int(C.MACRO_PCT['carb'][0]*100)}–{int(C.MACRO_PCT['carb'][1]*100)}% năng lượng (theo khoảng AMDR của WHO/FAO).
- **Chất xơ tối thiểu:** Nam 30 g, Nữ 25 g; **cholesterol** ≤ 300 mg (giả định, có thể điều chỉnh trong `dss/config.py`).
- Nguồn cần ghi vào báo cáo: Mifflin et al. (1990), Am J Clin Nutr; WHO/FAO Energy and Protein Requirements; WHO Fact sheet Obesity and overweight.
""")
    st.info("Chuyển sang mục 3 để đề xuất thực đơn, rồi thêm vào lịch trình ở mục 4.")


# ---------------------------------------------------------
# 3. ĐỀ XUẤT & TỐI ƯU THỰC ĐƠN
# ---------------------------------------------------------
elif page.startswith("3."):
    t = require_targets()
    st.markdown('<div class="main-title">🍽️ Đề xuất & tối ưu thực đơn</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Hệ thống tìm các thực đơn một ngày đáp ứng mục tiêu và các điều kiện bạn đặt, rồi so sánh các phương án.</div>', unsafe_allow_html=True)
    st.info(f"Mục tiêu: **{t['goal']}** – {t['kcal']} kcal/ngày, chất xơ ≥ {t['fiber_min']} g, "
            f"protein {t['protein_min']:.0f}–{t['protein_max']:.0f} g.")

    left, right = st.columns(2)
    with left:
        st.subheader("Ràng buộc")
        groups = sorted(catalog["source_group"].unique())
        excluded_groups = st.multiselect("Nhóm thực phẩm không ăn", groups,
                                         placeholder="Ví dụ: Thủy sản và sản phẩm chế biến")
        excluded_foods = st.multiselect("Món cụ thể không ăn", sorted(catalog["food_name"].tolist()))
        avoid_fried = st.checkbox("Loại món chiên/rán (ít lành mạnh)", value=True)
    with right:
        st.subheader("Tùy chọn")
        preset = st.selectbox("Ưu tiên", list(PRESETS.keys()), index=2,
                              help="Tiết kiệm: ưu tiên giá thấp. Sát mục tiêu: ưu tiên đúng calories. Cân bằng: kết hợp cả hai.")
        n_alt = st.slider("Số phương án so sánh", 1, 3, 3)
        min_items = st.slider("Số món tối thiểu trong ngày (đa dạng)", 3, 10, C.MIN_ITEMS)
        min_groups = st.slider("Số nhóm thực phẩm tối thiểu", 2, 5, C.MIN_GROUPS)
        apply_date = st.date_input("Ngày áp dụng thực đơn", value=date.today())

    if st.button("Tối ưu thực đơn", type="primary"):
        with st.spinner("Đang tìm các phương án thực đơn..."):
            st.session_state["menu_result"] = solve_menus(
                catalog, t, budget=None, excluded_foods=excluded_foods, excluded_groups=excluded_groups,
                preset=preset, n_alternatives=n_alt, min_items=min_items, min_groups=min_groups,
                avoid_fried=avoid_fried)

    res = st.session_state["menu_result"]
    if res is not None:
        st.markdown("---")
        if not res["feasible"]:
            st.error("Không tìm được thực đơn thỏa mãn đồng thời tất cả ràng buộc.")
            d = res["diagnosis"] or {"culprits": []}
            if d["culprits"]:
                names = ", ".join(BLOCK_NAMES_VI[b] for b in d["culprits"])
                st.markdown(f"**Nguyên nhân:** các ràng buộc sau đang xung đột: *{names}*.")
            st.markdown("**Gợi ý:** nới lỏng số món/nhóm tối thiểu, bỏ bớt nhóm thực phẩm loại trừ, "
                        "hoặc tắt lọc món chiên/rán.")
        else:
            alts = res["alternatives"]
            st.subheader(f"So sánh {len(alts)} phương án")
            cmp_rows = []
            for k, a in enumerate(alts, 1):
                tt = a["totals"]
                cmp_rows.append({
                    "Phương án": f"{k}. {a['preset']}",
                    "Số món": len(a["items"]),
                    "Calories (kcal)": tt["kcal"],
                    "Protein (g)": tt["protein"],
                    "Chất xơ (g)": tt["fiber"],
                    "Lệch mục tiêu (kcal)": int(round(tt["kcal"] - t["kcal"])),
                })
            st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, use_container_width=True)

            tabs = st.tabs([f"Phương án {k}" for k in range(1, len(alts) + 1)])
            for k, (tab, a) in enumerate(zip(tabs, alts), 1):
                with tab:
                    tt = a["totals"]
                    st.markdown(f"**Ưu tiên:** {a['preset']}")
                    df_items = pd.DataFrame([{
                        "Món": it["food"].capitalize(), "Nhóm": it["group"].capitalize(),
                        "Khẩu phần (g)": it["grams"], "Calories": it["kcal"], "Protein (g)": it["protein"],
                        "Chất béo (g)": it["fat"], "Carb (g)": it["carb"], "Xơ (g)": it["fiber"],
                    } for it in a["items"]])
                    st.dataframe(df_items, hide_index=True, use_container_width=True)

                    st.markdown("**Mức đáp ứng mục tiêu**")
                    st.progress(min(tt["kcal"] / t["kcal"], 1.0),
                                text=f"Calories: {tt['kcal']} / {t['kcal']} kcal")
                    st.progress(min(tt["protein"] / t["protein_min"], 1.0) if t["protein_min"] > 0 else 1.0,
                                text=f"Protein: {tt['protein']} g (tối thiểu {t['protein_min']:.0f} g)")
                    st.progress(min(tt["fiber"] / t["fiber_min"], 1.0) if t["fiber_min"] > 0 else 1.0,
                                text=f"Chất xơ: {tt['fiber']} g (tối thiểu {t['fiber_min']} g)")

                    if st.session_state["approved_plan"] and st.session_state["approved_plan"]["alt"] == k:
                        st.success("✅ Đây là phương án đã được phê duyệt")
                    if st.button(f"✔️ Phê duyệt phương án {k}", key=f"approve_{k}"):
                        st.session_state["approved_plan"] = {
                            "alt": k,
                            "preset": a["preset"],
                            "items": a["items"],
                            "totals": tt,
                            "targets": {key: t[key] for key in [
                                "goal", "kcal", "protein_min", "protein_max", "fat_min", "fat_max",
                                "carb_min", "carb_max", "fiber_min", "chol_max"]},
                            "criteria": {
                                "Loại trừ nhóm": excluded_groups,
                                "Loại trừ món": excluded_foods,
                                "Loại món chiên/rán": avoid_fried,
                                "Ưu tiên": preset,
                                "Số món tối thiểu": min_items,
                                "Số nhóm tối thiểu": min_groups,
                            },
                        }
                        st.rerun()

                    if st.button(f"➕ Thêm thực đơn này vào lịch trình ngày {apply_date.strftime('%d/%m/%Y')}",
                                 key=f"add_menu_{k}"):
                        add_items(apply_date.isoformat(), a["items"])
                        st.success("Đã thêm vào lịch trình. Xem ở mục 4.")
            st.caption("Giá trị dinh dưỡng lấy từ bộ dữ liệu thực phẩm. Khối lượng chọn theo bước 5 g.")

    ap = st.session_state["approved_plan"]
    if ap:
        st.markdown("---")
        st.subheader("📋 Phương án đã phê duyệt")
        st.markdown(f"**Ưu tiên:** {ap['preset']}  |  **Mục tiêu:** {ap['targets']['goal']} – {ap['targets']['kcal']} kcal/ngày")
        st.markdown("**Tiêu chí và ràng buộc đã áp dụng:**")
        st.table(pd.DataFrame(
            [{"Tiêu chí": k, "Giá trị": ", ".join(map(str, v)) if isinstance(v, list) else str(v)}
             for k, v in ap["criteria"].items()]))
        st.dataframe(pd.DataFrame([{
            "Món": it["food"].capitalize(), "Khẩu phần (g)": it["grams"], "Calories": it["kcal"],
            "Protein (g)": it["protein"], "Chất xơ (g)": it["fiber"],
        } for it in ap["items"]]), hide_index=True, use_container_width=True)
        if st.button("Hủy phê duyệt"):
            st.session_state["approved_plan"] = None
            st.rerun()


# ---------------------------------------------------------
# 4. LỊCH TRÌNH DINH DƯỠNG
# ---------------------------------------------------------
elif page.startswith("4."):
    t = require_targets()
    st.markdown('<div class="main-title">📅 Lịch trình dinh dưỡng</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Theo dõi các món đã ăn và dự kiến trong từng ngày, xem ảnh hưởng đến mục tiêu.</div>', unsafe_allow_html=True)

    ap = st.session_state["approved_plan"]
    if ap:
        if ap["targets"]["kcal"] != t["kcal"]:
            st.warning(f"Phương án đã duyệt tính cho mục tiêu {ap['targets']['kcal']} kcal, "
                       f"hiện tại là {t['kcal']} kcal. Nên duyệt lại phương án ở mục 3.")
        st.info(f"Phương án đã duyệt: **{ap['preset']}**, {ap['totals']['kcal']} kcal, "
                f"{len(ap['items'])} món. Thêm vào lịch trình bằng nút ở mục 3.")

    today = date.today()
    schedule = st.session_state["schedule"]
    st.session_state.setdefault("sel_day", today.isoformat())

    days = [today + timedelta(days=d) for d in range(-6, 8)]
    st.markdown("### Các ngày")
    for r in range(0, len(days), 7):
        cols = st.columns(7)
        for col, d in zip(cols, days[r:r + 7]):
            iso = d.isoformat()
            kcal = day_totals(schedule.get(iso, []))["kcal"]
            pct = round(kcal / t["kcal"] * 100) if kcal else 0
            if d < today:
                css, tag = "day-card-past", "Đã nạp"
            elif d == today:
                css, tag = "day-card-today", "Hôm nay"
            else:
                css, tag = "day-card-future", "Dự kiến"
            with col:
                st.markdown(
                    f'<div class="{css}"><div class="date-label">{WEEKDAYS[d.weekday()]} {d:%d/%m}</div>'
                    f'<div class="cal-value">{kcal} kcal</div>'
                    f'<div class="status-tag">{tag} · {pct}% mục tiêu</div></div>',
                    unsafe_allow_html=True)
                if st.button("Xem", key=f"day_{iso}"):
                    st.session_state["sel_day"] = iso
                    st.session_state.pop("remainder", None)

    rows = []
    for iso in sorted(schedule):
        items = schedule[iso]
        if not items:
            continue
        k = day_totals(items)["kcal"]
        rows.append({
            "Ngày": date.fromisoformat(iso).strftime("%d/%m/%Y"),
            "Trạng thái": "Đã nạp" if date.fromisoformat(iso) < today else "Dự kiến",
            "Số món": len(items),
            "Calories": k,
            "Mục tiêu": t["kcal"],
            "Chênh lệch": int(k - t["kcal"]),
        })
    if rows:
        st.markdown("### Ảnh hưởng đến mục tiêu")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.markdown("---")
    sel = st.session_state["sel_day"]
    sel_date = date.fromisoformat(sel)
    items = schedule.get(sel, [])
    tot = day_totals(items)
    rem = t["kcal"] - tot["kcal"]
    label = "Đã nạp" if sel_date < today else ("Hôm nay" if sel_date == today else "Dự kiến")
    st.subheader(f"Chi tiết ngày {sel_date.strftime('%d/%m/%Y')} ({label})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Calories", f"{tot['kcal']} kcal")
    c2.metric("Mục tiêu", f"{t['kcal']} kcal")
    c3.metric("Còn lại" if rem >= 0 else "Vượt mục tiêu", f"{abs(round(rem))} kcal")
    c4.metric("Số món", len(items))

    p1, p2, p3, p4 = st.columns(4)
    p1.markdown(f"**Protein:** {tot['protein']} g\n\n(mục tiêu {t['protein_min']:.0f}–{t['protein_max']:.0f} g)")
    p2.markdown(f"**Chất béo:** {tot['fat']} g\n\n(mục tiêu {t['fat_min']:.0f}–{t['fat_max']:.0f} g)")
    p3.markdown(f"**Carb:** {tot['carb']} g\n\n(mục tiêu {t['carb_min']:.0f}–{t['carb_max']:.0f} g)")
    p4.markdown(f"**Chất xơ:** {tot['fiber']} g\n\n(tối thiểu {t['fiber_min']} g)")

    if items:
        df_day = pd.DataFrame([{
            "Món": it["food"].capitalize(), "Khẩu phần (g)": it["grams"], "Calories": it["kcal"],
            "Protein (g)": it["protein"], "Chất béo (g)": it["fat"], "Carb (g)": it["carb"],
            "Xơ (g)": it["fiber"],
        } for it in items])
        st.dataframe(df_day, hide_index=True, use_container_width=True)
        if st.button("Xóa toàn bộ món của ngày này", key="clear_day"):
            schedule[sel] = []
            st.session_state.pop("remainder", None)
            st.rerun()
    else:
        st.caption("Chưa có món nào trong ngày này. Thêm từ mục 3 hoặc bằng nút bên dưới.")

    if rem < 0:
        st.warning(f"Đã vượt mục tiêu {abs(round(rem))} kcal trong ngày này.")
    elif sel_date >= today and rem >= 200:
        st.markdown("#### Gợi ý cho phần còn lại trong ngày")
        if st.button("Gợi ý món cho phần còn lại", key="suggest_rem", type="primary"):
            with st.spinner("Đang tính phương án bổ sung..."):
                r = solve_menus(catalog, remaining_targets(t, tot), budget=None, n_alternatives=1,
                                min_items=3, min_groups=2)
            st.session_state["remainder"] = {"day": sel, "result": r}
        rm = st.session_state.get("remainder")
        if rm and rm["day"] == sel:
            if rm["result"]["feasible"]:
                a = rm["result"]["alternatives"][0]
                st.dataframe(pd.DataFrame([{
                    "Món": it["food"].capitalize(), "Khẩu phần (g)": it["grams"], "Calories": it["kcal"],
                    "Protein (g)": it["protein"], "Chất xơ (g)": it["fiber"],
                } for it in a["items"]]), hide_index=True, use_container_width=True)
                if st.button("Thêm phần gợi ý vào ngày này", key="add_rem"):
                    add_items(sel, a["items"])
                    st.session_state.pop("remainder", None)
                    st.rerun()
            else:
                st.warning("Không tìm được món phù hợp với phần còn lại. Có thể chất béo, carb hoặc protein đã gần đầy. "
                           "Thử bớt món đã ăn hoặc đổi mục tiêu.")
    elif sel_date >= today:
        st.caption("Đã gần đủ mục tiêu, không cần bổ sung thêm.")

    with st.expander("➕ Thêm món thủ công vào ngày đã chọn"):
        food = st.selectbox("Món", catalog["food_name"].tolist(), key="manual_food")
        grams = st.number_input("Khẩu phần (g)", 5, 500, 100, 5, key="manual_g")
        if st.button("Thêm món", key="manual_add"):
            row = catalog[catalog["food_name"] == food].iloc[0]
            add_items(sel, [manual_item(row, int(grams))])
            st.rerun()

    st.caption("Lịch trình được lưu trong phiên làm việc. Tải lại trang sẽ mất dữ liệu; cần cơ sở dữ liệu nếu muốn lưu lâu dài.")


# ---------------------------------------------------------
# 5. DANH MỤC THỰC PHẨM
# ---------------------------------------------------------
elif page.startswith("5."):
    st.markdown('<div class="main-title">🥗 Danh mục thực phẩm</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Giá trị dinh dưỡng trên 100 g phần ăn được.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    kw = c1.text_input("Tìm tên món")
    grp = c2.selectbox("Nhóm", ["Tất cả"] + sorted(catalog["source_group"].unique()))
    df = catalog.copy()
    if kw:
        df = df[df["food_name"].str.contains(kw.lower(), case=False)]
    if grp != "Tất cả":
        df = df[df["source_group"] == grp]
    show = df[["food_name", "source_group", "calories", "protein", "fat", "carbohydrates", "fiber", "cholesterol"]].rename(columns={
        "food_name": "Tên món", "source_group": "Nhóm gốc", "calories": "Calories (kcal)", "protein": "Protein (g)",
        "fat": "Chất béo (g)", "carbohydrates": "Carb (g)", "fiber": "Chất xơ (g)", "cholesterol": "Cholesterol (mg)"})
    st.write(f"Số món: **{len(show)}**")
    st.dataframe(show, hide_index=True, use_container_width=True, height=500)